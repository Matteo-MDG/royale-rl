"""Parts of the learning step for the symmetrical network (examples/train_selfplay.py sym_update): the hold to the human copy
and the start where only the win estimate learns.

The hold (run5, from RoyaleFish's league: training/league.py, league_common.anchor_kl): a penalty for moving away from the
moves of the AI taught on human games, the network the run started from, kept as it was. How far it has moved is measured as
KL(human copy || the AI now) in three parts, each on the decisions where it means something, so that none is drowned out:
  what   wait (and how long), an ability, a save-up or a card: every decision
  card   which card, given that one is played: decisions where a card can be played
  tile   where, for the card it did play: its card plays
The penalty's strength isn't fixed: after each update it doubles while the largest part is over 1.5 times the target, and
halves while it is under the target / 1.5. So the AI is free to move up to about the target and held there."""
from __future__ import annotations

import numpy as np
import torch

from .env import CELLS, N_SLOTS, PLAY_BASE

PARTS = ("what", "card", "tile")
STRENGTH_MIN, STRENGTH_MAX = 0.03, 3.0                  # (RoyaleFish's; it starts at the smaller)
VALUE_ONLY = ("v.", "real_emb.")                        # the weights only the win estimate reads


def choice_logs(logits, act):
    """The network's masked scores -> log-chances (float32): what it does [B, PLAY_BASE + 1] (the last: any card), which card
    given a card [B, 4], and where for the card `act` played [B, CELLS] (of slot 0 where it played none)."""
    lp = torch.log_softmax(logits.float(), 1)
    tiles = lp[:, PLAY_BASE:].view(-1, N_SLOTS, CELLS)
    card = torch.logsumexp(tiles, 2)
    play = torch.logsumexp(card, 1, keepdim=True)
    slot = (act - PLAY_BASE).clamp(min=0) // CELLS
    tile = tiles.gather(1, slot[:, None, None].expand(-1, 1, CELLS))[:, 0]
    return torch.cat([lp[:, :PLAY_BASE], play], 1), card - play, tile - torch.logsumexp(tile, 1, keepdim=True)


def hold_kl(ref, now, act, mask, asked=None):
    """choice_logs of the human copy and of the AI now -> [B, 3]: each decision's KL in each part (PARTS), and [B, 3] whether
    that part counts there. asked [B]: the decisions the human copy was asked about (--hold-share); the others count for
    nothing, and nothing pulls on them."""
    can = mask[:, PLAY_BASE:].any(1)
    counts = torch.stack([torch.ones_like(can), can, act >= PLAY_BASE], 1)
    if asked is not None:
        counts = counts & asked[:, None]
        ref = [torch.where(asked[:, None], p, q.detach()) for p, q in zip(ref, now)]
    kl = torch.stack([(p.exp() * (p - q)).sum(1) for p, q in zip(ref, now)], 1)
    return torch.where(counts, kl, torch.zeros_like(kl)), counts


def next_strength(strength: float, kls, target: float, most: float = STRENGTH_MAX) -> float:
    """The hold's strength for the next update, from this one's average KL of each part. most (--hold-max): it goes no higher;
    at STRENGTH_MIN or under it stays there whatever the KL."""
    if most <= STRENGTH_MIN:
        return most
    top = max(kls)
    if top > 1.5 * target:
        return min(most, 2 * strength)
    if top < target / 1.5:
        return max(STRENGTH_MIN, min(most, strength / 2))
    return min(most, strength)


# The six predictions' weights on ONE scale (--weights, user 2026-12-28). Next card, where and when are picks from a list, scored
# by cross-entropy: around 1-3 whatever is asked. The win and the damage are numbers, scored by the squared miss, which shrinks
# with the square of how much the number varies: a weight of 1 on damage (varies by ~0.1) did what 0.01 does on a pick. On this
# scale a number's miss counts in steps of its usual spread. {name: (setting, what the setting is per 1 on this scale)}
WEIGHTS = {"win": ("vf", 2 / 0.5 ** 2), "taken": ("aux_damage", 1 / 0.1 ** 2), "dealt": ("aux_dealt", 1 / 0.1 ** 2),     # (the win's formula halves it)
           "next": ("aux_next", 1.0), "where": ("aux_where", 1.0), "when": ("aux_when", 1.0)}


def read_weights(text: str) -> dict:
    """--weights "win=0.0625,taken=0.01,...", all six named -> {setting: value} as the learning step uses them."""
    try:
        got = [(k.strip(), float(v)) for k, v in (x.split("=") for x in text.split(","))]
    except ValueError:
        raise ValueError(f"--weights {text}: not name=number,...") from None
    if sorted(k for k, _ in got) != sorted(WEIGHTS) or not all(0 <= v < 10 for _, v in got):
        raise ValueError(f"--weights {text}: name each of {', '.join(WEIGHTS)} once, each from 0 to under 10")
    return {WEIGHTS[k][0]: round(v * WEIGHTS[k][1], 6) for k, v in got}


def even_weights(settings) -> dict:
    """The other way: the weights a run's settings stand for, on the one scale."""
    return {k: round(float(settings.get(s) or 0.0) / per, 5) for k, (s, per) in WEIGHTS.items()}


class SideGuess(torch.nn.Module):
    """Side predictions, learned beside the moves (--aux-damage: the health its own towers lose in the next 30 s, as a share;
    --aux-dealt: the opponent's towers): one plain layer each on the summary the network sums a decision up in, the one its win
    estimate and its waits read. What they teach the shared layers is the point; nothing plays by them. They are kept beside the
    network, not in it: its layers, the move server, exams and saved AIs know nothing of them. They start at 0, so the first
    step pulls on nothing.
    CLASSES (2026-12-27): the opponent's next play - its card (--aux-next), where (--aux-where), when (--aux-when) - picked
    out of several answers. Where is a lane times a depth (LANES x depth, the left lane's first), and the summary is the same
    for a flipped battle: the lane is read off the halves' difference, so a flipped battle gets exactly the flipped guess."""
    LR = 1e-3                                           # (their own; the network learns from them at its own rate)
    CLASSES = {"next": "nxt", "where": "nwhere", "when": "nwhen"}                    # (guess: its answers' name in a segment, -1 none)

    def __init__(self, d: int, sizes, means=None):
        """sizes: {guess: how many answers it picks from (1: a number)}, or just the names of guesses of a number. means: {guess:
        what its answers stand for, e.g. how far ahead they look}, kept with it: resume starts one whose answers changed at 0."""
        super().__init__()
        self.means = dict(means or {})
        sizes = dict(sizes) if isinstance(sizes, dict) else {k: 1 for k in sizes}
        if any((n > 1) != (k in self.CLASSES) for k, n in sizes.items()) or sizes.get("where", 2) % 2:
            raise ValueError(f"side predictions of the wrong size: {sizes}")
        self.heads = torch.nn.ModuleDict({k: torch.nn.Linear(d, n // 2 if k == "where" else n) for k, n in sizes.items()})
        if "where" in sizes:                            # (last: the others keep their place in the optimizer)
            self.lane = torch.nn.Linear(d, sizes["where"] // 2, bias=False)
        for p in self.parameters():
            torch.nn.init.zeros_(p)
        self.opt = torch.optim.Adam(self.parameters(), lr=self.LR)

    def guess(self, k: str, z, turn):
        """Guess k from what the network kept of the decisions (keep_z): [B], or [B, answers]."""
        x = self.heads[k](z.float())
        if k == "where":
            lr = self.lane(turn.float())
            return torch.cat([x + lr, x - lr], 1)
        return x if k in self.CLASSES else x.squeeze(-1)

    @classmethod
    def answers(cls, k: str, segs, dev):
        """The batch's answers to guess k: numbers (NaN: none), or which one it was (-1: none)."""
        t = np.concatenate([s[cls.CLASSES.get(k, k)] for s in segs])
        return torch.as_tensor(t.astype(np.int64) if k in cls.CLASSES else t.astype(np.float32), device=dev)

    @staticmethod
    def has(t):
        return ~torch.isnan(t) if t.is_floating_point() else t >= 0

    @classmethod
    def loss(cls, pred, t, count):
        """This piece's decisions with an answer, `count` of them in the whole minibatch: the mean squared miss, or the mean
        cross-entropy."""
        if t.is_floating_point():
            return cls.misses(pred, t, count)
        ok = t >= 0
        return torch.nn.functional.cross_entropy(pred[ok].float(), t[ok], reduction="sum") / count

    def saved(self) -> dict:
        return {"heads": {k: v.detach().cpu() for k, v in self.state_dict().items()}, "opt": self.opt.state_dict(), "means": self.means}

    def resume(self, st) -> "SideGuess":
        """What saved() gave: each prediction it holds goes on where it was, the optimizer's history of it too. One that learned
        other answers (means) starts at 0, as when it was new: what it had learned would be wrong at once and push hard on the
        shared layers (2026-12-27: the next card went from 5 s to 10 s at update 641 with its old layer, and wins fell there)."""
        if st:
            old = st.get("means", {"next": 10000})      # (saved before they were kept: run5 from 641 to 2026-12-27)
            anew = tuple(f"heads.{k}." for k in self.means if old.get(k, self.means[k]) != self.means[k])
            anew += ("lane.",) if "heads.where." in anew else ()
            mine, had = self.state_dict(), list(st["heads"])
            self.load_state_dict({**mine, **{k: v for k, v in st["heads"].items() if k in mine and not k.startswith(anew or ("-",))}})
            now = self.opt.state_dict()                 # (it goes by the weights' order: state_dict's, there are no buffers)
            now["state"] = {i: st["opt"]["state"][had.index(k)] for i, k in enumerate(mine)
                            if k in had and not k.startswith(anew or ("-",)) and had.index(k) in st["opt"]["state"]}
            self.opt.load_state_dict(now)
        return self

    def start_anew(self, names) -> "SideGuess":
        """These guesses at 0, without history, as when they were new; the others stay as they are."""
        for k in names:
            for p in [*self.heads[k].parameters(), *(self.lane.parameters() if k == "where" else ())]:
                torch.nn.init.zeros_(p)
                self.opt.state.pop(p, None)
        return self

    @staticmethod
    def misses(pred, target, count):
        """The mean squared miss of this piece's decisions with a target (not NaN), `count` of them in the whole minibatch."""
        ok = ~torch.isnan(target)
        return (pred[ok].float() - target[ok]).pow(2).sum() / count


def value_only(net, on: bool):
    """Only the win estimate's own weights learn (on), or all of them. The moves can't change while on: nothing they are
    worked out from is touched."""
    for name, p in net.named_parameters():
        p.requires_grad_(not on or name.startswith(VALUE_ONLY))
