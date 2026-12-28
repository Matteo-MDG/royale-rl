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


def next_strength(strength: float, kls, target: float) -> float:
    """The hold's strength for the next update, from this one's average KL of each part."""
    top = max(kls)
    if top > 1.5 * target:
        return min(STRENGTH_MAX, 2 * strength)
    if top < target / 1.5:
        return max(STRENGTH_MIN, strength / 2)
    return strength


class SideGuess(torch.nn.Module):
    """Side predictions, learned beside the moves (--aux-damage: the health its own towers lose in the next 30 s, as a share;
    --aux-dealt: the opponent's towers): one plain layer each on the summary the network sums a decision up in, the one its win
    estimate and its waits read. What they teach the shared layers is the point; nothing plays by them. They are kept beside the
    network, not in it: its layers, the move server, exams and saved AIs know nothing of them. They start at 0, so the first
    step pulls on nothing."""
    LR = 1e-3                                           # (their own; the network learns from them at its own rate)

    def __init__(self, d: int, names):
        super().__init__()
        self.heads = torch.nn.ModuleDict({k: torch.nn.Linear(d, 1) for k in names})
        for h in self.heads.values():
            torch.nn.init.zeros_(h.weight)
            torch.nn.init.zeros_(h.bias)
        self.opt = torch.optim.Adam(self.parameters(), lr=self.LR)

    def saved(self) -> dict:
        return {"heads": {k: v.detach().cpu() for k, v in self.state_dict().items()}, "opt": self.opt.state_dict()}

    def resume(self, st) -> "SideGuess":
        """What saved() gave: each prediction it holds goes on where it was; the optimizer's history only when all are the same."""
        if st:
            mine = self.state_dict()
            self.load_state_dict({**mine, **{k: v for k, v in st["heads"].items() if k in mine}})
            if set(mine) == set(st["heads"]):
                self.opt.load_state_dict(st["opt"])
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
