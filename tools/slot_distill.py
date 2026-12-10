"""Switch on the shared slot scorer (rl.model.SlotScore) in a trained network, without losing what it
knows: the new network is taught the old one's choices averaged over every order of the hand.

Why averaged: the old network gave the same hand different chances in different slot orders (top
choice changed in 59% of reorderings, snap 23000), and a slot's order means nothing in the game.
The average over all 24 orders is the old network's choice with the order taken out: what the new
network, which can't see the order, should start from.

Steps:
  1. battles of the old network against itself on the stage 7 deck families: every decision kept
  2. each decision's move chances from the old network in all 24 slot orders, put back in the
     decision's own order and averaged (and its win guess likewise)
  3. the new network (the old weights, SlotScore on, started from their slot averages:
     SlotScore.start_from) learns those chances (cross-entropy) and win guesses, a share held back
     to check on; the learning rate is the trainer's for the old weights and higher for the new layer
  4. optional: a match, new against old, the same decks for both sides
  5. --write: into runs/<run>/trainer.pt (a copy of the old one kept beside it), so the next
     training start goes on from it

usage: python -I tools/slot_distill.py --run runs/run3 [--decisions 40000] [--epochs 6] [--match 200] [--write]
       python -I tools/slot_distill.py --run runs/run3 --use runs/run3/slots_start_NNNNNN.pt   (step 5 only)
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.cards import CardTable  # noqa: E402
from rl.decks import FAMILIES, DeckStage  # noqa: E402
from rl.env import ABILITY, CELLS, N_ACTIONS, N_SLOTS, PLAY_BASE, SAVE_BANK, SAVE_BASE, TwoPlayerEnv, Vocab  # noqa: E402
from rl.model import SLOT_COST, SLOT_READY, ClashNet, pick_moves, to_torch  # noqa: E402

PERMS = list(itertools.permutations(range(N_SLOTS)))          # (the identity first)
SLOTTED = ("hand", "card_live", "card_level")                  # obs parts with a row per hand slot (first 4 rows)


def now():
    return time.strftime("%I:%M %p").lstrip("0")


def make_net(vocab, slots: bool, sd: dict, device):
    ClashNet.use_core = any(k.startswith("core.") for k in sd)
    ClashNet.use_dmg = any(k.startswith("dmg.") for k in sd)
    ClashNet.use_slots = slots
    try:
        net = ClashNet(len(vocab.units), len(vocab.cards))
        net.load_state_dict(sd)
    finally:
        ClashNet.use_slots = False
    return net.to(device)


def perm_index(p) -> np.ndarray:
    """For slot order p (new slot s shows old slot p[s]): each move's index in the new order -> its
    index in the old order."""
    idx = np.arange(N_ACTIONS)
    for s in range(N_SLOTS):
        idx[SAVE_BASE + s] = SAVE_BASE + p[s]
        idx[PLAY_BASE + s * CELLS:PLAY_BASE + (s + 1) * CELLS] = np.arange(PLAY_BASE + p[s] * CELLS,
                                                                           PLAY_BASE + (p[s] + 1) * CELLS)
    return idx


def permute_obs(ob: dict, p) -> dict:
    """Batched torch obs with the hand slots reordered (new slot s shows old slot p[s])."""
    p = list(p)
    o = dict(ob)
    for k in SLOTTED:
        if k in o:
            o[k] = torch.cat([o[k][:, p], o[k][:, N_SLOTS:]], 1)
    sc = o["scalars"]
    o["scalars"] = torch.cat([sc[:, :SLOT_COST], sc[:, SLOT_COST:SLOT_COST + N_SLOTS][:, p],
                              sc[:, SLOT_READY:SLOT_READY + N_SLOTS][:, p], sc[:, SLOT_READY + N_SLOTS:]], 1)
    return o


def permute_mask(m: torch.Tensor, p) -> torch.Tensor:
    return m[:, torch.as_tensor(perm_index(p), device=m.device)]


def by_slot(pr: torch.Tensor) -> torch.Tensor:
    """[B, N_ACTIONS] chances -> [B, 11]: all waits, ability, bank, save slot 0-3, play slot 0-3."""
    play = pr[:, PLAY_BASE:].reshape(len(pr), N_SLOTS, CELLS).sum(-1)
    return torch.cat([pr[:, :ABILITY].sum(1, keepdim=True), pr[:, ABILITY:ABILITY + 1], pr[:, SAVE_BANK:SAVE_BANK + 1],
                      pr[:, SAVE_BASE:SAVE_BASE + N_SLOTS], play], 1)


def chances(net, ob, mask):
    logits, v = net(ob, mask)
    return torch.softmax(logits.float().masked_fill(~mask, -1e30), -1), v.float()


# ---------------------------------------------------------------- battles

def play(nets: list, n_battles: int, n_envs: int, seed: int, keep: bool, device, deck_spec: str, log_every=20):
    """n_battles battles on n_envs engines at once. nets: [net] (self-play) or [new, old] (a match:
    new plays team (battle number % 2), the same deck pair for both). -> (kept decisions
    [(obs, mask)], wins of nets[0] counted 1 / 0.5 for a draw, battles done)."""
    data = CardTable()
    stage = DeckStage.parse(deck_spec, data)
    rng = random.Random(seed)
    envs = [TwoPlayerEnv(data, seed=seed + 7919 * j) for j in range(n_envs)]
    slots = [None] * n_envs                       # per env: {"obs", "info", "who": [net index per team], "n": battle no}
    started, done_n, wins, kept = 0, 0, 0.0, []
    t0 = time.time()

    def start(j):
        nonlocal started
        if started >= n_battles:
            slots[j] = None
            return
        decks = stage.sample(rng, 0)
        obs, info = envs[j].reset(seed=rng.randrange(2 ** 31), decks=decks)
        who = [0, 0] if len(nets) == 1 else ([0, 1] if started % 2 == 0 else [1, 0])
        slots[j] = {"obs": obs, "info": info, "who": who, "n": started}
        started += 1

    for j in range(n_envs):
        start(j)
    with torch.no_grad():
        while any(s is not None for s in slots):
            ask = {}                                  # net index -> [(env, team)]
            masks = {}
            for j, s in enumerate(slots):
                if s is None:
                    continue
                mk = envs[j].action_masks()
                for t in (0, 1):
                    if s["info"][t]["acting"]:
                        ask.setdefault(s["who"][t], []).append((j, t))
                        masks[(j, t)] = mk[t]
            acts = {}
            for k, who in ask.items():
                obs_l = [slots[j]["obs"][t] for j, t in who]
                m = torch.as_tensor(np.stack([masks[w] for w in who]), device=device)
                logits, _ = nets[k](to_torch(obs_l, device), m)
                a, _ = pick_moves(logits.float(), m, False)
                for (j, t), x in zip(who, a.tolist()):
                    acts[(j, t)] = int(x)
                    if keep:
                        kept.append(({kk: vv.copy() for kk, vv in slots[j]["obs"][t].items()}, masks[(j, t)].copy()))
            for j, s in enumerate(slots):
                if s is None:
                    continue
                obs, _, over, info = envs[j].step((acts.get((j, 0), 0), acts.get((j, 1), 0)))
                s["obs"], s["info"] = obs, info
                if over:
                    w = info[0].get("winner")
                    if not info[0].get("crashed"):
                        done_n += 1
                        new_team = s["who"].index(0)
                        wins += 1.0 if w == new_team else (0.5 if w is None else 0.0)
                    if done_n % log_every == 0 and done_n:
                        extra = f", {len(kept)} decisions" if keep else f", new {100 * wins / done_n:.1f}%"
                        print(f"  {done_n}/{n_battles} battles{extra}, {time.time() - t0:.0f} s", flush=True)
                    start(j)
    for e in envs:
        e.close()
    return kept, wins, done_n


# ---------------------------------------------------------------- targets

@torch.no_grad()
def targets(old, kept, device, chunk=24):
    """-> (the chances averaged over the 24 orders [N, N_ACTIONS] half precision on the CPU, the win
    guess averaged [N], and the old network's own order's chances by slot vs the average: KL)."""
    maps = torch.as_tensor(np.stack([perm_index(p) for p in PERMS]), device=device)      # [24, A]
    tgt, val, kl_own = [], [], []
    for i in range(0, len(kept), chunk):
        part = kept[i:i + chunk]
        ob = to_torch([o for o, _ in part], device)
        mk = torch.as_tensor(np.stack([m for _, m in part]), device=device)
        B = len(part)
        acc = torch.zeros(B, N_ACTIONS, device=device)
        vacc = torch.zeros(B, device=device)
        own = None
        for pi, p in enumerate(PERMS):
            pr, v = chances(old, permute_obs(ob, p), permute_mask(mk, p))
            acc.scatter_add_(1, maps[pi].expand(B, -1), pr)               # (back in the decision's own order)
            vacc += v
            if pi == 0:
                own = pr
        acc /= len(PERMS)
        tgt.append(acc.half().cpu())
        val.append((vacc / len(PERMS)).cpu())
        kl_own.append(kl(acc, own).cpu())
    return torch.cat(tgt), torch.cat(val), torch.cat(kl_own)


def kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, over the moves p gives any chance."""
    p = p.float()
    on = p > 0
    return torch.where(on, p * (torch.log(p.clamp_min(1e-30)) - torch.log(q.float().clamp_min(1e-30))), 0.0).sum(1)


# ---------------------------------------------------------------- learning

def check(net, kept, tgt, val, idx, device, chunk=128):
    """On the held-back decisions: (mean KL(average || net) over every move, tiles included; the
    share whose top choice by slot matches the average's; the win guess's mean squared error; the
    card-choice KL: over which card or wait only, tiles summed)."""
    net.eval()
    kls, ckls, agree, mse = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            j = idx[i:i + chunk]
            ob = to_torch([kept[x][0] for x in j], device)
            mk = torch.as_tensor(np.stack([kept[x][1] for x in j]), device=device)
            pr, v = chances(net, ob, mk)
            t = tgt[j].to(device).float()
            kls.append(kl(t, pr).cpu())
            ckls.append(kl(by_slot(t), by_slot(pr)).cpu())
            agree.append((by_slot(pr).argmax(1) == by_slot(t).argmax(1)).float().cpu())
            mse.append(((v - val[j].to(device)) ** 2).cpu())
    return (float(torch.cat(kls).mean()), float(torch.cat(agree).mean()), float(torch.cat(mse).mean()),
            float(torch.cat(ckls).mean()))


def learn(net, kept, tgt, val, train_idx, test_idx, a, device):
    new = [p for n, p in net.named_parameters() if n.startswith("slots.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("slots.")]
    opt = torch.optim.Adam([{"params": rest, "lr": a.lr}, {"params": new, "lr": a.lr_new}])
    rng = np.random.default_rng(a.seed)
    best = None
    for ep in range(a.epochs):
        net.train()
        order = rng.permutation(train_idx)
        t0, tot, n = time.time(), 0.0, 0
        for i in range(0, len(order) - a.batch + 1, a.batch):
            j = order[i:i + a.batch]
            ob = to_torch([kept[x][0] for x in j], device)
            mk = torch.as_tensor(np.stack([kept[x][1] for x in j]), device=device)
            logits, v = net(ob, mk)
            logp = torch.log_softmax(logits.float().masked_fill(~mk, -1e30), -1)
            t = tgt[j].to(device).float()
            ce = -(t * torch.where(t > 0, logp, 0.0)).sum(1).mean()
            loss = ce + a.value_weight * ((v.float() - val[j].to(device)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            tot += float(ce.detach())
            n += 1
        res = check(net, kept, tgt, val, test_idx, device)
        print(f"epoch {ep + 1}/{a.epochs}: train cross-entropy {tot / max(1, n):.4f}; held back: KL {res[0]:.4f} (card choice {res[3]:.4f}), "
              f"top choice same {100 * res[1]:.1f}%, win guess error {res[2]:.4f} ({time.time() - t0:.0f} s, {now()})",
              flush=True)
        if best is None or res[0] < best[0]:
            best = (res[0], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep + 1, res)
    net.load_state_dict(best[1])
    print(f"kept epoch {best[2]} (lowest held-back KL)", flush=True)
    return best[3]


# ---------------------------------------------------------------- main

def write(run: Path, ckpt: Path, st: dict, sd: dict, it: int):
    """The new network into trainer.pt (its optimizer history kept: the new layer's starts empty);
    the old trainer.pt kept beside it as trainer_before_slots_NNNNNN.pt."""
    keep = run / f"trainer_before_slots_{it:06d}.pt"
    if not keep.exists():
        shutil.copy2(ckpt, keep)
    st["net"] = sd
    tmp = ckpt.with_suffix(".tmp")
    torch.save(st, tmp)
    tmp.replace(ckpt)
    print(f"wrote {ckpt} (the old one: {keep})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="runs/run3")
    ap.add_argument("--decisions", type=int, default=40000, help="decisions to learn from (both sides of self-play battles)")
    ap.add_argument("--envs", type=int, default=24, help="battles played at once")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5, help="for the old weights (the trainer's --lr)")
    ap.add_argument("--lr-new", type=float, default=1e-3, help="for the new layer")
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--hold-back", type=float, default=0.1, help="share of the decisions held back to check on")
    ap.add_argument("--match", type=int, default=0, help="battles of new against old afterwards (0: none)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--write", action="store_true", help="put the new network into runs/<run>/trainer.pt (old one kept)")
    ap.add_argument("--use", default="", help="put an earlier run's result (slots_start_NNNNNN.pt) into trainer.pt "
                    "and stop: only when trainer.pt is still at that update")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = (ROOT / a.run) if not Path(a.run).is_absolute() else Path(a.run)
    ckpt = run / "trainer.pt"
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    it = st["iteration"]
    if any(k.startswith("slots.") for k in st["net"]) and float(st["net"]["slots.on"]) > 0.5:
        raise SystemExit(f"{ckpt} has the slot scorer on already")
    if a.use:
        made = torch.load(a.use, map_location="cpu", weights_only=False)
        if made["iteration"] != it:
            raise SystemExit(f"{a.use} was made from update {made['iteration']}, trainer.pt is at {it}: run this again")
        write(run, ckpt, st, made["net"], it)
        return
    vocab = Vocab(CardTable())
    old = make_net(vocab, False, st["net"], device).eval()
    deck_spec = "families:" + "|".join(FAMILIES)
    print(f"{now()}: update {it}; collecting {a.decisions} decisions from self-play on {len(FAMILIES)} families", flush=True)
    n_b = max(1, a.decisions // 700 + 1)          # (~350 decisions a side a battle; more are started if short)
    kept, _, done = [], 0.0, 0
    seed = a.seed
    while len(kept) < a.decisions:
        k, _, d = play([old], n_b, a.envs, seed, True, device, deck_spec)
        kept += k
        done += d
        seed += 1
    kept = kept[:a.decisions]
    print(f"{now()}: {len(kept)} decisions from {done} battles", flush=True)
    t0 = time.time()
    tgt, val, kl_own = targets(old, kept, device)
    print(f"{now()}: averaged over the 24 orders ({time.time() - t0:.0f} s). The old network's own order vs the average: "
          f"KL {float(kl_own.mean()):.4f}", flush=True)
    new = make_net(vocab, True, st["net"], device)
    new.slots.start_from(new)
    idx = np.random.default_rng(a.seed).permutation(len(kept))
    n_test = int(len(kept) * a.hold_back)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    # the old network on the held-back decisions in their own order: how close it is to its own average
    o_kl, o_agree, o_mse, o_ckl = check(old, kept, tgt, val, test_idx, device)
    s_kl, s_agree, s_mse, s_ckl = check(new, kept, tgt, val, test_idx, device)
    print(f"held back ({n_test}): old network in its own order KL {o_kl:.4f} (card choice {o_ckl:.4f}), "
          f"top choice same {100 * o_agree:.1f}%, win guess error {o_mse:.4f}")
    print(f"held back: new network at the start KL {s_kl:.4f} (card choice {s_ckl:.4f}), top choice same "
          f"{100 * s_agree:.1f}%, win guess error {s_mse:.4f}", flush=True)
    res = learn(new, kept, tgt, val, train_idx, test_idx, a, device)
    summary = {"iteration": it, "decisions": len(kept), "battles": done, "old_kl": o_kl, "old_top_same": o_agree,
               "old_value_err": o_mse, "old_card_kl": o_ckl, "start_kl": s_kl, "start_card_kl": s_ckl, "start_top_same": s_agree, "new_kl": res[0], "new_top_same": res[1],
               "new_value_err": res[2], "new_card_kl": res[3]}
    new.eval()
    if a.match > 0:
        print(f"{now()}: match, new against old: {a.match} battles", flush=True)
        _, wins, n = play([new, old], a.match, a.envs, a.seed + 1000, False, device, deck_spec)
        summary.update(match_battles=n, match_new_share=wins / max(1, n))
        print(f"{now()}: new won {100 * wins / max(1, n):.1f}% of {n}", flush=True)
    sd = {k: v.detach().cpu() for k, v in new.state_dict().items()}
    out = run / f"slots_start_{it:06d}.pt"
    torch.save({"net": sd, "iteration": it, "summary": summary}, out)
    print(f"saved {out}")
    if a.write:
        write(run, ckpt, st, sd, it)
    (run / f"slots_start_{it:06d}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
