"""Self-play PPO on the battle backend (rl/engine.py; CPU, multi-process).

    python -I examples/train_selfplay.py --workers 14 --iterations 2000
    python -I examples/train_selfplay.py --smoke            (tiny run to check everything works)

Battles run in the external battle program configured for rl/engine.py (ROYALE_BATTLE_CMD or
rl/backend_local.json); each environment keeps one such process running.

Each iteration:
  1. the learner's weights are saved to runs/<name>/latest.pt;
  2. every worker process loads them and plays `--steps` decisions spread over its
     --envs-per-worker battles (the network runs batched over them), each against an opponent
     drawn from the league (current policy / past snapshot / heuristic / random);
  3. the main process runs a PPO update on all segments (masked categorical policy, GAE).
     With --overlap (the default when the update runs on the GPU) the workers already play the
     next batch during the update, with the weights from before it.
Every --snapshot-every iterations the policy joins the league; every --eval-every it is
scored against the heuristic bot. Deck mix comes from rl.decks.DeckPool (archetypes,
regular-match and ladder decks if data/decks/*.json exist, plus random decks).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.agents import HeuristicAgent, RandomAgent, evaluate  # noqa: E402
from rl.cards import CardTable  # noqa: E402
from rl.decks import DeckStage  # noqa: E402
from rl.env import N_ACTIONS, RewardConfig, TwoPlayerEnv, Vocab  # noqa: E402
from rl.model import OBS_KEYS, ClashNet, TorchAgent, masked_dist, to_torch  # noqa: E402

# ----------------------------------------------------------------------------- workers
# Each worker plays --envs-per-worker battles side by side and runs the network once per
# decision round for all of them: the learner's moves and the "self" opponents' moves in one
# batch, each league snapshot's moves in another. (One forward pass per decision costs about
# 2.5x more per observation than a batch of 16.)
_W = {}
SNAPSHOT_NETS = 4           # league snapshot nets a worker keeps loaded (~7 MB each)


def _make_net(vocab):
    return ClashNet(len(vocab.units), len(vocab.cards))


def _worker_init(seed, heartbeat, reward_kw, n_envs, deck_spec, watch_dir=None):
    torch.set_num_threads(1)
    from rl.cards import CardTable
    from rl.decks import DeckStage
    data = CardTable()
    wid = mp.current_process()._identity[0]
    vocab = Vocab(data)
    slots = [{"env": TwoPlayerEnv(data, heartbeat=heartbeat, reward=RewardConfig(**reward_kw),
                                  seed=seed + wid * 1000 + j), "obs": None} for j in range(n_envs)]
    _W.update(slots=slots, vocab=vocab, net=_make_net(vocab), version=None, snaps=OrderedDict(),
              rng=random.Random(seed + wid), stage=DeckStage.parse(deck_spec, data))
    if watch_dir and wid == 1:          # one battle of the first worker is saved for tools/viewer.py --run
        from rl.replay import BattleWriter
        slots[0]["writer"] = BattleWriter(Path(watch_dir), tag="w1_")


def _snapshot_net(path):
    """The loaded net for a league snapshot, or None when the cache is full of snapshots in use."""
    snaps = _W["snaps"]
    if path in snaps:
        snaps.move_to_end(path)
        return snaps[path]
    if len(snaps) >= SNAPSHOT_NETS:
        used = {s["opp"] for s in _W["slots"] if s.get("opp_kind") == "snapshot"}
        old = next((p for p in snaps if p not in used), None)
        if old is None:
            return None
        net = snaps.pop(old)
    else:
        net = _make_net(_W["vocab"])
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    snaps[path] = net
    return net


def _pick_opponent(league, mix):
    """-> (kind, opp): opp is a league snapshot path, an agent callable, or None for the current policy."""
    rng = _W["rng"]
    kind = rng.choices(list(mix), weights=list(mix.values()))[0]
    if kind == "snapshot" and league:
        path = rng.choice(league)
        if _snapshot_net(path) is None:             # every cached net is in use: play one of those
            path = rng.choice(list(_W["snaps"]))
            _W["snaps"].move_to_end(path)
        return "snapshot", path
    if kind == "heuristic":
        return "heuristic", HeuristicAgent(seed=rng.randrange(2 ** 31))
    if kind == "random":
        return "random", RandomAgent(seed=rng.randrange(2 ** 31))
    return "self", None


def _new_episode(s, league, mix):
    s["obs"], s["info"] = s["env"].reset(seed=_W["rng"].randrange(2 ** 31), decks=_W["stage"].sample(_W["rng"]))
    s["side"] = _W["rng"].randrange(2)
    s["opp_kind"], s["opp"] = _pick_opponent(league, mix)
    s["ep_ret"] = 0.0
    if "writer" in s:
        env = s["env"]
        names = ["policy" if t == s["side"] else s["opp_kind"] for t in (0, 1)]
        s["writer"].start(env, {"names": names, "decks": [env.decks[t].label or env.decks[t].source for t in (0, 1)],
                                "version": _W["version"]})


@torch.no_grad()
def _policy(net, obs_list, mask_list):
    m = torch.as_tensor(np.stack(mask_list))
    logits, v = net(to_torch(obs_list), m)
    d = masked_dist(logits, m)
    a = d.sample()
    return a.tolist(), d.log_prob(a).tolist(), v.reshape(-1).tolist()


def _rollout(args):
    latest, version, league, mix, n_steps = args
    net, slots = _W["net"], _W["slots"]
    if _W["version"] != version:
        net.load_state_dict(torch.load(latest, map_location="cpu", weights_only=True))
        _W["version"] = version
    if not _W.get("started"):
        # workers start their backend processes one after another, not all at the same moment
        time.sleep((mp.current_process()._identity[0] - 1) * 1.5)
        _W["started"] = True
    for s in slots:
        if s["obs"] is None:
            _new_episode(s, league, mix)
        s["buf"] = {k: [] for k in OBS_KEYS}
        s["traj"] = {k: [] for k in ("act", "logp", "val", "rew", "done", "mask", "t_ms")}
    finished = []
    for _ in range(max(1, n_steps // len(slots))):
        masks = [s["env"].action_masks() for s in slots]
        acting = [[s["info"][t]["acting"] for t in (0, 1)] for s in slots]
        # the learner's side of every battle, plus the opponents that are the current policy, for
        # the players deciding this step (a player waiting out a wait action has no decision)
        batch = [(i, slots[i]["side"]) for i in range(len(slots)) if acting[i][slots[i]["side"]]]
        batch += [(i, 1 - slots[i]["side"]) for i in range(len(slots))
                  if slots[i]["opp_kind"] == "self" and acting[i][1 - slots[i]["side"]]]
        acts, logps, vals = _policy(net, [slots[i]["obs"][t] for i, t in batch], [masks[i][t] for i, t in batch])             if batch else ([], [], [])
        moves = [[0, 0] for _ in slots]
        for (i, t), a in zip(batch, acts):
            moves[i][t] = a
        mine = {i: (acts[j], logps[j], vals[j]) for j, (i, t) in enumerate(batch) if t == slots[i]["side"]}
        # league snapshots: one batch per snapshot net
        by_snap: dict = {}
        for i, s in enumerate(slots):
            if s["opp_kind"] == "snapshot":
                by_snap.setdefault(s["opp"], []).append(i)
        for path, idx in by_snap.items():
            snap = _snapshot_net(path)
            ops = [(i, 1 - slots[i]["side"]) for i in idx if acting[i][1 - slots[i]["side"]]]
            if not ops:
                continue
            a_op, _, _ = _policy(snap, [slots[i]["obs"][t] for i, t in ops], [masks[i][t] for i, t in ops])
            for (i, t), a in zip(ops, a_op):
                moves[i][t] = a
        for i, s in enumerate(slots):
            me, op = s["side"], 1 - s["side"]
            if s["opp_kind"] in ("heuristic", "random") and acting[i][op]:
                moves[i][op] = s["opp"](s["obs"][op], masks[i][op], s["info"][op])
            nobs, r, done, ninfo = s["env"].step(tuple(moves[i]))
            if "writer" in s:
                s["writer"].frame(s["env"])
            tr = s["traj"]
            if i in mine:
                a, lp, v = mine[i]
                for k in OBS_KEYS:
                    x = s["obs"][me][k]
                    s["buf"][k].append(x.astype(np.float16) if x.dtype == np.float32 else x)
                tr["act"].append(a); tr["logp"].append(lp); tr["val"].append(v)
                tr["t_ms"].append(s["info"][me]["t_ms"])        # battle time of this decision
                tr["rew"].append(r[me] + s.pop("carry", 0.0)); tr["done"].append(done)
                tr["mask"].append(np.packbits(masks[i][me]))
            elif tr["rew"]:
                # while the learner waits, what comes in belongs to its last decision
                tr["rew"][-1] += r[me]
                tr["done"][-1] = tr["done"][-1] or done
            else:
                s["carry"] = s.get("carry", 0.0) + r[me]
            s["ep_ret"] += r[me]
            if done:
                w = s["env"].battle.winner()
                finished.append({"ret": s["ep_ret"], "won": w == me, "draw": w in (None, -1),
                                 "opp": s["opp_kind"]})
                s.pop("carry", None)
                if "writer" in s:
                    s["writer"].end_battle(s["env"])
                _new_episode(s, league, mix)
            else:
                s["obs"], s["info"] = nobs, ninfo
    _, _, last_v = _policy(net, [s["obs"][s["side"]] for s in slots], [s["env"].action_masks()[s["side"]] for s in slots])
    segs = []
    for s, lv in zip(slots, last_v):
        tr = s.pop("traj")
        if not tr["act"]:            # the learner waited through the whole segment
            s.pop("buf")
            continue
        segs.append({"obs": {k: np.stack(v) for k, v in s.pop("buf").items()}, "act": np.array(tr["act"]),
                     "logp": np.array(tr["logp"]), "val": np.array(tr["val"], np.float32),
                     "rew": np.array(tr["rew"], np.float32), "done": np.array(tr["done"]),
                     "mask": np.stack(tr["mask"]), "last_val": float(lv),
                     "t_ms": np.array(tr["t_ms"], np.int64), "t_end": int(s["info"][s["side"]]["t_ms"])})
    return segs, finished


# ----------------------------------------------------------------------------- PPO
def gae(rew, val, done, last_val, t_ms, t_end, gamma, lam):
    """GAE over decisions that are unevenly spaced in time: gamma and lam are per second of
    battle time, so a decision 2 s before the next is discounted as much as eight 0.25 s ones."""
    adv = np.zeros_like(rew)
    nxt, run = last_val, 0.0
    t_next = t_end
    for t in range(len(rew) - 1, -1, -1):
        nonterm = 0.0 if done[t] else 1.0
        dt = max(0, t_next - t_ms[t]) / 1000
        g, l = gamma ** dt, lam ** dt
        delta = rew[t] + g * nxt * nonterm - val[t]
        run = delta + g * l * nonterm * run
        adv[t] = run
        nxt, t_next = val[t], t_ms[t]
    return adv, adv + val


def ppo_update(net, opt, segs, a, n_actions):
    """PPO epochs on the device the net is on (the whole batch is copied there once)."""
    dev = next(net.parameters()).device
    # channels-last conv layout: about a quarter faster per minibatch on this CPU, same maths
    net.to(memory_format=torch.channels_last)
    obs = {k: torch.as_tensor(np.concatenate([s["obs"][k] for s in segs]), device=dev) for k in OBS_KEYS}
    act = torch.as_tensor(np.concatenate([s["act"] for s in segs]), device=dev)
    old_logp = torch.as_tensor(np.concatenate([s["logp"] for s in segs]), device=dev).float()
    mask = torch.as_tensor(np.unpackbits(np.concatenate([s["mask"] for s in segs]), axis=1)[:, :n_actions].astype(bool),
                           device=dev)
    advs, rets = zip(*(gae(s["rew"], s["val"], s["done"], s["last_val"], s["t_ms"], s["t_end"], a.gamma, a.lam)
                       for s in segs))
    adv, ret = np.concatenate(advs), np.concatenate(rets)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    adv, ret = torch.as_tensor(adv, device=dev).float(), torch.as_tensor(ret, device=dev).float()
    n = len(act)
    stats = []
    for _ in range(a.epochs):
        perm = torch.as_tensor(np.random.permutation(n), device=dev)
        for i in range(0, n, a.minibatch):
            idx = perm[i:i + a.minibatch]
            ob = {k: obs[k][idx].float() if obs[k].dtype == torch.float16 else obs[k][idx] for k in OBS_KEYS}
            ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
            logits, v = net(ob, mask[idx])
            d = masked_dist(logits, mask[idx])
            logp = d.log_prob(act[idx])
            ratio = torch.exp(logp - old_logp[idx])
            ad = adv[idx]
            pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
            vl = 0.5 * (v - ret[idx]).pow(2).mean()
            ent = d.entropy().mean()
            loss = pg + a.vf * vl - a.ent * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                # how far the playing policy is from the one being trained, and how much the clip bites
                kl = (old_logp[idx] - logp).mean()
                clipped = ((ratio - 1).abs() > a.clip).float().mean()
            stats.append((pg.item(), vl.item(), ent.item(), kl.item(), clipped.item()))
    n_mb = (n + a.minibatch - 1) // a.minibatch
    first = np.mean(stats[:n_mb], axis=0)       # the first pass over the batch, before it has fit it
    return (*np.mean(stats, axis=0)[:3], first[3], first[4]), n


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="selfplay")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--steps", type=int, default=256, help="decisions per worker per iteration (all its battles)")
    ap.add_argument("--envs-per-worker", type=int, default=2,
                    help="battles each worker plays side by side (each is one backend process)")
    ap.add_argument("--max-engines", type=int, default=36,
                    help="refuse to start more backend processes than this (workers x envs-per-worker). Each takes "
                         "~140-165 MB in WSL (7.7 GB by default); 224 at once exhausted it and hung WSL (2026-11-26)")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--heartbeat", type=int, default=10,
                    help="most ticks (50 ms) 'wait for something to happen' waits before deciding again")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.988,
                    help="discount per second of battle time (0.988: rewards ~80 s away count about a third)")
    ap.add_argument("--lam", type=float, default=0.81, help="GAE lambda per second of battle time")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--snapshot-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="where the PPO update runs (the workers always play on the CPU)")
    ap.add_argument("--tf32", action="store_true",
                    help="let the GPU use TF32 for convolutions and matmuls: ~30%% faster update, results drift "
                         "slightly from the CPU's (off: same results as the CPU up to rounding)")
    ap.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=None,
                    help="collect the next batch while the update runs (default: on when the update is on the GPU). "
                         "Each batch is then played by the policy from one update earlier; PPO's ratio clipping covers that")
    ap.add_argument("--decks", default="mirror:Hog 2.6 Cycle",
                    help="curriculum deck stage (rl.decks.DeckStage): 'mirror:Hog 2.6 Cycle' (stage 1), "
                         "'archetypes:A|B|C|D' then 'archetypes' (stage 2), 'pool' (stage 3)")
    ap.add_argument("--opponents", default="heuristic:0.5,self:0.3,snapshot:0.2",
                    help="league mix, kind:weight (self, snapshot, heuristic, random); move weight from heuristic to "
                         "self/snapshot as the policy overtakes the heuristic")
    ap.add_argument("--tower-damage", type=float, default=0.0,
                    help="reward per share of enemy tower HP removed (minus own lost); 0 = only the result counts "
                         "(win +1, loss -1, draw -0.5), so trading tower HP for a win is never penalised")
    ap.add_argument("--watch", action=argparse.BooleanOptionalAction, default=True,
                    help="save one worker's battles to runs/<name>/live/ for: python -I tools/viewer.py --run runs/<name>")
    ap.add_argument("--smoke", action="store_true", help="2 workers, 2 tiny iterations")
    a = ap.parse_args(argv)
    if a.workers * a.envs_per_worker > a.max_engines and not a.smoke:
        ap.error(f"{a.workers} workers x {a.envs_per_worker} battles = {a.workers * a.envs_per_worker} backend processes, "
                 f"more than --max-engines {a.max_engines}")
    if a.smoke:
        a.workers, a.steps, a.iterations, a.minibatch, a.eval_every, a.eval_games, a.snapshot_every = 2, 64, 2, 64, 2, 2, 1
        a.envs_per_worker = min(a.envs_per_worker, 4)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = a.tf32
    if a.overlap is None:
        a.overlap = a.device != "cpu"           # a CPU update would fight the workers for the cores
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    from rl.cards import CardTable
    vocab = Vocab(CardTable())
    net = _make_net(vocab).to(a.device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    start = 0
    ckpt = run / "trainer.pt"
    if ckpt.exists() and not a.smoke:
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        start = st["iteration"] + 1
        print(f"resumed from iteration {start}")
    league = sorted(str(p) for p in run.glob("snap_*.pt"))
    mix = {k: float(v) for k, v in (kv.split(":") for kv in a.opponents.split(","))}
    reward_kw = {"tower_damage": a.tower_damage}
    stage = DeckStage.parse(a.decks, CardTable())  # (also fails early on a bad --decks)
    log = (run / "log.jsonl").open("a", encoding="utf-8")
    n_actions = N_ACTIONS

    print(f"{a.workers} workers x {a.envs_per_worker} battles, update on {a.device}{' (TF32)' if a.tf32 else ''}"
          f"{', collecting during updates' if a.overlap else ''}", flush=True)
    cpu_state = lambda: {k: v.detach().cpu() for k, v in net.state_dict().items()}     # noqa: E731
    eval_env = TwoPlayerEnv(seed=a.seed)
    with mp.get_context("spawn").Pool(a.workers, initializer=_worker_init,
                                      initargs=(a.seed, a.heartbeat, reward_kw, a.envs_per_worker, a.decks,
                                                str(run / "live") if a.watch else None)) as pool:
        latest = run / "latest.pt"

        def collect(it):
            # workers read latest.pt when they start; it isn't rewritten until this batch is in
            torch.save(cpu_state(), latest)
            return pool.map_async(_rollout, [(str(latest), it, league, mix, a.steps)] * a.workers)

        pending = collect(start) if a.overlap else None
        t_prev = time.time()
        for it in range(start, start + a.iterations):
            t0 = time.time()
            res = (pending.get() if a.overlap else collect(it).get())
            segs = [sg for worker_segs, _ in res for sg in worker_segs]
            eps = [e for _, worker_eps in res for e in worker_eps]
            t1 = time.time()
            if a.overlap and it + 1 < start + a.iterations:
                pending = collect(it + 1)       # the next batch plays with the weights from before this update
            (pg, vl, ent, kl0, clip0), n = ppo_update(net, opt, segs, a, n_actions)
            t2 = time.time()
            row = {"it": it, "steps": n, "sps": round(n / (t2 - (t_prev if a.overlap else t0))),
                   "wait_s": round(t1 - t0, 2), "update_s": round(t2 - t1, 2),
                   "pg": round(pg, 4), "vf": round(vl, 4), "entropy": round(ent, 3),
                   "kl0": round(kl0, 5), "clip0": round(clip0, 4), "episodes": len(eps)}
            t_prev = t2
            if eps:
                row["ep_return"] = round(float(np.mean([e["ret"] for e in eps])), 3)
                for kind in mix:
                    ks = [e for e in eps if e["opp"] == kind]
                    if ks:
                        row[f"win_vs_{kind}"] = round(float(np.mean([e["won"] + 0.5 * e["draw"] for e in ks])), 3)
            if (it + 1) % a.snapshot_every == 0:
                snap = run / f"snap_{it + 1:06d}.pt"
                torch.save(cpu_state(), snap)
                league = (league + [str(snap)])[-20:]
            if (it + 1) % a.eval_every == 0:
                eval_net = _make_net(vocab)
                eval_net.load_state_dict(cpu_state())
                res = evaluate(TorchAgent(eval_net, greedy=False), HeuristicAgent(seed=it), games=a.eval_games, seed=10_000 + it,
                               env=eval_env, stage=stage)
                row["eval_vs_heuristic"] = res["win_rate"]
            torch.save({"net": cpu_state(), "opt": opt.state_dict(), "iteration": it}, ckpt)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
