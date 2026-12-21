"""Search lessons, the offline pilot (user 2026-12-19: "queue it", "build the pilot").

Does teaching the AI the moves its searches find make it stronger? Four parts, each picked up where
it stopped:

  collect  the newest snapshot plays the frozen stage-7 AI with its network's own moves while both
           searches judge every decision (rl/exam.py "+audit", as tools/mistake_study.py); a move
           the searches beat is looked at a second time on fresh dice. What the network saw at every
           judged decision is kept (obs/gNNNNNN.npz, written when its game ends), so a confirmed
           mistake can be taught. Every finished game is saved at once: stopping loses only the
           games in play.
  train    a COPY of that snapshot learns the confirmed mistakes (the search's move against its own:
           the odds between just those two, toward a fixed target) while staying as it was on
           decisions the searches agreed with. A tenth of the games is held back and never trained
           on: agreement rising there too means the lessons carry over to positions it never saw.
  match    the same 400 games three ways: lessoned against unlessoned, and each against the frozen
           stage-7 AI.
  curve    how many lessons does it take? (user 2026-12-19: bears on how long and how often the
           searching should run) Further copies learn a quarter and a half of the lessons (whole
           games' worth, the quarter inside the half); the same held-back lessons judge each.
  report   lessons an hour, how often the searches overturn moves the network was sure of (false
           confidence), the training curve, the matches, the lesson-count comparison.

    python -I tools/search_lessons.py run --minutes 150      (everything; training must be OFF)
    python -I tools/search_lessons.py collect --minutes 60   (more lessons, e.g. an hour a night)
    python -I tools/search_lessons.py train | match | curve | report
    python -I tools/search_lessons.py preflight [--cpu]      (the whole chain tiny, own folder)

The run itself is never touched: the snapshot is copied in (base.pt) and everything stays in
experiments/search_lessons/. The GPU parts refuse to start while a trainer is running."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import threading
import time
import zlib
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "rl" / "exam.py").exists())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

OUT = ROOT / "experiments" / "search_lessons"
CHOICE = "c4,h300,z1,t4"                    # (tools/search_test.py's specs: the 12-15 tests' pace)
TILE = "k8,c4,h180,p1,r2,z1,t4"
SURE = 0.9                                  # (the "sure" level the 12-16 skip test used)
ARMS = (("lessoned_vs_plain", "lessoned", "base"), ("lessoned_vs_frozen", "lessoned", "frozen"),
        ("plain_vs_frozen", "base", "frozen"))


# ---------------------------------------------------------------- small pieces (tested)

def held_back(game: int) -> bool:
    """A tenth of the games, the same ones however much is collected: never trained on."""
    return zlib.crc32(str(int(game)).encode()) % 10 == 0


def in_share(game: int, share: float) -> bool:
    """A fixed `share` of the games, a smaller share always inside a bigger one (the lesson-count
    comparison); nothing to do with which games are held back."""
    return share >= 1 or zlib.crc32(f"share{int(game)}".encode()) / 2 ** 32 < share


def confirmed(v, z: float) -> bool:
    """A search's verdict [best, gap, z, gap again, z again] that held up in its second look."""
    return bool(v) and len(v) >= 5 and v[4] is not None and v[4] > z and v[3] > 0


def bank(rows: list[dict], z: float = 2.0) -> tuple[list[dict], list[tuple[int, int]]]:
    """The games' judged decisions -> (lessons, steady). A lesson: a move a search beat twice (kind
    "c" another kind of move, "t" another tile for the same card), with how clearly ("z": the weaker
    of its two looks) and how sure the network was of its own move. steady: (game, row) of decisions
    no search flagged - the network is to stay as it was there."""
    lessons, steady = [], []
    for r in rows:
        for j in r.get("audit") or []:
            if "i" not in j:
                continue
            flagged = False
            for k in ("c", "t"):
                v = j.get(k)
                if not v:
                    continue
                flagged = flagged or len(v) >= 5
                if confirmed(v, z) and int(v[0]) != int(j["net"]):
                    lessons.append({"game": r["game"], "i": j["i"], "kind": k, "net": int(j["net"]), "best": int(v[0]),
                                    "z": float(min(v[2], v[4])), "sure": j.get(k + "s")})
            if not flagged:
                steady.append((r["game"], j["i"]))
    return lessons, steady


def spans(lesson: dict) -> tuple[int, int, int, int]:
    """The actions a lesson compares -> (best from, best to, own from, own to): a tile lesson the two
    tiles, a move-choice lesson every move of the two kinds (all waits, all of a card's tiles)."""
    b, n = lesson["best"], lesson["net"]
    if lesson["kind"] == "t":
        return b, b + 1, n, n + 1
    from rl.search import MOVE_GROUPS, move_group
    gb, gn = MOVE_GROUPS[move_group(b)], MOVE_GROUPS[move_group(n)]
    return gb[1], gb[2], gn[1], gn[2]


def direction(lesson: dict) -> str:
    """Which way a lesson pushes: "play" (the network waited or saved up, the search used a card or
    the ability), "hold" (the reverse), "other" (another card; wait against save up), "tile" (the
    same card on another tile)."""
    if lesson["kind"] == "t":
        return "tile"
    from rl.search import MOVE_GROUPS, move_group
    b, n = (MOVE_GROUPS[move_group(lesson[k])][0] in ("wait", "save") for k in ("best", "net"))
    return "other" if b == n else "hold" if b else "play"


def balance(lessons: list[dict], seed: int = 1) -> list[dict]:
    """The lessons with as many "play" as "hold" ones: the bigger side loses a random part (the same
    part for the same lessons), the order kept. (Pilot 2026-12-20: 1402 play lessons against 50 hold
    ones taught the copy to play more everywhere - 50 waits a game for 79 - and cost it 15.5 points.)"""
    side = {d: [k for k, x in enumerate(lessons) if direction(x) == d] for d in ("play", "hold")}
    big = max(side, key=lambda d: len(side[d]))
    drop = set(random.Random(seed).sample(side[big], len(side[big]) - min(len(v) for v in side.values())))
    return [x for k, x in enumerate(lessons) if k not in drop]


def pair_loss(lo, q: float):
    """The lesson's loss for log-odds `lo` (the search's move against the network's own; a tensor):
    the distance from a fixed target share q for the search's move - no push once it is there."""
    import torch.nn.functional as F
    ent = -(q * math.log(q) + (1 - q) * math.log(1 - q))
    return q * F.softplus(-lo) + (1 - q) * F.softplus(lo) - ent


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if not n:
        return float("nan"), float("nan")
    m = sum(xs) / n
    return m, (math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan"))


def sure_table(rows: list[dict], z: float = 2.0, sure: float = SURE) -> dict:
    """False confidence: {kind: {"sure" | "unsure": [searches, flagged, confirmed]}} - how often a
    search overturns the network's move when it was sure of it (its share >= `sure`) and when not."""
    out = {k: {"sure": [0, 0, 0], "unsure": [0, 0, 0]} for k in ("c", "t")}
    for r in rows:
        for j in r.get("audit") or []:
            for k in ("c", "t"):
                v, s = j.get(k), j.get(k + "s")
                if not v or s is None:
                    continue
                cell = out[k]["sure" if s >= sure else "unsure"]
                cell[0] += 1
                cell[1] += len(v) >= 5
                cell[2] += confirmed(v, z)
    return out


# ---------------------------------------------------------------- files

def read_rows(path: Path) -> list[dict]:
    rows, seen = [], set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue                        # (a line cut short when it was stopped)
                if r["game"] not in seen:
                    seen.add(r["game"])
                    rows.append(r)
    return rows


def newest_snapshot() -> Path:
    snaps = sorted((ROOT / "runs" / "run3").glob("snap_*.pt"))
    if not snaps:
        raise SystemExit("no snapshot in runs/run3")
    return snaps[-1]


def trainers_running() -> list[str]:
    """Trainer processes besides this one - and anything that can't be told apart from one (a check
    that can't see counts as "running": the 4 GB card can't hold both)."""
    try:
        import psutil
    except ImportError:
        return ["psutil is missing: can't check"]
    mine = {os.getpid()} | {q.pid for q in psutil.Process().parents()}
    out = []
    for q in psutil.process_iter(["pid", "name", "cmdline"]):
        if q.info["pid"] in mine or "python" not in (q.info["name"] or "").lower():
            continue
        cmd = q.info["cmdline"]
        if not cmd:
            out.append(f"python process {q.info['pid']}: its command line can't be read")
        elif any("train_selfplay.py" in c for c in cmd):
            out.append(f"trainer, process {q.info['pid']}")
    return out


def need_gpu_free(cpu: bool):
    if cpu:
        return
    busy = trainers_running()
    if busy:
        raise SystemExit("training is running (" + "; ".join(busy) + "): this needs the graphics card to itself. "
                         "Stop training first (python -I tools/stop_training.py). Nothing started.")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no graphics card visible to torch (CUDA_VISIBLE_DEVICES?). Nothing started.")


# (the number of moves before the save-up for an ability's elixir, 2026-12-20: folders made before
# their settings recorded it)
MOVES_BEFORE_ABILITY_SAVE = 2317


def same_moves(out: Path, s: dict | None = None) -> dict:
    """The folder's settings, refused when its searches were saved under another list of moves: the
    saved move numbers and legal-move rows would be read one place off without any error (a new
    move shifts every move after it; the pilot's folders are from before the ability's save-up)."""
    from rl.env import N_ACTIONS
    if s is None:
        s = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    had = s.get("n_actions", MOVES_BEFORE_ABILITY_SAVE)
    if had != N_ACTIONS:
        raise SystemExit(f"{out}: its searches were saved with {had} moves, the code now has {N_ACTIONS} "
                         "(a move was added since): the saved move numbers no longer line up. Collect again in a new folder.")
    return s


def settle(out: Path, a) -> dict:
    """The folder's settings (made by the first collect, the same ever after: its lessons are one
    snapshot's, one search's)."""
    import search_test as st
    from rl.env import N_ACTIONS
    f = out / "settings.json"
    if f.exists():
        s = same_moves(out, json.loads(f.read_text(encoding="utf-8")))
        for k, v in (("choice", a.choice), ("tile", a.tile), ("confirm", a.confirm), ("games", a.games)):
            if v is not None and v != s[k]:
                raise SystemExit(f"{f} has {k} = {s[k]!r}, not {v!r}: another folder (--out) for other settings")
        if a.snapshot and Path(a.snapshot).name != s["snapshot"]:
            raise SystemExit(f"{f} is for {s['snapshot']}, not {a.snapshot}: another folder (--out) for another snapshot")
        return s
    snap = Path(a.snapshot) if a.snapshot else newest_snapshot()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(snap, out / "base.pt")             # (the run drops old snapshots; this one stays)
    s = {"snapshot": snap.name, "choice": a.choice or CHOICE, "tile": a.tile or TILE, "confirm": a.confirm or 8,
         "games": a.games or 300, "decks": st.families(), "frozen": str(st.FROZEN), "made": time.strftime("%Y-%m-%d %H:%M"),
         "n_actions": N_ACTIONS}
    f.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


# ---------------------------------------------------------------- collect

def keep_inputs(ex, folder: Path):
    """In an exam worker: what the network saw at each judged decision is kept, and written when its
    game ends (obs/gNNNNNN.npz; the row's judged decisions say which row: "i"); how sure the network
    was of its move goes with each verdict ("cs" / "ts")."""
    import numpy as np
    from rl.search import TileSearch
    judge, game, sureness = ex._judge, ex._game, TileSearch._sureness
    kept = []

    def sure(self, acts, own, top=None):
        self._lesson_sure = sureness(self, acts, own, top)
        return self._lesson_sure

    def judge2(env, team, obs, mask, a, choice, search, confirm=8):
        for s in (choice, search):
            if s is not None:
                s._lesson_sure = None
        j = judge(env, team, obs, mask, a, choice, search, confirm)
        if j is None:
            return None
        for k, s in (("c", choice), ("t", search)):
            if j.get(k) and s is not None and s._lesson_sure is not None:
                j[k + "s"] = round(float(s._lesson_sure), 4)
        j["i"] = len(kept)
        kept.append(({k: np.array(v) for k, v in obs.items()}, np.array(mask, bool)))
        return j

    def game2(g):
        kept.clear()
        row = game(g)
        if kept:
            tmp = folder / f"g{g:06d}.tmp.npz"
            np.savez_compressed(tmp, mask=np.packbits(np.stack([m for _, m in kept]), axis=1),
                                **{"obs_" + k: np.stack([o[k] for o, _ in kept]) for k in kept[0][0]})
            os.replace(tmp, folder / f"g{g:06d}.npz")
        return row

    TileSearch._sureness, ex._judge, ex._game = sure, judge2, game2


def collect_worker(conn, infer_conn, player, opponent, decks, games, balanced=False, rf_conn=None, helpers=()):
    """rl.exam's worker, keeping the judged decisions' inputs (LESSONS_OBS_DIR: set by collect)."""
    import rl.exam as ex
    try:
        keep_inputs(ex, Path(os.environ["LESSONS_OBS_DIR"]))
    except Exception as e:                              # noqa: BLE001 (reported to the collector)
        conn.send(("err", f"keep_inputs: {type(e).__name__}: {e}"))
        return
    ex._worker(conn, infer_conn, player, opponent, decks, games, balanced, rf_conn, helpers)


def collect(out: Path, a) -> int:
    """Play the games still missing, for at most a.minutes. -> games added."""
    import rl.exam as ex
    import search_test as st
    need_gpu_free(a.cpu)
    s = settle(out, a)
    (out / "obs").mkdir(exist_ok=True)
    numbers = st.game_numbers(len(s["decks"].partition(":")[2].split("|")), s["games"])
    random.Random(0).shuffle(numbers)                   # (a run cut short still covers the decks evenly)
    have = {r["game"] for r in read_rows(out / "audit.jsonl")}
    todo = [g for g in numbers if g not in have]
    if not todo:
        print(f"all {len(numbers)} games are collected")
        return 0
    if a.cpu:
        import rl.infer
        rl.infer.raise_priority = lambda: None          # (beside training: never above it)
    os.environ["LESSONS_OBS_DIR"] = str(out / "obs")    # (the workers read it: they start as new programs)
    ex._worker = collect_worker
    stop, t0, n = threading.Event(), time.time(), [0]
    timer = threading.Timer(a.minutes * 60, stop.set) if a.minutes else None
    if timer:
        timer.daemon = True
        timer.start()
    player = f"{out / 'base.pt'}@split0.1+choice:{s['choice']}+search:{s['tile']}+audit:c{s['confirm']}"
    print(time.strftime("%I:%M %p"), f"collecting: {len(todo)} of {len(numbers)} games to go"
          + (f", for at most {a.minutes:g} min" if a.minutes else ""), flush=True)
    try:
        with (out / "audit.jsonl").open("a", encoding="utf-8") as f:
            def keep(r):
                f.write(json.dumps(r) + "\n")
                f.flush()
                n[0] += 1
                if n[0] % 10 == 0:
                    print(time.strftime("%I:%M %p"), f"{n[0]} games in {(time.time() - t0) / 60:.0f} min", flush=True)
            ex._run_games(player, s["frozen"] + "@split0.1", s["decks"], todo, min(a.workers, len(todo)), stop=stop,
                          balanced=True, on_row=keep)
    except ex.ExamStopped:
        print(time.strftime("%I:%M %p"), "time is up: the games in play are dropped, the finished ones kept", flush=True)
    finally:
        if timer:
            timer.cancel()
        with (out / "sessions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"start": t0, "seconds": round(time.time() - t0, 1), "games": n[0], "workers": a.workers}) + "\n")
    print(time.strftime("%I:%M %p"), f"{n[0]} games added in {(time.time() - t0) / 60:.1f} min", flush=True)
    return n[0]


# ---------------------------------------------------------------- train

def build_net(path: Path, torch):
    """The snapshot's network, built as the exam's move server builds it -> (network, its saved state)."""
    from rl.cards import CardTable
    from rl.env import Vocab
    from rl.model import ClashNet
    st = torch.load(path, map_location="cpu", weights_only=False)
    st = st["net"] if isinstance(st, dict) and "net" in st else st
    if any(k.startswith("core.") for k in st):
        ClashNet.use_core = True
    if any(k.startswith("slots.") for k in st):
        ClashNet.use_slots = True
    if "sym_on" in st and float(st["sym_on"]) > 0:
        ClashNet.symmetric = True
    if "canon_on" in st and float(st["canon_on"]) > 0:
        ClashNet.canonical = True
    v = Vocab(CardTable())
    net = ClashNet(len(v.units), len(v.cards))
    net.load_state_dict(st)
    return net, st


def load_inputs(out: Path, wanted: list[tuple[int, int]]):
    """The kept inputs of (game, row) pairs, in that order -> ({key: array [n, ...]}, masks [n, actions])."""
    import numpy as np
    from rl.env import N_ACTIONS
    same_moves(out)
    by_game: dict[int, list[int]] = {}
    for n, (g, i) in enumerate(wanted):
        by_game.setdefault(g, []).append(n)
    obs, mask = None, np.zeros((len(wanted), N_ACTIONS), bool)
    for g, ns in by_game.items():
        with np.load(out / "obs" / f"g{g:06d}.npz") as z:
            rows = [wanted[n][1] for n in ns]
            if obs is None:
                obs = {k[4:]: np.zeros((len(wanted),) + z[k].shape[1:], z[k].dtype) for k in z.files if k.startswith("obs_")}
            for k in obs:
                obs[k][ns] = z["obs_" + k][rows]
            mask[ns] = np.unpackbits(z["mask"][rows], axis=1)[:, :N_ACTIONS].astype(bool)
    return obs, mask


class Rows:
    """Kept inputs in memory, a batch at a time on the device."""

    def __init__(self, out: Path, wanted, torch, dev):
        self.obs, self.mask = load_inputs(out, wanted) if wanted else ({}, None)
        self.n, self.torch, self.dev = len(wanted), torch, dev

    def batch(self, idx):
        from rl.env import OBS_KEYS
        t = self.torch
        obs = {}
        for k in OBS_KEYS:
            x = t.as_tensor(self.obs[k][idx], device=self.dev)
            obs[k] = x.float() if x.dtype == t.float16 else x
        return obs, t.as_tensor(self.mask[idx], device=self.dev)


def log_odds(net, rows: Rows, idx, sp, torch):
    """The network's log-probabilities for rows idx -> (all [B, actions], the lessons' log-odds [B] of
    the search's move against its own; sp: their spans [B, 4], None = no lessons)."""
    obs, mask = rows.batch(idx)
    logits, _ = net(obs, mask)
    for k in ("last_dmg", "last_dealt", "last_next", "last_where", "last_when"):
        if hasattr(net, k):
            setattr(net, k, None)
    lp = torch.log_softmax(logits.float().masked_fill(~mask, -1e9), 1)
    if sp is None:
        return lp, None
    ar = torch.arange(lp.shape[1], device=lp.device)[None]
    s = torch.as_tensor(sp, device=lp.device)
    best = torch.logsumexp(lp.masked_fill(~((ar >= s[:, 0:1]) & (ar < s[:, 1:2])), -1e9), 1)
    own = torch.logsumexp(lp.masked_fill(~((ar >= s[:, 2:3]) & (ar < s[:, 3:4])), -1e9), 1)
    return lp, best - own


def measure(net, rows: Rows, sp, torch, batch: int = 128) -> tuple[float, float]:
    """Over lessons: (the share where the network now prefers the search's move, its mean share of the two)."""
    import numpy as np
    if not rows.n:
        return float("nan"), float("nan")
    los = []
    with torch.no_grad():
        for k in range(0, rows.n, batch):
            idx = np.arange(k, min(rows.n, k + batch))
            los.append(log_odds(net, rows, idx, sp[idx], torch)[1].cpu())
    lo = torch.cat(los)
    return float((lo > 0).float().mean()), float(torch.sigmoid(lo).mean())


def train(out: Path, a, share: float = 1.0) -> dict | None:
    """A copy of the snapshot learns the bank's lessons -> lessoned.pt (the epoch with the lowest
    lesson loss on the held-back games) + train_log.jsonl. share < 1 (the lesson-count comparison):
    only that share of the games' lessons, judged on the same held-back lessons; nothing saved but
    its curve (curve_NNN.jsonl). Either way its result is added to curve.jsonl and returned."""
    need_gpu_free(a.cpu)
    import numpy as np
    import torch
    rows = read_rows(out / "audit.jsonl")
    lessons, steady = bank(rows, a.z)
    full = sum(not held_back(x["game"]) for x in lessons)
    tr = [x for x in lessons if not held_back(x["game"]) and in_share(x["game"], share)]
    he = [x for x in lessons if held_back(x["game"])]
    if getattr(a, "balance", False):
        was = {d: sum(direction(x) == d for x in tr) for d in ("play", "hold", "other", "tile")}
        tr, he = balance(tr), balance(he)
        print("balanced: " + ", ".join(f"{was[d]} -> {sum(direction(x) == d for x in tr)} {d}" for d in was) + " lessons to learn",
              flush=True)
    rng = random.Random(1)
    st_tr = [x for x in steady if not held_back(x[0]) and in_share(x[0], share)]
    st_he = [x for x in steady if held_back(x[0])]
    st_tr = rng.sample(st_tr, min(len(st_tr), max(len(tr), 64)))
    st_he = rng.sample(st_he, min(len(st_he), 500))
    print((f"{share:.0%} of the games: " if share < 1 else "") + f"{len(lessons)} lessons from {len(rows)} games: {len(tr)} to learn, {len(he)} held back; "
          f"{len(st_tr)} steady decisions beside them ({len(st_he)} held back)", flush=True)
    if len(tr) < 2:
        if share < 1:
            print("too few lessons in this share: left out", flush=True)
            return None
        raise SystemExit("too few lessons to learn from")
    log, hist = out / ("train_log.jsonl" if share >= 1 else f"curve_{round(share * 100):03d}.jsonl"), {}
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    net, state = build_net(out / "base.pt", torch)
    net = net.to(dev).train()
    L, H = Rows(out, [(x["game"], x["i"]) for x in tr], torch, dev), Rows(out, [(x["game"], x["i"]) for x in he], torch, dev)
    S, SH = Rows(out, st_tr, torch, dev), Rows(out, st_he, torch, dev)
    sp_l, sp_h = np.array([spans(x) for x in tr], np.int64), np.array([spans(x) for x in he], np.int64).reshape(-1, 4)
    w_l = np.array([min(x["z"], a.zmax) / a.zmax for x in tr], np.float32)     # (a clearer mistake counts more)

    def before(rs: Rows):
        """The untouched network's log-probabilities there: what "as it was" means."""
        outs = []
        with torch.no_grad():
            for k in range(0, rs.n, 128):
                outs.append(log_odds(net, rs, np.arange(k, min(rs.n, k + 128)), None, torch)[0].cpu())
        return torch.cat(outs) if outs else None

    lp0, lp0h = before(S), before(SH)

    def drift(rs: Rows, base) -> float:
        if not rs.n:
            return float("nan")
        tot = 0.0
        with torch.no_grad():
            for k in range(0, rs.n, 128):
                idx = np.arange(k, min(rs.n, k + 128))
                lp = log_odds(net, rs, idx, None, torch)[0]
                b = base[idx].to(dev)
                tot += float((b.exp() * (b - lp)).sum())
        return tot / rs.n

    def held_loss() -> float:
        if not H.n:
            return float("nan")
        with torch.no_grad():
            lo = torch.cat([log_odds(net, H, np.arange(k, min(H.n, k + 128)), sp_h[k:k + 128], torch)[1] for k in range(0, H.n, 128)])
            return float(pair_loss(lo, a.target).mean())

    def line(epoch: int, secs: float) -> dict:
        (ag_l, sh_l), (ag_h, sh_h) = measure(net, L, sp_l, torch), measure(net, H, sp_h, torch)
        r = {"epoch": epoch, "learned": round(ag_l, 4), "held": round(ag_h, 4), "share_learned": round(sh_l, 4),
             "share_held": round(sh_h, 4), "held_loss": round(held_loss(), 5), "drift": round(drift(SH, lp0h), 5), "secs": round(secs, 1)}
        print(f"epoch {epoch}: prefers the search's move on {ag_l:.1%} of the learned lessons, {ag_h:.1%} of the held-back ones "
              f"(its share there {sh_h:.2f}); moved {r['drift']:.4f} on steady decisions; {secs:.0f} s", flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        hist[epoch] = r
        return r

    log.unlink(missing_ok=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    best, t0 = (line(0, 0.0)["held_loss"], 0), time.time()

    def save(path: Path):
        if share < 1:
            return                                      # (a comparison copy: only its numbers are kept)
        new = dict(state)                               # (the parts the lessons never touch stay the snapshot's)
        new.update({k: v.detach().cpu() for k, v in net.state_dict().items() if k in state})
        tmp = path.with_suffix(".tmp")
        torch.save(new, tmp)
        os.replace(tmp, path)

    save(out / "lessoned.pt")                           # (epoch 0 = the snapshot itself, until an epoch beats it)
    order, steps = np.arange(L.n), 0
    for epoch in range(1, a.epochs + 1):
        np.random.default_rng(epoch).shuffle(order)
        for k in range(0, L.n, a.batch):
            idx = np.sort(order[k:k + a.batch])
            lo = log_odds(net, L, idx, sp_l[idx], torch)[1]
            loss = (pair_loss(lo, a.target) * torch.as_tensor(w_l[idx], device=dev)).mean()
            if S.n:
                sidx = np.sort(np.random.default_rng(1000 * epoch + k).choice(S.n, min(S.n, len(idx)), replace=False))
                lp = log_odds(net, S, sidx, None, torch)[0]
                b = lp0[sidx].to(dev)
                loss = loss + a.steady * (b.exp() * (b - lp)).sum(1).mean()
            # a fresh Adam's first steps move every weight by the whole learning rate (12-19 check: 8
            # steps at 5e-5 moved the weights as far as ~15 training updates): eased in over a.warm steps
            steps += 1
            for grp in opt.param_groups:
                grp["lr"] = a.lr * min(1.0, steps / max(1, a.warm))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        r = line(epoch, time.time() - t0)
        nan = math.isnan(r["held_loss"])                # (no held-back lessons: the last epoch is kept)
        if (not nan and r["held_loss"] < best[0]) or (nan and epoch == a.epochs):
            best = (r["held_loss"], epoch)
            save(out / "lessoned.pt")
        elif not nan and epoch - best[1] >= a.patience:
            print(f"no better on the held-back lessons for {a.patience} epochs: stopping", flush=True)
            break
    b = hist[best[1]]
    res = {"share": share, "lessons": len(tr), "epoch": best[1], "held_start": hist[0]["held"], "held": b["held"],
           "share_held_start": hist[0]["share_held"], "share_held": b["share_held"], "learned": b["learned"],
           "secs": round(time.time() - t0, 1), "key": [a.z, a.lr, a.warm, a.target, a.steady, a.batch, full, len(he)]
           + (["balanced"] if getattr(a, "balance", False) else [])}
    with (out / "curve.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    if share < 1:
        return res
    (out / "lessoned.json").write_text(json.dumps({"epoch": best[1], "held_loss": best[0], "lessons": len(tr), "z": a.z,
                                                    "lr": a.lr, "warm": a.warm, "target": a.target, "steady": a.steady,
                                                    "epochs": a.epochs, "balance": bool(getattr(a, "balance", False)),
                                                    "crc": zlib.crc32((out / "lessoned.pt").read_bytes())}), encoding="utf-8")
    print(f"lessoned.pt = epoch {best[1]}" + (" (no epoch beat the snapshot itself on the held-back lessons)" if best[1] == 0 else ""), flush=True)
    return res


def curve(out: Path, a) -> None:
    """The lesson-count comparison: copies that learn only a share of the games' lessons."""
    for sh in sorted(float(x) for x in a.curve.split(",") if x.strip()):
        if 0 < sh < 1:
            train(out, a, sh)


def curve_rows(out: Path) -> list[dict]:
    """curve.jsonl's newest row per share, of the newest full run's settings and lessons only."""
    f = out / "curve.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []
    fulls = [r for r in rows if r["share"] >= 1]
    if not fulls:
        return []
    got = {}
    for r in rows:
        if r["key"] == fulls[-1]["key"]:
            got[r["share"]] = r
    return [got[k] for k in sorted(got)]


# ---------------------------------------------------------------- match

def match(out: Path, a) -> None:
    import rl.exam as ex
    import search_test as st
    need_gpu_free(a.cpu)
    s = same_moves(out)
    if not (out / "lessoned.json").exists():
        raise SystemExit("no lessoned.pt yet: train first")
    crc = json.loads((out / "lessoned.json").read_text(encoding="utf-8"))["crc"]
    if crc != zlib.crc32((out / "lessoned.pt").read_bytes()):
        raise SystemExit("lessoned.pt isn't the file lessoned.json describes: train again")
    mdir = out / f"match_{crc:08x}"                     # (another lessoned network: its own games)
    mdir.mkdir(exist_ok=True)
    who = {"lessoned": str(out / "lessoned.pt"), "base": str(out / "base.pt"), "frozen": s["frozen"]}
    numbers = st.game_numbers(len(s["decks"].partition(":")[2].split("|")), a.match_games)
    if a.cpu:
        import rl.infer
        rl.infer.raise_priority = lambda: None
    for arm, p, o in ARMS:
        have = {r["game"] for r in read_rows(mdir / f"{arm}.jsonl")}
        todo = [g for g in numbers if g not in have]
        if not todo:
            continue
        print(time.strftime("%I:%M %p"), f"{arm}: {len(todo)} games", flush=True)
        with (mdir / f"{arm}.jsonl").open("a", encoding="utf-8") as f:
            def keep(r, f=f):
                f.write(json.dumps(r) + "\n")
                f.flush()
            ex._run_games(who[p] + "@split0.1", who[o] + "@split0.1", s["decks"], todo, min(a.workers, len(todo)),
                          balanced=True, on_row=keep)
    (out / "match_now.txt").write_text(mdir.name, encoding="utf-8")


# ---------------------------------------------------------------- report

def report(out: Path, a) -> str:
    rows = read_rows(out / "audit.jsonl")
    if not rows:
        return "nothing collected yet"
    s = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    lessons, steady = bank(rows, a.z)
    judged = sum(len(r.get("audit") or []) for r in rows)
    secs = sum(json.loads(x)["seconds"] for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()) \
        if (out / "sessions.jsonl").exists() else 0.0
    nc, nt = sum(x["kind"] == "c" for x in lessons), sum(x["kind"] == "t" for x in lessons)
    txt = [f"Search lessons pilot: {s['snapshot']} against the frozen stage-7 AI",
           f"  collected: {len(rows)} of {s['games']} games in {secs / 3600:.2f} h; {judged} decisions judged",
           f"  lessons (held up in the second look, > {a.z:g} standard errors): {len(lessons)} = {nc} other move + {nt} other tile"
           + (f"; {len(lessons) / (secs / 3600):.0f} an hour" if secs > 60 else ""),
           "  which way they push: " + ", ".join(f"{sum(direction(x) == d for x in lessons)} {d}" for d in ("play", "hold", "other", "tile"))
           + " (play: it waited or saved up, the search used a card; hold: the reverse)",
           f"  held back, never trained on: {sum(held_back(x['game']) for x in lessons)}; steady decisions: {len(steady)}",
           "", "False confidence (does the search overturn moves the network was sure of?):"]
    for k, name in (("c", "wait or play"), ("t", "which tile")):
        t = sure_table(rows, a.z)[k]
        for lvl in ("sure", "unsure"):
            n, fl, cf = t[lvl]
            txt.append(f"  {name}, network {lvl} ({'>=' if lvl == 'sure' else '<'} {SURE:g}): {n} searches, "
                       + (f"{fl / n:.1%} flagged, {cf / n:.1%} confirmed mistakes" if n else "none"))
    if (out / "train_log.jsonl").exists():
        txt += ["", "Learning (share of lessons where the network prefers the search's move):"]
        for ln in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(ln)
            txt.append(f"  epoch {r['epoch']:>2}: learned {r['learned']:.1%}  held back {r['held']:.1%}  moved on steady {r['drift']:.4f}")
        if (out / "lessoned.json").exists():
            lj = json.loads((out / "lessoned.json").read_text(encoding="utf-8"))
            txt.append(f"  kept: epoch {lj['epoch']}" + (" (the snapshot itself: no epoch beat it on the held-back lessons)" if not lj["epoch"] else ""))
            txt.append(f"  settings: {lj['lessons']} lessons" + (", play and hold lessons in equal numbers" if lj.get("balance") else "")
                       + f", target share {lj['target']:g}, hold weight {lj['steady']:g}, learning rate {lj['lr']:g}"
                       + (f", up to {lj['epochs']} passes" if "epochs" in lj else ""))
    cr = curve_rows(out)
    if len(cr) > 1:
        txt += ["", "How many lessons it takes (held-back lessons where it prefers the search's move, at its best epoch):"]
        for r in cr:
            txt.append(f"  {r['share']:>4.0%} of the games, {r['lessons']} lessons: {r['held']:.1%} (before any: {r['held_start']:.1%}); "
                       f"the search's move's share {r['share_held']:.2f} (before {r['share_held_start']:.2f}); best epoch {r['epoch']}")
    if (out / "match_now.txt").exists():
        mdir = out / (out / "match_now.txt").read_text(encoding="utf-8").strip()
        got = {arm: {r["game"]: (1.0 if r["won"] else 0.5 if r["draw"] else 0.0) for r in read_rows(mdir / f"{arm}.jsonl")}
               for arm, _, _ in ARMS}
        txt += ["", "Matches (a draw counts half):"]
        for arm, p, o in ARMS:
            m, se = mean_se(list(got[arm].values()))
            txt.append(f"  {p} against {o}: {m:.1%} +- {se:.1%} over {len(got[arm])} games")
        both = sorted(set(got["lessoned_vs_frozen"]) & set(got["plain_vs_frozen"]))
        if both:
            m, se = mean_se([got["lessoned_vs_frozen"][g] - got["plain_vs_frozen"][g] for g in both])
            txt.append(f"  against the frozen AI on the same {len(both)} games, lessoned minus plain: {m:+.1%} +- {se:.1%}")
    return "\n".join(txt)


# ---------------------------------------------------------------- command line

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "collect", "train", "match", "curve", "report", "preflight"))
    ap.add_argument("--out", default=None, help="the pilot's folder (default experiments/search_lessons)")
    ap.add_argument("--snapshot", default=None, help="first collect only: the snapshot (default: the run's newest)")
    ap.add_argument("--games", type=int, default=None, help="first collect only: games in all (default 300)")
    ap.add_argument("--minutes", type=float, default=0, help="collect for at most this long (0: until all games are in)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--choice", default=None, help=f"wait-or-play search (default {CHOICE})")
    ap.add_argument("--tile", default=None, help=f"tile search (default {TILE})")
    ap.add_argument("--confirm", type=int, default=None, help="copies in the second look (default 8)")
    ap.add_argument("--z", type=float, default=2.0, help="a lesson: the second look's gap past this many standard errors")
    ap.add_argument("--zmax", type=float, default=4.0, help="a lesson this clear or clearer counts in full")
    ap.add_argument("--target", type=float, default=0.8, help="the search's move's share against the network's own, to reach")
    ap.add_argument("--steady", type=float, default=1.0, help="weight of staying as it was on steady decisions")
    ap.add_argument("--balance", action="store_true", help="learn as many 'play' lessons as 'hold' ones (the bigger side cut at random)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warm", type=int, default=30, help="steps the learning rate eases in over")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--match-games", type=int, default=400)
    ap.add_argument("--curve", default="0.25,0.5", help="shares of the games for the lesson-count comparison ('' = none)")
    ap.add_argument("--cpu", action="store_true", help="no graphics card (a small check beside training; slow)")
    ap.add_argument("--no-preflight", action="store_true", help="run: skip the tiny whole-chain check first")
    a = ap.parse_args(argv)
    if a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"       # (before torch loads; the workers inherit it)
    out = Path(a.out) if a.out else OUT
    if a.what == "report":
        print(report(out, a))
        return 0
    if a.what == "preflight":
        # the whole chain tiny, in its own folder, from nothing each time: every part runs once
        # before hours are spent on it
        out = out / "preflight"
        if out.exists():
            shutil.rmtree(out)
        a.games, a.choice, a.tile = a.games or 3, a.choice or "c2,h40,z1,t4", a.tile or "k3,c2,h40,p1,r1,z1,t4"
        a.confirm = a.confirm or 2
        a.z, a.epochs, a.match_games, a.minutes = 0.0, 2, 4, 0
        a.workers = min(a.workers, 3)
    elif a.what == "run" and not a.no_preflight:
        import subprocess
        need_gpu_free(a.cpu)
        print(time.strftime("%I:%M %p"), "preflight first (the whole chain, tiny)", flush=True)
        r = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "preflight", "--out", str(out)]
                           + (["--cpu"] if a.cpu else []), cwd=ROOT)
        if r.returncode != 0:
            out.mkdir(parents=True, exist_ok=True)
            (out / "failed.txt").write_text(f"{time.strftime('%Y-%m-%d %I:%M %p')} preflight: exit {r.returncode}\n", encoding="utf-8")
            raise SystemExit(f"PILOT FAILED: the preflight ended with exit {r.returncode}: nothing collected")
    out.mkdir(parents=True, exist_ok=True)
    mark = out / "running.json"                         # (watch/pilot_watch.py: is it still going?)
    mark.write_text(json.dumps({"pid": os.getpid(), "what": a.what, "start": time.time()}), encoding="utf-8")
    try:
        if a.what in ("run", "collect", "preflight"):
            collect(out, a)
        if a.what in ("run", "train", "preflight"):
            train(out, a)
        if a.what in ("run", "match", "preflight"):
            match(out, a)
        if a.what in ("run", "curve", "preflight"):     # (last: the main result is in before it)
            curve(out, a)
        text = report(out, a)
        print("\n" + text)
        (out / "report.txt").write_text(text + "\n", encoding="utf-8")
        print(time.strftime("%I:%M %p"), f"PILOT DONE: {a.what}", flush=True)
    except BaseException as e:
        print(time.strftime("%I:%M %p"), f"PILOT FAILED: {a.what}: {type(e).__name__}: {e}", flush=True)
        (out / "failed.txt").write_text(f"{time.strftime('%Y-%m-%d %I:%M %p')} {a.what}: {type(e).__name__}: {e}\n", encoding="utf-8")
        raise
    finally:
        mark.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
