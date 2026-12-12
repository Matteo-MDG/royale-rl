"""How far each snapshot's choices moved from the snapshot before it, for the viewer's drift graphs.

Both snapshots look at the same saved battle situations (runs/<run>/drift_states.npz, kept fixed so
the numbers stay comparable). For each situation where the older snapshot would play a card, it
compares the two snapshots' tile odds for that card: the KL between them, and whether the top tile
is the same. Also the KL of the whole move choice, and the same two for the kind of move (wait, ability,
save up, each card in hand: rl.search.MOVE_GROUPS, the wait-or-play teacher's choice) at situations with
two or more kinds to choose from. Written to runs/<run>/drift.jsonl, one row per snapshot (player =
the newer one). --backfill adds the kind-of-move numbers to older rows whose snapshots are still kept.

Only pairs one snapshot apart with no roll back between them: after a roll back the newer snapshot's
weights come from another snapshot, fewer updates back.

Runs beside training on the CPU with one thread at below-normal priority; each new snapshot costs one
pass of one network over the situations (the older one's odds are kept from the pass before).

    python -I tools/drift_watch.py --run runs/run3
"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # (an empty value doesn't hide the GPU on this PC)
import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]


def low_priority():
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)      # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(10)
    except Exception:
        pass


def snap_no(p) -> int:
    m = re.match(r"snap_0*(\d+)\.pt$", Path(p).name)
    return int(m.group(1)) if m else -1


def roll_backs(run: Path) -> list:
    """The updates a roll back happened at (train_selfplay logs a note with rolled_back, at_update)."""
    out = []
    try:
        with open(run / "log.jsonl", encoding="utf-8") as fh:
            for ln in fh:
                if '"rolled_back"' in ln:
                    try:
                        out.append(int(json.loads(ln)["at_update"]))
                    except (ValueError, KeyError, TypeError):
                        pass
    except OSError:
        pass
    return out


class Drift:
    def __init__(self, states: Path):
        import train_selfplay as ts
        from rl.cards import CardTable
        from rl.env import CELLS, OBS_KEYS, PLAY_BASE, Vocab
        d = np.load(states)
        self.obs = {k: torch.as_tensor(d["o_" + k]).float() if d["o_" + k].dtype in (np.float16, np.float32)
                    else torch.as_tensor(d["o_" + k]) for k in OBS_KEYS if "o_" + k in d}
        from rl.env import PLAY_F
        if "plays" in self.obs and self.obs["plays"].shape[-1] < PLAY_F:
            # (saved with fewer numbers per play than the network reads now - the Mirror mark,
            # 2026-12-09: those situations had none, 0)
            p = self.obs["plays"]
            self.obs["plays"] = torch.cat([p, p.new_zeros(p.shape[:-1] + (PLAY_F - p.shape[-1],))], -1)
        self.mask = torch.as_tensor(d["mask"]).bool()
        self.make = lambda: ts._make_net(Vocab(CardTable()))
        self.cells, self.base = CELLS, PLAY_BASE
        self.cache = {}

    def logp(self, path: Path):
        key = (str(path), path.stat().st_mtime)
        if key not in self.cache:
            net = self.make()
            st = torch.load(path, map_location="cpu", weights_only=False)
            net.load_state_dict(st["net"] if isinstance(st, dict) and "net" in st else st)
            net.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(self.mask), 128):
                    ob = {k: v[i:i + 128] for k, v in self.obs.items()}
                    lg = net(ob, self.mask[i:i + 128])[0].float().masked_fill(~self.mask[i:i + 128], -1e9)
                    out.append(torch.log_softmax(lg, 1))
            self.cache = {k: v for k, v in self.cache.items() if k[0] != str(path)}
            self.cache[key] = torch.cat(out)
            while len(self.cache) > 2:
                del self.cache[next(iter(self.cache))]
        return self.cache[key]

    def compare(self, old: Path, new: Path) -> dict:
        p, q = self.logp(old), self.logp(new)
        kl = (p.exp() * (p - q)).sum(1)
        # the tile, for the card the older one likes best (situations where it would play a card)
        play = p[:, self.base:].exp().view(len(p), -1, self.cells)
        card = play.sum(2).argmax(1)
        rows = play.sum((1, 2)) > 0.2
        idx = self.base + card[:, None] * self.cells + torch.arange(self.cells)
        m = self.mask.gather(1, idx)
        tp = torch.log_softmax(p.gather(1, idx).masked_fill(~m, -1e9), 1)
        tq = torch.log_softmax(q.gather(1, idx).masked_fill(~m, -1e9), 1)
        tkl = (tp.exp() * (tp - tq)).sum(1)[rows]
        same = (tp.argmax(1) == tq.argmax(1))[rows].float().mean()
        out = {"tile_kl": round(float(tkl.mean()), 4), "same_top": round(float(same), 4),
               "move_kl": round(float(kl.mean()), 4), "states": int(rows.sum())}
        return {**out, **self.kinds(p, q)}

    def kinds(self, p, q) -> dict:
        """The kind of move (wait-or-play): each kind's share of the odds - all its legal moves together -
        at the situations with two or more kinds to choose from; the KL between the two snapshots and
        whether the likeliest kind is the same."""
        from rl.search import MOVE_GROUPS
        ok = torch.stack([self.mask[:, lo:hi].any(1) for _, lo, hi in MOVE_GROUPS], 1)
        gp, gq = (torch.log_softmax(torch.stack([torch.logsumexp(x[:, lo:hi], 1) for _, lo, hi in MOVE_GROUPS], 1)
                                    .masked_fill(~ok, -1e9), 1) for x in (p, q))
        rows = ok.sum(1) >= 2
        kl = torch.where(ok, gp.exp() * (gp - gq), torch.zeros_like(gp)).sum(1)[rows]
        same = (gp.argmax(1) == gq.argmax(1))[rows].float().mean()
        return {"choice_kl": round(float(kl.mean()), 4), "same_kind": round(float(same), 4),
                "choice_states": int(rows.sum())}


def code_stamp() -> float:
    """The newest change time of the code this watcher runs (rl/, examples/train_selfplay.py, this
    file): a watcher whose code changed after it started restarts itself (2026-12-11: one started at
    2:12 PM kept the old network loader after the next-play guess went in at 2:55 PM, failed on every
    new snapshot and left the graphs empty for 3.5 hours)."""
    files = [*(ROOT / "rl").glob("*.py"), ROOT / "examples" / "train_selfplay.py", Path(__file__).resolve()]
    return max((f.stat().st_mtime for f in files if f.is_file()), default=0.0)


def restart_self():
    """Start a fresh copy of this watcher (same arguments, detached, same log) and leave: the new
    one waits for this process to end before its one-per-run check, then catches up."""
    import subprocess
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    env = {**os.environ, "DRIFT_WATCH_AFTER": str(os.getpid())}
    subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT), env=env,
                     stdout=sys.stdout, stderr=sys.stderr, stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
    print(f"{time.strftime('%I:%M %p')} the code changed: restarting with it", flush=True)
    sys.stdout.flush()
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/run3")
    ap.add_argument("--every", type=int, default=50, help="updates between snapshots")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between looks for a new snapshot")
    ap.add_argument("--once", action="store_true", help="fill in what's missing, then stop")
    ap.add_argument("--backfill", action="store_true",
                    help="add the kind-of-move numbers to older rows whose two snapshots are still kept, then stop")
    a = ap.parse_args()
    run = Path(a.run)
    if not run.is_absolute():
        run = ROOT / run
    after = os.environ.pop("DRIFT_WATCH_AFTER", "")
    if after:                                          # (restart_self: let the old copy end first)
        try:
            import psutil
            psutil.Process(int(after)).wait(60)
        except Exception:                              # noqa: BLE001 (gone already)
            pass
    if not (a.once or a.backfill):
        # (training starts one: examples/train_selfplay.py start_drift_watch; two would write each row twice)
        try:
            import psutil
            me = os.getpid()
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                c = p.info["cmdline"] or []
                if (p.info["pid"] != me and "python" in (p.info["name"] or "").lower()
                        and any(x.endswith("drift_watch.py") for x in c) and "--once" not in c and "--backfill" not in c
                        and Path(c[c.index("--run") + 1] if "--run" in c[:-1] else "runs/run3").name == run.name):
                    print(f"a drift watch for {run.name} is already running (process {p.info['pid']}): leaving", flush=True)
                    return
        except ImportError:
            pass
    out = run / "drift.jsonl"
    torch.set_num_threads(1)
    low_priority()
    drift = Drift(run / "drift_states.npz")
    if a.backfill:
        rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n = 0
        for row in rows:
            old, new = run / row.get("prev", ""), run / row["player"]
            if "choice_kl" in row or not (old.is_file() and new.is_file()):
                continue
            try:
                row.update(drift.kinds(drift.logp(old), drift.logp(new)))
                n += 1
                print(f"{old.name} -> {new.name}: kind KL {row['choice_kl']:.3f}, same kind {row['same_kind']:.1%}", flush=True)
            except Exception as e:                     # (e.g. a snapshot from another network layout)
                print(f"{new.name}: {type(e).__name__}: {e}", flush=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8")
        tmp.replace(out)
        print(f"filled in {n} of {len(rows)} rows", flush=True)
        return
    failed = set()
    started_code = code_stamp()
    while True:
        if not (a.once or a.backfill) and code_stamp() > started_code:
            restart_self()                             # (also retries the snapshots that failed)
        done = set()
        if out.exists():
            for ln in out.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(ln)["player"])
                except (ValueError, KeyError):
                    pass
        snaps = {snap_no(p): p for p in run.glob("snap_*.pt")}
        backs = roll_backs(run)
        # snap_N holds the weights after update N-1: a roll back at update R in [P, N) means snap_N
        # doesn't come from snap_P
        todo = [n for n in sorted(snaps) if n - a.every in snaps and snaps[n].name not in done
                and snaps[n].name not in failed and not any(n - a.every <= r < n for r in backs)]
        for n in todo:
            old, new = snaps[n - a.every], snaps[n]
            if time.time() - new.stat().st_mtime < 5:
                continue                               # (still being written: next look)
            try:
                row = {"player": new.name, "prev": old.name, **drift.compare(old, new),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            except FileNotFoundError:
                continue                               # (deleted by training's snapshot clean up meanwhile)
            except Exception as e:                     # (e.g. a snapshot from another network layout)
                print(f"{new.name}: {type(e).__name__}: {e}", flush=True)
                failed.add(new.name)
                continue
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{old.name} -> {new.name}: tile KL {row['tile_kl']:.3f}, same top tile {row['same_top']:.1%}, "
                  f"kind KL {row['choice_kl']:.3f}, same kind {row['same_kind']:.1%}", flush=True)
        if a.once:
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
