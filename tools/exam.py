"""Score a policy on the fixed exam (rl/exam.py): the same seeds and decks every time.

    python -I tools/exam.py runs/run1/latest.pt                       200 games vs the heuristic
    python -I tools/exam.py runs/run1/snap_000500.pt --vs runs/run1/snap_000250.pt
    python -I tools/exam.py --watch runs/run1 --workers 3              score each new snapshot

Results are printed and, for a policy inside runs/<name>/, appended to runs/<name>/exam.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.exam import exam  # noqa: E402


def record(res: dict, path: str | None):
    print(json.dumps(res), flush=True)
    if path and Path(path).suffix == ".pt":
        out = Path(path).parent / "exam.jsonl"
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res | {"time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player", nargs="?", help="heuristic | random | path to a .pt policy")
    ap.add_argument("--vs", default="heuristic", help="opponent: heuristic | random | a .pt policy")
    ap.add_argument("--decks", default="mirror:Hog 2.6 Cycle", help="deck stage (rl.decks.DeckStage)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--watch", help="runs/<name>: score every snap_*.pt as it appears (skips ones already scored)")
    a = ap.parse_args(argv)
    if a.watch:
        run = Path(a.watch)
        done = set()
        log = run / "exam.jsonl"
        if log.exists():
            done = {json.loads(ln)["player"] for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()}
        while True:
            # the newest unscored snapshot first, so the score shown is current even when
            # snapshots appear faster than an exam takes; older ones are filled in afterwards
            todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True) if str(s) not in done]
            if todo:
                record(exam(str(todo[0]), a.vs, a.decks, a.games, a.workers), str(todo[0]))
                done.add(str(todo[0]))
            else:
                time.sleep(30)
    if not a.player:
        ap.error("give a player or --watch")
    record(exam(a.player, a.vs, a.decks, a.games, a.workers), a.player)


if __name__ == "__main__":
    main()
