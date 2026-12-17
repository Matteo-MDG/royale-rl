"""Score a policy on the fixed exam (rl/exam.py): the same seeds and decks every time.

    python -I tools/exam.py runs/run1/latest.pt                       200 games vs the heuristic
    python -I tools/exam.py runs/run1/snap_000500.pt --vs runs/run1/snap_000250.pt
    python -I tools/exam.py --watch runs/run1 --workers 3              score each new snapshot
    python -I tools/exam.py runs/run3/snap_019100.pt@t0.3 --balanced --decks archetypes:...
        its moves picked sharper (rl.model.pick_how: @t0.3, @greedy, @split0.3): a measurement,
        not written to exam.jsonl

The training run already scores its own snapshots (train_selfplay.py --exam-workers, on by
default); --watch is for a run trained without it.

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

from rl.exam import exam, record as record_result, scored  # noqa: E402


def record(res: dict, path: str | None):
    print(json.dumps(res), flush=True)
    if path and Path(path).suffix == ".pt":
        record_result(res, Path(path).parent)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player", nargs="?", help="heuristic | random | path to a .pt policy")
    ap.add_argument("--vs", default="heuristic", help="opponent: heuristic | random | a .pt policy")
    ap.add_argument("--decks", default="mirror:Hog 2.6 Cycle", help="deck stage (rl.decks.DeckStage)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--balanced", action="store_true", help="every deck pairing the same games (rl/exam.py)")
    ap.add_argument("--real-play", action="store_true",
                    help="the player plays as it does for real (rl/play_setup.py: both searches, the search gate, "
                         "the battle going on while it thinks); a measurement, not written to exam.jsonl")
    ap.add_argument("--watch", help="runs/<name>: score every snap_*.pt as it appears (skips ones already scored)")
    a = ap.parse_args(argv)
    if a.watch:
        run = Path(a.watch)
        done = scored(run, a.vs)
        while True:
            # the newest unscored snapshot first, so the score shown is current even when
            # snapshots appear faster than an exam takes; older ones are filled in afterwards
            todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True) if s.name not in done]
            if todo:
                record(exam(str(todo[0]), a.vs, a.decks, a.games, a.workers), str(todo[0]))
                done.add(todo[0].name)
            else:
                time.sleep(30)
    if not a.player:
        ap.error("give a player or --watch")
    if a.real_play:
        from rl.play_setup import real_play
        a.player = real_play(a.player, one_game=a.workers == 1)
        print(f"real play: {a.player}", flush=True)
    record(exam(a.player, a.vs, a.decks, a.games, a.workers, balanced=a.balanced), a.player)


if __name__ == "__main__":
    main()
