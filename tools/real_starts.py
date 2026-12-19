"""Recorded battles as starting positions for training (train_selfplay --real-starts).

    python -I tools/real_starts.py ../RoyaleFish/results/B-general_vs_18800_13decks.jsonl --out experiments/real_starts.jsonl

Reads match results that carry both sides' plays (tools/royalefish_match.py: "rf_log" / "our_log",
each play its tick, card and tile) and plays every battle again from its seed and decks with only
those plays (TwoPlayerEnv.replay). A battle that comes out the same - every play could be made, the
same crowns, ending near the logged end (END_SLACK before to END_AFTER after) - is
written as one line: its seed, decks, plays and length. Training can then start a battle at any
moment of it: the opening is played again as recorded, then both sides are played live.

Battles that don't come out the same are left out and counted (an ability used, which the results
don't record, or battle code that changed since the match).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# a replayed battle is the recorded one tick for tick (checked on fresh battles 2026-12-06: units,
# hit points and elixir the same at every tick compared, the last included), but the end a match
# logged is where its loop next looked, which can be later: once a battle is decided both players
# only take 2 s waits. The RoyaleFish matches logged their ends up to 68 ticks after the replays'
# (the same crowns); a replay may end up to END_SLACK ticks before the logged end, or up to
# END_AFTER after it (3 of the 676 ended 2-6 ticks after, the same crowns: where a run stops)
END_SLACK, END_AFTER = 100, 10
# replayed this many ticks at a time: when each side's first tower fell, to within it ("fell")
FELL_TICKS = 10


def merged_plays(row: dict) -> list:
    """Both sides' plays of a match result, in the order they were made: [tick, team, card, col, row]
    (team 0 before team 1 on the same tick, as the battle took them)."""
    side = row["rf_side"]
    plays = [[p[0], side, p[1], p[2], p[3]] for p in row["rf_log"]]
    plays += [[p[0], 1 - side, p[1], p[2], p[3]] for p in row["our_log"]]
    return sorted(plays, key=lambda p: (p[0], p[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="match result files (.jsonl) with rf_log / our_log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--decks", default="archetypes", help="the deck stage the matches drew from (decks found by label)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many battles a file (0: all)")
    a = ap.parse_args()

    from rl.cards import CardTable
    from rl.decks import DeckStage
    from rl.env import TwoPlayerEnv
    from rl.exam import BASE_SEED

    cards = CardTable()
    by = {d.label: d for d in DeckStage.parse(a.decks, cards).decks}
    env = TwoPlayerEnv(cards)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = total = 0
    why = {}
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for path in a.results:
            rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
            rows = [r for r in rows if "rf_log" in r and "our_log" in r]
            for r in rows[:a.limit or None]:
                total += 1
                side = r["rf_side"]
                labels = (r["rf_deck"], r["our_deck"]) if side == 0 else (r["our_deck"], r["rf_deck"])
                if labels[0] not in by or labels[1] not in by:
                    why["deck not in the stage"] = why.get("deck not in the stage", 0) + 1
                    continue
                decks = (by[labels[0]], by[labels[1]])
                plays = merged_plays(r)
                seed = BASE_SEED + r["game"]
                env.reset(seed=seed, decks=decks, start={"plays": plays, "until": r["ticks"] + 100, "chunk": FELL_TICKS})
                b = env.battle
                if not env.start_matched:
                    k = "a play couldn't be made"
                elif not -END_AFTER <= r["ticks"] - b.tick <= END_SLACK:
                    k = "another length"
                elif list(b.crowns()) != list(r["crowns"]):
                    k = "other crowns"
                else:
                    k = None
                if k:
                    why[k] = why.get(k, 0) + 1
                    continue
                kept += 1
                f.write(json.dumps({"from": f"{Path(path).stem} game {r['game']}", "seed": seed,
                                    "decks": [asdict(d) for d in decks], "plays": plays, "ticks": r["ticks"],
                                    "crowns": list(r["crowns"]),
                                    # (RoyaleFish's side, and how it did: 1 won, 0.5 draw, 0 lost)
                                    "rf_side": side, "rf_result": r["rf_won"] + 0.5 * r["draw"],
                                    # (the tick each side's first tower fell, to within FELL_TICKS; None: none did)
                                    "fell": list(env.replay_fell)}) + "\n")
                if total % 25 == 0:
                    print(f"{total} battles, {kept} the same ({time.time() - t0:.0f} s)", flush=True)
    env.close()
    print(f"{kept} of {total} battles came out the same -> {out}")
    for k, n in sorted(why.items(), key=lambda kv: -kv[1]):
        print(f"  left out, {k}: {n}")


if __name__ == "__main__":
    main()
