"""Where it goes wrong (user 2026-12-15): the AI plays the frozen stage-7 AI with its network's own
moves only, while both searches judge every decision (rl/exam.py "+audit": wait-vs-play wherever
a card can be played, the tile search on every play). A decision is a clear mistake when the
searches' best move beats the network's by more than --z standard errors of their paired
difference. The mistakes are then sorted by where they happened - losses against wins, single /
double / triple elixir, defending or attacking, elixir in hand, minute, card - to see whether they
bunch up (a weak spot) or spread evenly.

    python -I tools/mistake_study.py                 (plays --games, resumes; then the report)
    python -I tools/mistake_study.py --report [--z 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import search_test as st  # noqa: E402

OUT = ROOT / "experiments" / "mistake_study"


def rows() -> list[dict]:
    f = OUT / "audit.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def kind(a: int, hand: list[str]) -> str:
    from rl.env import ABILITY, ABILITY2, CELLS, PLAY_BASE, SAVE_BASE
    if a < ABILITY:
        return "wait"
    if a in (ABILITY, ABILITY2):
        return "ability"
    if SAVE_BASE <= a < PLAY_BASE:
        return "save"
    s = (a - PLAY_BASE) // CELLS
    return hand[s] if s < len(hand) else f"card{s}"


def phase(tick: int) -> str:
    return "single" if tick < 2401 else "double" if tick < 4801 else "triple/overtime"


def situation(j: dict) -> str:
    if j["enemies_here"]:
        return "defending (enemies on our side)"
    if j["mine_there"]:
        return "attacking (ours on their side)"
    return "calm"


def mistakes(j: dict, z: float) -> list[tuple[str, str]]:
    """[(which search, what it would change)] for the clear mistakes at a judged decision."""
    out = []
    for k in ("c", "t"):
        v = j.get(k)
        # (flagged by the search, then held up in the second look: its own gap and standard errors)
        if v and len(v) >= 5 and v[4] is not None and v[4] > z and v[3] > 0:
            if k == "t":
                out.append(("tile", f"{kind(j['net'], j['hand'])}: other tile"))
            else:
                a, b = kind(j["net"], j["hand"]), kind(v[0], j["hand"])
                play = lambda x: x not in ("wait", "save", "ability")  # noqa: E731
                what = ("play other card" if play(a) and play(b) else f"{a} -> play {b}" if play(b)
                        else f"play {a} -> {b}" if play(a) else f"{a} -> {b}")
                out.append(("choice", what))
    return out


def report(z: float) -> str:
    rs = rows()
    if not rs:
        return "no games yet"
    flagged = [v for r in rs for j in r.get("audit", []) for v in (j.get("c"), j.get("t")) if v and len(v) >= 5]
    held = sum(1 for v in flagged if v[4] is not None and v[4] > z and v[3] > 0)
    out = [f"{len(rs)} games: won {sum(r['won'] for r in rs)}, lost {sum(r['lost'] for r in rs)}, "
           f"draw {sum(r['draw'] for r in rs)}; a clear mistake = the searches' best beat the network's move "
           f"by more than 2 standard errors, then by more than {z:g} again in a second look at just the two "
           f"(fresh dice); {held} of {len(flagged)} flagged held up"]
    for label, group in (("losses", [r for r in rs if r["lost"]]), ("wins", [r for r in rs if r["won"]])):
        if not group:
            continue
        judged = [j for r in group for j in r.get("audit", [])]
        ms = [(j, m) for j in judged for m in mistakes(j, z)]
        out.append(f"\n{label} ({len(group)} games): {len(judged) / len(group):.0f} judged decisions a game, "
                   f"{len(ms) / len(group):.1f} clear mistakes a game ({100 * len(ms) / max(1, len(judged)):.1f} per 100 decisions)")
        for name, key in (("kind", lambda j, m: m[0] + ": " + (m[1] if m[0] == "choice" else "same card, other tile")),
                          ("elixir phase", lambda j, m: phase(j["tick"])),
                          ("situation", lambda j, m: situation(j)),
                          ("before / after our first tower fell", lambda j, m: "after" if j["lost"] else "before"),
                          ("minute", lambda j, m: f"minute {j['tick'] // 1200 + 1}"),
                          ("elixir in hand", lambda j, m: "0-2" if j["elixir"] < 3 else "3-5" if j["elixir"] < 6 else "6-8" if j["elixir"] < 9 else "9-10")):
            # (mistakes per 100 decisions judged in each group: busy groups aren't simply bigger)
            base = Counter()
            for j in judged:
                for g in ((key(j, ("tile", "")),) if name != "kind" else ()):
                    base[g] += 1
            c = Counter(key(j, m) for j, m in ms)
            items = sorted(c.items(), key=lambda kv: -kv[1])[:8]
            if name == "kind":
                out.append(f"  by {name}: " + ", ".join(f"{k} {v} ({100 * v / max(1, len(ms)):.0f}%)" for k, v in items))
            else:
                out.append(f"  by {name}: " + ", ".join(f"{k} {v} ({100 * v / max(1, base[k]):.1f} per 100)" for k, v in items))
        tile_cards = Counter(m[1].split(":")[0] for _, m in ms if m[0] == "tile")
        plays = Counter(kind(j["net"], j["hand"]) for j in judged if j.get("t"))
        worst = sorted(((100 * v / plays[k], k, v, plays[k]) for k, v in tile_cards.items() if plays[k] >= 15), reverse=True)[:8]
        out.append("  tile mistakes by card (per 100 of its plays, 15+ plays): "
                   + ", ".join(f"{k} {p:.0f} ({v}/{n})" for p, k, v, n in worst))
        decks = defaultdict(lambda: [0, 0])
        for r in group:
            decks[r["deck"]][0] += sum(len(mistakes(j, z)) for j in r.get("audit", []))
            decks[r["deck"]][1] += 1
        worst = sorted(((v[0] / v[1], k, v[1]) for k, v in decks.items() if v[1] >= 3), reverse=True)[:6]
        out.append("  most mistakes a game by our deck (3+ games): " + ", ".join(f"{k} {m:.1f} ({n})" for m, k, n in worst))
    return "\n".join(out)


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="default: the search test's (experiments/search_test/settings.json)")
    ap.add_argument("--games", type=int, default=120, help="games, spread over the deck pairings (~45%% are lost)")
    ap.add_argument("--confirm", type=int, default=8,
                    help="copies for the second look at a flagged decision (the network's move vs the search's "
                         "best only, fresh dice): a mistake must hold up there too")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="where the games are kept (a smoke test: elsewhere)")
    a = ap.parse_args(argv)
    OUT = Path(a.out)
    if a.report:
        print(report(a.z))
        return
    snap = a.snapshot or json.loads((st.OUT / "settings.json").read_text(encoding="utf-8"))["snapshot"]
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = st.game_numbers(len(st.families().partition(":")[2].split("|")), a.games)
    have = {r["game"] for r in rows()}
    todo = [g for g in numbers if g not in have]
    if todo:
        from rl.exam import _run_games
        t0 = time.time()
        with (OUT / "audit.jsonl").open("a", encoding="utf-8") as f:
            def keep(r, f=f):
                f.write(json.dumps(r) + "\n")
                f.flush()
            _run_games(snap + "@split0.1+choice:" + st.CHOICE + "+search:" + st.TILE + f"+audit:c{a.confirm}", str(st.FROZEN) + "@split0.1",
                       st.families(), todo, a.workers, balanced=True, on_row=keep)
        print(time.strftime("%I:%M %p"), f"{len(todo)} games in {time.time() - t0:.0f} s", flush=True)
    print(report(a.z))
    print("\n--- stricter: more than 3 standard errors ---")
    print(report(3.0))


if __name__ == "__main__":
    main()
