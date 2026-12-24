"""Hindsight study (user 2026-12-15): take the AI's losses back to just before its first tower fell
and play on from there twice - plain, and with the searches on until the moment the tower fell -
to see what the searches change and whether the tower survives.

  1. record: the snapshot plays the frozen stage-7 AI (both @split0.1) on the search test's games
     (experiments/search_test: the same battle starts), each battle's plays kept (EXAM_KEEP_PLAYS)
  2. each loss where our first tower fell is rebuilt (seed + plays: TwoPlayerEnv.reset start) at
     --before seconds before that fall, and played on from there:
       plain     the network alone (what the same moment gives without search: the baseline)
       searched  wait-vs-play then the tile search on our side until the fall's tick, plain after;
                 every move they changed is kept
  3. the report, paired game by game: our tower never fell / fell later / about as before, the
     results, and what kinds of moves the searches changed

    python -I tools/hindsight_study.py              (resumes; --report only prints)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import search_test as st  # noqa: E402

OUT = ROOT / "experiments" / "hindsight"
TICKS_PER_S = 20


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def play(snapshot: str, spec: str, games: list[int], path: Path, workers: int, env: dict):
    have = {r["game"] for r in rows(path)}
    todo = [g for g in games if g not in have]
    if not todo:
        return
    from rl.exam import _run_games
    os.environ.update(env)                      # (the exam workers are started with this environment)
    try:
        with path.open("a", encoding="utf-8") as f:
            def keep(r, f=f):
                f.write(json.dumps(r) + "\n")
                f.flush()
            _run_games(snapshot + spec, str(st.FROZEN) + "@split0.1", st.families(), todo, workers,
                       balanced=True, on_row=keep)
    finally:
        for k in env:
            os.environ.pop(k, None)


def kind(a: int) -> str:
    from rl.env import ABILITY, ABILITY2, CELLS, PLAY_BASE, SAVE_BASE
    if a < ABILITY:
        return "wait"
    if a in (ABILITY, ABILITY2):
        return "ability"
    if SAVE_BASE <= a < PLAY_BASE:
        return "save"
    return f"card{(a - PLAY_BASE) // CELLS}"


def change_kind(c: list) -> str:
    _, a0, _, a, _ = c
    k0, k = kind(a0), kind(a)
    if k0 == k:
        return "same card, other tile" if k.startswith("card") else f"{k}, other length"
    p0, p1 = k0.startswith("card"), k.startswith("card")
    if p0 and p1:
        return "other card"
    if p1:
        return f"{k0} -> play"
    if p0:
        return f"play -> {k}"
    return f"{k0} -> {k}"


def outcome(r: dict, fell: int) -> str:
    f = r.get("fell")
    return "never fell" if f is None else "fell over 1 s later" if f > fell + TICKS_PER_S else "fell about as before"


def report(before: int) -> str:
    rec = {r["game"]: r for r in rows(OUT / "record.jsonl")}
    win = json.loads((OUT / "windows.json").read_text(encoding="utf-8")) if (OUT / "windows.json").exists() else {}
    arms = {a: {r["game"]: r for r in rows(OUT / f"{a}.jsonl")} for a in ("plain", "searched")}
    lost = [g for g, r in rec.items() if r["lost"]]
    out = [f"recorded {len(rec)} games: {len(lost)} lost, {len(win)} of them rebuildable with our tower falling "
           f"(searches on in the {before} s before the fall)"]
    both = [int(g) for g in win if all(int(g) in arms[a] and arms[a][int(g)].get("start_matched") for a in arms)]
    bad = sum(1 for g in win if any(int(g) in arms[a] and not arms[a][int(g)].get("start_matched") for a in arms))
    out.append(f"  played on from the rebuilt moment: {len(both)} (rebuild failed: {bad})")
    if not both:
        return "\n".join(out)
    n = len(both)
    for a in ("plain", "searched"):
        oc = Counter(outcome(arms[a][g], win[str(g)]["to"]) for g in both)
        res = Counter("won" if arms[a][g]["won"] else "draw" if arms[a][g]["draw"] else "lost" for g in both)
        score = (res["won"] + 0.5 * res["draw"]) / n
        out.append(f"  {a:8} our tower: " + ", ".join(f"{k} {oc[k]} ({oc[k] / n:.0%})" for k in
                   ("never fell", "fell over 1 s later", "fell about as before"))
                   + f" | games won {res['won']}, draw {res['draw']}, lost {res['lost']} (score {score:.1%})")
    d = [(arms["searched"][g]["won"] + 0.5 * arms["searched"][g]["draw"]) - (arms["plain"][g]["won"] + 0.5 * arms["plain"][g]["draw"]) for g in both]
    m = sum(d) / n
    se = (sum((x - m) ** 2 for x in d) / max(1, n - 1) / n) ** 0.5
    out.append(f"  searched minus plain, same moments: {m * 100:+.1f} pts (95% {(m - 1.96 * se) * 100:+.1f} to {(m + 1.96 * se) * 100:+.1f})")
    ch = [c for g in both for c in arms["searched"][g].get("changed", [])]
    out.append(f"  moves the searches changed before the fall: {len(ch)} ({len(ch) / n:.1f} a game)")
    for k, c in Counter(change_kind(c) for c in ch).most_common():
        out.append(f"    {k}: {c} ({c / max(1, len(ch)):.0%})")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", default=None, help="default: the search test's (experiments/search_test/settings.json)")
    ap.add_argument("--before", type=int, default=20, help="seconds before the fall the rebuilt moment is")
    ap.add_argument("--games", type=int, default=400, help="the search test's game numbers recorded")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        print(report(a.before))
        return
    snap = a.snapshot or json.loads((st.OUT / "settings.json").read_text(encoding="utf-8"))["snapshot"]
    OUT.mkdir(parents=True, exist_ok=True)
    numbers = st.game_numbers(len(st.families().partition(":")[2].split("|")), 400)[:a.games]
    t0 = time.time()
    play(snap, "@split0.1", numbers, OUT / "record.jsonl", a.workers, {"EXAM_KEEP_PLAYS": "1"})
    print(time.strftime("%I:%M %p"), f"recorded {len(numbers)} games in {time.time() - t0:.0f} s", flush=True)
    win = {r["game"]: {"from": max(0, r["fell"] - a.before * TICKS_PER_S), "to": r["fell"], "plays": r["play_log"]}
           for r in rows(OUT / "record.jsonl") if r["game"] in numbers and r["lost"] and r.get("fell") is not None
           and r.get("play_log") is not None}
    wpath = OUT / "windows.json"
    wpath.write_text(json.dumps(win), encoding="utf-8")
    for arm, spec in (("plain", "@split0.1"), ("searched", "@split0.1+choice:" + st.CHOICE + "+search:" + st.TILE)):
        t0 = time.time()
        play(snap, spec, list(win), OUT / f"{arm}.jsonl", a.workers, {"EXAM_SEARCH_WINDOWS": str(wpath)})
        print(time.strftime("%I:%M %p"), f"{arm}: {len(win)} moments in {time.time() - t0:.0f} s", flush=True)
    print(report(a.before))


if __name__ == "__main__":
    main()
