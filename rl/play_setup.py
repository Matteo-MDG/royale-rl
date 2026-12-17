"""How our AI plays for real (user 2026-12-16 "wire it into real play"): both searches, the search gate deciding
which to skip, both in one batch only when the network wants a card, and the battle going on while it thinks -
the copies looking ahead by a rolling average of its own search times. In one place, so every tool that plays
the AI for real (tools/exam.py --real-play, tools/search_test.py's real-time arms) plays the same setup; training and its exams don't.

    real_play("runs/run3/snap_028850.pt")   -> the exam spec (rl/exam.py load_agent) of that setup

one_game (the default): one battle at a time, as against a person - each search lets the battle run on for as
long as it really took (live "m1"), with 2 helper processes. Otherwise (many battles at once: the PC shared, so
a search's own time is not a solo one) each search's time is drawn from this PC's measured solo times
(think_times.json, "v1"), or the measured averages when that file is missing.

Per computer, git-ignored (runs/search_delay/): search_gate.json (tools/fit_search_gate.py - fit on the
playing network, rl/search_gate.py warns when it isn't), think_times.json (measured search times),
think_clock.json (the rolling average, kept between sessions)."""
from __future__ import annotations

import json
import os
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "runs" / "search_delay"
PICK = "split0.1"                                     # (as everywhere the AI plays for real: memory play-pick-split)
CHOICE = "c4,h300,z1,t4,G1"                           # wait vs play (rl/search.py ChoiceSearch), gated
TILE = "k8,c4,h180,p1,r2,z1,t4,G1"                    # where to play (TileSearch), gated
# solo search times on this PC (2026-12-16 5:45 PM, 20 ticks a second): wait vs play, tile, one batch -
# where the rolling average starts until it has seen this computer's own
BASE = {"c": 9, "t": 11, "b": 14}


def base_ticks() -> dict:
    """This PC's measured solo search times in ticks (think_times.json averages), else BASE."""
    p = DIR / "think_times.json"
    try:
        ms = json.loads(p.read_text(encoding="utf-8"))
        return {k: max(1, round(sum(ms[k]) / len(ms[k]) / 50.0)) if ms.get(k) else BASE[k] for k in BASE}
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return dict(BASE)


def real_play(spec: str, one_game: bool = True) -> str:
    """A saved policy's exam spec as it plays for real (see the top). A spec that already has searches or
    live timing ("+...") is left as it is."""
    if not spec.split("@")[0].endswith(".pt") or "+" in spec:
        return spec
    if "@" not in spec:
        spec = f"{spec}@{PICK}"
    c = base_ticks()
    os.environ.setdefault("ROYALE_THINK_CLOCK", str(DIR / "think_clock.json"))
    if one_game:
        timing = "m1"
    elif (DIR / "think_times.json").is_file():
        os.environ.setdefault("ROYALE_THINK_TIMES", str(DIR / "think_times.json"))
        timing = "v1"
    else:
        timing = ""
    live = f"c{c['c']},t{c['t']},b{c['b']},a1,s1,r1" + (f",{timing}" if timing else "")
    return f"{spec}+choice:{CHOICE}+search:{TILE}+together:mix" + ("+procs:2" if one_game else "") + f"+live:{live}"
