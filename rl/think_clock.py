"""How long a search thinks, for live play (user 2026-12-16): look-ahead has to pick how far ahead its copies
start before the search runs, and a real search's time varies (the cards it can play, the board, the PC).

ThinkClock keeps the last `keep` thinking times of each kind of search - "c" wait vs play, "t" the tile
search, "b" both in one batch, in ticks (20 a second) - and guesses the next one as their average
(user 2026-12-16; aiming at the time 85% finished within held early moves back longer and did worse,
76.6% vs 79.7% on 64 games; `q` still aims there). Before any time is seen it guesses the measured base
times. With a path it
is saved and read back, so it carries over between games and sessions and follows a PC getting faster
or slower within about two games (rl/exam.py: "+live:...,r1"; ROYALE_THINK_CLOCK).

think_times: measured search times (ms) to draw from, so a test's thinking times vary as a real game's
(rl/exam.py "+live:...,v1"; ROYALE_THINK_TIMES = a JSON file {"c": [...], "t": [...], "b": [...]}).
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from pathlib import Path

KINDS = ("c", "t", "b")
_TIMES: dict = {}


def think_ticks(ms: float) -> int:
    """A thinking time in ms -> the ticks it takes (rounded up, at least 1)."""
    return max(1, math.ceil(float(ms) / 50.0 - 1e-9))


def think_times(path: str | None = None) -> dict:
    """Measured search times to draw from: {kind: [ms, ...]} (cached per file)."""
    p = path or os.environ.get("ROYALE_THINK_TIMES")
    if not p:
        raise RuntimeError("live 'v1' draws each search's time from measured ones: set ROYALE_THINK_TIMES to a "
                           "JSON file {\"c\": [ms, ...], \"t\": [...], \"b\": [...]}")
    if p not in _TIMES:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        _TIMES[p] = {k: [float(x) for x in d.get(k, [])] for k in KINDS}
    return _TIMES[p]


class ThinkClock:
    def __init__(self, base: dict, keep: int = 100, q: float | None = None, path: str | None = None):
        self.base = {k: int(base.get(k, 0) or 0) for k in KINDS}
        self.keep, self.q, self.path = int(keep), (None if q is None else float(q)), path
        self.seen = {k: deque(maxlen=self.keep) for k in KINDS}
        if path and os.path.exists(path):
            self.load()

    def guess(self, kind: str) -> int:
        """The next thinking time of `kind` to aim at, in ticks."""
        s = self.seen[kind]
        if not s:
            return self.base[kind]
        if self.q is None:                      # (the average, rounded to the nearest tick)
            return int(math.floor(sum(s) / len(s) + 0.5))
        xs = sorted(s)
        return int(xs[min(len(xs) - 1, max(0, math.ceil(self.q * len(xs)) - 1))])

    def add(self, kind: str, ticks: int):
        self.seen[kind].append(int(ticks))

    def save(self):
        if not self.path:
            return
        p = Path(self.path)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({k: list(v) for k, v in self.seen.items()}), encoding="utf-8")
        tmp.replace(p)

    def load(self):
        try:
            d = json.loads(Path(self.path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return                              # (an unreadable file: start from the base times)
        for k in KINDS:
            self.seen[k].extend(int(x) for x in d.get(k, [])[-self.keep:])
