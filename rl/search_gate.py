"""When to search (user 2026-12-16): a small model, fit on logged searches (tools/fit_search_gate.py), that
guesses from the network's sureness and the battle what a search would gain - the win chance its best
candidate adds over the network's own move (0 when it keeps it) - and skips searches below a cut. It takes
the place of the fixed sureness cut ("q0.9").

gate_features: what is known before a search runs, all cheap. SearchGate: the fitted model (a JSON file:
per kind of search - "tile" / "choice" - feature means and spreads, weights, a bias and the cut); used by
a search with the setting "G1" and ROYALE_SEARCH_GATE = the file (default: runs/search_delay/search_gate.json,
kept per computer). Searches log their features and gain with "L1" (the exam row's "slog").

The gate is fit on ONE network's searches: what a search gains depends on how good the network's own move
is, so the file records that network (net_id) and a search with another network warns once (check): refit
it on the new network (user 2026-12-16 - use the gate in all real-time play, with this guard)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "runs" / "search_delay" / "search_gate.json"
_IDS: dict = {}
_WARNED: set = set()

FEATURES = ("conf", "conf_low", "options", "elixir", "minutes", "overtime", "crowns_own", "crowns_opp",
            "towers_own", "towers_opp", "units_own", "units_opp", "threat", "push", "is_card", "is_wait")


def gate_features(env, team: int, action: int, conf, options: int) -> list[float]:
    """The features of a decision about to be searched (FEATURES order). conf: the network's sureness of its
    move (search._sureness; None = unknown), options: the candidates' kinds (wait vs play) or tiles (tile)."""
    from .engine import ARENA_H
    from .env import ABILITY, PLAY_BASE
    b = env.battle
    c = -1.0 if conf is None else float(conf)
    own_y = (lambda u: u.y) if team == 0 else (lambda u: ARENA_H - u.y)
    mine = [u for u in b.units if u.team == team]
    theirs = [u for u in b.units if u.team != team]
    cr = b.crowns()
    return [c, float(c < 0.5), float(options), float(b.free_elixir(team)), b.tick / 1200.0, float(b.tick >= 3600),
            float(cr[team]), float(cr[1 - team]), b.tower_fraction(team), b.tower_fraction(1 - team),
            float(len(mine)), float(len(theirs)),
            float(sum(1 for u in theirs if own_y(u) < ARENA_H / 2)),     # (enemies on our side of the river)
            float(sum(1 for u in mine if own_y(u) >= ARENA_H / 2)),      # (ours on theirs)
            float(action >= PLAY_BASE), float(action < ABILITY)]


def net_id(path) -> dict | None:
    """Which network a snapshot file holds: its name and the sha256 of its bytes (cached), or None (no such file)."""
    p = Path(str(path))
    if not p.is_file():
        return None
    key = (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
    if key not in _IDS:
        _IDS[key] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    return _IDS[key]


class SearchGate:
    def __init__(self, path: str | None = None):
        path = path or os.environ.get("ROYALE_SEARCH_GATE") or (str(DEFAULT) if DEFAULT.is_file() else None)
        if not path:
            raise RuntimeError("search setting G1 needs a gate file: ROYALE_SEARCH_GATE, or "
                               f"{DEFAULT} (tools/fit_search_gate.py)")
        d = json.loads(open(path, encoding="utf-8").read())
        assert list(d["features"]) == list(FEATURES), "the gate file was fit on other features"
        self.kinds, self.path, self.net = d["kinds"], str(path), d.get("net")

    def check(self, net_path) -> str | None:
        """The guard: a warning (printed once per gate file and network) when the network searching is not
        the one the gate was fit on, or the file doesn't say which that was; else None."""
        now = net_id(net_path)
        if now is None:
            return None                         # (not a snapshot file - a test's stand-in network)
        if not self.net:
            msg = f"search gate {self.path} doesn't say which network it was fit on - refit it (tools/fit_search_gate.py)"
        elif self.net.get("sha256") != now["sha256"]:
            msg = (f"search gate {self.path} was fit on {self.net.get('file')}, but {now['file']} is searching: its guesses "
                   f"of what a search gains are another AI's - refit it on this network (tools/fit_search_gate.py)")
        else:
            return None
        if (self.path, now["sha256"]) not in _WARNED:
            _WARNED.add((self.path, now["sha256"]))
            print(f"WARNING: {msg}", file=sys.stderr, flush=True)
        return msg

    def gain(self, kind: str, feats: list[float]) -> float:
        """The gain a search of `kind` is guessed to bring (win chance, >= 0)."""
        m = self.kinds[kind]
        z = m["b"] + sum(w * (x - mu) / sd for w, x, mu, sd in zip(m["w"], feats, m["mu"], m["sd"]))
        return max(0.0, z)

    def skip(self, kind: str, feats: list[float]) -> bool:
        return self.gain(kind, feats) < self.kinds[kind]["cut"]
