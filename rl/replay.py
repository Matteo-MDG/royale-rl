"""Battle frames for the viewer (tools/viewer.py), and saving the battles a training run plays.

A frame is one moment of a battle as the viewer draws it (units, both players' elixir and hand,
crowns, recent plays). The trainer (--watch) writes one battle per file into runs/<name>/live/:
a first line {"info": ...}, then one frame per line (with "wall", the seconds since the battle
started, so the viewer can replay it at the pace training played it), then {"end": ...}.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

KEEP_FILES = 30


def frame_of(env, plays: list) -> dict:
    b = env.battle
    tower_ids = {tw.id for tw in b.towers}
    units = [[u.id, u.team, u.name, u.x, u.y, u.hp, u.max_hp, int(u.air), int(u.building),
              int(u.id in tower_ids), u.state, u.target] for u in b.units]
    players = []
    for t in (0, 1):
        pl = b.players[t]
        deck = b.decks[t]
        nxt = deck[pl.queue[0]] if pl.queue and 0 <= pl.queue[0] < len(deck) else None
        players.append({"elixir": pl.elixir, "hand": pl.hand[:4], "cost": pl.cost[:4], "next": nxt,
                        "ready": [b.slot_ready(t, s) for s in range(4)], "towers": round(b.tower_fraction(t), 4)})
    w = b.winner() if b.over else None
    fx = [list(e) for e in getattr(b, "effects", [])]
    return {"tick": b.tick, "units": units, "fx": fx, "players": players, "crowns": b.crowns(), "plays": plays,
            "over": b.over, "winner": None if w in (None, -1) else w, "draw": w == -1}


def result_of(env) -> dict:
    b = env.battle
    w = b.winner()
    return {"winner": None if w in (None, -1) else w, "crowns": b.crowns(), "ticks": b.tick}


class PlayLog:
    """The cards played so far in a battle, as [tick, team, card, cost] (the frames show the last 12)."""

    def __init__(self):
        self.log, self.seen = [], [0, 0]

    def update(self, b) -> list:
        for t in (0, 1):
            for p in b.played[t][self.seen[t]:]:
                self.log.append([p[0], t, p[1], p[2]])
            self.seen[t] = len(b.played[t])
        return self.log[-12:]


class BattleWriter:
    """Writes the battles one env plays into a folder, one file per battle (the last KEEP_FILES kept)."""

    def __init__(self, folder: Path, tag: str = ""):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tag, self.f, self.n = tag, None, 0
        self.t0 = 0.0
        self.plays = PlayLog()

    def start(self, env, info: dict):
        self.end_battle(None)
        name = f"battle_{time.strftime('%Y%m%d_%H%M%S')}_{self.tag}{self.n:05d}.jsonl"
        self.n += 1
        self.f = (self.folder / name).open("w", encoding="utf-8", buffering=1)   # line by line: the viewer follows it
        self.t0 = time.time()
        self.plays = PlayLog()
        self.f.write(json.dumps({"info": info}) + "\n")
        self.frame(env)
        old = sorted(self.folder.glob("battle_*.jsonl"))
        for p in old[:-KEEP_FILES]:
            try:
                p.unlink()
            except OSError:
                pass

    def frame(self, env):
        if self.f is None:
            return
        fr = frame_of(env, self.plays.update(env.battle))
        fr["wall"] = round(time.time() - self.t0, 3)
        self.f.write(json.dumps(fr, separators=(",", ":")) + "\n")

    def end_battle(self, env):
        if self.f is None:
            return
        if env is not None:
            self.f.write(json.dumps({"end": result_of(env)}) + "\n")
        self.f.close()
        self.f = None


def display_names(cards) -> dict:
    """Internal name -> the name players know, from the card list: the card itself
    (RageBarbarian -> Lumberjack) and the single unit of a multi-unit card (Bat -> Bat, from
    Bats). The viewer splits other names into words."""
    out = {}
    for key, c in cards.cards.items():
        disp = c["display_name"]
        out[key] = disp
        if key.endswith("s"):
            out.setdefault(key[:-1], disp[:-1] if disp.endswith("s") else disp)
    return out
