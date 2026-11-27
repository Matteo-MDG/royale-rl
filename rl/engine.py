"""A battle backend running in an external program, driven over a line protocol.

The program is named by local configuration only (nothing about it lives in this repository):
  * the environment variable ROYALE_BATTLE_CMD (a shell command line), or
  * rl/backend_local.json: {"cmd": ["prog", "arg", ...]}   (untracked; see .gitignore)

Protocol (stdin, one command per line; stdout answers):
  seed N | elixir 0 | level N | deck0 A,B,... | deck1 A,B,...    battle setup ('+' for a space)
  run T                                  advance until tick T, then print the state and "# ready T+1"
  at T play TEAM CARD X Y                play CARD from TEAM's hand at (X, Y) on tick T
  end                                    quit
State lines printed after each run:
  T tick ...
  P team mana M hand c0 c1 c2 c3 idx i0..i3 q q0.. cost k0..k3
  F id air building clock load
  O id team name x y hp max_hp state _ _ _ target
"# over T" marks the end of the battle.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

LOCAL_CFG = Path(__file__).resolve().parent / "backend_local.json"
ARENA_W, ARENA_H = 18000, 32000
TOWER_IDS = 6          # the first six character objects are the crown towers (king, princess, princess)


def backend_cmd() -> list[str]:
    env = os.environ.get("ROYALE_BATTLE_CMD")
    if env:
        return shlex.split(env, posix=os.name != "nt")
    if LOCAL_CFG.exists():
        return list(json.loads(LOCAL_CFG.read_text(encoding="utf-8"))["cmd"])
    raise RuntimeError("no battle backend configured: set ROYALE_BATTLE_CMD or write rl/backend_local.json")


@dataclass
class Unit:
    id: int
    team: int
    name: str
    x: int
    y: int
    hp: int
    max_hp: int
    air: bool = False
    building: bool = False
    tower: bool = False
    state: int = 0            # 1 walking, 2 attacking, 4 deploying, others: special states
    target: int = -1          # the id of what it is attacking or walking to, -1 none
    clock: int = -1           # attack clock (ms into the current swing), -1 without an attack
    load: int = -1            # attack load (ms), -1 without an attack
    dx: float = 0.0           # movement per tick since the previous state
    dy: float = 0.0


@dataclass
class Player:
    elixir: float = 0.0
    hand: list[str] = field(default_factory=list)
    cost: list[int] = field(default_factory=list)
    idx: list[int] = field(default_factory=list)
    queue: list[int] = field(default_factory=list)


class EngineBattle:
    """One battle in one backend process. decks are 8 card names each, in cycle order."""

    def __init__(self, deck0: list[str], deck1: list[str], seed: int = 1, level: int | None = None,
                 cmd: list[str] | None = None, max_ticks: int = 12000):
        self.decks = (list(deck0), list(deck1))
        self.max_ticks = max_ticks
        self.proc = subprocess.Popen(cmd or backend_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.tick = 0
        self.over = False
        self.players = [Player(), Player()]
        self.units: list[Unit] = []
        self.towers: list[Unit] = []
        self.tower_max: list[int] = []
        self.plays: list[tuple] = []          # (tick, team, card, slot or -1) as the backend reported
        # plays sent but not landed yet: the hand keeps the card and the elixir isn't spent until
        # the play goes through, so a pending slot and its cost count as used already
        self.pending: list[list[tuple]] = [[], []]     # (slot, card, cost, until tick)
        # cards that left each hand (were played), as both players see it: (tick, card, cost)
        self.played: list[list[tuple]] = [[], []]
        lines = [f"seed {int(seed)}", "elixir 0"]
        if level is not None:
            lines.append(f"level {int(level)}")
        for t in (0, 1):
            lines.append(f"deck{t} " + ",".join(c.replace(" ", "+") for c in self.decks[t]))
        lines.append("run 0")
        self._send(lines)
        self._read()
        self.tower_max = [u.max_hp for u in self.towers]

    # ------------------------------------------------------------------ protocol
    def _send(self, lines):
        self.proc.stdin.write("".join(ln + "\n" for ln in lines))
        self.proc.stdin.flush()

    def _read(self):
        units, flags = [], {}
        before, t_before = {u.id: (u.x, u.y) for u in self.units}, self.tick
        hands = [(list(pl.hand), list(pl.cost)) for pl in self.players]
        for raw in self.proc.stdout:
            p = raw.split()
            if not p:
                continue
            if p[0] == "#":
                if len(p) >= 3 and p[1] == "ready":
                    self.tick = int(p[2])
                    break
                if len(p) >= 3 and p[1] == "over":
                    self.over = True
                    break
                if len(p) >= 6 and p[1] == "play":
                    self.plays.append((self.tick, int(p[2]), p[3], int(p[-1])))
                continue
            if p[0] == "P":
                pl = self.players[int(p[1])]
                pl.elixir = int(p[3]) / 10000
                i = p.index("hand")
                pl.hand = [c.replace("+", " ") for c in p[i + 1:i + 5]]
                j = p.index("idx")
                pl.idx = [int(v) for v in p[j + 1:j + 5]]
                k = p.index("q")
                e = p.index("cost") if "cost" in p else len(p)
                pl.queue = [int(v) for v in p[k + 1:e]]
                pl.cost = [int(v) for v in p[e + 1:e + 5]] if e < len(p) else [0] * 4
            elif p[0] == "F":
                f = [int(v) for v in p[1:]] + [-1, -1]
                flags[f[0]] = (f[1] != 0, f[2] != 0, f[3], f[4])
            elif p[0] == "O":
                oid = int(p[1])
                if oid // 1000000 != 5:
                    continue          # characters and buildings only
                # (name may contain spaces: id team name... x y hp max_hp and 6 more fields)
                name = " ".join(p[3:len(p) - 9])
                x, y, hp, mhp = (int(v) for v in p[len(p) - 9:len(p) - 5])
                air, bld, clk, ld = flags.get(oid, (False, False, -1, -1))
                units.append(Unit(oid, int(p[2]), name, x, y, hp, mhp, air, bld, state=int(p[len(p) - 5]),
                                  target=int(p[-1]), clock=clk, load=ld))
        else:
            self.over = True
        for t, (hand, cost) in enumerate(hands):
            new = self.players[t].hand
            for s, card in enumerate(hand[:4]):
                if card not in ("-", "") and s < len(new) and new[s] != card:
                    self.played[t].append((self.tick, card, cost[s] if s < len(cost) else 0))
        if units:
            units.sort(key=lambda u: u.id)
            if not self.towers:
                self.towers = units[:TOWER_IDS]
            alive = {u.id: u for u in units}
            for tw in self.towers:
                tw.tower = True
                if tw.id in alive:
                    tw.hp = alive[tw.id].hp
                else:
                    tw.hp = 0
            self.units = [u for u in units if u.hp > 0]
            dt = max(1, self.tick - t_before)
            for u in self.units:
                if u.id in before:
                    u.dx, u.dy = (u.x - before[u.id][0]) / dt, (u.y - before[u.id][1]) / dt
            for u in self.units:
                u.tower = u.id in {tw.id for tw in self.towers}
        if self.tick >= self.max_ticks:
            self.over = True

    # ------------------------------------------------------------------ actions
    PENDING_TICKS = 25
    FIRST_PLAY_TICK = 90       # plays sent before this tick are dropped by the battle

    def _prune(self, team):
        pl = self.players[team]
        self.pending[team] = [p for p in self.pending[team]
                              if self.tick < p[3] and p[0] < len(pl.hand) and pl.hand[p[0]] == p[1]]

    def free_elixir(self, team: int) -> float:
        self._prune(team)
        return self.players[team].elixir - sum(p[2] for p in self.pending[team])

    def slot_ready(self, team: int, slot: int) -> bool:
        self._prune(team)
        pl = self.players[team]
        if self.tick < self.FIRST_PLAY_TICK:
            return False
        if not (0 <= slot < len(pl.hand)) or pl.hand[slot] in ("-", ""):
            return False
        if any(p[0] == slot for p in self.pending[team]):
            return False
        cost = pl.cost[slot] if slot < len(pl.cost) else 0
        return 0 <= cost <= self.free_elixir(team)

    def play(self, team: int, slot: int, x: int, y: int) -> bool:
        """Queue hand[slot] at (x, y) for the current tick; False when it can't be played now."""
        pl = self.players[team]
        if self.over or not self.slot_ready(team, slot):
            return False
        self.pending[team].append((slot, pl.hand[slot], pl.cost[slot] if slot < len(pl.cost) else 0,
                                   self.tick + self.PENDING_TICKS))
        x = min(max(int(x), 0), ARENA_W - 1)
        y = min(max(int(y), 0), ARENA_H - 1)
        self._send([f"at {self.tick} play {team} {pl.hand[slot].replace(' ', '+')} {x} {y}"])
        return True

    def advance(self, ticks: int):
        if self.over:
            return
        self._send([f"run {self.tick + max(1, int(ticks)) - 1}"])
        self._read()

    # ------------------------------------------------------------------ results
    def crowns(self) -> list[int]:
        """[crowns of team 0, crowns of team 1]: a fallen king is three."""
        out = [0, 0]
        for k in (0, 1):
            mine = self.towers[3 * k:3 * k + 3]
            if not mine:
                continue
            if mine[0].hp <= 0:
                out[1 - k] = 3
            else:
                out[1 - k] = sum(1 for tw in mine[1:] if tw.hp <= 0)
        return out

    def tower_fraction(self, team: int) -> float:
        """Share of team's crown-tower hitpoints left (0..1)."""
        mine = self.towers[3 * team:3 * team + 3]
        mx = self.tower_max[3 * team:3 * team + 3]
        tot = sum(mx) or 1
        return sum(max(0, tw.hp) for tw in mine) / tot

    def winner(self) -> int | None:
        if not self.over:
            return None
        c = self.crowns()
        if c[0] != c[1]:
            return 0 if c[0] > c[1] else 1
        lows = [min((tw.hp for tw in self.towers[3 * k:3 * k + 3] if tw.hp > 0), default=0) for k in (0, 1)]
        if lows[0] != lows[1]:
            return 0 if lows[0] > lows[1] else 1
        return -1

    def close(self):
        if self.proc.poll() is None:
            try:
                self._send(["end"])
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
