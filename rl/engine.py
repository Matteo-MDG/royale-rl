"""A battle backend running in an external program, driven over a line protocol.

The program is named by local configuration only (nothing about it lives in this repository):
  * the environment variable ROYALE_BATTLE_CMD (a shell command line), or
  * rl/backend_local.json: {"cmd": ["prog", "arg", ...]}   (untracked; see .gitignore)

Protocol (stdin, one command per line; stdout answers):
  seed N | elixir 0 | level N | deck0 A,B,... | deck1 A,B,...    battle setup ('+' for a space)
  deck0 A@L,B,...                        a card at level index L (the card's own index, within its
                                         rarity); without @: the "level" setting / its default
  tower0 ROW | tower1 ROW                a team's tower troop (King_CannonTowers, King_KnifeTowers,
                                         King_ChefTowers; King_PrincessTowers is the default)
  run T                                  advance until tick T, then print the state and "# ready T+1"
  wake W0 W1 E0 E1                       the next run stops after the first tick with an event for
                                         a waiting player (Wt = 1); Et: mana at which one of t's
                                         cards becomes affordable (see rl/env.py _woken)
  at T play TEAM CARD X Y                play CARD from TEAM's hand at (X, Y) on tick T
  zones 1 NAME,NAME...                   after each run, also print where each hand card may be
                                         dropped (the game's own check; NAMEs: cards dropped on a
                                         tile corner)
  end                                    quit
State lines printed after each run:
  T tick ...
  P team mana M hand c0 c1 c2 c3 idx i0..i3 q q0.. cost k0..k3 spend N evo e0..e3
                                         evo: 1 for a hand card whose evolution is on (it comes out
                                         evolved on every (cycle + 1)th play)
  F id air building clock load spawn enchant enchant_n incoming incoming_ms idle idle_full charge
                                         spawn: ms until a spawner's next spawn (Tombstone, Witch,
                                         Barbarian Hut...) or an Elixir Collector's next elixir,
                                         -1 for every other unit; enchant / enchant_n: a Rune
                                         Giant's enchantment on the unit - attacks counted so far
                                         and the count at which one gets the extra damage (-1 -1
                                         without one); incoming / incoming_ms: damage already on
                                         its way to the unit from homing shots, and when it lands
                                         idle / idle_full: ms until a buff for not attacking comes
                                         on (Royal Ghost's invisibility; 0 = on) and its full time;
                                         charge: a charging unit's run-up, 0..10000 (-1: none)
  K id tx ty homing                      a shot in flight: where it is going, and 1 when it follows
                                         its target (0: it lands where it was aimed)
  R id rep rep_len dur dur_len quest quest_len stage stages wait ab_cd ab_cd_full ab_charges
                                         (units with any; -1 = none) the unit's live timers, from
                                         the game's action runtimes: ms to the soonest repeat of
                                         an Interval and its interval; the longest timed effect's
                                         ms left and full time; a quest's timer and the stage's
                                         interval (-1 during its start delay), its stage and
                                         stages; 1 while it waits to switch on (a king asleep...);
                                         its ability (champions, heroes): cooldown left, full
                                         cooldown, charges
     ... cd cd_full chg chg_max used used_max prog   then its card-specific state: the soonest
                                         cooldown (Hunter evo net, Rune Giant, Dagger Duchess
                                         recharge) ms left and full; charges left and most
                                         (Dagger Duchess daggers, Musketeer evo ammo); one-time
                                         uses made and all (Goblin Drill evo relocations); a
                                         build-up bar in 1/1000 (Royal Chef cooking)
     ... ab_check ab_cost                for a unit with an ability: the game's own check of its
                                         button (0 = it may be pressed now, else the refusal: on
                                         cooldown, no charges left...; 9999 while a press is on its
                                         way) and the ability's elixir cost. An older backend
                                         stops early (the rest read as -1)
  V id hash:value ...                    the unit's named variables (the game's per-unit
                                         variables, e.g. evolution attack counters), keyed by the
                                         Java hash of the name, top bit cleared; rl/env.py knows which matter
  O id team name x y hp max_hp state _ tags _ target   tags: the unit's game tags as one hex
                                         word, bit i = row i of the game's tag table
                                         (rl/effects.json "tags")
  S id flags shield shield_max | buff:ms (with zones) a unit's game tags (c charging, i inactive,
                                         a activating, s shield, m no move, k no attack), shield
                                         HP and buffs with their time left
  Z team slot HEX                        (with zones) bit r*18+c: a drop on the tile at row r,
                                         column c of the player's own view stays where it was aimed
                                         ('-': no card)
Each play prints "# cmd validate V ..." (0: taken; otherwise refused, e.g. a tile nothing can go
on) and then "# play TEAM CARD -> slot S". "# over T" marks the end of the battle.
"""
from __future__ import annotations

import copy
import json
import os
import select
import shlex
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

LOCAL_CFG = Path(__file__).resolve().parent / "backend_local.json"
MIRROR = "Mirror"          # plays as a copy of its player's last card (one level up, one elixir more)
ARENA_W, ARENA_H = 18000, 32000
TOWER_ROW = "King_PrincessTowers"      # the default tower troop's row (the Tower Princess)
TOWER_PLAIN = "PrincessTower"          # ... and the name its princess towers carry
TOWER_IDS = 6          # the first six character objects are the crown towers (king, princess, princess)


_ZONE_CACHE: dict = {}


def _zone_grid(hexbits: str):
    """A "Z" line's tiles: bit r*18+c, little-endian within each byte -> (32, 18) bool array."""
    g = _ZONE_CACHE.get(hexbits)
    if g is None:
        import numpy as np
        g = np.unpackbits(np.frombuffer(bytes.fromhex(hexbits), np.uint8), bitorder="little")[:32 * 18]
        g = g.reshape(32, 18).astype(bool)
        g.setflags(write=False)
        if len(_ZONE_CACHE) > 4096:
            _ZONE_CACHE.clear()
        _ZONE_CACHE[hexbits] = g
    return g


def backend_cmd() -> list[str]:
    env = os.environ.get("ROYALE_BATTLE_CMD")
    if env:
        return shlex.split(env, posix=os.name != "nt")
    if LOCAL_CFG.exists():
        return list(json.loads(LOCAL_CFG.read_text(encoding="utf-8"))["cmd"])
    raise RuntimeError("no battle backend configured: set ROYALE_BATTLE_CMD or write rl/backend_local.json")


def backend_tcp() -> dict | None:
    """The engine host's TCP setting, rl/backend_local.json "tcp": {"start": [...], "port": N} - "start"
    makes sure the host runs and prints "TAG ADDRESS" (tools/parity/host crconnect BINARY --tcp N);
    battles then connect straight to ADDRESS:N, no launcher process per battle. None: start a
    process per battle ("cmd"). ROYALE_BATTLE_CMD set, or ROYALE_BATTLE_TCP=0, turns it off."""
    if os.environ.get("ROYALE_BATTLE_CMD") or os.environ.get("ROYALE_BATTLE_TCP") == "0":
        return None
    if LOCAL_CFG.exists():
        return json.loads(LOCAL_CFG.read_text(encoding="utf-8")).get("tcp")
    return None


_TCP_HOST: tuple[str, str, int] | None = None     # (tag, address, port) of the running engine host


def _tcp_open(cfg: dict) -> "_SockProc":
    """A battle engine on a new connection to the engine host (started first if it isn't running)."""
    global _TCP_HOST
    for attempt in range(3):
        if _TCP_HOST is None or attempt > 0:
            # (stdin off the console: wsl.exe puts the console it reads into raw input while it runs, and
            # with many workers starting at once one put back another's raw mode - Ctrl-C then reached
            # nobody in the training window, 2026-12-04)
            r = subprocess.run(cfg["start"], capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
            p = r.stdout.split()
            if r.returncode != 0 or len(p) < 2:
                if attempt == 2:
                    raise RuntimeError(f"engine host didn't start ({r.returncode}): {r.stderr.strip()[-300:]}")
                continue
            _TCP_HOST = (p[0], p[1], int(cfg["port"]))
        tag, addr, port = _TCP_HOST
        try:
            s = socket.create_connection((addr, port), timeout=20)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            proc = _SockProc(s)
            hello = proc._r.readline().split()
            if hello[:3] == ["#", "zyg", tag]:
                s.settimeout(None)
                return proc
            proc.kill()                     # (another host on the port: start ours again)
        except OSError:
            pass
    raise RuntimeError(f"engine host on {_TCP_HOST} doesn't answer")


class _SockLines:
    """An engine connection's output lines; a broken connection reads as the end (like a pipe)."""

    def __init__(self, proc: "_SockProc"):
        self.proc = proc

    def __iter__(self):
        r = self.proc._r
        while True:
            try:
                line = r.readline()
            except (OSError, ValueError):
                line = ""
            if not line:
                self.proc._gone()
                return
            yield line

    def readline(self):
        try:
            line = self.proc._r.readline()
        except (OSError, ValueError):
            line = ""
        if not line:
            self.proc._gone()
        return line


class _SockProc:
    """An engine copy playing on a TCP connection to the engine host, in the shape of the
    subprocess.Popen this file otherwise uses: stdin, stdout, poll, kill, wait. The copy ends when
    the connection closes, from either side."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.returncode = None
        self.stdin = sock.makefile("w", encoding="utf-8", newline="\n")
        self._r = sock.makefile("r", encoding="utf-8", newline="\n")
        self.stdout = _SockLines(self)

    def _gone(self):
        if self.returncode is None:
            self.returncode = 0

    def poll(self):
        if self.returncode is None:
            try:
                ready, _, _ = select.select([self.sock], [], [], 0)
                if ready and not self.sock.recv(1, socket.MSG_PEEK):
                    self.returncode = 0
            except (OSError, ValueError):
                self.returncode = -1
        return self.returncode

    def _close(self):
        for f in (self.stdin, self._r):
            try:
                f.close()
            except Exception:
                pass
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def kill(self):
        if self.returncode is None:
            self.returncode = -9
        self._close()

    def wait(self, timeout=None):
        if self.returncode is None:
            self.sock.settimeout(timeout)
            try:
                while self.sock.recv(65536):
                    pass
                self.returncode = 0
            except socket.timeout:
                raise subprocess.TimeoutExpired("engine", timeout)
            except OSError:
                self.returncode = 0
        self._close()
        return self.returncode


# an F line's fields when the backend doesn't print them: id air building clock load spawn enchant
# enchant_n incoming incoming_ms
F_REST = [0, 0, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1]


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
    spawn: int = -1           # ms until its next spawn / elixir, -1 when it makes neither
    enchant: int = -1         # a Rune Giant's enchantment: attacks counted so far (-1: not enchanted);
    enchant_n: int = -1       # the attack made with the count at enchant_n - 1 gets the extra damage
    incoming: int = 0         # damage already on its way to it from homing shots (the game's own
    incoming_ms: int = 0      # count, by which shooters skip a target about to die), and ms until it lands
    idle: int = -1            # a buff for when it isn't attacking (Royal Ghost's invisibility): ms until it
    idle_full: int = -1       # comes on (0 = on; counts down once it stops attacking) and the full time; -1 none
    charge: int = -1          # how far a charging unit has run toward its charge, 0..10000 (charging); -1 none
    level: int = -1           # its level as the game's index (10 = level 11; character +0x120's low byte,
                              # what SetCharacterLevel changes: Mirror +1, the Royal Chef's pancakes,
                              # the evo Electro Giant's de-level); -1 unknown
    timers: tuple = ()        # the R line's 21 numbers (rep ... ab_cost), () without one
    variables: tuple = ()     # the V line's (hash, value) pairs, () without one
    dx: float = 0.0           # movement per tick since the previous state
    dy: float = 0.0
    # (with zones on) the game's tags: c charging, i inactive (a king asleep), a activating,
    # s has a shield, m no move, k no attack; the shield's HP; buffs as (name, ms left)
    flags: str = ""
    shield: int = 0
    shield_max: int = 0
    buffs: tuple = ()
    # every game tag the unit carries, as the game's own word (bit i: rl/effects.json "tags"[i] -
    # CHARGING, DASHING, INACTIVE, UNTARGETABLE, ...); 0 from a backend that doesn't say
    tags: int = 0


@dataclass
class Player:
    elixir: float = 0.0
    hand: list[str] = field(default_factory=list)
    cost: list[int] = field(default_factory=list)
    idx: list[int] = field(default_factory=list)
    queue: list[int] = field(default_factory=list)
    # whole elixir the game lets this player spend now (the play command's check: the bar, less
    # plays on their way and what recent plays hold back); None from a backend that doesn't say
    spend: int | None = None
    # each hand card's level as the card's own index (it counts within its rarity: a common's 10
    # is a rare's 8 - both level 11; rl.env.unified_level); [] from a backend that doesn't say
    levels: list[int] = field(default_factory=list)


# seconds this process has spent on its battle programs (measured only; the trainer logs where a
# worker's time goes): "engine" waiting for a program's first line of output after a command (the
# battle running), "parse" reading the rest and turning it into the battle's state here
TIMES = {"engine": 0.0, "parse": 0.0}
_ATTACH_POOL = None                 # (EngineBattle.fork_many's threads, made on first use)


# The evolved Goblin Drill (2026-12-24, user: once it is up beside a crown tower, where it comes up next follows from how it works).
# The game's own rule (ActionGoblinDrillEvoRelocate): 20 spots in a ring round the enemy tower it stands beside, half-tile cells from
# the tower's; at 66% and at 33% health it goes 5 spots on (a quarter turn), the way whose next spot is further from the enemy king;
# beside no tower it comes up where it was. Checked on 176 resurfacings of human games: watch/drill_rule.py
DRILL = "GoblinDrill_EV1"
DRILL_RING = ((-5, 5), (-5, 3), (-5, 1), (-5, -1), (-5, -3), (-5, -5), (-3, -5), (-1, -5), (1, -5), (3, -5), (5, -5), (5, -3), (5, -1),
              (5, 1), (5, 3), (5, 5), (3, 5), (1, 5), (-1, 5), (-3, 5))


def drill_path(x: int, y: int, towers, king) -> tuple:
    """((x, y), (x, y)): where an evolved Drill first up at (x, y) comes up at 66% and at 33% health. towers: the (x, y) of the enemy
    towers standing, king: the enemy king's."""
    cx, cy = x // 500, y // 500
    for tx, ty in towers:
        tx, ty = tx // 500, ty // 500
        if (cx - tx, cy - ty) in DRILL_RING:
            i = DRILL_RING.index((cx - tx, cy - ty))
            at = lambda j: (tx + DRILL_RING[j % 20][0], ty + DRILL_RING[j % 20][1])                               # noqa: E731
            far = lambda p: (p[0] - king[0] // 500) ** 2 + (p[1] - king[1] // 500) ** 2                           # noqa: E731
            step = -5 if far(at(i + 5)) < far(at(i - 5)) else 5
            return tuple((500 * a, 500 * b) for a, b in (at(i + step), at(i + 2 * step)))
    return (x, y), (x, y)


def drill_moves(timers) -> int:
    """How many of its two moves an evolved Drill has finished (the game's count: 1 up, 2 going under, 3 up again, 4, 5)."""
    return max(0, (timers[16] if len(timers) > 16 else -1) - 1) // 2


class EngineBattle:
    """One battle in one backend process. decks are 8 card names each, in cycle order."""

    # a backend process plays this many battles (one after another, "reset" between them) before
    # it is replaced: starting one takes seconds, longer than playing a battle
    BATTLES_PER_PROCESS = 50

    def __init__(self, deck0: list[str], deck1: list[str], seed: int = 1, level: int | None = None,
                 cmd: list[str] | None = None, max_ticks: int = 12000, reuse: "EngineBattle | None" = None,
                 zones: tuple[str, ...] | None = None, evo: bool = False,
                 towers: tuple[str | None, str | None] | None = None,
                 levels: tuple[list[int] | None, list[int] | None] | None = None,
                 forms: tuple[dict | None, dict | None] | None = None):
        """reuse: a finished (or abandoned) battle whose backend process plays this one.
        zones: ask the backend where each hand card may be played (the game's own drop check),
        after every step: self.zones[team][slot]. The names are the cards dropped on a tile's
        corner (2x2 buildings) rather than its centre.
        towers: each team's tower troop, as the battle program's row name (rl.decks.TOWER_TROOPS);
        None = the Tower Princess. The princess towers then carry that troop's name (Cannoneer,
        DaggerDuchess, ChefTower) and its numbers.
        levels: each team's card levels, in deck order, as each card's own level index (within its
        rarity: rl.env.card_index); None = the battle program's default (level 11 for all).
        forms: each team's special slots, {card: "e" (evolution slot) or "h" (hero slot)}; the
        battle program builds those cards in that form (a deck token "Name#e" / "Name#h"). A
        champion needs no mark. Needs a battle program that reads the marks (scen.c, 2026-12-18)."""
        self.decks = (list(deck0), list(deck1))
        self.forms = tuple(dict(f or {}) for f in (forms or (None, None)))
        for t, f in enumerate(self.forms):
            bad = {c: m for c, m in f.items() if m not in ("e", "h") or c not in self.decks[t]}
            if bad:
                raise ValueError(f"team {t}: form marks {bad} are not 'e' / 'h' on a card of its deck")
        self.max_ticks = max_ticks
        broken = reuse is not None and reuse.crashed
        proc = reuse.detach() if reuse is not None else None
        if proc is not None and (broken or proc.poll() is not None
                                 or getattr(proc, "battles", 0) >= self.BATTLES_PER_PROCESS):
            if broken and proc.poll() is None:
                proc.kill()                 # a battle that broke: don't trust its process with another
            _end(proc)
            proc = None
        if proc is None:
            tcp = None if cmd else backend_tcp()
            if tcp:
                proc = _tcp_open(tcp)
            else:
                proc = subprocess.Popen(cmd or backend_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1)
            proc.battles = 0
            proc.tower_named = False            # a tower troop was named in this process (it stays set there)
        reset = proc.battles > 0
        proc.battles += 1
        self.proc = proc
        self.tick = 0
        self.over = False
        self.crashed = False                  # the backend died mid-battle: over, but with no result
        self.players = [Player(), Player()]
        self.units: list[Unit] = []
        self.bombs: list[Unit] = []           # death bombs on their fuse (no HP): the AI's inputs only
        # projectiles (kind 4) and area effects (kind 3): (id, kind, team, name, x, y, dx, dy, target),
        # dx / dy = movement per tick since the previous state, target = (x, y) where a spell flying
        # from the king tower lands (None otherwise)
        self.effects: list[tuple] = []
        self.towers: list[Unit] = []
        self.base_level = [-1, -1]
        # each deck card's level index as the battle built it (the D line; the card's own index,
        # in deck order), each played card's (aligned with self.played) and each unit's level when
        # it was first seen (a change after that: the Royal Chef's pancakes, the evo Electro Giant)
        self.deck_lvls: list[list[int]] = [[], []]
        self.played_lvls: list[list[int]] = [[], []]
        self.level_first: dict[int, int] = {}
        self.tower_max: list[int] = []
        self.plays: list[tuple] = []          # (tick, team, card, slot or -1) as the backend reported
        self.refused: list[tuple] = []        # (tick, team, card, code): plays the backend refused at once
        # plays sent but not landed yet: the hand keeps the card and the elixir isn't spent until
        # the play goes through, so a pending slot and its cost count as used already
        self.pending: list[list[tuple]] = [[], []]     # (slot, card, cost, until tick)
        # plays the backend took: their cost is held back from the elixir a player can spend until
        # the card lands (HOLD_TICKS at most), when the bar drops instead
        self.holds: list[list[tuple]] = [[], []]       # (tick sent, cost, slot)
        self.unread: list[list[int]] = [[], []]        # costs of plays sent since the last state read
        # where each play was sent: a spell flying from the king lands there (its target)
        self.sent: list[list[tuple]] = [[], []]        # (tick, card, x, y)
        # each card's first play sent, per team: card -> (tick, x, y) (an evo slot's diamond: rl.env)
        self.first_sent: list[dict] = [{}, {}]
        self.fx_target: dict[int, tuple[int, int]] = {}
        # shots in flight, by id (the K line): (x, y) where it is going and whether it follows its
        # target; a shot that doesn't (a Mortar's shell, a Bowler's rock) lands where it was aimed
        self.shot_to: dict[int, tuple[int, int, bool]] = {}
        # evolutions on (the battle program's switch: every card of both decks that has one): the
        # cards seen in a hand with theirs on, as the program says (the P line's "evo"). Where a
        # card is in its cycle - its plays since its last evolved one - follows from self.played
        self.evo_on = bool(evo)
        self.evo_cards: set[str] = set()
        # each team's cards in an evolution slot (forms "e"), on top of evo_cards (the global switch)
        self.evo_slot: tuple[set, set] = tuple({c for c, m in f.items() if m == "e"} for f in self.forms)
        self.hero_slot: tuple[set, set] = tuple({c for c, m in f.items() if m == "h"} for f in self.forms)
        # a mirrored Miner / Goblin Drill shows where it will come up (its effect does in the game):
        # unit id underground -> (x, y)
        self.dig_target: dict[int, tuple[int, int]] = {}
        # each evolved Goblin Drill's next two spots (drill_path), by unit id, from when it first came up; where each side last sent one
        self.drill_next: dict[int, tuple] = {}
        self.drill_sent: list = [None, None]
        # area effect / projectile id -> the tick it was first seen (how long an area has been down)
        self.fx_born: dict[int, int] = {}
        # what runs out by itself, from the game's own countdowns: object -> (ms left, ms in all; -1 = not told).
        # A spell area's life, a unit's deploying. (Until 2026-12-24 both were timed from our first look, so what
        # began during a wait read too new.)
        self.time_left: dict[int, tuple] = {}
        # unit id -> the tick it was first seen deploying (state 4), while it still is
        self.deploy_from: dict[int, int] = {}
        # cards that left each hand (were played), as both players see it: (tick, card, cost)
        self.played: list[list[tuple]] = [[], []]
        # ability presses sent, per team: (tick, unit name, cost) - for the replays only (the game takes
        # the cost ABILITY_TICKS later; its own spend figure counts it at once)
        self.abilities: list[list[tuple]] = [[], []]
        # where each hand card may be dropped, by the game's own check (with zones=...): per team
        # and slot a (32, 18) bool array in the player's own view (row 0 = its back row), or None
        self.zones: list[list] | None = [[None] * 4, [None] * 4] if zones is not None else None
        lines = (["reset"] if reset else []) + [f"seed {int(seed)}", "elixir 0", f"evo {int(bool(evo))}"]
        if zones is not None:
            lines.append("zones 1 " + (",".join(c.replace(" ", "+") for c in zones) or "-"))
        if level is not None:
            lines.append(f"level {int(level)}")
        # the program keeps a named tower troop for its later battles, so once one was named in
        # this process both are named every time (the Tower Princess by its own row)
        self.tower_rows = tuple(towers) if towers is not None else (None, None)
        if any(self.tower_rows) or getattr(proc, "tower_named", False):
            proc.tower_named = True
            lines += [f"tower{t} {self.tower_rows[t] or TOWER_ROW}" for t in (0, 1)]
        for t in (0, 1):
            lv = (levels or (None, None))[t]
            fm = self.forms[t]
            lines.append(f"deck{t} " + ",".join(c.replace(" ", "+") + (f"#{fm[c]}" if c in fm else "")
                                                + (f"@{int(lv[i])}" if lv and lv[i] is not None and lv[i] >= 0 else "")
                                                for i, c in enumerate(self.decks[t])))
        lines.append("run 0")
        self._send(lines)
        self._read()
        self.tower_max = [u.max_hp for u in self.towers]

    # ------------------------------------------------------------------ protocol
    def _send(self, lines):
        try:
            self.proc.stdin.write("".join(ln + "\n" for ln in lines))
            self.proc.stdin.flush()
        except (OSError, ValueError):       # the backend process is gone
            self.over = self.crashed = True

    def _read(self, lines=None, tape=None):
        """Read the backend's answer into the battle. lines: read these instead (an answer read
        before); tape: a list that gets every line read (advance_until_event's pieces)."""
        t0 = time.perf_counter()
        self._first = None                      # when the answer's first line came (TIMES)
        try:
            self._read_state(lines, tape)
        finally:
            t2 = time.perf_counter()
            t1 = self._first if self._first is not None else t2
            TIMES["engine"] += t1 - t0
            TIMES["parse"] += t2 - t1

    def _player_line(self, p: list[str]):
        """A "P" line (split): a player's elixir, hand, deck indices, queue, costs and levels."""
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
        pl.spend = int(p[p.index("spend") + 1]) if "spend" in p else None
        if "evo" in p[e:]:                   # hand cards with their evolution on (see evo_cards)
            v = p.index("evo", e)
            self.evo_cards.update(c for c, on in zip(pl.hand, p[v + 1:v + 5]) if on == "1")
        if "lv" in p[e:]:
            v = p.index("lv", e)
            pl.levels = [int(x) for x in p[v + 1:v + 5]]

    def _read_state(self, lines=None, tape=None):
        self.unread = [[], []]                  # the run being read took the plays sent before it
        units, flags, validate, effects, status, timers, variables, shots = [], {}, None, [], {}, {}, {}, {}
        time_left, was = {}, {}
        before, t_before = {u.id: (u.x, u.y) for u in self.units}, self.tick
        fx_before = {e[0]: (e[4], e[5]) for e in self.effects}
        hands = [(list(pl.hand), list(pl.cost), list(pl.levels)) for pl in self.players]
        for raw in (self.proc.stdout if lines is None else lines):
            if tape is not None:
                tape.append(raw)
            if self._first is None:
                self._first = time.perf_counter()
            p = raw.split()
            if not p:
                continue
            if p[0] == "#":
                if len(p) >= 4 and p[1] == "cmd" and p[2] == "validate":
                    validate = int(p[3])          # the backend's check of the play that follows
                    continue
                if len(p) >= 3 and p[1] == "ready":
                    self.tick = int(p[2])
                    break
                if len(p) >= 3 and p[1] == "over":
                    self.over = True
                    break
                if len(p) >= 6 and p[1] == "play":
                    team, slot = int(p[2]), int(p[-1])
                    self.plays.append((self.tick, team, p[3], slot))
                    if validate not in (None, 0):
                        # refused on the spot (e.g. a tile nothing can be placed on): the card
                        # stays in hand and its elixir is free again now, not when it expires
                        self.refused.append((self.tick, team, p[3].replace("+", " "), validate))
                        self.pending[team] = [q for q in self.pending[team] if q[0] != slot]
                        self.holds[team] = [h for h in self.holds[team] if not (h[2] == slot and h[0] >= self.tick - 1)]
                    validate = None
                continue
            if p[0] == "D":                     # each deck card's level index, in deck order
                self.deck_lvls[int(p[1])] = [int(v) for v in p[2:10]]
                continue
            if p[0] == "P":
                self._player_line(p)
            elif p[0] == "S":
                # S id flags shield shield_max | buff:ms ...
                k = p.index("|") if "|" in p else len(p)
                buffs = tuple((w.rsplit(":", 1)[0], int(w.rsplit(":", 1)[1])) for w in p[k + 1:] if ":" in w)
                status[int(p[1])] = (p[2].strip("-"), int(p[3]), int(p[4]), buffs)
            elif p[0] == "Z":
                if getattr(self, "zones", None) is not None:
                    t, s = int(p[1]), int(p[2])
                    self.zones[t][s] = None if p[3] == "-" else _zone_grid(p[3])
            elif p[0] == "F":
                f = [int(v) for v in p[1:]]
                f += F_REST[len(f):]                 # (an older backend prints fewer fields)
                flags[f[0]] = (f[1] != 0, f[2] != 0, *f[3:13])
            elif p[0] == "R":
                r = [int(v) for v in p[1:23]]
                r += [-1] * (22 - len(r))            # (an older backend prints fewer)
                timers[r[0]] = tuple(r[1:])
            elif p[0] == "B":                    # where a shot (or a unit told of for the first time) was a tick ago
                was[int(p[1])] = (int(p[2]), int(p[3]))
            elif p[0] == "E":
                time_left[int(p[1])] = (int(p[2]), int(p[3]))
            elif p[0] == "K":
                shots[int(p[1])] = (int(p[2]), int(p[3]), p[4] != "0")
            elif p[0] == "V":
                variables[int(p[1])] = tuple(tuple(int(v) for v in kv.split(":")) for kv in p[2:])
            elif p[0] == "O":
                oid = int(p[1])
                kind = oid // 1000000
                if kind != 5:         # projectiles (4) and area effects (3): for the viewer only
                    if kind in (3, 4):
                        effects.append((oid, kind, int(p[2]), " ".join(p[3:len(p) - 9]),
                                        int(p[len(p) - 9]), int(p[len(p) - 8])))
                    continue
                # (name may contain spaces: id team name... x y hp max_hp and 6 more fields)
                name = " ".join(p[3:len(p) - 9])
                x, y, hp, mhp = (int(v) for v in p[len(p) - 9:len(p) - 5])
                air, bld, clk, ld, spn, ench, ench_n, inc, inc_ms, idl, idl_full, chg = flags.get(oid, (False, False, *F_REST[3:]))
                st = status.get(oid, ("", 0, 0, ()))
                try:                    # (the tag word, hex; 63 bits kept)
                    tags = int(p[len(p) - 3], 16) & 0x7fffffffffffffff
                except ValueError:
                    tags = 0
                units.append(Unit(oid, int(p[2]), name, x, y, hp, mhp, air, bld, state=int(p[len(p) - 5]),
                                  level=int(p[len(p) - 4]) & 0xff,
                                  target=int(p[-1]), clock=clk, load=ld, spawn=spn, enchant=ench,
                                  enchant_n=ench_n, incoming=inc, incoming_ms=inc_ms, idle=idl, idle_full=idl_full,
                                  charge=chg, flags=st[0], shield=st[1],
                                  shield_max=st[2], buffs=st[3], tags=tags, timers=timers.get(oid, ()),
                                  variables=variables.get(oid, ())))
        else:
            # the output ended without "# ready" / "# over": the backend process died. The battle
            # stops here without a result (crashed), it must not count as won or lost.
            self.over = self.crashed = True
        for t, (hand, cost, lvls) in enumerate(hands):
            new = self.players[t].hand
            for s, card in enumerate(hand[:4]):
                if card not in ("-", "") and s < len(new) and new[s] != card:
                    sent_cost = next((q[2] for q in self.pending[t] if q[0] == s and q[1] == card), None)
                    self.played[t].append((self.tick, card, sent_cost if sent_cost is not None else
                                           (cost[s] if s < len(cost) else 0)))
                    self.played_lvls[t].append(lvls[s] if s < len(lvls) else -1)
        if units:
            dt_fx = max(1, self.tick - t_before)
            self.time_left = time_left
            # a spell that just left the king tower: its target is where that card was sent
            for e in effects:
                if e[1] == 4 and e[3].endswith("Spell") and e[0] not in self.fx_target:
                    sent = [s for s in self.sent[e[2]] if e[3].startswith(s[1])]
                    if sent:
                        self.fx_target[e[0]] = (sent[-1][2], sent[-1][3])
            for u in units:
                if u.state == 6 and u.id not in self.dig_target and u.id not in before:
                    sent = [e for e in self.sent[u.team] if len(e) > 4 and e[4] and u.name.startswith(e[1])]
                    if sent:
                        self.dig_target[u.id] = (sent[-1][2], sent[-1][3])
                # Mighty Miner digging with his ability: he always comes up at the same spot on the other side of the arena
                # (measured from 13 spots, 2026-12-29: exact, a building there or not)
                elif u.state == 7 and u.id not in self.dig_target and u.id in before:
                    self.dig_target[u.id] = (ARENA_W - before[u.id][0], before[u.id][1])
            digging = {u.id for u in units if u.state in (6, 7)}          # (up again: his next dig goes elsewhere)
            self.dig_target = {i: t for i, t in self.dig_target.items() if i in digging}
            alive_fx = {e[0] for e in effects}
            self.fx_born = {i: self.fx_born.get(i, self.tick) for i in alive_fx}
            self.fx_target = {i: t for i, t in self.fx_target.items() if i in alive_fx}
            # (a shot's movement: its last step, the same however long ago we last looked)
            self.effects = [e + (float(e[4] - was[e[0]][0]), float(e[5] - was[e[0]][1])) if e[0] in was else
                            e + ((e[4] - fx_before[e[0]][0]) / dt_fx, (e[5] - fx_before[e[0]][1]) / dt_fx)
                            if e[0] in fx_before else e + (0.0, 0.0) for e in effects]
            self.effects = [e + (self.fx_target.get(e[0]),) for e in self.effects]
            self.shot_to = shots
            units.sort(key=lambda u: u.id)
            for u in units:
                if u.level >= 0:
                    self.level_first.setdefault(u.id, u.level)
            if not self.towers:
                self.towers = units[:TOWER_IDS]
                # each side's standard level: its King Tower's (every card comes at it; a unit
                # above or below it was levelled up or down in the battle)
                self.base_level = [self.towers[3 * t].level if len(self.towers) > 3 * t else -1 for t in (0, 1)]
            alive = {u.id: u for u in units}
            for u in units:
                if u.name == DRILL and u.id not in self.drill_next:
                    self._new_drill(u, alive)
            for tw in self.towers:
                tw.tower = True
                if tw.id in alive:
                    tw.hp = alive[tw.id].hp
                else:
                    tw.hp = 0
            self.units = [u for u in units if u.hp > 0]
            # units with no HP at all (-1; dead ones are 0): death bombs (Balloon, Giant Skeleton, Bomb
            # Tower) while their fuse runs - deploying (state 4) for the fuse's length. Kept apart so
            # only the AI's inputs see them (rl/env.py Encoder), with their fuse as a deploy timer;
            # the bot, wake-ups and measures go on reading `units` alone
            self.bombs = [u for u in units if u.hp < 0 and u.id not in {tw.id for tw in self.towers}]
            dt = max(1, self.tick - t_before)
            for u in self.units:
                if u.id in before:
                    u.dx, u.dy = (u.x - before[u.id][0]) / dt, (u.y - before[u.id][1]) / dt
                elif u.id in was:
                    u.dx, u.dy = float(u.x - was[u.id][0]), float(u.y - was[u.id][1])
            tower_ids = {tw.id for tw in self.towers}
            for u in self.units:
                u.tower = u.id in tower_ids
            self.deploy_from = {u.id: self.deploy_from.get(u.id, self.tick) for u in self.units + self.bombs if u.state == 4}
        if self.tick >= self.max_ticks:
            self.over = True

    # ------------------------------------------------------------------ actions
    PENDING_TICKS = 25
    ABILITY_TICKS = 21         # a press's cost leaves the bar this many ticks after it (measured 2026-12-13)
    # a play's cost is held back until it lands, as in the real game. (Until 2026-12-22 it stayed held
    # ~61 ticks, on top of the bar dropping: the battle program asked the game's check twice, and each
    # yes held the cost back. Human replays showed it: tests ElixirHold, watch/replay_check.py)
    HOLD_TICKS = PENDING_TICKS
    FIRST_PLAY_TICK = 90       # plays sent before this tick are dropped by the battle

    def _prune(self, team):
        pl = self.players[team]
        # a play stays pending (its elixir spent) until it lands: the hand then shows the next
        # card in its slot. Right after the play the slot shows '-' while the elixir bar hasn't
        # dropped yet, and the backend refuses plays that the in-flight one leaves unaffordable.
        self.pending[team] = [p for p in self.pending[team]
                              if self.tick < p[3] and p[0] < len(pl.hand) and pl.hand[p[0]] in (p[1], "-", "")]

    def mirrored(self, team: int) -> str | None:
        """The card a Mirror played by `team` now would copy: its last card played (None before any)."""
        last = [c for _, c, _ in self.played[team] if c != MIRROR]
        return last[-1] if last else None

    def free_elixir(self, team: int) -> float:
        """Elixir the backend lets this player spend now. From the game itself when the backend
        reports it (Player.spend: the play command's own check), less plays sent since; otherwise
        the bar, minus plays on their way (the bar drops when they land)."""
        self._prune(team)
        self.holds[team] = [h for h in self.holds[team] if self.tick - h[0] < self.HOLD_TICKS]
        spend = self.players[team].spend
        if spend is not None:
            return spend - sum(self.unread[team])
        return self.players[team].elixir - sum(p[2] for p in self.pending[team])

    def hold_expiries(self, team: int) -> list[int]:
        """Ticks at which held-back elixir of `team` becomes spendable again (with the game's own
        figure the backend wakes a waiting player itself when a card becomes affordable)."""
        if self.players[team].spend is not None:
            return []
        return [h[0] + self.HOLD_TICKS for h in self.holds[team] if h[0] + self.HOLD_TICKS > self.tick]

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

    def _new_drill(self, u: Unit, alive: dict):
        """An evolved Drill seen for the first time: its next spots. Seen after a long wait it may have moved already (the game
        counts its moves): then its first spot is worked back from where it is, of two possible ones the one its card was sent to."""
        foe = [tw for tw in self.towers if tw.team != u.team]
        if not foe:
            return
        king, up = max(foe, key=lambda t: t.max_hp), [(t.x, t.y) for t in foe if t.id in alive and alive[t.id].hp > 0]
        path = lambda p: drill_path(*p, up, (king.x, king.y))                                                   # noqa: E731
        here, done = (u.x, u.y), drill_moves(u.timers)
        first = here
        if done:
            ring = [(500 * (tx // 500 + a), 500 * (ty // 500 + b)) for tx, ty in up for a, b in DRILL_RING]
            can = [p for p in ring if path(p)[min(done, 2) - 1] == here]
            to = self.drill_sent[u.team]
            if can:
                first = min(can, key=lambda p: abs(p[0] - to[0]) + abs(p[1] - to[1])) if to else can[0]
        self.drill_next[u.id] = path(first)

    def play(self, team: int, slot: int, x: int, y: int) -> bool:
        """Queue hand[slot] at (x, y) for the current tick; False when it can't be played now."""
        pl = self.players[team]
        if self.over or not self.slot_ready(team, slot):
            return False
        cost = pl.cost[slot] if slot < len(pl.cost) else 0
        self.pending[team].append((slot, pl.hand[slot], cost, self.tick + self.PENDING_TICKS))
        card = pl.hand[slot]
        real = self.mirrored(team) if card == MIRROR else card
        self.sent[team] = [e for e in self.sent[team] if self.tick - e[0] < 60] +             [(self.tick, real, min(max(int(x), 0), ARENA_W - 1), min(max(int(y), 0), ARENA_H - 1), card == MIRROR)]
        if real == "GoblinDrill":
            self.drill_sent[team] = self.sent[team][-1][2:4]
        self.first_sent[team].setdefault(card, self.sent[team][-1][:4])     # (a Mirror under its own name)
        self.holds[team].append((self.tick, cost, slot))
        self.unread[team].append(cost)
        x = min(max(int(x), 0), ARENA_W - 1)
        y = min(max(int(y), 0), ARENA_H - 1)
        self._send([f"at {self.tick} play {team} {pl.hand[slot].replace(' ', '+')} {x} {y}"])
        return True

    def ability_units(self, team: int) -> list:
        """team's units whose ability button the game would take now (its own check, no press on
        its way) and whose elixir cost is free to spend."""
        if self.over or self.tick < self.FIRST_PLAY_TICK:
            return []
        free = self.free_elixir(team)
        return [u for u in self.units if u.team == team and len(u.timers) >= 21
                and u.timers[19] == 0 and 0 <= u.timers[20] <= free]

    def use_ability(self, team: int, unit=None) -> bool:
        """Press the ability button of `unit` (one of ability_units), or of the first of them the
        game takes; False when none can be pressed now. The elixir goes as for a play."""
        ready = self.ability_units(team)
        if unit is not None:
            ready = [u for u in ready if u.id == unit.id]
        if not ready:
            return False
        u = ready[0]
        name = u.name if unit is not None else "-"
        self.unread[team].append(u.timers[20])
        self.abilities[team].append((self.tick, u.name, u.timers[20], u.x, u.y))   # (where its unit stood)
        self._send([f"at {self.tick} ability {team} {name.replace(' ', '+')} 0 0"])
        return True

    def advance(self, ticks: int):
        if self.over:
            return
        self._send([f"run {self.tick + max(1, int(ticks)) - 1}"])
        self._read()

    def advance_until_event(self, ticks: int, waiting: tuple[bool, bool], afford: tuple[float, float],
                            watch: list[int] = (), frames: tuple | None = None):
        """Run up to `ticks`, stopping after the first tick with an event for a waiting player
        (the backend checks every tick: see rl/env.py _woken for the list). afford[t]: the
        elixir at which one of t's cards becomes affordable (0 = none); negative: t is saving up
        to that much spendable elixir (whole elixir), and a card becoming affordable doesn't wake it.

        frames: (n, fn) - the engine runs at most n ticks at a time and fn() is called between
        those pieces, the battle as it stands then (the viewer's frames of the recorded battle).
        The battle then goes back to where the run began and reads the pieces as one run: what is
        measured per run (speeds, cards that left a hand, deploy timers...) comes out as without."""
        if self.over:
            return
        w = [int(bool(x)) for x in waiting]
        e = [int(round(x * 10000)) if x > 0 else int(round(x)) for x in afford]
        ids = "".join(f" {int(i)}" for i in list(watch)[:256])      # also stop when one of these arrives
        wake = f"wake {w[0]} {w[1]} {e[0]} {e[1]}{ids}"
        ticks = max(1, int(ticks))
        if not frames or ticks <= frames[0]:
            self._send([wake, f"run {self.tick + ticks - 1}"])
            self._read()
            return
        n, fn = frames
        keep = copy.deepcopy({k: v for k, v in vars(self).items() if k != "proc"})
        end, pieces = self.tick + ticks, []
        while True:
            goal = min(end, self.tick + n)
            pieces.append([])
            # (nozones: the drop zones are worked out once, where the run ends, as in one run: the
            # backend's zone cache would remember more moments otherwise)
            self._send([wake, "nozones", f"run {goal - 1}"])
            self._read(tape=pieces[-1])
            ended = self.crashed or any(raw.startswith("# over") for raw in pieces[-1])
            # over, woken (the backend's "# woke": a stop on the piece's last tick looks done
            # otherwise), or the whole run done
            if ended or goal >= end or self.tick != goal or any(raw.startswith("# woke") for raw in pieces[-1]):
                break
            fn()
        if ended:
            last = pieces.pop()             # (no state comes with the end, as in one run)
        else:
            last = []                       # the state where it ended, with the drop zones: a run of no ticks
            self._send([f"run {self.tick - 1}"])
            self._read(tape=last)
        # as one run: the events of the pieces (plays, refusals, deck levels...), then the state
        events = [raw for piece in pieces for raw in piece
                  if raw[:1] in ("D", "Z") or (raw[:1] == "#" and raw.split()[1:2] not in (["ready"], ["over"]))]
        vars(self).update(keep)
        self._read(lines=events + last)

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

    def fork(self, seed: int = 0, hide: int = -1) -> "EngineBattle":
        """A copy of this battle as it stands, on an engine of its own (the engine host's "fork":
        tools/parity/host scen.c); both go on separately and this one is unchanged. seed: the copy's
        random numbers start again from it (0: the same as this battle's). hide: in the copy, this
        team's card plays not landed yet were never sent (-1: none) - the card stays in its hand
        and its elixir unspent, as the other side knows it. Needs the TCP engine host
        (rl/backend_local.json "tcp")."""
        port = self.fork_port(seed, hide)
        return self.state_copy().attach(port, hide)

    def fork_port(self, seed: int = 0, hide: int = -1) -> int:
        """fork's first half: the engine makes the copy and says the port it waits on (for one
        connection, 30 s: attach). For a copy picked up by another process (rl/teach.py)."""
        return self.fork_ports([(seed, hide)])[0]

    def fork_ports(self, specs) -> list[int]:
        """fork_port for many copies, asked for in one message: [(seed, hide), ...] -> their ports,
        in order. The host makes them one after another, each as fork_port's (a copy drops what the
        connection sent after its own "fork": scen.c)."""
        specs = list(specs)
        # (the host's address: known to a process that connected to it, else carried by a copy: attach)
        addr = _TCP_HOST[1] if _TCP_HOST is not None else getattr(self, "copy_addr", None)
        if addr is None or not isinstance(self.proc, _SockProc):
            raise RuntimeError("a battle copy needs the TCP engine host")
        self._send([f"fork {int(s)} {int(h)}" for s, h in specs])
        ports = []
        # (a host built without "fork" never answers: give up after 30 s instead of hanging; the
        # battle's connection can't be trusted after that)
        self.proc.sock.settimeout(30)
        try:
            while len(ports) < len(specs):
                line = self.proc._r.readline()
                if not line:
                    self.over = self.crashed = True
                    raise RuntimeError("the battle's engine ended while making a copy")
                if line.startswith("# fork"):
                    ports.append(int(line.split()[2]))
        except OSError as e:
            self.over = self.crashed = True
            raise RuntimeError("the engine host made no copy in 30 s: is it built with \"fork\"?") from e
        finally:
            if not self.crashed:
                self.proc.sock.settimeout(None)
        if any(p < 0 for p in ports):
            raise RuntimeError("the engine made no copy")      # (the copies made end alone in 30 s)
        self.proc_tower_named = getattr(self.proc, "tower_named", False)    # (for attach)
        self.copy_addr = addr                  # (for attach: another process may not have met the host yet)
        return ports

    def fork_many(self, specs) -> list["EngineBattle"]:
        """fork for many copies at once: [(seed, hide), ...] -> their battles, in order, each as fork
        makes it. The host is asked for all in one message and the copies are connected to at the
        same time, instead of one round trip after another (2026-12-15: a tile search's 40 copies
        made one by one took 30% of its time). RuntimeError if any copy fails (none is kept)."""
        specs = list(specs)
        ports = self.fork_ports(specs)
        return attach_many([self.state_copy() for _ in ports], ports, [h for _, h in specs])

    def state_copy(self) -> "EngineBattle":
        """This battle's state with no engine behind it (attach gives it one)."""
        new = EngineBattle.__new__(EngineBattle)
        new.__dict__.update(copy.deepcopy({k: v for k, v in vars(self).items() if k != "proc"}))
        new.proc = None
        return new

    def attach(self, port: int, hide: int = -1) -> "EngineBattle":
        """fork's second half, on a state copy made when the copy was (state_copy, or one sent to
        another process): connect to the copy's engine at `port` -> self."""
        s = socket.create_connection((self.copy_addr, port), timeout=20)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        proc = _SockProc(s)
        hello = proc._r.readline().split()
        if hello[:2] != ["#", "copy"] or int(hello[2]) != self.tick:
            proc.kill()
            raise RuntimeError(f"the copy said {hello}")
        s.settimeout(None)
        proc.battles = self.BATTLES_PER_PROCESS      # (never handed a battle of its own: closed after this one)
        proc.tower_named = getattr(self, "proc_tower_named", False)
        self.proc = proc
        self.dropped = int(hello[3])
        if hide in (0, 1):
            # its plays not landed: gone from the copy's engine, so gone here too (their costs, the
            # elixir held back for them, where they were sent)
            gone = {p[1] for p in self.pending[hide]}
            self.pending[hide], self.unread[hide] = [], []
            self.abilities[hide] = [a for a in self.abilities[hide] if self.tick - a[0] >= self.ABILITY_TICKS]
            self.holds[hide] = [h for h in self.holds[hide] if self.tick - h[0] >= self.PENDING_TICKS]
            self.sent[hide] = [e for e in self.sent[hide] if self.tick - e[0] >= self.PENDING_TICKS or e[1] not in gone]
        return self

    def recard(self, team: int, hand: list[int], queue: list[int], swaps: dict[int, str] | None = None):
        """For a battle copy (fork): set `team`'s hand (4 deck indices, slot order) and queue (the
        next 4, front first) - each deck index once - and put card swaps[i] at deck index i (the
        engine host's "cards"). rl/search.py: the copy knows the other side's cards only as far as
        the searching side could."""
        swaps = swaps or {}
        args = [str(int(v)) for v in list(hand) + list(queue)]
        args += [f"{int(i)}:{name.replace(' ', '+')}" for i, name in sorted(swaps.items())]
        self._send([f"cards {int(team)} " + " ".join(args)])
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self.over = self.crashed = True
                raise RuntimeError("the battle's engine ended while setting its cards")
            p = line.split()
            if p[:2] == ["#", "cards"]:
                if p[2:] == ["-1"]:
                    raise RuntimeError(f"the engine refused the cards {args}")
                self.deck_lvls[team] = [int(v) for v in p[2:10]]
                break
            if p[:1] == ["P"]:
                self._player_line(p)
        deck = list(self.decks[team])
        for i, name in swaps.items():
            old = deck[i]
            deck[i] = name
            if old != name and old not in deck:      # a swapped-out card takes its slot's form with it
                self.forms[team].pop(old, None)
                self.evo_slot[team].discard(old); self.hero_slot[team].discard(old)
        self.decks = tuple(deck if t == team else list(d) for t, d in enumerate(self.decks))

    def detach(self):
        """Hand over this battle's backend process (for the next battle); this battle is done."""
        proc, self.proc = self.proc, None
        return proc

    def close(self):
        if self.proc is not None:
            _end(self.proc)
            self.proc = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def attach_many(copies, ports, hides) -> list:
    """EngineBattle.attach for many state copies at the same time (their own ports and hidden
    teams): -> the copies, connected. RuntimeError if any fails (none stays connected)."""
    global _ATTACH_POOL
    if _ATTACH_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _ATTACH_POOL = ThreadPoolExecutor(16, thread_name_prefix="attach")
    futs = [_ATTACH_POOL.submit(c.attach, p, h) for c, p, h in zip(copies, ports, hides)]
    out, err = [], None
    for f in futs:
        try:
            out.append(f.result())
        except Exception as e:                  # (OSError, a copy saying the wrong thing...)
            err = err or e
    if err is not None:
        for c in out:
            c.close()
        raise RuntimeError(f"a battle copy could not be connected: {err}") from err
    return out


def _end(proc):
    """Stop a backend process."""
    if proc.poll() is None:
        try:
            proc.stdin.write("end\n")
            proc.stdin.flush()
            proc.stdin.close()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
