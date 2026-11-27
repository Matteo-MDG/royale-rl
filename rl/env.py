"""Gymnasium environments around a battle backend (rl/engine.py: an external battle program).

ClashEnv       single-agent: the learner plays one side, `opponent` plays the other.
TwoPlayerEnv   both sides act every step (simultaneous self-play).

Everything is from the acting player's point of view: the board is mirrored for the
team-1 player so "my king" is always at the bottom and one policy can play both sides.
The opponent's hand and elixir are not read from the battle; each player keeps what a player
who counts would know (OpponentView): the cards the opponent has played, in order, and an
elixir count from those plays.

Observation (dict):
  grid     float32 (C, 32, 18)  per-tile HP sums: own / enemy x ground / air / building / tower,
                                then own / enemy unit counts
  units    float32 (64, F)      per-unit features: position, HP, kind flags, state (walking /
                                attacking / deploying / other), attack clock and load, target
                                (offset and whether it is a tower), movement per tick
  unit_ids int64   (64,)        unit identity index (hashed name, 0 = padding), for embeddings
  hand     int64   (5,)         card index of the 4 hand cards + next card
  opp      int64   (8,)         opponent cards seen: [0..3] their last four plays, most recent
                                first ([3] returns to their hand next), [4..7] the others seen
                                (in their hand); 0 = not seen yet
  scalars  float32 (S,)         elixir, clock, crowns, tower HP, hand costs/affordability, the
                                opponent's counted elixir, wait time left

Action (Discrete):
  0                       wait until something happens (at most `heartbeat` ticks)
  1                       ability (not used yet, always masked)
  2 + slot*576 + row*18 + col   play hand[slot] at tile (col, row); decide again next tick
  WAIT_BASE + i           wait WAITS[i] ticks
  RESUME                  carry on with a timed wait that an event cut short
action_masks() -> bool array marking legal actions (use with masked policies).

Each player has its own next decision tick: a step advances to the earliest one, and
info["acting"] says whether that player decides now (other players' actions are ignored).
Every wait ends early (wake_on_events, default on) when something happens that the player
may want to answer: a card played by either side, a new enemy unit, an enemy crossing onto
its half, damage to one of its towers, one of its units dying, a card in its hand becoming
affordable, full elixir, or the first tick plays are taken. The rest of a cut-short timed
wait is in the observation and RESUME continues it. The battle runs one tick at a time so
events are seen on their tick; only the policy is skipped.
"""
from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cards import CardTable
from .decks import DeckPool
from .engine import ARENA_H, ARENA_W, EngineBattle

W, H = 18, 32
TILE = 1000
CELLS = W * H
N_SLOTS = 4
HEARTBEAT = 10                         # "wait for something to happen" decides again after this at most
WAITS = tuple(range(1, 11)) + (12, 15, 20, 25, 30, 40)    # ticks a timed wait skips
WAIT_BASE = 2 + N_SLOTS * CELLS
RESUME = WAIT_BASE + len(WAITS)        # carry on with a timed wait an event cut short
N_ACTIONS = RESUME + 1
MAX_UNITS = 64
GRID_C = 10
UNIT_F = 22
N_SCALARS = 28
N_UNIT_IDS = 1024
TICK_MS = 50
REGULATION_TICKS = 180 * 1000 // TICK_MS


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = -0.5            # both sides: a draw needs equal lowest towers, i.e. a stalemate
    tower_damage: float = 1.0     # x fraction of the enemy's total tower HP removed (minus own lost)
    crown: float = 0.0            # bonus per crown taken (minus crowns lost)
    elixir_waste: float = 0.0     # penalty per second spent at full elixir


PLACEMENT_FILE = Path(__file__).resolve().parent / "placement.json"
_PLACEMENT: dict = {}


def _placement_maps(team: int) -> dict:
    """The measured placement maps of a team as (H, W) bool arrays in its own view: troop /
    building / pocket ('#' tiles: the unit lands there) and taken (not refused)."""
    if team not in _PLACEMENT:
        doc = json.loads(PLACEMENT_FILE.read_text(encoding="utf-8"))[f"team{team}"]
        troop = np.array([list(row) for row in doc["troop"][::-1]])        # stored back row last
        own = troop == "#"
        # buildings: the same own-half tiles, but not the back row or the bridges (the backend
        # moves them off those; the measured building map is noisy from buildings left standing)
        building = own.copy()
        building[0] = False
        building[15:] = False
        # a fallen enemy princess tower opens its side: the bridge's second row and the five rows
        # past the river, not the river-bank corners (the measured pocket map, cleaned the same way)
        pocket = np.zeros((H, W), bool)
        pocket[16] = own[15]
        pocket[17:22] = True
        pocket[17] &= troop[17] != "."
        _PLACEMENT[team] = {"troop": own, "building": building, "pocket": pocket, "taken": troop != "."}
    return _PLACEMENT[team]


class Vocab:
    """Stable integer ids for cards (hand) and units (board: a hash of the unit's name)."""

    def __init__(self, cards: CardTable):
        self.cards = ["<pad>"] + cards.playable_cards()
        self.card_id = {n: i for i, n in enumerate(self.cards)}
        self.units = ["<pad>"] + [f"#{i}" for i in range(1, N_UNIT_IDS)]

    def unit(self, name: str) -> int:
        return 1 + zlib.crc32(name.encode()) % (N_UNIT_IDS - 1)


class Encoder:
    """Observations and action masks for one player, in Python, from the backend's state."""

    def __init__(self, cards: CardTable):
        self.cards, self.vocab = cards, Vocab(cards)

    @staticmethod
    def view_y(team, y):
        return y if team == 0 else ARENA_H - y

    def observe(self, b: EngineBattle, team: int, view=None, wait_left: int = 0) -> dict:
        grid = np.zeros((GRID_C, H, W), np.float32)
        units = np.zeros((MAX_UNITS, UNIT_F), np.float32)
        ids = np.zeros(MAX_UNITS, np.int64)
        king_y = 3000
        rows = []
        for u in b.units:
            vy = self.view_y(team, u.y)
            col, row = min(W - 1, max(0, u.x // TILE)), min(H - 1, max(0, vy // TILE))
            own = u.team == team
            cat = 3 if u.tower else 2 if u.building else 1 if u.air else 0
            grid[(0 if own else 4) + cat, row, col] += u.hp / 1000.0
            grid[8 if own else 9, row, col] += 1.0
            rows.append((0 if own else 1, abs(vy - king_y), u, vy, own))
        rows.sort(key=lambda r: (r[0], r[1]))
        by_id = {u.id: u for u in b.units}
        sgn = 1.0 if team == 0 else -1.0
        for i, (_, _, u, vy, own) in enumerate(rows[:MAX_UNITS]):
            tg = by_id.get(u.target)
            tdx = (tg.x - u.x) / ARENA_W if tg else 0.0
            tdy = sgn * (tg.y - u.y) / ARENA_H if tg else 0.0
            units[i] = [u.x / ARENA_W, vy / ARENA_H, u.hp / max(1, u.max_hp), u.hp / 1000.0, float(own),
                        float(u.air), float(u.building), float(u.tower), u.max_hp / 1000.0, 1.0,
                        float(u.state == 1), float(u.state == 2), float(u.state == 4),
                        float(u.state not in (0, 1, 2, 4)),
                        max(0, u.clock) / 2000.0, max(0, u.load) / 2000.0,
                        float(tg is not None), tdx, tdy, float(bool(tg and tg.tower)),
                        u.dx / 100.0, sgn * u.dy / 100.0]
            ids[i] = self.vocab.unit(u.name)
        pl = b.players[team]
        hand = np.zeros(5, np.int64)
        for s, c in enumerate(pl.hand[:4]):
            hand[s] = self.vocab.card_id.get(c, 0)
        deck = b.decks[team]
        nxt = deck[pl.queue[0]] if pl.queue and 0 <= pl.queue[0] < len(deck) else None
        if nxt:
            hand[4] = self.vocab.card_id.get(nxt, 0)
        crowns = b.crowns()
        sc = np.zeros(N_SCALARS, np.float32)
        sc[0] = b.free_elixir(team) / 10.0
        sc[1] = b.tick / REGULATION_TICKS
        sc[2] = float(b.tick > REGULATION_TICKS)
        sc[3], sc[4] = crowns[team] / 3.0, crowns[1 - team] / 3.0
        for k, side in enumerate((team, 1 - team)):
            tw = b.towers[3 * side:3 * side + 3]
            mx = b.tower_max[3 * side:3 * side + 3]
            for j in range(3):
                sc[5 + 3 * k + j] = (max(0, tw[j].hp) / max(1, mx[j])) if j < len(tw) else 0.0
            sc[11 + k] = b.tower_fraction(side) if b.towers else 0.0
        for s in range(4):
            cost = pl.cost[s] if s < len(pl.cost) else 0
            sc[13 + s] = cost / 10.0
            sc[17 + s] = float(b.slot_ready(team, s))
        sc[21] = (self.cards.cost(nxt) / 10.0) if nxt else 0.0
        sc[22] = sum(1 for r in rows if r[4]) / 20.0
        sc[23] = sum(1 for r in rows if not r[4]) / 20.0
        opp = np.zeros(8, np.int64)
        if view is not None:
            for i, c in enumerate(view.cards()):
                opp[i] = self.vocab.card_id.get(c, 0) if c else 0
            sc[24] = view.elixir / 10.0
            sc[25] = len(view.order) / 8.0
        sc[26] = wait_left / WAITS[-1]
        sc[27] = float(b.tick >= b.FIRST_PLAY_TICK)
        return {"grid": grid, "units": units, "unit_ids": ids, "hand": hand, "opp": opp, "scalars": sc}

    # ------------------------------------------------------------------ actions
    def decode(self, team: int, action: int):
        """-> None (wait for an event) | ("ability",) | ("wait", ticks) | ("resume",) | (slot, x, y)
        in arena coordinates."""
        if action <= 0:
            return None
        if action == 1:
            return ("ability",)
        if action == RESUME:
            return ("resume",)
        if action >= WAIT_BASE:
            return ("wait", WAITS[action - WAIT_BASE])
        slot, cell = divmod(action - 2, CELLS)
        row, col = divmod(cell, W)
        return slot, col * TILE + TILE // 2, self.view_y(team, row * TILE + TILE // 2)

    def placement(self, b: EngineBattle, team: int, kind: str) -> np.ndarray:
        """(H, W) tiles a card may go on, in the player's view, from the maps measured on the
        backend (rl/placement.json, tools/probe_placement.py): only tiles where the unit lands
        where it was asked (the backend moves other plays, e.g. a troop on the enemy side to the
        own front row, so those tiles would only repeat another action).
          spell     anywhere
          troop     own half (not under the king, not the river corners), the back row behind
                    the king, the bridge ends; with an enemy princess tower down, that side's
                    pocket (the bridge, then five rows into the enemy half)
          building  the same own-half tiles where it fits, no bridge or back row; the pocket's
                    rows past the river
          anywhere  troops / buildings that can go on the enemy side (Miner, Goblin Drill):
                    every tile the backend doesn't refuse"""
        if kind == "spell":
            return np.ones((H, W), bool)
        maps = _placement_maps(team)
        if kind == "anywhere":
            return maps["taken"].copy()
        m = (maps["building"] if kind == "building" else maps["troop"]).copy()
        enemy = b.towers[3 * (1 - team):3 * (1 - team) + 3]
        for tw in enemy[1:]:
            if tw.hp <= 0:
                cols = slice(0, W // 2) if tw.x < ARENA_W // 2 else slice(W // 2, W)
                pocket = maps["pocket"].copy()
                if kind == "building":
                    pocket[:17] = False             # not on the river or the bridges
                m[:, cols] |= pocket[:, cols]
        return m

    @staticmethod
    def decided(b: EngineBattle) -> bool:
        """The result is settled and the battle is only winding down (it ends ~50-80 ticks later):
        a king tower is down, or the 3:00 are up with the crowns unequal. The backend refuses
        every play then."""
        if any(b.towers[3 * k].hp <= 0 for k in (0, 1) if len(b.towers) > 3 * k):
            return True
        c = b.crowns()
        return b.tick >= REGULATION_TICKS and c[0] != c[1]

    def action_mask(self, b: EngineBattle, team: int, wait_left: int = 0) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, bool)
        mask[0] = True
        mask[WAIT_BASE:RESUME] = True
        mask[RESUME] = wait_left > 0
        if b.over or self.decided(b):
            return mask
        pl = b.players[team]
        for s, c in enumerate(pl.hand[:4]):
            if not b.slot_ready(team, s):
                continue
            p = self.placement(b, team, self.cards.placement(c)).reshape(-1)
            mask[2 + s * CELLS:2 + (s + 1) * CELLS] = p
        return mask


def observation_space(enc: Encoder) -> spaces.Dict:
    return spaces.Dict({
        "grid": spaces.Box(0, np.inf, (GRID_C, H, W), np.float32),
        "units": spaces.Box(-1, np.inf, (MAX_UNITS, UNIT_F), np.float32),
        "unit_ids": spaces.Box(0, len(enc.vocab.units), (MAX_UNITS,), np.int64),
        "hand": spaces.Box(0, len(enc.vocab.cards), (5,), np.int64),
        "opp": spaces.Box(0, len(enc.vocab.cards), (8,), np.int64),
        "scalars": spaces.Box(-np.inf, np.inf, (N_SCALARS,), np.float32),
    })


# Elixir the battle hands out besides the regular bar, as a player learns it by watching:
COLLECTOR = "ElixirCollector"           # +1 for its owner 318 ticks after it lands, then every 300,
COLLECTOR_FIRST, COLLECTOR_EVERY = 318, 300   # and +1 more when it is gone (expired or destroyed)
ELIXIR_ON_DEATH = {                     # unit -> (who gains: "owner" / "enemy", elixir)
    COLLECTOR: ("owner", 1.0),
    "ElixirGolem1": ("enemy", 1.0),     # Elixir Golem, then its two Golemites and four Blobs
    "ElixirGolem2": ("enemy", 0.5),
    "ElixirGolem4": ("enemy", 0.5),
}


class OpponentView:
    """What one player can know about the other from what it sees, as a player who counts
    would: the cards played so far (in order: the last four are at the back of their cycle, the
    rest of those seen are in their hand) and an elixir count (both start equal, both gain at the
    rate this player sees for itself, each play costs what the card costs, and the opponent's
    Elixir Collectors and this player's Elixir Golem pieces add what they give)."""

    def __init__(self, team: int, b: EngineBattle):
        self.team, self.opp = team, 1 - team
        self.elixir = b.players[team].elixir
        self.rate = None                  # elixir per tick, from the own elixir bar
        self.order: list[str] = []        # cards seen played, most recent last
        self._n = [len(b.played[0]), len(b.played[1])]
        self._units: dict[int, tuple[str, int]] = {}     # id -> (name, team) last seen
        self._collectors: dict[int, int] = {}            # the opponent's: id -> tick it landed
        self.bonus = 0.0                                 # elixir counted from those (for tests)

    def _gains(self, b: EngineBattle, t_before: int) -> tuple[float, float]:
        """Elixir (the opponent, this player) got in (t_before, b.tick] from Collectors and
        Elixir Golems."""
        got = {self.opp: 0.0, self.team: 0.0}
        alive = {u.id: (u.name, u.team) for u in b.units}
        for i, (name, team) in alive.items():
            if name == COLLECTOR and i not in self._collectors:
                self._collectors[i] = (b.tick, team)
        for i, (t0, team) in self._collectors.items():
            if i in alive:              # productions at t0 + FIRST + k * EVERY within the interval
                for t in range(t_before + 1, b.tick + 1):
                    k = t - t0 - COLLECTOR_FIRST
                    if k >= 0 and k % COLLECTOR_EVERY == 0:
                        got[team] += 1.0
        for i, (name, team) in self._units.items():
            if i not in alive and name in ELIXIR_ON_DEATH:
                who, amount = ELIXIR_ON_DEATH[name]
                got[team if who == "owner" else 1 - team] += amount
        self._collectors = {i: v for i, v in self._collectors.items() if i in alive}
        self._units = alive
        self.bonus += got[self.opp]
        return got[self.opp], got[self.team]

    def update(self, b: EngineBattle, own_before: float, dt: int):
        gained, own_bonus = self._gains(b, b.tick - dt)
        own = b.players[self.team].elixir
        spent = sum(c for _, _, c in b.played[self.team][self._n[self.team]:])
        # what the own bar gained by itself: without this player's Collector / Golem elixir, which
        # over a run of several ticks would otherwise look like a faster rate
        d = own - own_before + spent - own_bonus
        if dt > 0 and own_before < 10 and own < 10 and 0 < d / dt < 0.08:
            self.rate = d / dt
            regen = d             # both bars fill at the same rate: they got what this one got (exact
                                  # across the switch to double elixir, unlike rate x ticks)
        else:
            regen = (self.rate or 0.0) * dt
        self.elixir = min(10.0, self.elixir + regen + gained)
        for _, card, cost in b.played[self.opp][self._n[self.opp]:]:
            self.elixir = max(self.elixir, cost) - cost       # they had at least that much
            if card in self.order:
                self.order.remove(card)
            self.order.append(card)
        self._n = [len(b.played[0]), len(b.played[1])]

    def cards(self) -> list:
        """8 entries: [0..3] the last four plays, most recent first (they are in the opponent's
        cycle; [3] comes back into their hand next), [4..7] other cards seen (in their hand);
        None where nothing is known yet."""
        recent = self.order[::-1]
        return [recent[i] if i < len(recent) else None for i in range(8)]


class _Base:
    def __init__(self, cards: CardTable | None = None, deck_pool: DeckPool | None = None, *,
                 heartbeat: int = HEARTBEAT, level: int | None = None, reward: RewardConfig | None = None,
                 seed: int | None = None, max_ticks: int = 12000, wake_on_events: bool = True,
                 fast_wake: bool = True):
        self.cards = cards or CardTable()
        self.pool = deck_pool or DeckPool.default(self.cards)
        self.enc = Encoder(self.cards)
        self.heartbeat, self.level, self.max_ticks = heartbeat, level, max_ticks
        self.wake_on_events = wake_on_events
        # fast_wake: the backend checks the wake events itself (the "wake" command), so a wait
        # is one round trip; off, the battle is run one tick per round trip and checked here
        # (the viewer uses that to record every tick)
        self.fast_wake = fast_wake
        self.rcfg = reward or RewardConfig()
        self.rng = random.Random(seed)
        self.battle: EngineBattle | None = None
        self.decks = (None, None)
        self.observation_space = observation_space(self.enc)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def _new_battle(self, decks=None):
        if self.battle is not None:
            self.battle.close()
        if decks is None:
            decks = (self.pool.sample(self.rng), self.pool.sample(self.rng))
        self.decks = decks
        # the battle takes each deck in cycle order (the first 4 are the starting hand); the
        # shuffle is part of setting the match up, as in the game
        order = [self.rng.sample(list(d.cards), len(d.cards)) for d in decks]
        self.battle = EngineBattle(order[0], order[1], seed=self.rng.randrange(1, 2 ** 31), level=self.level,
                                   max_ticks=self.max_ticks)
        self._last = self._score()
        self.busy = [self.battle.tick, self.battle.tick]     # each player's next decision tick
        self.timed = [False, False]                           # in a timed wait (vs waiting for an event)
        self.wait_left = [0, 0]                               # ticks left of a timed wait an event cut short
        self.views = [OpponentView(t, self.battle) for t in (0, 1)]

    def _obs(self, team):
        return self.enc.observe(self.battle, team, self.views[team], self.wait_left[team])

    def _mask(self, team):
        return self.enc.action_mask(self.battle, team, self.wait_left[team])

    def _score(self):
        b = self.battle
        return ([b.tower_fraction(0), b.tower_fraction(1)], b.crowns())

    def _apply(self, team, action):
        """Action index -> wait / ability / card play; sets the player's next decision tick."""
        d = self.enc.decode(team, int(action))
        wait, timed = self.heartbeat, False
        if d == ("resume",):
            if self.wait_left[team] > 0:
                wait, timed = self.wait_left[team], True
        elif d is not None and d[0] == "wait":
            wait, timed = d[1], True
        elif d is not None and d != ("ability",):
            self.battle.play(team, *d)
            wait = 1                           # free to follow up (or wait) on the next tick
        self.busy[team] = self.battle.tick + max(1, wait)
        self.timed[team], self.wait_left[team] = timed, 0

    def _acting(self, team):
        return not self.battle.over and self.battle.tick >= self.busy[team]

    def _snapshot(self):
        b = self.battle
        return ({u.id: (u.team, u.hp, u.y, u.tower) for u in b.units}, [b.players[t].elixir for t in (0, 1)],
                [len(b.played[t]) for t in (0, 1)], [b.free_elixir(t) for t in (0, 1)])

    def _woken(self, team, before) -> bool:
        """Did something happen since `before` that a waiting player may want to answer?"""
        b = self.battle
        units, elixir, played, free = before
        pl = b.players[team]
        if len(b.played[0]) > played[0] or len(b.played[1]) > played[1]:
            return True                                           # a card was played (either side)
        if b.tick == b.FIRST_PLAY_TICK:
            return True                                           # plays are taken from now on
        if pl.elixir >= 10 > elixir[team]:
            return True                                           # full elixir
        if b.tick >= b.FIRST_PLAY_TICK:
            f = b.free_elixir(team)
            if any(free[team] < c <= f for c in pl.cost[:4]):
                return True                                       # a card became affordable
        mid = ARENA_H // 2
        now = set()
        for u in b.units:
            now.add(u.id)
            old = units.get(u.id)
            if u.team == team:
                if old is not None and u.tower and u.hp < old[1]:
                    return True                                   # my tower took damage
            elif old is None:
                return True                                       # a new enemy unit
            elif (u.y < mid <= old[2]) if team == 0 else (u.y >= mid > old[2]):
                return True                                       # it crossed onto my half
        return any(v[0] == team and i not in now for i, v in units.items())   # one of mine died

    def _afford_at(self, team) -> float:
        """The elixir bar level at which the next card of `team`'s hand becomes affordable
        (pending plays count as spent), 0 when there is none or plays aren't taken yet."""
        b = self.battle
        if b.tick < b.FIRST_PLAY_TICK:
            return 0.0
        free = b.free_elixir(team)
        above = [c for c in b.players[team].cost[:4] if c > free]
        return min(above) + (b.players[team].elixir - free) if above else 0.0

    def _advance(self, ticks) -> int:
        """Run up to `ticks`; with wake_on_events one at a time, ending a player's wait at the
        first event. Returns the ticks run."""
        b, t0 = self.battle, self.battle.tick
        if self.wake_on_events and self.fast_wake:
            # the backend runs tick by tick and stops on the first event for a waiting player:
            # one round trip instead of one per tick (more only when a run stops with nobody woken)
            while b.tick - t0 < ticks and not b.over:
                before = self._snapshot()
                t1 = b.tick
                waiting = [self.busy[t] > b.tick for t in (0, 1)]
                run = ticks - (b.tick - t0)
                # a play that never lands stops counting as spent when it expires; the backend
                # can't see that, so the run also stops there and the check below sees it
                expiries = [p[3] for t in (0, 1) if waiting[t] for p in b.pending[t] if p[3] > b.tick]
                expiries += [e for t in (0, 1) if waiting[t] for e in b.hold_expiries(t)]
                if expiries:
                    run = min(run, min(expiries) - b.tick)
                b.advance_until_event(run, waiting, [self._afford_at(t) for t in (0, 1)])
                for t in (0, 1):
                    self.views[t].update(b, before[1][t], b.tick - t1)
                woke = False
                for t in (0, 1):
                    if waiting[t] and self.busy[t] > b.tick and self._woken(t, before):
                        if self.timed[t]:
                            self.wait_left[t] = self.busy[t] - b.tick
                        self.busy[t], woke = b.tick, True
                if woke:
                    break
            return max(1, b.tick - t0)
        step = 1 if self.wake_on_events else ticks
        while b.tick - t0 < ticks and not b.over:
            before = self._snapshot()
            t1 = b.tick
            b.advance(min(step, ticks - (b.tick - t0)))
            for t in (0, 1):
                self.views[t].update(b, before[1][t], b.tick - t1)
            if not self.wake_on_events:
                continue
            woke = False
            for t in (0, 1):
                if self.busy[t] > b.tick and self._woken(t, before):
                    if self.timed[t]:
                        self.wait_left[t] = self.busy[t] - b.tick
                    self.busy[t], woke = b.tick, True
            if woke:
                break
        return max(1, b.tick - t0)

    def _advance_and_reward(self, ticks=None):
        """ticks (default: to the earliest next decision), then [reward of team 0, of team 1]."""
        b, rc = self.battle, self.rcfg
        if ticks is None:
            ticks = max(1, min(self.busy) - b.tick)
        full = [b.players[t].elixir >= 10 for t in (0, 1)]
        ticks = self._advance(ticks)
        (f0, c0), (f1, c1) = self._last, self._score()
        self._last = (f1, c1)
        out = []
        for t in (0, 1):
            o = 1 - t
            r = rc.tower_damage * ((f0[o] - f1[o]) - (f0[t] - f1[t]))
            r += rc.crown * ((c1[t] - c0[t]) - (c1[o] - c0[o]))
            if full[t]:
                r -= rc.elixir_waste * ticks * TICK_MS / 1000
            if b.over:
                w = b.winner()
                r += rc.draw if w in (None, -1) else rc.win if w == t else rc.loss
            out.append(float(r))
        return out

    def _info(self, team, with_battle=True):
        """`battle` is only included for rule-based agents (it isn't comparable/serialisable)."""
        b = self.battle
        w = b.winner()
        info = {"t_ms": b.tick * TICK_MS, "winner": None if w in (None, -1) else w, "crowns": b.crowns(),
                "deck": self.decks[team].label or self.decks[team].source,
                "opp_deck": self.decks[1 - team].label or self.decks[1 - team].source, "team": team,
                "acting": self._acting(team)}
        if with_battle:
            info["battle"] = b
            info["encoder"] = self.enc
        return info

    def close(self):
        if self.battle is not None:
            self.battle.close()
            self.battle = None


class ClashEnv(_Base, gym.Env):
    """Single-agent env. `opponent(obs, mask, info) -> action` plays the other side.

    side="random" puts the learner on either team each episode (the board is mirrored,
    so this only matters for robustness).
    """
    metadata = {"render_modes": []}

    def __init__(self, opponent=None, side: str | int = "random", **kw):
        super().__init__(**kw)
        from .agents import HeuristicAgent
        self.opponent = opponent or HeuristicAgent(seed=self.rng.randrange(2 ** 31))
        self.side_mode = side
        self.me = 0

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
            if hasattr(self.opponent, "seed"):
                self.opponent.seed(seed + 1)
        self._new_battle((options or {}).get("decks"))
        self.me = self.rng.randrange(2) if self.side_mode == "random" else int(self.side_mode)
        return self._obs(self.me), self._info(self.me, with_battle=False)

    def action_masks(self):
        return self._mask(self.me)

    def step(self, action):
        """The learner's action, then the battle runs (the opponent deciding on its own ticks)
        until the learner's next decision; the reward is everything that came in meanwhile."""
        b, me, op = self.battle, self.me, 1 - self.me
        self._apply(me, action)
        r = 0.0
        while not b.over:
            if self._acting(op):
                self._apply(op, self.opponent(self._obs(op), self._mask(op), self._info(op)))
            r += self._advance_and_reward()[me]
            if self._acting(me):
                break
        return self._obs(me), r, b.over, False, self._info(me, with_battle=False)


class TwoPlayerEnv(_Base):
    """Both players act each step: step((a0, a1)) -> (obs, rewards, done, info) per player."""

    def reset(self, seed=None, decks=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self._new_battle(decks)
        return [self._obs(t) for t in (0, 1)], [self._info(t) for t in (0, 1)]

    def action_masks(self):
        return [self._mask(t) for t in (0, 1)]

    def step(self, actions):
        """The actions of the players deciding now (the others' are ignored), then the battle
        runs to the earliest next decision."""
        for t in (0, 1):
            if self._acting(t):
                self._apply(t, actions[t])
        rew = self._advance_and_reward()
        obs = [self._obs(t) for t in (0, 1)]
        return obs, rew, self.battle.over, [self._info(t) for t in (0, 1)]


def make_env(seed=0, **kw):
    """Factory for gymnasium.vector.AsyncVectorEnv([lambda: make_env(i) for i in range(n)])."""
    return ClashEnv(seed=seed, **kw)
