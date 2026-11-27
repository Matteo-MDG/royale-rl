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
                                (offset and whether it is a tower), movement per tick, and flags
                                for spells in flight, spell areas and units underground. An enemy
                                underground (Miner, Goblin Drill) shows its trail, not its target;
                                a spell in flight shows where it is and how it moves
  unit_ids int64   (64,)        unit identity index (hashed name, 0 = padding), for embeddings
  hand     int64   (5,)         card index of the 4 hand cards + next card
  cycle    int64   (3,)         its own cycle after the next card: the cards it played last (most
                                recent last), 0 where it hasn't played enough cards to know yet
  opp      int64   (8,)         opponent cards seen: [0..3] their last four plays, most recent
                                first ([3] returns to their hand next), [4..7] the others seen
                                (in their hand); 0 = not seen yet
  scalars  float32 (S,)         elixir, clock, crowns, tower HP, hand costs/affordability, the
                                opponent's counted elixir, and per hand slot the ticks until a
                                play it scheduled goes out

Action (Discrete):
  i < len(WAITS)          wait WAITS[i] ticks, then decide again (sooner if something happens)
  ABILITY                 ability (not used yet, always masked)
  PLAY_BASE + (slot*576 + row*18 + col) * N_DELAYS + d
                          play hand[slot] at tile (col, row) in DELAYS[d] ticks (d = 0: now);
                          decide again next tick
wait_action() and play_action() build the indices (WAIT = the usual 10-tick wait), tile_mask()
reads the tiles a slot may go on.
action_masks() -> bool array marking legal actions (use with masked policies).

A play scheduled for later reserves its hand slot and its elixir at once and goes out on its
tick (or the first tick after it on which it can be paid for; it is dropped if its tile is no
longer allowed by then). Meanwhile the player keeps deciding.

Each player has its own next decision tick: a step advances to the earliest one, and
info["acting"] says whether that player decides now (other players' actions are ignored).
Every wait ends early (wake_on_events, default on) when something happens that the player
may want to answer: a card played by either side, a new enemy unit, an enemy crossing onto
its half, damage to one of its towers, one of its units dying, a card in its hand becoming
affordable, full elixir, or the first tick plays are taken.
"""
from __future__ import annotations

import json
import math
import random
import zlib
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cards import CardTable
from .decks import DeckPool
from .engine import ARENA_H, ARENA_W, MIRROR, EngineBattle

W, H = 18, 32
TILE = 1000
CELLS = W * H
N_SLOTS = 4
# ticks a wait runs before the player decides again (an event ends it sooner). Any later tick is
# reached by waiting again, and a play in between by a wait and a delayed play together
WAITS = (1, 2, 3, 5, 10, 20, 40)
DELAYS = (0, 1, 2, 3, 5)               # a play goes out now (0) or in that many ticks
N_DELAYS = len(DELAYS)
ABILITY = len(WAITS)
PLAY_BASE = ABILITY + 1
N_ACTIONS = PLAY_BASE + N_SLOTS * CELLS * N_DELAYS
LATE_TICKS = 40                        # a scheduled play that still can't be paid for this late is dropped
MAX_UNITS = 64
UNDERGROUND = 6                        # unit state while travelling underground (Miner, Goblin Drill)
GRID_C = 10
UNIT_F = 25
N_SCALARS = 32
N_UNIT_IDS = 1024


def play_action(slot: int, col: int, row: int, delay: int = 0) -> int:
    """The action that plays hand[slot] on tile (col, row) of the player's view in DELAYS[delay] ticks."""
    return PLAY_BASE + (slot * CELLS + row * W + col) * N_DELAYS + delay


def tile_mask(mask: np.ndarray, slot: int) -> np.ndarray:
    """(CELLS,) the tiles hand[slot] may be played on, from an action mask (the same for every delay)."""
    return mask[PLAY_BASE:].reshape(N_SLOTS, CELLS, N_DELAYS)[slot, :, 0]


def wait_action(ticks: int) -> int:
    """The wait of `ticks` (one of WAITS)."""
    return WAITS.index(ticks)


WAIT = wait_action(10)                 # the usual wait: half a second, or until something happens


TICK_MS = 50
REGULATION_TICKS = 180 * 1000 // TICK_MS
OVERTIME_END_TICK = REGULATION_TICKS + 120 * 1000 // TICK_MS      # 6000: two minutes of overtime


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = -0.5            # both sides: a draw needs equal lowest towers, i.e. a stalemate
    tower_damage: float = 0.0     # x fraction of the enemy's total tower HP removed (minus own lost); off:
                                  # only the result counts, trading tower HP for a win is fine
    crown: float = 0.0            # bonus per crown taken (minus crowns lost)
    elixir_waste: float = 0.0     # penalty per second spent at full elixir


PLACEMENT_FILE = Path(__file__).resolve().parent / "placement.json"
_PLACEMENT: dict = {}


# the game's tiles in a player's own view (row 0 = its back row)
BACK_ROW = np.zeros(W, bool)
BACK_ROW[6:12] = True                    # the 6 tiles behind the king
KING_TILES = (slice(1, 5), slice(7, 11))     # the king tower, 4x4
PRINCESS_ROWS = slice(5, 8)                  # the princess towers, 3x3 (columns 2-4 and 13-15)


def _placement_maps(team: int) -> dict:
    """The measured placement maps of a team as (H, W) bool arrays in its own view: troop /
    building / pocket ('#' tiles: the unit lands there) and taken (not refused)."""
    if team not in _PLACEMENT:
        doc = json.loads(PLACEMENT_FILE.read_text(encoding="utf-8"))[f"team{team}"]
        troop = np.array([list(row) for row in doc["troop"][::-1]])        # stored back row last
        # the game's own tiles on top of what the backend takes (it is more lenient: it snaps a
        # play to a tile centre and accepts one more spot in the back row, and plays on the
        # tower tiles, pushing the troop out): the 6 back-row tiles behind the king, nothing on
        # the king tower's 4x4 tiles (the princess towers' 3x3: see placement())
        own = troop == "#"
        own[0] &= BACK_ROW
        own[KING_TILES] = False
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

    @property
    def _spell_names(self) -> tuple:
        """Names that start a spell's projectile (FireballSpell, BarbLogProjectileRolling, ...)."""
        if not hasattr(self, "_spells"):
            self._spells = tuple(sorted((k for k in self.cards.playable_cards() if self.cards.kind(k) == "spell"),
                                        key=len, reverse=True))
        return self._spells

    def observe(self, b: EngineBattle, team: int, view=None, scheduled=()) -> dict:
        """scheduled: the player's plays waiting to go out, as (tick, slot, ...) tuples."""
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
            if own or u.state != UNDERGROUND:                # an enemy underground: no HP shown
                grid[(0 if own else 4) + cat, row, col] += u.hp / 1000.0
            grid[8 if own else 9, row, col] += 1.0
            rows.append((0 if own else 1, abs(vy - king_y), u, vy, own))
        # spells on their way (from the king tower) and spell areas on the board: where they are and
        # how they move, never where they are going (a player reads that from the flight path)
        for e in getattr(b, "effects", []):
            eid, kind, eteam, name, ex, ey = e[:6]
            if kind == 4 and not name.startswith(self._spell_names):
                continue                                  # a unit's or tower's shot
            evy = self.view_y(team, ey)
            rows.append((0 if eteam == team else 1, abs(evy - king_y), e, evy, eteam == team))
        rows.sort(key=lambda r: (r[0], r[1]))
        by_id = {u.id: u for u in b.units}
        sgn = 1.0 if team == 0 else -1.0
        for i, (_, _, u, vy, own) in enumerate(rows[:MAX_UNITS]):
            if isinstance(u, tuple):                      # a spell in flight (kind 4) or an area (3)
                kind, name, ex, ey, edx, edy = u[1], u[3], u[4], u[5], u[6], u[7]
                # a spell flying from the king tower: where it lands (its effect shows that in the game)
                land = u[8] if len(u) > 8 else None
                tdx = (land[0] - ex) / ARENA_W if land else 0.0
                tdy = sgn * (land[1] - ey) / ARENA_H if land else 0.0
                units[i] = ([ex / ARENA_W, vy / ARENA_H] + [0.0] * 2 + [float(own)] + [0.0] * 4 + [1.0]
                            + [0.0] * 6 + [float(land is not None), tdx, tdy, 0.0]
                            + [edx / 100.0, sgn * edy / 100.0, float(kind == 4), float(kind == 3), 0.0])
                ids[i] = self.vocab.unit(name)
                continue
            # an enemy travelling underground (Miner, Goblin Drill): its trail shows (the engine routes
            # it by a bridge, so many targets share the same path), not its target or its HP
            under = u.state == UNDERGROUND
            hidden = under and not own
            tg = None if hidden else by_id.get(u.target)
            tdx = (tg.x - u.x) / ARENA_W if tg else 0.0
            tdy = sgn * (tg.y - u.y) / ARENA_H if tg else 0.0
            dig = getattr(b, "dig_target", {}).get(u.id) if hidden else None
            if dig:                               # a mirrored digger: its effect shows where it comes up
                tdx, tdy = (dig[0] - u.x) / ARENA_W, sgn * (dig[1] - u.y) / ARENA_H
            hp, mhp = (0, 0) if hidden else (u.hp, u.max_hp)
            units[i] = [u.x / ARENA_W, vy / ARENA_H, hp / max(1, mhp), hp / 1000.0, float(own),
                        float(u.air), float(u.building), float(u.tower), mhp / 1000.0, 1.0,
                        float(u.state == 1), float(u.state == 2), float(u.state == 4),
                        float(u.state not in (0, 1, 2, 4)),
                        max(0, u.clock) / 2000.0, max(0, u.load) / 2000.0,
                        float(tg is not None or bool(dig)), tdx, tdy, float(bool(tg and tg.tower)),
                        u.dx / 100.0, sgn * u.dy / 100.0, 0.0, 0.0, float(under)]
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
        # its own cycle, as a player who tracks it knows it: each card played goes to the back of
        # the queue, so the last three plays are the three cards after the next one (most recent
        # last); until three cards have been played, the earlier positions are unknown (0)
        cycle = np.zeros(3, np.int64)
        mine = [c for _, c, _ in b.played[team]][-3:]
        for k, c in enumerate(mine):
            cycle[3 - len(mine) + k] = self.vocab.card_id.get(c, 0)
        opp = np.zeros(8, np.int64)
        if view is not None:
            for i, c in enumerate(view.cards()):
                opp[i] = self.vocab.card_id.get(c, 0) if c else 0
            sc[24] = view.elixir / 10.0
            sc[25] = len(view.order) / 8.0
        sc[26] = len(scheduled) / N_SLOTS
        sc[27] = float(b.tick >= b.FIRST_PLAY_TICK)
        for e in scheduled:                      # per hand slot: ticks until its scheduled play goes out
            if 0 <= e[1] < N_SLOTS:              # (1 = this tick or overdue, 0 = nothing scheduled)
                sc[28 + e[1]] = (max(0, e[0] - b.tick) + 1) / (DELAYS[-1] + 1)
        return {"grid": grid, "units": units, "unit_ids": ids, "hand": hand, "cycle": cycle, "opp": opp,
                "scalars": sc}

    # ------------------------------------------------------------------ actions
    def decode(self, team: int, action: int):
        """-> ("wait", ticks) | ("ability",) | (slot, x, y, delay): play hand[slot] at (x, y) in
        arena coordinates in `delay` ticks."""
        if action < ABILITY:
            return ("wait", WAITS[max(0, action)])
        if action == ABILITY:
            return ("ability",)
        k, d = divmod(action - PLAY_BASE, N_DELAYS)
        slot, cell = divmod(k, CELLS)
        row, col = divmod(cell, W)
        return slot, col * TILE + TILE // 2, self.view_y(team, row * TILE + TILE // 2), DELAYS[d]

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
        mine = b.towers[3 * team:3 * team + 3]
        for tw in mine[1:]:                     # a princess tower's tiles, while it stands
            if tw.hp > 0:
                m[PRINCESS_ROWS, slice(2, 5) if tw.x < ARENA_W // 2 else slice(13, 16)] = False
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
        """No more plays are taken and the battle is only winding down (it ends 70-200 ticks
        later): a king tower is down, the 3:00 are up with the crowns unequal, or overtime is up
        (the tiebreak follows). Measured: the last tick a play is taken is 3600 with a crown lead
        and 6000 at the end of overtime."""
        if any(b.towers[3 * k].hp <= 0 for k in (0, 1) if len(b.towers) > 3 * k):
            return True
        if b.tick > OVERTIME_END_TICK:
            return True
        c = b.crowns()
        return b.tick > REGULATION_TICKS and c[0] != c[1]

    def action_mask(self, b: EngineBattle, team: int) -> np.ndarray:
        """A card that can be played now on a tile can be played there with any delay."""
        mask = np.zeros(N_ACTIONS, bool)
        mask[:ABILITY] = True                   # the waits
        if b.over or self.decided(b):
            return mask
        plays = mask[PLAY_BASE:].reshape(N_SLOTS, CELLS, N_DELAYS)      # a view into mask
        pl = b.players[team]
        for s, c in enumerate(pl.hand[:4]):
            if not b.slot_ready(team, s):
                continue
            if c == MIRROR:                     # plays as the player's last card: its rules
                c = b.mirrored(team)
                if c is None:
                    continue                    # nothing to copy yet
            p = self.placement(b, team, self.cards.placement(c))
            if self.cards.anchor(c) == "corner":
                # played at the tile's lower-left corner (see _apply): all four tiles that meet there
                q = np.zeros_like(p)
                q[1:, 1:] = p[1:, 1:] & p[:-1, 1:] & p[1:, :-1] & p[:-1, :-1]
                p = q
            plays[s] = p.reshape(-1)[:, None]
        return mask


def observation_space(enc: Encoder) -> spaces.Dict:
    return spaces.Dict({
        "grid": spaces.Box(0, np.inf, (GRID_C, H, W), np.float32),
        "units": spaces.Box(-1, np.inf, (MAX_UNITS, UNIT_F), np.float32),
        "unit_ids": spaces.Box(0, len(enc.vocab.units), (MAX_UNITS,), np.int64),
        "hand": spaces.Box(0, len(enc.vocab.cards), (5,), np.int64),
        "cycle": spaces.Box(0, len(enc.vocab.cards), (3,), np.int64),
        "opp": spaces.Box(0, len(enc.vocab.cards), (8,), np.int64),
        "scalars": spaces.Box(-np.inf, np.inf, (N_SCALARS,), np.float32),
    })


# The elixir bar's refill, the same for both players (measured on the engine, mana per tick,
# 10000 = 1 elixir): normal, double from tick 2401, triple from 4801, none from 6004 (the end).
REFILL = ((2, 0), (2401, 178), (4801, 357), (6004, 537))        # (first tick of the next rate, rate before it)


def refill(t0: int, t1: int) -> float:
    """Elixir the bar refills in ticks (t0, t1] (before the cap of 10)."""
    total, lo = 0, t0 + 1
    for until, rate in REFILL:
        hi = min(t1, until - 1)
        if hi >= lo:
            total += (hi - lo + 1) * rate
            lo = hi + 1
    return total / 10000


def transit_objects(b: EngineBattle, team: int) -> list[tuple[int, str]]:
    """(id, name) of `team`'s things on their way: spell projectiles flying from its king tower
    and its units underground."""
    out = [(e[0], e[3]) for e in getattr(b, "effects", []) if e[2] == team and e[1] == 4 and e[3].endswith("Spell")]
    out += [(u.id, u.name) for u in b.units if u.team == team and u.state == UNDERGROUND]
    return out


def transit_names(b: EngineBattle, team: int) -> set:
    return {n for _, n in transit_objects(b, team)}


class OpponentView:
    """What one player can know about the other from what it sees, as a player who counts
    would: the cards played so far (in order: the last four are at the back of their cycle, the
    rest of those seen are in their hand) and an elixir count (both start equal, both gain at the
    rate as this player, each play costs what the card costs, and the drops it sees the opponent
    get from Elixir Collectors and Elixir Golems add what they give)."""

    def __init__(self, team: int, b: EngineBattle, cards: CardTable | None = None):
        self.team, self.opp = team, 1 - team
        self.table = cards
        # the opponent's cards still on their way (a spell flying from their king, a unit
        # underground): seen when played, and noticed again when they arrive. [card, cost, seen, tick played]
        self.in_transit: list[list] = []
        self.arrived = 0                  # how many arrived in the last update (a wake event)
        self.elixir = b.players[team].elixir
        self.order: list[str] = []        # cards seen played, most recent last
        self._n = [len(b.played[0]), len(b.played[1])]
        self.bonus = 0.0                  # elixir seen gained from Collectors / Elixir Golems (for tests)

    def update(self, b: EngineBattle, own_before: float, dt: int, opp_before: float | None = None):
        """dt ticks passed. The count grows by the refill (the same for both bars) and by what this
        player sees the opponent gain: an Elixir Collector's drop, Elixir Golem pieces dying (both
        show in the game); it shrinks by each card they play. A gain is read off the opponent's bar
        only as the jump beyond refill and plays, i.e. exactly the drops a player sees, whenever they
        come (a stunned or frozen Collector produces late)."""
        regen = refill(b.tick - dt, b.tick)
        new = b.played[self.opp][self._n[self.opp]:]
        gained = 0.0
        if opp_before is not None:
            now = b.players[self.opp].elixir
            jump = now - opp_before + sum(c for _, _, c in new) - regen
            if jump > 0.3 and opp_before < 10:
                # drops come in 1 and 0.5; one that fills the bar shows only the part that fitted
                gained = math.ceil(jump * 2 - 1e-6) / 2 if now >= 9.999 else round(jump * 2) / 2
        self.bonus += gained
        self.elixir = min(10.0, self.elixir + regen + gained)
        for _, card, cost in new:
            if card == MIRROR:                  # it travels like the card it copies
                last = [c for c in self.order if c != MIRROR]
                real = last[-1] if last else None
            else:
                real = card
            self._seen(card, cost)
            card = real or card
            if self.table is not None and self.table.transit(card):
                self.in_transit.append([card, cost, False, b.tick])
        self._n = [len(b.played[0]), len(b.played[1])]
        # a card on its way has arrived when nothing of it is still flying / underground
        moving = transit_names(b, self.opp)
        self.arrived = 0
        for entry in list(self.in_transit):
            card, cost, seen, t0 = entry
            if any(n.startswith(card) for n in moving):
                entry[2] = True
            elif seen or b.tick - t0 > 150:
                self.in_transit.remove(entry)
                self.arrived += 1

    def _seen(self, card: str, cost: int):
        self.elixir = max(self.elixir, cost) - cost           # they had at least that much
        if card in self.order:
            self.order.remove(card)
        self.order.append(card)

    def cards(self) -> list:
        """8 entries: [0..3] the last four plays, most recent first (they are in the opponent's
        cycle; [3] comes back into their hand next), [4..7] other cards seen (in their hand);
        None where nothing is known yet."""
        recent = self.order[::-1]
        return [recent[i] if i < len(recent) else None for i in range(8)]


class _Base:
    def __init__(self, cards: CardTable | None = None, deck_pool: DeckPool | None = None, *,
                 level: int | None = None, reward: RewardConfig | None = None,
                 seed: int | None = None, max_ticks: int = 12000, wake_on_events: bool = True,
                 fast_wake: bool = True):
        self.cards = cards or CardTable()
        self.pool = deck_pool or DeckPool.default(self.cards)
        self.enc = Encoder(self.cards)
        self.level, self.max_ticks = level, max_ticks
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
        old, self.battle = self.battle, None     # its backend process plays the next battle
        if decks is None:
            decks = (self.pool.sample(self.rng), self.pool.sample(self.rng))
        self.decks = decks
        # the battle takes each deck in cycle order (the first 4 are the starting hand); the
        # shuffle is part of setting the match up, as in the game
        order = [self.rng.sample(list(d.cards), len(d.cards)) for d in decks]
        self.battle = EngineBattle(order[0], order[1], seed=self.rng.randrange(1, 2 ** 31), level=self.level,
                                   max_ticks=self.max_ticks, reuse=old)
        self._last = self._score()
        self.busy = [self.battle.tick, self.battle.tick]     # each player's next decision tick
        # plays scheduled for later, per player: (tick to go out, slot, card, cost, x, y, action now)
        self.scheduled: list[list[tuple]] = [[], []]
        self.dropped = [0, 0]                                 # scheduled plays that could not go out
        self.views = [OpponentView(t, self.battle, self.cards) for t in (0, 1)]

    def _obs(self, team):
        return self.enc.observe(self.battle, team, self.views[team], self.scheduled[team])

    def _mask(self, team):
        return self.enc.action_mask(self.battle, team)

    def _score(self):
        b = self.battle
        return ([b.tower_fraction(0), b.tower_fraction(1)], b.crowns())

    def _apply(self, team, action):
        """Action index -> wait / ability / card play; sets the player's next decision tick."""
        b = self.battle
        d = self.enc.decode(team, int(action))
        wait = WAITS[WAIT]                     # (the ability, not used yet: as the usual wait)
        if d[0] == "wait":
            wait = d[1]                        # decide again in that many ticks (or at an event)
        elif d != ("ability",):
            slot, x, y, delay = d
            if delay <= 0:
                self._play_now(team, slot, x, y)
            elif b.slot_ready(team, slot):
                # reserve the slot and the elixir now (as a play on its way does) until it goes out
                pl = b.players[team]
                cost = pl.cost[slot] if slot < len(pl.cost) else 0
                now = int(action) - (int(action) - PLAY_BASE) % N_DELAYS   # the same play with delay 0
                self.scheduled[team].append((b.tick + delay, slot, pl.hand[slot], cost, x, y, now))
                b.pending[team].append((slot, pl.hand[slot], cost, b.tick + delay + 1))
            wait = 1                           # free to follow up (or wait) on the next tick
        self.busy[team] = b.tick + max(1, wait)

    def _play_now(self, team, slot, x, y) -> bool:
        hand = self.battle.players[team].hand
        card = hand[slot] if slot < len(hand) else None
        if card == MIRROR:
            card = self.battle.mirrored(team)
        if card is not None and self.cards.anchor(card) == "corner":
            # the tile's lower-left corner in the player's view: lands the same way for both sides
            x, y = x - TILE // 2, self.enc.view_y(team, self.enc.view_y(team, y) - TILE // 2)
        return self.battle.play(team, slot, x, y)

    def _fire(self) -> bool:
        """Send the scheduled plays whose tick has come. One that can't be paid for yet stays
        (it goes out on the first tick it can, for up to LATE_TICKS); one whose tile is no longer
        allowed, or whose card left the hand, is dropped. -> whether any is still overdue."""
        b, overdue = self.battle, False
        for team in (0, 1):
            keep = []
            for e in self.scheduled[team]:
                tick, slot, card, cost, x, y, now = e
                if tick > b.tick:
                    keep.append(e)
                    continue
                pl = b.players[team]
                b.pending[team] = [p for p in b.pending[team] if not (p[0] == slot and p[1] == card)]
                if b.over or slot >= len(pl.hand) or pl.hand[slot] != card or self.enc.decided(b):
                    self.dropped[team] += 1
                elif not b.slot_ready(team, slot):
                    if b.tick - tick >= LATE_TICKS:
                        self.dropped[team] += 1
                    else:                           # not affordable yet: hold the slot, try next tick
                        b.pending[team].append((slot, card, cost, b.tick + 2))
                        keep.append(e)
                        overdue = True
                elif self._mask(team)[now] and self._play_now(team, slot, x, y):
                    pass
                else:
                    self.dropped[team] += 1
            self.scheduled[team] = keep
        return overdue

    def _next_fire(self) -> int | None:
        ticks = [e[0] for t in (0, 1) for e in self.scheduled[t]]
        return min(ticks) if ticks else None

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
        if len(b.played[team]) > played[team]:
            return True                                           # a card of mine landed
        if len(b.played[1 - team]) > played[1 - team]:
            return True                                           # the opponent played a card
        if self.views[team].arrived:
            return True                                           # one of theirs on its way arrived (hit)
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
            elif u.state == UNDERGROUND:
                continue                                          # noticed when it comes up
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
                overdue = self._fire()          # scheduled plays whose tick has come go out first
                before = self._snapshot()
                t1 = b.tick
                waiting = [self.busy[t] > b.tick for t in (0, 1)]
                run = ticks - (b.tick - t0)
                nxt = self._next_fire()         # ... and the run stops at the next one's tick
                if overdue:
                    run = 1
                elif nxt is not None and nxt > b.tick:
                    run = min(run, nxt - b.tick)
                # a play that never lands stops counting as spent when it expires; the backend
                # can't see that, so the run also stops there and the check below sees it
                expiries = [p[3] for t in (0, 1) if waiting[t] for p in b.pending[t] if p[3] > b.tick]
                expiries += [e for t in (0, 1) if waiting[t] for e in b.hold_expiries(t)]
                if expiries:
                    run = min(run, min(expiries) - b.tick)
                watch = [i for t in (0, 1) if waiting[1 - t] for i, _ in transit_objects(b, t)]
                b.advance_until_event(run, waiting, [self._afford_at(t) for t in (0, 1)], watch)
                for t in (0, 1):
                    self.views[t].update(b, before[1][t], b.tick - t1, before[1][1 - t])
                woke = False
                for t in (0, 1):
                    if waiting[t] and self.busy[t] > b.tick and self._woken(t, before):
                        self.busy[t], woke = b.tick, True
                if woke:
                    break
            return max(1, b.tick - t0)
        while b.tick - t0 < ticks and not b.over:
            overdue = self._fire()
            before = self._snapshot()
            t1 = b.tick
            step = ticks - (b.tick - t0)
            nxt = self._next_fire()
            if self.wake_on_events or overdue:
                step = 1
            elif nxt is not None and nxt > b.tick:
                step = min(step, nxt - b.tick)
            b.advance(step)
            for t in (0, 1):
                self.views[t].update(b, before[1][t], b.tick - t1, before[1][1 - t])
            if not self.wake_on_events:
                continue
            woke = False
            for t in (0, 1):
                if self.busy[t] > b.tick and self._woken(t, before):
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
            if b.over and not b.crashed:        # a battle whose backend died has no result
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
                "acting": self._acting(team), "crashed": b.crashed}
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
