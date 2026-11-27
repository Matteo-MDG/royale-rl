"""Gymnasium environments around a battle backend (rl/engine.py: an external battle program).

ClashEnv       single-agent: the learner plays one side, `opponent` plays the other.
TwoPlayerEnv   both sides act every step (simultaneous self-play).

Everything is from the acting player's point of view: the board is mirrored for the
team-1 player so "my king" is always at the bottom and one policy can play both sides.
Hidden information stays hidden: neither the opponent's hand nor their elixir is observed.

Observation (dict):
  grid     float32 (C, 32, 18)  per-tile HP sums: own / enemy x ground / air / building / tower,
                                then own / enemy unit counts
  units    float32 (64, F)      per-unit features (position, HP, flags)
  unit_ids int64   (64,)        unit identity index (hashed name, 0 = padding), for embeddings
  hand     int64   (5,)         card index of the 4 hand cards + next card
  scalars  float32 (S,)         elixir, clock, crowns, tower HP, hand costs/affordability

Action (Discrete):  0 = wait, 1 = ability (not used yet, always masked),
                    2 + slot * 576 + row * 18 + col = play hand[slot] at tile (col, row)
action_masks() -> bool array marking legal actions (use with masked policies).
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass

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
N_ACTIONS = 2 + N_SLOTS * CELLS
MAX_UNITS = 64
GRID_C = 10
UNIT_F = 10
N_SCALARS = 26
N_UNIT_IDS = 1024
TICK_MS = 50
REGULATION_TICKS = 180 * 1000 // TICK_MS


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = 0.0
    tower_damage: float = 1.0     # x fraction of the enemy's total tower HP removed (minus own lost)
    crown: float = 0.0            # bonus per crown taken (minus crowns lost)
    elixir_waste: float = 0.0     # penalty per second spent at full elixir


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

    def observe(self, b: EngineBattle, team: int) -> dict:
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
        for i, (_, _, u, vy, own) in enumerate(rows[:MAX_UNITS]):
            units[i] = [u.x / ARENA_W, vy / ARENA_H, u.hp / max(1, u.max_hp), u.hp / 1000.0, float(own),
                        float(u.air), float(u.building), float(u.tower), u.max_hp / 1000.0, 1.0]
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
        return {"grid": grid, "units": units, "unit_ids": ids, "hand": hand, "scalars": sc}

    # ------------------------------------------------------------------ actions
    def decode(self, team: int, action: int):
        """-> None (wait) | ("ability",) | (slot, x, y) in arena coordinates."""
        if action <= 0:
            return None
        if action == 1:
            return ("ability",)
        slot, cell = divmod(action - 2, CELLS)
        row, col = divmod(cell, W)
        return slot, col * TILE + TILE // 2, self.view_y(team, row * TILE + TILE // 2)

    def placement(self, b: EngineBattle, team: int, kind: str) -> np.ndarray:
        """(H, W) tiles a card of this kind may go on, in the player's view: spells anywhere;
        troops and buildings on the own half, and in the enemy's half up to four rows past the
        river on a side whose enemy princess tower has fallen."""
        if kind == "spell":
            return np.ones((H, W), bool)
        m = np.zeros((H, W), bool)
        m[1:15, :] = True
        enemy = b.towers[3 * (1 - team):3 * (1 - team) + 3]
        for tw in enemy[1:]:
            if tw.hp <= 0:
                cols = slice(0, W // 2) if tw.x < ARENA_W // 2 else slice(W // 2, W)
                m[15:21, cols] = True
        return m

    def action_mask(self, b: EngineBattle, team: int) -> np.ndarray:
        mask = np.zeros(N_ACTIONS, bool)
        mask[0] = True
        if b.over:
            return mask
        pl = b.players[team]
        for s, c in enumerate(pl.hand[:4]):
            if not b.slot_ready(team, s):
                continue
            p = self.placement(b, team, self.cards.kind(c)).reshape(-1)
            mask[2 + s * CELLS:2 + (s + 1) * CELLS] = p
        return mask


def observation_space(enc: Encoder) -> spaces.Dict:
    return spaces.Dict({
        "grid": spaces.Box(0, np.inf, (GRID_C, H, W), np.float32),
        "units": spaces.Box(-1, np.inf, (MAX_UNITS, UNIT_F), np.float32),
        "unit_ids": spaces.Box(0, len(enc.vocab.units), (MAX_UNITS,), np.int64),
        "hand": spaces.Box(0, len(enc.vocab.cards), (5,), np.int64),
        "scalars": spaces.Box(-np.inf, np.inf, (N_SCALARS,), np.float32),
    })


class _Base:
    def __init__(self, cards: CardTable | None = None, deck_pool: DeckPool | None = None, *,
                 frame_skip: int = 5, level: int | None = None, reward: RewardConfig | None = None,
                 seed: int | None = None, max_ticks: int = 12000):
        self.cards = cards or CardTable()
        self.pool = deck_pool or DeckPool.default(self.cards)
        self.enc = Encoder(self.cards)
        self.frame_skip, self.level, self.max_ticks = frame_skip, level, max_ticks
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

    def _score(self):
        b = self.battle
        return ([b.tower_fraction(0), b.tower_fraction(1)], b.crowns())

    def _apply(self, team, action):
        """Action index -> wait / ability / card play; -> whether the play was sent."""
        d = self.enc.decode(team, int(action))
        if d is None or d == ("ability",):
            return False
        return self.battle.play(team, *d)

    def _advance_and_reward(self):
        """frame_skip ticks, then [reward of team 0, reward of team 1]."""
        b, rc = self.battle, self.rcfg
        full = [b.players[t].elixir >= 10 for t in (0, 1)]
        b.advance(self.frame_skip)
        (f0, c0), (f1, c1) = self._last, self._score()
        self._last = (f1, c1)
        out = []
        for t in (0, 1):
            o = 1 - t
            r = rc.tower_damage * ((f0[o] - f1[o]) - (f0[t] - f1[t]))
            r += rc.crown * ((c1[t] - c0[t]) - (c1[o] - c0[o]))
            if full[t]:
                r -= rc.elixir_waste * self.frame_skip * TICK_MS / 1000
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
                "opp_deck": self.decks[1 - team].label or self.decks[1 - team].source, "team": team}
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
        return self.enc.observe(self.battle, self.me), self._info(self.me, with_battle=False)

    def action_masks(self):
        return self.enc.action_mask(self.battle, self.me)

    def step(self, action):
        b, me, op = self.battle, self.me, 1 - self.me
        self._apply(me, action)
        oa = self.opponent(self.enc.observe(b, op), self.enc.action_mask(b, op), self._info(op))
        self._apply(op, oa)
        r = self._advance_and_reward()[me]
        return self.enc.observe(b, me), r, b.over, False, self._info(me, with_battle=False)


class TwoPlayerEnv(_Base):
    """Both players act each step: step((a0, a1)) -> (obs, rewards, done, info) per player."""

    def reset(self, seed=None, decks=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self._new_battle(decks)
        return [self.enc.observe(self.battle, t) for t in (0, 1)], [self._info(t) for t in (0, 1)]

    def action_masks(self):
        return [self.enc.action_mask(self.battle, t) for t in (0, 1)]

    def step(self, actions):
        for t in (0, 1):
            self._apply(t, actions[t])
        rew = self._advance_and_reward()
        obs = [self.enc.observe(self.battle, t) for t in (0, 1)]
        return obs, rew, self.battle.over, [self._info(t) for t in (0, 1)]


def make_env(seed=0, **kw):
    """Factory for gymnasium.vector.AsyncVectorEnv([lambda: make_env(i) for i in range(n)])."""
    return ClashEnv(seed=seed, **kw)
