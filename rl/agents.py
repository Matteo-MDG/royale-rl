"""Baseline agents and evaluation.

Agents are callables: agent(obs, mask, info) -> action index. `info["battle"]`, `info["team"]`
and `info["encoder"]` give rule-based agents the full battle state; learned agents should only
use `obs` and `mask`.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .env import ABILITY, PLAY_BASE, TILE, WAIT, W, TwoPlayerEnv, play_action, tile_mask


def _action(slot: int, col: int, row: int) -> int:
    return play_action(slot, col, row)          # played now (the rule-based bots don't schedule)


def _nearest(mask, slot: int, col: int, row: int) -> int | None:
    """The action that plays `slot` on the allowed tile nearest (col, row), or None if it has none
    (the wanted tile itself may be a tower's, the river's...)."""
    a = _action(slot, col, row)
    if mask[a]:
        return a
    cells = np.flatnonzero(tile_mask(mask, slot))
    if len(cells) == 0:
        return None
    r, c = np.divmod(cells, W)
    best = int(cells[np.argmin((r - row) ** 2 + (c - col) ** 2)])
    return play_action(slot, int(best % W), int(best // W))


class _Bot:
    def __init__(self, seed: int | None):
        self.rng = random.Random(seed)

    def seed(self, seed: int | None):
        self.rng = random.Random(seed)


class RandomAgent(_Bot):
    """Uniform over legal actions, but waits most of the time (so it doesn't spam)."""

    def __init__(self, act_prob: float = 0.05, seed: int | None = None):
        super().__init__(seed)
        self.act_prob = act_prob

    def __call__(self, obs, mask, info):
        legal = np.flatnonzero(mask[PLAY_BASE:])           # the plays
        if len(legal) == 0 or self.rng.random() >= self.act_prob:
            return WAIT
        return int(PLAY_BASE + legal[self.rng.randrange(len(legal))])


class HeuristicAgent(_Bot):
    """Simple rules a beginner would follow:
      * defend: when enemies cross onto my half, drop a card next to the closest one
                (a spell on clumps of 3+);
      * attack: at high elixir, play a troop at a bridge, tanks first;
      * a champion's or hero's ability: pressed once an enemy troop or building is within
        ABILITY_NEAR of the unit (when the game would take the press).
    """
    ABILITY_NEAR = 5000

    def __init__(self, attack_at: float = 8.5, think_ms: int = 500, seed: int | None = None):
        super().__init__(seed)
        self.attack_at, self.think_ms = attack_at, think_ms
        self._next_ms = 0

    def __call__(self, obs, mask, info):
        b, team, enc = info["battle"], info["team"], info["encoder"]
        if info["t_ms"] < self._next_ms:
            return WAIT
        self._next_ms = info["t_ms"] + self.think_ms
        if info["t_ms"] == 0:
            self._next_ms = self.think_ms
        pl = b.players[team]
        if mask[ABILITY]:
            for u in b.ability_units(team):
                if any(math.hypot(v.x - u.x, v.y - u.y) < self.ABILITY_NEAR
                       for v in b.units if v.team != team and not v.tower):
                    return ABILITY
        slots = [s for s in range(4) if tile_mask(mask, s).any()]
        if not slots:
            return WAIT
        kinds = {s: enc.cards.kind(pl.hand[s]) for s in slots}
        enemies = [u for u in b.units if u.team != team and not u.tower]
        view = lambda u: (enc.view_x(team, u.x), enc.view_y(team, u.y))
        threats = sorted((u for u in enemies if view(u)[1] < 16000), key=lambda u: view(u)[1])
        # a spell on a clump of 3+ enemies
        for s in slots:
            if kinds[s] != "spell":
                continue
            for u in enemies:
                ux, uy = view(u)
                near = sum(1 for v in enemies if math.hypot(v.x - u.x, v.y - u.y) < 2500)
                if near >= 3:
                    a = _action(s, min(W - 1, ux // TILE), min(31, uy // TILE))
                    if mask[a]:
                        return a
        troops = [s for s in slots if kinds[s] != "spell"]
        if threats and troops:
            ux, uy = view(threats[0])
            s = min(troops, key=lambda k: pl.cost[k] if k < len(pl.cost) else 0)
            row = max(1, min(14, uy // TILE - 2))
            a = _nearest(mask, s, min(W - 1, ux // TILE), row)
            if a is not None:
                return a
        if pl.elixir >= self.attack_at and troops:
            s = max(troops, key=lambda k: pl.cost[k] if k < len(pl.cost) else 0)
            col = 3 if self.rng.random() < 0.5 else 14
            a = _nearest(mask, s, col, 13)
            if a is not None:
                return a
        return WAIT


def play_match(agent0, agent1, env: TwoPlayerEnv | None = None, decks=None, seed=None, start=None, on_step=None):
    """One full battle. Returns (winner or None, info). start: a recorded battle's plays to replay
    before the agents take over (TwoPlayerEnv.reset; env.start_matched says whether it replayed).
    on_step: called with the env at every step, before the agents decide (rl/ahead.py)."""
    env = env or TwoPlayerEnv(seed=seed)
    obs, info = env.reset(seed=seed, decks=decks, start=start)
    for a in (agent0, agent1):
        if hasattr(a, "_next_ms"):
            a._next_ms = 0
    done = False
    while not done:
        if on_step is not None:
            on_step(env)
        masks = env.action_masks()
        a = tuple(ag(obs[t], masks[t], info[t]) if info[t]["acting"] else 0
                  for t, ag in enumerate((agent0, agent1)))
        obs, _, done, info = env.step(a)
    w = env.battle.winner()
    return (None if w in (None, -1) else w), info[0]


def _decks(stage, seed):
    return stage.sample(random.Random(seed)) if stage is not None else None


def evaluate(agent_a, agent_b, games: int = 20, seed: int = 0, env: TwoPlayerEnv | None = None, stage=None) -> dict:
    """Win rate of agent_a vs agent_b, alternating sides. stage: an rl.decks.DeckStage (default: the env's pool)."""
    env = env or TwoPlayerEnv(seed=seed)
    wins = losses = draws = 0
    for g in range(games):
        if g % 2 == 0:
            w, _ = play_match(agent_a, agent_b, env, decks=_decks(stage, seed + g), seed=seed + g)
            a_won, b_won = w == 0, w == 1
        else:
            w, _ = play_match(agent_b, agent_a, env, decks=_decks(stage, seed + g), seed=seed + g)
            a_won, b_won = w == 1, w == 0
        wins += a_won
        losses += b_won
        draws += not (a_won or b_won)
    return {"games": games, "wins": wins, "losses": losses, "draws": draws,
            "win_rate": (wins + 0.5 * draws) / games}
