"""Search ahead (user 2026-12-15): the searches (rl/search.py) take ~2.5 s on a PC of its own (tile
search 1.6 s, wait-vs-play 0.9 s), too slow to run when the AI decides in a live game. So, as a
live game's background search would, it searches all the time, each plan `lead` ticks ahead of
the moment it is for, and the AI uses a plan when that moment comes:

  * which moment: the tick the next card in hand becomes affordable (afford_tick: from the bar now,
    the refill - rl.env.REFILL, single / double / triple elixir - and the player's own Elixir
    Collectors' drops by their spawn clock, 1 elixir every 15 s in the game files) when that is at
    least `lead` ticks off, else `lead` ticks from now. What can't be foreseen - elixir from the
    opponent's Elixir Golem pieces dying (1 / 0.5 / 0.5 to their opponent), a Collector's 1 when it
    is destroyed - leaves the bar off what was foreseen, and the plan unused;
  * the plan: a fork of the battle (fresh dice, the opponent's cards not landed yet hidden, as the
    searches' copies) run on to its moment with both sides waiting; there the network's own move
    and the searches' (wait-vs-play, then tiles for the card it plays) are worked out. The next
    plan starts once its moment has passed (one search at a time, as on one PC);
  * at a decision within LATE ticks of a plan's moment the plan's move is played if it is still
    fresh (neither side played since it started, the bar as foreseen) and legal; a fresh plan that
    plays a card ends a wait the player is in (a live player acts when its search says so); every
    other decision is the network's own, unsearched (in a live game a search then would delay it).

In an exam (rl/exam.py, "+ahead:L<lead ticks>" with "+choice"/"+search") the battle waits while a
plan is worked out, as for any search; what a live game adds - each plan's state is `lead` ticks
old when it is used - is played out exactly by the rules above."""
from __future__ import annotations

import math
import random

from .env import PLAY_BASE, TICK_MS, WAIT, refill

COLLECTOR = "ElixirCollector"
COLLECTOR_TICKS = 15000 // TICK_MS          # (ManaGenerateTimeMs 15000, ManaCollectAmount 1)
LATE = 20                                   # (a decision this many ticks after the foreseen moment doesn't use its plan)


def free_now(b, team: int) -> float:
    """The elixir the player can spend now: the bar, less what plays on their way still hold."""
    pl = b.players[team]
    held = max(0, math.floor(pl.elixir) - pl.spend) if pl.spend is not None else 0
    return pl.elixir - held


def afford_tick(b, team: int, cost: float, horizon: int = 400) -> int | None:
    """The first tick `team` can spend `cost` elixir, foreseen from the bar now, the refill and its
    own Elixir Collectors' drops (None: not within `horizon` ticks)."""
    m = free_now(b, team)
    if m >= cost:
        return b.tick
    drops = []
    for u in b.units:
        if u.team == team and u.name == COLLECTOR and u.spawn >= 0:
            first = b.tick + max(1, math.ceil(u.spawn / TICK_MS))
            drops += list(range(first, b.tick + horizon + 1, COLLECTOR_TICKS))
    drops = sorted(drops)
    t, i = b.tick, 0
    while t < b.tick + horizon:
        t += 1
        m = min(10.0, m + refill(t - 1, t))
        while i < len(drops) and drops[i] <= t:
            m = min(10.0, m + 1)
            i += 1
        if m >= cost - 1e-6:
            return t
    return None


def next_moment(b, team: int) -> int | None:
    """The tick the next card in hand that can't be played now becomes affordable (None: every card
    already is, or none within reach)."""
    pl = b.players[team]
    free = free_now(b, team)
    ticks = [afford_tick(b, team, c) for c in pl.cost if c > free + 1e-6]
    ticks = [t for t in ticks if t is not None and t > b.tick]
    return min(ticks) if ticks else None


class Ahead:
    """One player's search-ahead in a battle (see the top). me: the player's network agent
    (obs, mask, info) -> move; choice / search: its rl.search ChoiceSearch / TileSearch, or None."""

    def __init__(self, lead: int, me, choice=None, search=None, seed: int = 0):
        self.lead, self.me, self.choice, self.search = lead, me, choice, search
        self.rng = random.Random(seed)
        self.plan = None
        self.stats = {"plans": 0, "moment": 0, "used": 0, "changed": 0, "woke": 0, "kept_waiting": 0, "stale_opp": 0, "stale_own": 0,
                      "stale_elixir": 0, "missed": 0, "illegal": 0}

    def _fresh(self, b, team: int) -> bool:
        p = self.plan
        return (len(b.played[1 - team]) == p["opp"] and len(b.played[team]) == p["own"]
                and abs(free_now(b, team) - p["elixir"]) <= 0.5)

    def step(self, env, team: int):
        """Called at every step of the battle. Searching never stops, as a live game's background
        search would not: when the last plan's time has come (its result long since ready), the
        next starts, aimed at the moment the next card becomes affordable when that is at least
        `lead` ticks off, else at `lead` ticks from now (a decision about then)."""
        b = env.battle
        if b.over:
            return
        if self.plan is not None:
            if b.tick < self.plan["at"]:
                return                           # (still being worked out, or waiting for its moment)
            if b.tick <= self.plan["at"] + LATE and not self.plan["done"]:
                move = self.plan.get("move")
                if move is not None and move >= PLAY_BASE and not env._acting(team) and self._fresh(b, team):
                    # (a play ready for now while the player sits in a wait it chose earlier: a live
                    # player acts on it then, so the wait ends here and it decides on the next tick)
                    env.busy[team] = b.tick
                    self.stats["woke"] += 1
                return                           # (its moment: a decision may still use it)
            if not self.plan["done"]:
                move = self.plan.get("move")
                if move is not None and move < PLAY_BASE and not env._acting(team):
                    self.stats["kept_waiting"] += 1   # (it said wait and the player was waiting anyway)
                else:
                    self.stats["missed"] += 1    # (no decision of the player's around its moment)
            self.plan = None
        at = next_moment(b, team)
        moment = at is not None and at - b.tick >= self.lead
        if not moment:
            at = b.tick + self.lead
        self.plan = {"at": at, "start": b.tick, "opp": len(b.played[1 - team]), "own": len(b.played[team]),
                     "done": False}
        self.stats["plans"] += 1
        self.stats["moment"] += moment
        self.plan.update(self._work_out(env, team, at))

    def _work_out(self, env, team: int, at: int) -> dict:
        from .search import choice_worth_searching, copy_env
        base = copy_env(env, env.battle.fork(seed=self.rng.randrange(1, 2 ** 31), hide=1 - team))
        try:
            while not base.battle.over and base.battle.tick < at:
                base.step((WAIT, WAIT), observe=False)
            if base.battle.over:
                return {"move": None}
            obs, mask, info = base._obs(team), base._mask(team), base._info(team)
            a = net = int(self.me(obs, mask, info))
            if self.choice is not None and choice_worth_searching(mask):
                a = self.choice.choose(base, team, obs, mask, a)
            if self.search is not None:
                a = self.search.choose(base, team, obs, mask, a)
            return {"move": int(a), "net": net, "elixir": free_now(base.battle, team)}
        finally:
            base.close()

    def decide(self, env, team: int, mask, action: int) -> int:
        """The move at a decision: the plan's when its moment has come (within LATE ticks), it is
        still fresh (nobody played since it started, the bar as foreseen) and legal (see the top);
        else `action`, the network's own."""
        p, b = self.plan, env.battle
        if p is None or p["done"] or b.tick < p["at"] or b.tick > p["at"] + LATE:
            return action
        p["done"] = True
        if p.get("move") is None:
            return action
        if len(b.played[1 - team]) != p["opp"]:
            self.stats["stale_opp"] += 1
            return action
        if len(b.played[team]) != p["own"]:
            self.stats["stale_own"] += 1         # (it played something itself meanwhile)
            return action
        if abs(free_now(b, team) - p["elixir"]) > 0.5:
            self.stats["stale_elixir"] += 1      # (elixir it couldn't foresee: Elixir Golem pieces, a Collector destroyed)
            return action
        if not mask[p["move"]]:
            self.stats["illegal"] += 1
            return action
        self.stats["used"] += 1
        self.stats["changed"] += p["move"] != action
        return p["move"]
