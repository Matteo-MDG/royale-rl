"""RL environment: observation layout, action masks, mirroring; with a battle backend
configured (rl/engine.py), also the gymnasium checker, a full match and determinism."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.cards import CardTable  # noqa: E402
from rl.decks import ARCHETYPES, DeckEntry, to_internal  # noqa: E402
from rl.engine import Player, Unit, backend_cmd  # noqa: E402
from rl.env import (CELLS, GRID_C, H, MAX_UNITS, N_ACTIONS, N_SCALARS, RESUME, UNIT_F, W, WAIT_BASE,  # noqa: E402
                    WAITS, Encoder)

CARDS = CardTable()
HOG = DeckEntry(to_internal(CARDS, ARCHETYPES["Hog 2.6 Cycle"]), "archetype", "hog")
PUMP = DeckEntry(["Elixir Collector", "ElixirGolem", "Knight", "Archer", "Fireball", "Zap", "Cannon", "Skeletons"],
                 "test", "pump")

try:
    backend_cmd()
    HAVE_BACKEND = True
except RuntimeError:
    HAVE_BACKEND = False


class FakeBattle:
    """The parts of EngineBattle the encoder reads."""
    FIRST_PLAY_TICK = 90

    def __init__(self, hand=("Knight", "Fireball", "Archer", "Cannon"), cost=(3, 4, 3, 3), elixir=5.0):
        self.tick, self.over, self.crashed = 100, False, False
        self.decks = (list(HOG.cards), list(HOG.cards))
        self.players = [Player(elixir, list(hand), list(cost), [0, 1, 2, 3], [4, 5, 6, 7]) for _ in (0, 1)]
        self.towers = [Unit(5000000 + i, i // 3, "Tower", x, y, 3000, 3000, tower=True)
                       for i, (x, y) in enumerate([(9000, 3000), (3500, 6500), (14500, 6500),
                                                   (9000, 29000), (3500, 25500), (14500, 25500)])]
        self.tower_max = [3000] * 6
        self.played = [[], []]
        self.units = list(self.towers) + [Unit(5000010, 0, "Knight", 9000, 8000, 600, 600),
                                          Unit(5000011, 1, "Minion", 4000, 20000, 100, 100, air=True)]

    def crowns(self):
        return [0, 0]

    def tower_fraction(self, team):
        return 1.0

    def free_elixir(self, team):
        return self.players[team].elixir

    def slot_ready(self, team, slot):
        return self.players[team].cost[slot] <= self.players[team].elixir


class Encoding(unittest.TestCase):
    def test_shapes(self):
        o = Encoder(CARDS).observe(FakeBattle(), 0)
        self.assertEqual(o["grid"].shape, (GRID_C, H, W))
        self.assertEqual(o["units"].shape, (MAX_UNITS, UNIT_F))
        self.assertEqual(o["unit_ids"].shape, (MAX_UNITS,))
        self.assertEqual(o["hand"].shape, (5,))
        self.assertEqual(o["opp"].shape, (8,))
        self.assertEqual(o["cycle"].shape, (3,))
        self.assertEqual(o["scalars"].shape, (N_SCALARS,))
        self.assertTrue((o["hand"][:4] > 0).all())

    def test_mirroring(self):
        b, enc = FakeBattle(), Encoder(CARDS)
        g0, g1 = enc.observe(b, 0)["grid"], enc.observe(b, 1)["grid"]
        # team 0's own towers (channel 3) at the bottom; team 1 sees its own there too
        self.assertGreater(g0[3, :16].sum(), 0)
        self.assertGreater(g1[3, :16].sum(), 0)
        self.assertEqual(g0[3, 16:].sum(), 0)

    def test_mask(self):
        b, enc = FakeBattle(elixir=3.0), Encoder(CARDS)
        m = enc.action_mask(b, 0)
        self.assertEqual(m.shape, (N_ACTIONS,))
        self.assertTrue(m[0])
        self.assertFalse(m[1])
        self.assertTrue(m[WAIT_BASE:RESUME].all())                        # timed waits are always legal
        self.assertFalse(m[RESUME])                                       # nothing to resume
        self.assertTrue(enc.action_mask(b, 0, wait_left=4)[RESUME])
        knight = m[2:2 + CELLS].reshape(H, W)
        self.assertTrue(knight[9].all() and not knight[20].any())       # own half only
        self.assertEqual(np.flatnonzero(knight[0]).tolist(), list(range(6, 12)))   # the 6 tiles behind the king
        self.assertFalse(knight[1:5, 7:11].any())                         # the king tower's tiles
        self.assertFalse(knight[5:8, 2:5].any() or knight[5:8, 13:16].any())   # princess towers standing
        self.assertTrue(knight[15, 2:4].all() and not knight[15, 5:13].any())  # bridge ends, not the river
        self.assertFalse(m[2 + CELLS:2 + 2 * CELLS].any())               # Fireball unaffordable at 3
        b.players[0].elixir = 10.0
        fire = enc.action_mask(b, 0)[2 + CELLS:2 + 2 * CELLS]
        self.assertTrue(fire.all())                                      # a spell goes anywhere

    def test_decode_round_trip(self):
        enc = Encoder(CARDS)
        a = 2 + 1 * CELLS + 7 * W + 4
        self.assertEqual(enc.decode(0, a), (1, 4500, 7500))
        self.assertEqual(enc.decode(1, a), (1, 4500, 32000 - 7500))
        self.assertEqual(enc.decode(0, WAIT_BASE + 3), ("wait", WAITS[3]))
        self.assertEqual(enc.decode(0, RESUME), ("resume",))


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class WithBackend(unittest.TestCase):
    def test_gymnasium_checker(self):
        from gymnasium.utils.env_checker import check_env
        from rl.env import ClashEnv
        env = ClashEnv(seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check_env(env, skip_render_check=True)
        env.close()

    def test_full_match(self):
        from rl.agents import HeuristicAgent, RandomAgent, play_match
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=1)
        w, info = play_match(HeuristicAgent(seed=1), RandomAgent(seed=2), env, seed=1)
        self.assertTrue(env.battle.over)
        self.assertIn(w, (0, 1, None))
        self.assertGreater(info["t_ms"], 60000)
        env.close()

    def test_wait_action(self):
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=4)
        obs, info = env.reset(seed=4)
        t0 = env.battle.tick
        obs, _, _, info = env.step([WAIT_BASE + WAITS.index(20), WAIT_BASE + WAITS.index(1)])
        self.assertFalse(info[0]["acting"])           # player 0 waits 20 ticks
        self.assertTrue(info[1]["acting"])            # player 1 waited one
        self.assertEqual(env.battle.tick, t0 + 1)
        while not info[0]["acting"]:
            obs, _, _, info = env.step([0, 0])
        self.assertEqual(env.battle.tick, t0 + 20)
        env.close()

    def test_wait_ends_on_enemy_play(self):
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=6)
        obs, info = env.reset(seed=6)
        b = env.battle
        self.assertFalse(any(env.action_masks()[1][2:WAIT_BASE]))     # no plays before the battle takes them
        while b.tick < b.FIRST_PLAY_TICK:
            obs, _, _, info = env.step([0, 0])
        slot = next(s for s in range(4) if env.cards.kind(b.players[1].hand[s]) != "spell" and b.slot_ready(1, s))
        play = 2 + slot * CELLS + 8 * W + 9                      # player 1, its own half
        seen = lambda: {u.id for u in b.units if u.team == 1 and not u.tower}
        obs, _, _, info = env.step([WAIT_BASE + WAITS.index(20), play])
        t_play = b.tick
        while not seen():
            self.assertLess(b.tick, t_play + 60)
            if info[0]["acting"]:
                obs, _, _, info = env.step([WAIT_BASE + WAITS.index(20), 0])
            else:
                obs, _, _, info = env.step([0, 0])
        self.assertTrue(info[0]["acting"])                     # woken on the tick it appeared
        env.close()

    def test_resume_after_event(self):
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=7)
        obs, info = env.reset(seed=7)
        b = env.battle
        while b.tick < b.FIRST_PLAY_TICK + 5:
            obs, _, _, info = env.step([WAIT_BASE, WAIT_BASE])
        slot = next(s for s in range(4) if b.slot_ready(1, s))
        obs, _, _, info = env.step([WAIT_BASE + WAITS.index(30), 2 + slot * CELLS + 8 * W + 9])
        t_end = b.tick - 1 + 30
        while not info[0]["acting"]:
            obs, _, _, info = env.step([0, 0])
        self.assertLess(b.tick, t_end)                # woken early by player 1's card
        self.assertEqual(round(obs[0]["scalars"][26] * WAITS[-1]), t_end - b.tick)
        self.assertTrue(env.action_masks()[0][RESUME])
        obs, _, _, info = env.step([RESUME, 0])
        while not info[0]["acting"]:
            obs, _, _, info = env.step([0, 0])
        self.assertLessEqual(b.tick, t_end)
        env.close()

    def test_opponent_view(self):
        """Counting from the plays alone matches the opponent's real elixir and cycle."""
        self._count(HOG)

    def test_opponent_view_collector_and_elixir_golem(self):
        """... also with Elixir Collectors and Elixir Golems on the board (seed 8 has a Zap that
        stuns a Collector and delays its production: the drop is counted when it shows)."""
        views = self._count(PUMP)
        self.assertTrue(all(v.bonus > 0 for v in views))

    def _count(self, deck, tolerance=0.05):
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=8)
        obs, info = env.reset(seed=8, decks=(deck, deck))
        b, bots, worst = env.battle, (HeuristicAgent(seed=1), HeuristicAgent(seed=2)), 0.0
        checked = 0
        while not b.over and b.tick < 3600:
            m = env.action_masks()
            obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else 0
                                           for t in (0, 1)])
            for t in (0, 1):
                v = env.views[t]
                worst = max(worst, abs(v.elixir - b.players[1 - t].elixir))
                if len(b.played[1 - t]) >= 4:
                    deck, q = b.decks[1 - t], b.players[1 - t].queue
                    self.assertEqual(v.cards()[:4][::-1], [deck[i] for i in q[-4:]])   # back of the cycle
                    checked += 1
        self.assertLess(worst, tolerance)
        self.assertGreater(checked, 0)
        env.close()
        return env.views

    def test_own_cycle(self):
        """The cards the player knows after its next card are the engine's real queue."""
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=6)
        obs, info = env.reset(seed=6)
        b, bots, checked, unknown_at_start = env.battle, (HeuristicAgent(seed=1), HeuristicAgent(seed=2)), 0, None
        while not b.over and b.tick < 2400:
            for t in (0, 1):
                o, pl = env.enc.observe(b, t), b.players[t]
                if unknown_at_start is None:
                    unknown_at_start = int((o["cycle"] == 0).sum())
                if len(pl.queue) != 4 or "-" in pl.hand:
                    continue                                    # a card on its way: the queue is moving
                real = [env.enc.vocab.card_id[b.decks[t][i]] for i in pl.queue[1:4]]
                for k in range(3):
                    if o["cycle"][k]:
                        self.assertEqual(o["cycle"][k], real[k])
                        checked += 1
            m = env.action_masks()
            obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else 0 for t in (0, 1)])
        self.assertEqual(unknown_at_start, 3)                   # nothing played yet: all three unknown
        self.assertGreater(checked, 50)
        env.close()

    def test_masked_plays_are_taken(self):
        """Every play the mask allows is taken by the backend (none refused), for both teams,
        with decks covering troops, buildings, spells and a card that can go anywhere."""
        from rl.agents import RandomAgent
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        deck0 = DeckEntry(["Knight", "Minions", "Cannon", "Fireball", "Miner", "Xbow", "Heal", "BarbLog"], "test")
        deck1 = DeckEntry(["Archer", "Giant", "Tesla", "Zap", "GoblinDrill", "RoyalDelivery", "Mirror", "Musketeer"], "test")
        for seed in (3, 4):
            env = TwoPlayerEnv(seed=seed)
            bots = (RandomAgent(act_prob=0.6, seed=seed), RandomAgent(act_prob=0.6, seed=seed + 1))
            obs, info = env.reset(seed=seed, decks=(deck0, deck1) if seed == 3 else (deck1, deck0))
            b = env.battle
            while not b.over and b.tick < 2400:
                m = env.action_masks()
                obs, _, _, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else 0 for t in (0, 1)])
            self.assertGreater(sum(len(p) for p in b.played), 20)
            self.assertEqual(b.refused, [])
            env.close()

    def test_deterministic(self):
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        runs = []
        for _ in range(2):
            env = TwoPlayerEnv(seed=5)
            obs, info = env.reset(seed=5)
            bots = (HeuristicAgent(seed=1), HeuristicAgent(seed=2))
            for _ in range(200):
                m = env.action_masks()
                obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) for t in (0, 1)])
                if done:
                    break
            runs.append((env.battle.tick, [(u.name, u.x, u.y, u.hp) for u in env.battle.units]))
            env.close()
        self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
