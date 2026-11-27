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
from rl.env import CELLS, GRID_C, H, MAX_UNITS, N_ACTIONS, N_SCALARS, UNIT_F, W, Encoder  # noqa: E402

CARDS = CardTable()
HOG = DeckEntry(to_internal(CARDS, ARCHETYPES["Hog 2.6 Cycle"]), "archetype", "hog")

try:
    backend_cmd()
    HAVE_BACKEND = True
except RuntimeError:
    HAVE_BACKEND = False


class FakeBattle:
    """The parts of EngineBattle the encoder reads."""

    def __init__(self, hand=("Knight", "Fireball", "Archer", "Cannon"), cost=(3, 4, 3, 3), elixir=5.0):
        self.tick, self.over = 100, False
        self.decks = (list(HOG.cards), list(HOG.cards))
        self.players = [Player(elixir, list(hand), list(cost), [0, 1, 2, 3], [4, 5, 6, 7]) for _ in (0, 1)]
        self.towers = [Unit(5000000 + i, i // 3, "Tower", x, y, 3000, 3000, tower=True)
                       for i, (x, y) in enumerate([(9000, 3000), (3500, 6500), (14500, 6500),
                                                   (9000, 29000), (3500, 25500), (14500, 25500)])]
        self.tower_max = [3000] * 6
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
        knight = m[2:2 + CELLS].reshape(H, W)
        self.assertTrue(knight[5].all() and not knight[20].any())       # own half only
        self.assertFalse(m[2 + CELLS:2 + 2 * CELLS].any())               # Fireball unaffordable at 3
        b.players[0].elixir = 10.0
        fire = enc.action_mask(b, 0)[2 + CELLS:2 + 2 * CELLS]
        self.assertTrue(fire.all())                                      # a spell goes anywhere

    def test_decode_round_trip(self):
        enc = Encoder(CARDS)
        a = 2 + 1 * CELLS + 7 * W + 4
        self.assertEqual(enc.decode(0, a), (1, 4500, 7500))
        self.assertEqual(enc.decode(1, a), (1, 4500, 32000 - 7500))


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
