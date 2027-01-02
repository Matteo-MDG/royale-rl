"""RL environment: observation layout, action masks, mirroring; with a battle backend
configured (rl/engine.py), also the gymnasium checker, a full match and determinism."""
import os
import sys
import unittest
import warnings
from pathlib import Path

# (many tests compare answers number by number: full precision, whichever test runs first. Those about half
# precision ask for it themselves)
os.environ.setdefault("ROYALE_SERVE_HALF", "0")

import math

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def viewer_page() -> str:
    """tools/viewer.html with its graphs (tools/viewer_metrics.js, kept apart since 2026-12-14 so an open
    page swaps in changed graphs without a refresh)."""
    return ((ROOT / "tools" / "viewer.html").read_text(encoding="utf-8") + "\n" +
            (ROOT / "tools" / "viewer_metrics.js").read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT))

from rl.cards import CardTable  # noqa: E402
from rl.decks import ARCHETYPES, DeckEntry, to_internal  # noqa: E402
from rl.engine import Player, Unit, backend_cmd  # noqa: E402
from rl.env import (CELLS, GRID_C, H, MAX_UNITS, N_ACTIONS, N_SCALARS, UNIT_F, W,  # noqa: E402
                    ABILITY, ABILITY2, IDLE_WAIT, PLAY_BASE, SAVE_BASE, WAIT, WAITS, Encoder, play_action, tile_mask, wait_action)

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
        self.towers = [Unit(5000000 + i, i // 3, "PrincessTower" if i % 3 else "KingTower", x, y, 3000, 3000, tower=True)
                       for i, (x, y) in enumerate([(9000, 3000), (3500, 6500), (14500, 6500),
                                                   (9000, 29000), (3500, 25500), (14500, 25500)])]
        self.tower_max = [3000] * 6
        self.played = [[], []]
        self.units = list(self.towers) + [Unit(5000010, 0, "Knight", 9000, 8000, 600, 600),
                                          Unit(5000011, 1, "Minion", 4000, 20000, 100, 100, air=True)]
        # drop zones as the backend reports them: the own half for troops, anywhere for a spell
        own = np.zeros((H, W), bool)
        own[:15] = True
        self.zones = [[np.ones((H, W), bool) if CARDS.placement(c) == "spell" else own.copy() for c in hand]
                      for _ in (0, 1)]

    def crowns(self):
        return [0, 0]

    def tower_fraction(self, team):
        return 1.0

    pending = ([], [])

    def mirrored(self, team):
        return None

    def free_elixir(self, team):
        return self.players[team].elixir

    def slot_ready(self, team, slot):
        return self.players[team].cost[slot] <= self.players[team].elixir

    def ability_units(self, team):
        return []


class ReplayFrames(unittest.TestCase):
    def test_pieces_with_no_hp_are_recorded(self):
        """The viewer's frames carry death bombs / bottles (battle.bombs, no HP: -1) as units."""
        from types import SimpleNamespace
        from rl.replay import frame_of
        b = FakeBattle()
        b.bombs = [Unit(5000020, 1, "BalloonBomb", 9000, 9000, -1, -1, state=4)]
        units = frame_of(SimpleNamespace(battle=b), [])["units"]
        self.assertEqual(len(units), len(b.units) + 1)
        bomb = next(u for u in units if u[0] == 5000020)
        self.assertEqual((bomb[1], bomb[2], bomb[5], bomb[9], bomb[10]), (1, "BalloonBomb", -1, 0, 4))
        del b.bombs                              # (a battle without the list: units alone)
        self.assertEqual(len(frame_of(SimpleNamespace(battle=b), [])["units"]), len(b.units))


class DeckEras(unittest.TestCase):
    def test_exam_spec_follows_the_snapshot_era(self):
        """A snapshot is examined on the lists it trained with: the spec as at its update, tagged."""
        from rl.cards import CardTable
        from rl.decks import ARCHETYPES, DECK_CHANGES, DeckStage, era_spec, now_spec, plain_spec
        spec = "archetypes:Golem Beatdown|Miner WB"
        first = min(u for u, _, _ in DECK_CHANGES)
        old = era_spec(spec, first - 1)
        self.assertTrue(old.startswith("archetypes@0:"))
        self.assertIn("Miner Poison Control", old)                 # (renamed at 8732: its old name)
        self.assertEqual(plain_spec(now_spec(spec)), spec)
        self.assertEqual(era_spec("pool", 5), "pool")
        cards = CardTable()
        then = {d.label: d.cards for d in DeckStage.parse(old, cards).decks}
        now = {d.label: d.cards for d in DeckStage.parse(now_spec(spec), cards).decks}
        self.assertIn("BarbLog", then["Golem Beatdown"])            # (Barbarian Barrel before 8808)
        self.assertIn("Zap", now["Golem Beatdown"])
        self.assertIn("InfernoTower", then["Miner Poison Control"])
        self.assertEqual(sorted(now), sorted(["Golem Beatdown", "Miner WB"]))
        # renamed twice (Miner Poison Control -> WB Miner Poison -> Miner WB, 2026-12-02):
        # back one step at a time
        mid = era_spec(spec, max(u for u, _, _ in DECK_CHANGES) - 1)
        self.assertIn("WB Miner Poison", mid)
        then2 = {d.label: d.cards for d in DeckStage.parse(mid, cards).decks}
        self.assertIn("RoyalDelivery", then2["WB Miner Poison"])
        self.assertIn("EliteArcher", now["Miner WB"])
        self.assertNotIn("Miner Poison Control", ARCHETYPES)


class UnitIds(unittest.TestCase):
    def test_every_listed_name_has_an_id_of_its_own(self):
        """No two names in rl/unit_ids.json share an id (units, spells in flight, spell areas,
        evolutions and heroes); ids already in use stay as they were; a name not listed never gets
        a listed name's id."""
        import zlib
        from rl.env import N_UNIT_IDS, UNIT_IDS, Vocab
        vocab = Vocab(CARDS)
        ids = {n: vocab.unit(n) for n in UNIT_IDS["names"]}
        self.assertEqual(len(set(ids.values())), len(ids))
        self.assertTrue(all(0 < i < N_UNIT_IDS for i in ids.values()))
        self.assertNotIn(UNIT_IDS["unknown"], ids.values())
        # (moved from run3 ~14466, and kept)
        self.assertEqual((ids["Cannon"], ids["MegaKnight"], ids["Firecracker"]), (1, 2, 4))
        # names the AI has long seen keep their hash id
        for n in ("Ghost", "ZapMachine", "Princess", "Lightning", "InfernoTower", "Minion", "BalloonBomb", "Golem"):
            self.assertEqual(ids[n], 1 + zlib.crc32(n.encode()) % (N_UNIT_IDS - 1), n)
        # the Balloon's bomb, Rage bottle and falling barrel, evolutions and the game's newer names are listed
        for n in ("BalloonBomb", "RageBarbarianBottle", "SkeletonContainerNew", "RoyalHogs_EV1", "BarrelGoblin"):
            self.assertIn(n, ids)
        taken = set(ids.values())
        for k in range(300):                    # made-up names: their hash id, or "unknown" when it is taken
            i = vocab.unit(f"NotACard{k}")
            self.assertTrue(i not in taken or i == UNIT_IDS["unknown"])
        from rl.env import UNIT_UNLISTED                # (and each is said, so it gets listed)
        self.assertIn("NotACard7", UNIT_UNLISTED)
        self.assertNotIn("Cannon", UNIT_UNLISTED)

    def test_every_game_object_is_listed(self):
        """Every unit, building, area, projectile and hero/evolution form in the game data
        (decoded/csv_logic, kept in the main checkout only) is in rl/unit_ids.json. The table once
        missed the [EXT.x] blocks: 117 hero forms, evolution areas and event objects shared the
        "unknown" id or an unlisted hash id (found 2026-12-15)."""
        import re
        data = ROOT / "decoded" / "csv_logic"
        if not data.is_dir():
            self.skipTest("no decoded game data here")
        from rl.env import UNIT_IDS
        listed = set(UNIT_IDS["names"])
        missing = set()
        for f in data.rglob("*.toml"):
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"\s*\[(AEO|BUILDING|CHARACTER|EXT|PROJECTILE)\.(\w+)\]\s*$", ln)
                if m and m.group(2) not in listed:
                    missing.add(m.group(2))
        self.assertEqual(sorted(missing), [], "add these to rl/unit_ids.json (new ids only, old ones never move)")


class RolePlays(unittest.TestCase):
    def test_pekka_plays_counted_by_what_was_on_its_half(self):
        import types
        from rl.engine import ARENA_H
        from rl.env import TwoPlayerEnv
        unit = lambda team, x, y, **kw: Unit(1, team, "Knight", x, y, 100, 100, **kw)   # noqa: E731
        env = types.SimpleNamespace(_end=None, battle=types.SimpleNamespace(units=[]), play_count=[0, 0],
                                    calm_plays=[0, 0], building_plays=[{}, {}], role_plays=[{}, {}],
                                    enc=types.SimpleNamespace(view_y=lambda t, y: y if t == 0 else ARENA_H - y,
                                                              view_col=lambda t, c: c),
                                    _slot_card=lambda t, s: "Pekka", BUILDING_CARDS=TwoPlayerEnv.BUILDING_CARDS,
                                    ROLE_CARDS=TwoPlayerEnv.ROLE_CARDS, ON_ENEMY=TwoPlayerEnv.ON_ENEMY,
                                    cards=CARDS, lane_def=[[0] * 4, [0] * 4])
        # (_count_play also counts plays by the push's lane since 2026-12-12: _count_lane_def)
        env._count_lane_def = lambda team, x: TwoPlayerEnv._count_lane_def(env, team, x)    # noqa: E731
        play = lambda team, x, y: TwoPlayerEnv._count_play(env, team, 0, x, y)           # noqa: E731
        play(0, 9000, 2500)                                       # nothing on its half
        env.battle.units = [unit(1, 9000, 20000), unit(1, 3500, 6500, tower=True), unit(0, 9000, 8000)]
        play(0, 9000, 8000)                                       # an enemy on its own half, a tower, its own troop
        self.assertEqual(TwoPlayerEnv.role_summary(env, 0), {"Pekka": [2, 0, 0]})
        env.battle.units = [unit(1, 9000, 10000)]
        play(0, 9000, 8000)                                       # placed on an attacker
        play(0, 16000, 2000)                                      # an attacker there, placed far from it
        self.assertEqual(TwoPlayerEnv.role_summary(env, 0), {"Pekka": [4, 2, 1]})
        env.battle.units = [unit(0, 9000, 22000)]                 # the other side: its half is the far one
        play(1, 9000, 24000)
        self.assertEqual(TwoPlayerEnv.role_summary(env, 1), {"Pekka": [1, 1, 1]})
        self.assertTrue({"MegaKnight", "ThreeMusketeers"} <= set(TwoPlayerEnv.ROLE_CARDS))


class InputUse(unittest.TestCase):
    def test_each_part_knocked_out_and_put_back(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        train_selfplay.torch = torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 6)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(6, 1)
        torch.manual_seed(0)
        net = ClashNet(len(vocab.units), len(vocab.cards)).eval()
        with torch.no_grad():
            net.tile_pos.pos.normal_()
        keep = net.tile_pos.pos.detach().clone()
        got = train_selfplay.input_use(net, obs, mask)
        self.assertEqual(set(got), {"use_board", "use_units", "use_cards", "use_opp_cards", "use_cycle", "use_numbers",
                                    "use_tilepos", "use_unit_tiles", "use_card_tile", "use_kind_pickers",
                                    "use_history", "use_effects", "use_timers", "use_card_stats", "use_unit_stats",
                                    "use_shots", "use_evo", "use_tower_troops", "use_own_deck", "use_card_levels", "use_old_plays",
                                    *train_selfplay.INPUT_NUMBERS})                # (use_core: test_attention_core)
        self.assertEqual(got["use_unit_tiles"], 0.0)                         # (starts as no change)
        self.assertEqual(got["use_card_stats"], 0.0)                         # (the cards' and units' numbers too)
        self.assertEqual(got["use_unit_stats"], 0.0)
        self.assertEqual(got["use_old_plays"], 0.0)                          # (the older plays too)
        self.assertEqual(got["use_history"], 0.0)                            # (the play history too)
        self.assertEqual(got["use_effects"], 0.0)                            # (and the effects on units)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in got.values()))
        self.assertTrue(torch.equal(net.tile_pos.pos, keep))                 # (put back as it was)


class TilesBoost(unittest.TestCase):
    def test_boost_tapers_back_and_old_optimizer_state_splits(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        b = train_selfplay.layer_boost
        self.assertEqual([b(10500, 10000, 5, 1000, 300), b(11000, 10000, 5, 1000, 300), b(11150, 10000, 5, 1000, 300),
                          b(11300, 10000, 5, 1000, 300), b(12000, 10000, 5, 1000, 300), b(10500, 10000, 1, 1000, 300),
                          b(10500, None, 5, 1000, 300)],
                         [5.0, 5.0, 3.0, 1.0, 1.0, 1.0, 1.0])
        from rl.env import Vocab
        from rl.model import ClashNet
        net = ClashNet(len(Vocab(CARDS).units), len(Vocab(CARDS).cards))
        old = torch.optim.Adam(net.parameters(), lr=1e-4)              # (one group, as saved before)
        for p in net.parameters():
            p.grad = torch.ones_like(p)
        old.step()
        so = old.state_dict()
        tiles = {id(p) for p in net.unit_tiles.parameters()}
        two = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in tiles]},
                                {"params": [p for p in net.parameters() if id(p) in tiles]}], lr=1e-4)
        two.load_state_dict(train_selfplay.regroup_opt_state(so, train_selfplay.old_opt_layout(so, net), two, net))
        for p in net.parameters():                                     # every parameter keeps its own history
            self.assertTrue(torch.equal(two.state[p]["exp_avg"], old.state[p]["exp_avg"]))
        self.assertEqual([len(g["params"]) for g in two.param_groups],
                         [len(list(net.parameters())) - len(tiles), len(tiles)])
        # the two groups saved as run3 had them -> one per added layer; and back by the saved names
        from rl.model import ADDED_LAYERS
        has = [n for n in ADDED_LAYERS if getattr(net, n, None) is not None]     # (the core only with --core)
        so2 = two.state_dict()
        ins = {id(p) for n in has for p in getattr(net, n).parameters()}
        per = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in ins]}] +
                               [{"params": list(getattr(net, n).parameters())} for n in has], lr=1e-4)
        per.load_state_dict(train_selfplay.regroup_opt_state(so2, train_selfplay.old_opt_layout(so2, net), per, net))
        self.assertEqual(len(per.param_groups), 1 + len(has))
        again = torch.optim.Adam(per.param_groups[:1] and [{"params": list(net.parameters())}], lr=1e-4)
        again.load_state_dict(train_selfplay.regroup_opt_state(per.state_dict(), train_selfplay.opt_layout(per, net),
                                                               again, net))
        for p in net.parameters():
            self.assertTrue(torch.equal(per.state[p]["exp_avg"], old.state[p]["exp_avg"]))
            self.assertTrue(torch.equal(again.state[p]["exp_avg"], old.state[p]["exp_avg"]))
        # a network loaded from before an added layer says which: its boost starts then
        net2 = ClashNet(len(Vocab(CARDS).units), len(Vocab(CARDS).cards))
        net2.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("card_tile.")})
        self.assertEqual(net2.added_layers, ["card_tile"])


class OneBlock(unittest.TestCase):
    def test_weights_in_one_block_copy_as_one(self):
        """A saved policy's weights into the spare network in one copy: the spare then answers
        exactly as the saved policy does, and the saved policy still loads new weights."""
        import torch
        from rl.infer import PolicyServer
        from rl.model import ClashNet

        enc = Encoder(CARDS)

        def make():
            return ClashNet(len(enc.vocab.units), len(enc.vocab.cards))
        srv = PolicyServer(lambda: [], make, device="cpu")
        torch.manual_seed(1)
        saved, other, spare = make().eval(), make().eval(), make().eval()
        with torch.no_grad():
            for net in (saved, other):                             # (no weight left at its zero start)
                for p in net.parameters():
                    p.normal_(0, 0.05)
        want = {k: v.clone() for k, v in saved.state_dict().items()}
        srv.spare = spare
        n = sum(p.numel() for p in spare.parameters())
        self.assertEqual(srv._one_block(spare).numel(), n)
        self.assertEqual(srv._one_block(saved).numel(), n)
        for k, v in saved.state_dict().items():                    # laid out again: the same weights
            self.assertTrue(torch.equal(v, want[k]), k)
        srv._to_spare("a", saved)
        for k, v in spare.state_dict().items():
            self.assertTrue(torch.equal(v, want[k]), k)
        b = FakeBattle()
        o = {k: torch.as_tensor(v)[None] for k, v in enc.observe(b, 0).items()}
        m = torch.as_tensor(enc.action_mask(b, 0))[None]
        with torch.inference_mode():
            (l1, v1), (l2, v2) = saved(o, m), spare(o, m)
        self.assertTrue(torch.equal(l1, l2) and torch.equal(v1, v2))
        srv._to_spare("b", other)                                  # one not laid out: copied one by one
        for k, v in spare.state_dict().items():
            self.assertTrue(torch.equal(v, other.state_dict()[k]), k)
        self.assertEqual(srv.spare_copies, 2)
        saved.load_state_dict(other.state_dict())                  # new weights go into the block
        self.assertTrue(torch.equal(saved.__dict__["_block"],
                                    torch.cat([p.reshape(-1) for p in other.parameters()])))


class EmptyRequests(unittest.TestCase):
    def test_nothing_to_ask_is_answered_in_the_worker(self):
        from rl.infer import PolicyClient

        class Pipe:
            def __init__(self):
                self.sent, self.answers = [], []

            def send(self, msg):
                self.sent.append(msg)

            def recv(self):
                return self.answers.pop(0)
        pipe = Pipe()
        c = PolicyClient(pipe, slots=2)
        c._put = lambda *a: None                                   # (no shared block in this test)
        c.send([("play", [], [])], slot=0)                         # nothing to ask: stays here
        c.send([("play", ["obs"], ["mask"])], slot=1)              # goes to the server
        c.send([("play", [], []), ("snap.pt", [], [])], slot=0)    # two empty parts: stays here
        self.assertEqual(len(pipe.sent), 1)
        pipe.answers.append([([3], [-0.5], [0.1])])
        self.assertEqual(c.recv(), [([], [], [])])                 # answers come in the order asked
        self.assertEqual(c.recv(), [([3], [-0.5], [0.1])])
        self.assertEqual(c.recv(), [([], [], []), ([], [], [])])
        self.assertEqual(len(c.pending), 0)


class TimeShares(unittest.TestCase):
    def test_workers_time_by_part(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        out = train_selfplay.time_shares([{"moves": 3.0, "engine": 1.0}, None, {"moves": 1.0, "idle": 5.0}])
        self.assertEqual(set(out), set(train_selfplay.WORKER_PARTS))
        self.assertEqual((out["moves"], out["engine"], out["idle"], out["obs"]), (0.4, 0.1, 0.5, 0.0))
        self.assertEqual(train_selfplay.time_shares([None]), {})

    def test_battle_program_time_counted(self):
        from rl import engine
        b = object.__new__(engine.EngineBattle)
        b._read_state = lambda lines=None, tape=None: setattr(b, "_first", __import__("time").perf_counter())
        before = dict(engine.TIMES)
        engine.EngineBattle._read(b)
        self.assertGreaterEqual(engine.TIMES["engine"], before["engine"])
        self.assertGreaterEqual(engine.TIMES["parse"], before["parse"])


class PairBlend(unittest.TestCase):
    def test_few_battles_lean_on_the_deck(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        # deck A: 20 battles at its marks' average less 0.3 in all; A vs Z has none
        pairs = {"A vs X": (2.0, 10, 0.5), "A vs Y": (4.0, 10, 0.7), "A vs Z": (0.0, 0, 0.8),
                 "B vs X": (30.0, 40, 0.75)}
        out = train_selfplay.blend_pairs(pairs, 10, 5)
        g = ((10 * 0.5 - 2) + (10 * 0.7 - 4)) / 20                       # 0.3
        w, n, mark = out["A vs Z"]
        self.assertEqual((n, mark), (10, 0.8))
        self.assertAlmostEqual(w / n, 0.8 - g)                             # its mark less its deck's gap
        w, n, _ = out["A vs X"]                                            # half its own, half its deck's
        self.assertAlmostEqual(w / n, (2 + 10 * (0.5 - g)) / 20)
        w, n, _ = out["B vs X"]                                            # B at its mark: unchanged
        self.assertAlmostEqual(w / n, 0.75)
        self.assertIsNone(train_selfplay.blend_pairs(pairs, 10, 25))      # a deck under min battles
        self.assertIsNone(train_selfplay.blend_pairs(pairs, 0, 5))        # prior 0: a pairing has none
        self.assertEqual(train_selfplay.blend_pairs({"A vs X": (2.0, 10, 0.5)}, 0, 5), {"A vs X": (2.0, 10, 0.5)})


class CardSums(unittest.TestCase):
    def test_play_chance_by_deck_and_card(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        B, n_ids = 3, 10
        probs = torch.zeros(B, PLAY_BASE + N_SLOTS * CELLS)
        mask = torch.zeros(B, PLAY_BASE + N_SLOTS * CELLS, dtype=torch.bool)
        hand = torch.zeros(B, 5, dtype=torch.long)
        hand[:, :4] = torch.tensor([[3, 4, 5, 6], [3, 4, 5, 6], [3, 7, 8, 9]])
        for b, (slot, p) in enumerate([(0, 0.2), (0, 0.4), (0, 0.1)]):        # card 3 in slot 0 each time
            probs[b, PLAY_BASE + slot * CELLS] = p
            mask[b, PLAY_BASE + slot * CELLS] = True
        mask[0, PLAY_BASE + 1 * CELLS + 5] = True                                # card 4 playable once, chance 0
        did = torch.tensor([0, 0, 1])                                            # decisions 0, 1: deck 0; 2: deck 1
        out = train_selfplay.card_sums(probs, hand, mask, did, n_ids, 2 * n_ids)
        self.assertAlmostEqual(out[0, 3].item(), 0.6, places=5)                 # deck 0, card 3: 0.2 + 0.4
        self.assertEqual(out[1, 3].item(), 2)
        self.assertEqual((out[1, 4].item(), out[0, 4].item()), (1, 0))           # deck 0, card 4: once, never played
        self.assertAlmostEqual(out[0, n_ids + 3].item(), 0.1, places=5)         # deck 1, card 3
        self.assertEqual(out[1, n_ids + 7].item(), 0)                            # not playable: not counted


class TileLesson(unittest.TestCase):
    def test_lesson_is_over_the_cards_legal_tiles(self):
        """--teach: the loss sees only the best tile's card and that card's legal tiles."""
        sys.path.insert(0, str(ROOT / "examples"))
        import math
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        n = PLAY_BASE + N_SLOTS * CELLS
        logits = torch.zeros(2, n)
        mask = torch.zeros(2, n, dtype=torch.bool)
        mask[:, :PLAY_BASE] = True                                  # (waits: never part of the lesson)
        for b, slot in enumerate((0, 2)):
            mask[b, PLAY_BASE + slot * CELLS + torch.arange(4)] = True          # 4 legal tiles
            logits[b, PLAY_BASE + slot * CELLS + 3] = 5.0                       # its top tile: the 4th
        logits[:, PLAY_BASE + 1 * CELLS] = 50.0                                 # another card's tile: ignored
        logits[:, PLAY_BASE + 10] = 50.0                                        # an illegal tile: ignored
        best = torch.tensor([PLAY_BASE + 1, PLAY_BASE + 2 * CELLS + 3])
        ce, agree = train_selfplay.tile_lesson(logits, mask, best)
        self.assertAlmostEqual(ce[0].item(), -math.log(1 / (3 + math.exp(5))), places=4)
        self.assertAlmostEqual(ce[1].item(), -math.log(math.exp(5) / (3 + math.exp(5))), places=4)
        self.assertEqual(agree.tolist(), [False, True])
        w = torch.zeros(2, CELLS)
        w[:, 1] = w[:, 3] = 0.5                                     # (a soft target: two tiles)
        ce, _ = train_selfplay.tile_lesson(logits, mask, best, w)
        self.assertAlmostEqual(ce[0].item(), -0.5 * math.log(1 / (3 + math.exp(5))) - 0.5 * math.log(math.exp(5) / (3 + math.exp(5))), places=4)

    def test_only_sure_searches_teach(self):
        """A search teaches the tiles that beat the network's top tile (its first candidate) by more
        than z standard errors, shared evenly; nothing when none did."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import PLAY_BASE
        c = [PLAY_BASE + 5, PLAY_BASE + 6, PLAY_BASE + 7]
        lab = {"cands": c, "scores": [0.0, 0.5, 0.1], "se": [0.1, 0.1, 0.1]}
        w = train_selfplay.lesson_target(lab, 2.0)
        self.assertEqual((w[6], w.sum()), (1.0, 1.0))                     # 0.5 > 2 * 0.141; 0.1 isn't
        lab["scores"][2] = 0.4
        self.assertEqual((w := train_selfplay.lesson_target(lab, 2.0))[6], w[7])
        self.assertIsNone(train_selfplay.lesson_target({"cands": c, "scores": [0.0, 0.2, 0.1], "se": [0.1] * 3}, 2.0))
        self.assertIsNone(train_selfplay.lesson_target({"cands": c, "scores": [0.0, 0.9, 0.1]}, 2.0))   # (no spread known)

    def test_graded_target_gaps_past_the_noise(self):
        """--teach-mode graded: each tile's gap to the top tile in standard errors, less the shrink,
        capped; None when no gap is past the noise."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import CELLS, PLAY_BASE
        c = [PLAY_BASE + 2 * CELLS + 5, PLAY_BASE + 2 * CELLS + 6, PLAY_BASE + 2 * CELLS + 7, PLAY_BASE + 2 * CELLS + 8]
        se = 0.1 / 2 ** 0.5                                         # (a difference's error: 0.1)
        cells, z = train_selfplay.graded_target({"cands": c, "scores": [0.0, 0.25, -0.15, 0.9], "se": [se] * 4}, 1.0, 3.0)
        self.assertEqual(cells.tolist(), [5, 6, 7, 8])
        self.assertEqual([round(float(x), 4) for x in z], [0.0, 1.5, -0.5, 2.0])          # (2.5-1, -(1.5-1), cap 3-1)
        self.assertIsNone(train_selfplay.graded_target({"cands": c, "scores": [0.0, 0.05, -0.05, 0.0], "se": [se] * 4}, 1.0, 3.0))
        self.assertIsNone(train_selfplay.graded_target({"cands": c, "scores": [0.0, 0.9, 0.1, 0.0]}, 1.0, 3.0))   # (no spread)

    def test_pair_order_counts_clear_pairs(self):
        """Clear pairs: one tile scored more than z standard errors of the difference above another;
        counted as the same when the network's log-odds order them the same way."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        se = [0.1 / 2 ** 0.5] * 3                                   # (a difference's error: 0.1)
        scores = [0.0, 0.5, 0.35]                                   # clear: 1>0, 2>0; not 1 vs 2 (1.5)
        self.assertEqual(train_selfplay.pair_order([-1.0, -2.0, -0.5], scores, se, 2.0), (1, 2))
        self.assertEqual(train_selfplay.pair_order([-1.0, -2.0, -0.5], scores, None, 2.0), (0, 0))

    def test_paired_copies_sharpen_the_gaps(self):
        """Paired copies (dse: each pair's standard error from their copies' own differences) make a
        gap clear that two independent means can't tell from noise: luck common to both cancels."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import CELLS, PLAY_BASE
        from rl.search import pair_se
        a = {0: 0.10, 1: 0.60, 2: -0.40, 3: 0.20}                   # (copy j's score: big shared luck)
        b = {0: 0.00, 1: 0.52, 2: -0.49, 3: 0.09}                   # (b about 0.09 under a in every copy)
        self.assertAlmostEqual(pair_se(a, b), 0.00645, places=4)
        self.assertEqual(pair_se(a, {0: 1.0}), float("inf"))        # (fewer than 2 copies in common)
        c = [PLAY_BASE + 2 * CELLS + 5, PLAY_BASE + 2 * CELLS + 6]
        lab = {"cands": c, "scores": [0.025, 0.115], "se": [0.22, 0.22]}
        self.assertIsNone(train_selfplay.graded_target(lab, 1.0, 3.0))          # (unpaired: 0.09 is noise)
        lab["dse"] = [[0.0, 0.01], [0.01, 0.0]]
        cells, z = train_selfplay.graded_target(lab, 1.0, 3.0)
        self.assertEqual([round(float(x), 4) for x in z], [0.0, 2.0])          # (9 errors: capped 3-1)
        self.assertEqual(train_selfplay.pair_order([-1.0, -0.5], lab["scores"], lab["se"], 2.0, lab["dse"]), (1, 1))
        gain = []
        train_selfplay.pair_gain(lab, gain)
        self.assertAlmostEqual(gain[0], 0.01 / (0.22 * 2 ** 0.5), places=4)

    def test_graded_lesson_moves_only_the_searched_tiles(self):
        """The graded lesson: no push at z = 0; a better scored tile gains and a worse one loses,
        among the searched tiles only - their total odds and every other tile stay put."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        n = PLAY_BASE + N_SLOTS * CELLS
        torch.manual_seed(0)
        logits = torch.randn(1, n, requires_grad=True)
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, PLAY_BASE + CELLS:PLAY_BASE + CELLS + 20] = True                   # card 1: 20 legal tiles
        best = torch.tensor([PLAY_BASE + CELLS + 4])
        cells = torch.tensor([[2, 4, 9, 0]])
        ok = torch.tensor([[True, True, True, False]])                              # (the 4th: padding)
        zero = train_selfplay.graded_lesson(logits, mask, best, cells, torch.zeros(1, 4), ok, 1.0)
        self.assertLess(abs(zero.item()), 1e-6)
        loss = train_selfplay.graded_lesson(logits, mask, best, cells, torch.tensor([[0.0, 2.0, -1.0, 5.0]]), ok, 1.0)
        loss.sum().backward()
        g = logits.grad[0]
        tiles = PLAY_BASE + CELLS + torch.tensor([2, 4, 9])
        self.assertLess(g[tiles[1]].item(), 0)                     # (gradient descent: the better tile goes up)
        self.assertGreater(g[tiles[2]].item(), 0)                  # (the worse one down)
        self.assertAlmostEqual(g[tiles].sum().item(), 0.0, places=6)
        others = torch.ones(n, dtype=torch.bool)
        others[tiles] = False
        self.assertEqual(g[others].abs().max().item(), 0.0)        # (unsearched tiles, the padding, other cards)

    def test_graded_fixed_target_goes_still_once_reached(self):
        """--teach-anchor: the target is the odds the label came in with, tilted once; odds already
        there push nothing, where the moving target (its odds now, tilted again) still pushes."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        n = PLAY_BASE + N_SLOTS * CELLS
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, PLAY_BASE:PLAY_BASE + 5] = True
        cells, z, ok = torch.tensor([[0, 1, 2]]), torch.tensor([[0.0, 1.0, -1.0]]), torch.tensor([[True, True, True]])
        best = torch.tensor([PLAY_BASE])
        anchor = torch.zeros(1, 3)                                      # (all three even when it came in)
        logits = torch.zeros(1, n)
        logits[0, PLAY_BASE:PLAY_BASE + 3] = torch.tensor([0.0, 1.0, -1.0])   # (already tilted by z)
        logits.requires_grad_()
        moving = train_selfplay.graded_lesson(logits, mask, best, cells, z, ok, 1.0)
        fixed = train_selfplay.graded_lesson(logits, mask, best, cells, z, ok, 1.0, anchor, torch.tensor([True]))
        self.assertGreater(moving.item(), 0.05)
        self.assertAlmostEqual(fixed.item(), 0.0, places=5)
        fixed.sum().backward()
        self.assertAlmostEqual(logits.grad.abs().max().item(), 0.0, places=5)
        unset = train_selfplay.graded_lesson(logits, mask, best, cells, z, ok, 1.0, anchor, torch.tensor([False]))
        self.assertAlmostEqual(unset.item(), moving.item(), places=5)          # (no anchor kept: as before)

    def test_loss_start_window_before_the_first_tower(self):
        """--loss-start-share hands over 10-20 s (200-400 ticks) before its first tower fell; never
        before 10 s in; a loss with no tower down anywhere from 10 s in to 80% of it."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        w = train_selfplay.loss_start_window
        self.assertEqual(w({"fell": 3000, "ticks": 4000}, (200, 400)), (2600, 2800))
        self.assertEqual(w({"fell": 500, "ticks": 4000}, (200, 400)), (200, 300))
        self.assertEqual(w({"fell": 250, "ticks": 4000}, (200, 400)), (200, 201))     # (a tower down that early)
        self.assertEqual(w({"fell": None, "ticks": 4000}, (200, 400)), (200, 3200))

    def test_loss_back_steps_by_its_own_results(self):
        """Replayed losses hand over LOSS_BACK_STEP earlier when won under RF_WIN_LOW of RF_SEEN,
        later over RF_WIN_HIGH, not before RF_STEP_EVERY updates since its last step; each kind
        (frozen copy, RoyaleFish) moves only by its own scores."""
        sys.path.insert(0, str(ROOT / "examples"))
        import collections
        import train_selfplay as t
        frozen, rf = [1500, 200, -10 ** 9], [1500, 200, -10 ** 9]
        seen_f = collections.deque([0.2] * t.RF_SEEN, maxlen=t.RF_SEEN)
        seen_r = collections.deque([0.5] * t.RF_SEEN, maxlen=t.RF_SEEN)
        frozen[0], rf[0] = t.step_loss_back(frozen, seen_f, 100), t.step_loss_back(rf, seen_r, 100)
        self.assertEqual((frozen[0], rf[0]), (1500 + t.LOSS_BACK_STEP, 1500))
        self.assertEqual((frozen[2], len(seen_f), len(seen_r)), (100, 0, t.RF_SEEN))
        seen_f.extend([0.9] * t.RF_SEEN)
        self.assertEqual(t.step_loss_back(frozen, seen_f, 100 + t.RF_STEP_EVERY - 1), frozen[0])   # (too soon)
        frozen[0] = t.step_loss_back(frozen, seen_f, 100 + t.RF_STEP_EVERY)
        self.assertEqual(frozen[0], 1500)
        seen_r.extend([0.0] * t.RF_SEEN)
        rf[0] = t.LOSS_BACK_MAX
        self.assertEqual(t.step_loss_back(rf, seen_r, 200), t.LOSS_BACK_MAX)                  # (at the end)

    def test_graded_progress_along_the_nudge(self):
        """The share of a fixed target's nudge made: halfway 0.5, there 1, a shift of all its tiles 0,
        the wrong way below 0; padding and other labels' sizes don't skew it (totals)."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        n = PLAY_BASE + N_SLOTS * CELLS
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, PLAY_BASE:PLAY_BASE + 5] = True
        cells = torch.tensor([[0, 1, 2, 0]])
        z, ok = torch.tensor([[0.0, 1.0, -1.0, 0.0]]), torch.tensor([[True, True, True, False]])
        best, has = torch.tensor([PLAY_BASE]), torch.tensor([True])
        anchor = torch.tensor([[0.3, -0.2, 0.1, 0.0]])

        def share(shift):
            logits = torch.zeros(1, n)
            logits[0, PLAY_BASE:PLAY_BASE + 3] = anchor[0, :3] + shift
            moved, nudge = train_selfplay.graded_progress(logits, mask, best, cells, z, ok, 1.0, anchor, has)
            return float(moved[0] / nudge[0])
        self.assertAlmostEqual(share(torch.tensor([0.0, 0.5, -0.5])), 0.5, places=4)
        self.assertAlmostEqual(share(torch.tensor([0.0, 1.0, -1.0])), 1.0, places=4)
        self.assertAlmostEqual(share(torch.tensor([2.0, 2.0, 2.0])), 0.0, places=4)
        self.assertLess(share(torch.tensor([0.0, -0.5, 0.5])), 0.0)

    def test_rank_pairs_weighted_by_the_gap(self):
        """Ranking lessons: every pair one tile scored more than z standard errors of the difference
        above another, weighted gap / z, capped at 2; none without a clear pair or without errors."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import CELLS, PLAY_BASE
        c = [PLAY_BASE + CELLS + t for t in (2, 4, 9, 11)]
        se = [0.1 / 2 ** 0.5] * 4                                   # (a difference's error: 0.1)
        hi, lo, w = train_selfplay.rank_pairs({"cands": c, "scores": [0.0, 0.8, 0.35, 0.1], "se": se}, 3.0)
        self.assertEqual(list(hi), [4, 4, 4, 9])
        self.assertEqual(list(lo), [2, 9, 11, 2])
        self.assertEqual([round(float(x), 4) for x in w], [2.0, 1.5, 2.0, 1.1667])   # (8 -> cap, 4.5, 7 -> cap, 3.5)
        self.assertIsNone(train_selfplay.rank_pairs({"cands": c, "scores": [0.0, 0.25, 0.1, 0.0], "se": se}, 3.0))
        self.assertIsNone(train_selfplay.rank_pairs({"cands": c, "scores": [0.0, 0.9, 0.1, 0.0]}, 3.0))

    def test_rank_lesson_stops_at_the_margin(self):
        """A pair already ranked by the margin pushes nothing; one short of it lifts the better tile and
        lowers the worse by its weight; padding and pairs with an illegal tile push nothing."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        n = PLAY_BASE + N_SLOTS * CELLS
        logits = torch.zeros(1, n)
        logits[0, PLAY_BASE + CELLS + 4], logits[0, PLAY_BASE + CELLS + 9] = 1.0, -1.0
        logits.requires_grad_()
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, PLAY_BASE + CELLS:PLAY_BASE + CELLS + 15] = True                    # card 1: tiles 0-14 legal
        best = torch.tensor([PLAY_BASE + CELLS + 4])
        hi, lo = torch.tensor([[4, 9, 15, 0]]), torch.tensor([[2, 2, 2, 0]])
        w = torch.tensor([[2.0, 1.0, 1.0, 0.0]])                                    # (tile 15 illegal; the 4th: padding)
        loss = train_selfplay.rank_lesson(logits, mask, best, hi, lo, w, 0.5)
        self.assertAlmostEqual(loss.item(), 1.5, places=5)                          # (only 9 over 2: 0.5 - (-1))
        loss.sum().backward()
        g = logits.grad[0]
        self.assertAlmostEqual(g[PLAY_BASE + CELLS + 9].item(), -1.0, places=5)    # (gradient descent: up)
        self.assertAlmostEqual(g[PLAY_BASE + CELLS + 2].item(), 1.0, places=5)     # (down)
        g[[PLAY_BASE + CELLS + 9, PLAY_BASE + CELLS + 2]] = 0.0
        self.assertEqual(g.abs().max().item(), 0.0)

    def test_label_learned_in_the_minibatchs_own_pass(self):
        """A kept label goes through the network with its minibatch (extra rows, one pass) and the
        update moves its card's tile odds toward the label's tile, against the same update without it."""
        import copy
        import types
        import torch
        from rl.env import CELLS, PLAY_BASE, Vocab
        from rl.model import ClashNet
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
        plays = np.flatnonzero(mask[PLAY_BASE:]) + PLAY_BASE
        slot = (plays[0] - PLAY_BASE) // CELLS
        tiles = [t for t in plays if (t - PLAY_BASE) // CELLS == slot]
        top, best = int(tiles[0]), int(tiles[len(tiles) // 2])
        n = 8
        seg = {"obs": {k: np.stack([obs[k]] * n) for k in obs}, "act": np.full(n, plays[0]),
               "logp": np.full(n, -3.0, np.float32), "val": np.zeros(n, np.float32),
               "rew": np.zeros(n, np.float32), "done": np.zeros(n, bool), "mask": np.stack([np.packbits(mask)] * n),
               "last_val": 0.0, "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": ["Hog"] * n}
        label = {"obs": obs, "mask": np.packbits(mask), "best": best, "picked": top, "cands": [top, best],
                 "scores": [0.0, 0.9], "se": [0.01, 0.01], "version": 0, "seconds": 1.0}
        torch.manual_seed(0)
        net0 = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for p in net0.parameters():
                p.add_(torch.randn_like(p) * 0.05)

        def odds_after(rows, mode="sure", anchor=0):
            net = copy.deepcopy(net0)
            a = types.SimpleNamespace(epochs=2, minibatch=4, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0,
                                      card_floor=0.0, save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0,
                                      xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, gamma=0.996,
                                      lam=0.98, target_kl=None, teach_weight=20.0, teach_z=2.0, _teach_rows=rows,
                                      teach_mode=mode, teach_beta=1.0, teach_shrink=1.0, teach_zmax=3.0,
                                      teach_pair_z=3.0, teach_margin=0.5, teach_anchor=anchor)
            np.random.seed(0)
            torch.manual_seed(0)
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), [seg], a, N_ACTIONS)
            with torch.no_grad():
                ob = {k: torch.as_tensor(np.stack([v])) for k, v in obs.items()}
                ob = {k: v.float() if v.dtype == torch.float16 else v for k, v in ob.items()}
                lg = net(ob, torch.as_tensor(mask)[None])[0][0]
            blk = lg[PLAY_BASE + slot * CELLS:PLAY_BASE + (slot + 1) * CELLS]
            blk = blk.masked_fill(~torch.as_tensor(mask[PLAY_BASE + slot * CELLS:PLAY_BASE + (slot + 1) * CELLS]), -1e4)
            return float(torch.log_softmax(blk, 0)[best - PLAY_BASE - slot * CELLS]), a._times

        without, _ = odds_after([])
        with_label, times = odds_after([label])
        self.assertEqual(times["teach_learn"], 1)
        self.assertTrue(np.isfinite(times["teach_loss"]))
        self.assertGreater(with_label, without + 0.01)
        graded, times = odds_after([dict(label, fresh=True)], "graded")   # (the graded lesson: same direction;
        self.assertEqual(times["teach_learn"], 1)                          # a new label is measured first too)
        # (the pair measured before learning: in the search's order if the starting network already
        # likes the label's tile better - a matter of its random start, so read off it here)
        with torch.no_grad():
            ob0 = {k: torch.as_tensor(np.stack([v])) for k, v in obs.items()}
            lg0 = net0({k: v.float() if v.dtype == torch.float16 else v for k, v in ob0.items()},
                       torch.as_tensor(mask)[None])[0][0]
        ordered = float(lg0[best] > lg0[top])
        self.assertEqual((times["teach_pairs"], times["teach_pairs_n"], times["teach_graded"]), (ordered, 1, 1.0))
        self.assertTrue(np.isfinite(times["teach_loss"]))
        self.assertGreater(graded, without + 0.01)
        fixed_label = dict(label, fresh=True)
        fixed, times = odds_after([fixed_label], "graded", anchor=1)     # (a fixed target: same direction,
        self.assertEqual(len(fixed_label["anchor"]), 2)                    # its odds kept with the label)
        self.assertGreater(fixed, without + 0.01)
        self.assertNotIn("teach_done", times)                              # (none learned from before)
        _, times = odds_after([dict(fixed_label, fresh=False)], "graded", anchor=1)
        self.assertAlmostEqual(times["teach_done"], 0.0, places=3)         # (the same start: not moved yet)
        self.assertEqual(len(times["teach_done_parts"]), 2)                # (its two sums, for the viewer)
        ranked, times = odds_after([dict(label, fresh=True, kinds=["top", "random"])], "rank")   # (the ranking
        self.assertEqual((times["teach_learn"], times["teach_graded"]), (1, 1.0))      # lesson: same direction)
        self.assertEqual(times["teach_outside"], 1.0)                  # (its best tile: one tried outside its top K)
        self.assertNotIn("teach_target", times)
        self.assertIn(times["teach_quiet"], (0.0, 1.0))
        self.assertTrue(np.isfinite(times["teach_loss"]))
        self.assertGreater(ranked, without + 0.01)


class OutsideTiles(unittest.TestCase):
    """Random tiles the search tries besides the network's top K (user 2026-12-06), and what each
    spell can hit (game data) for the spell graphs."""

    def test_spell_reach_from_card_data(self):
        """What each spell can hit and how far, read from the game's card data; a rolling spell
        reaches forward, not back."""
        from rl.cards import can_hit, in_reach, spell_reach
        log, fb, eq = spell_reach("Log"), spell_reach("Fireball"), spell_reach("Earthquake")
        self.assertEqual((log["shape"], log["ground"], log["air"]), ("roll", True, False))
        self.assertAlmostEqual(log["length"], 10.1)
        self.assertEqual((fb["shape"], fb["ground"], fb["air"]), ("circle", True, True))
        self.assertAlmostEqual(fb["radius"], 2.5)
        self.assertEqual((eq["ground"], eq["air"]), (True, False))
        self.assertEqual(spell_reach("GoblinCurse")["air"], True)          # (no kind given: both)
        for name in ("GoblinBarrel", "Graveyard", "Rage", "Clone", "Mirror", "Knight"):
            self.assertIsNone(spell_reach(name), name)                     # (troops, own side, not a spell)
        import types
        air = types.SimpleNamespace(air=True, building=False, tower=False)
        hut = types.SimpleNamespace(air=False, building=True, tower=False)
        self.assertEqual((can_hit(eq, air), can_hit(eq, hut), can_hit(fb, air)), (False, True, True))
        self.assertTrue(in_reach(log, 0, 5000, 20000, 5000, 25000, 0.0))     # (team 0 rolls toward +y)
        self.assertFalse(in_reach(log, 0, 5000, 20000, 5000, 18000, 0.0))
        self.assertTrue(in_reach(log, 1, 5000, 20000, 5000, 18000, 0.0))

    def test_search_tries_random_tiles(self):
        """With r set the candidates gain that many random legal tiles of the card, none already a
        candidate; without it, none."""
        from rl.env import CELLS, PLAY_BASE
        from rl.search import SearchConfig, TileSearch
        slot, n = 1, PLAY_BASE + 4 * CELLS
        mask = np.zeros(n, bool)
        mask[PLAY_BASE + slot * CELLS:PLAY_BASE + slot * CELLS + 6] = True          # 6 legal tiles
        cands = [PLAY_BASE + slot * CELLS, PLAY_BASE + slot * CELLS + 1]
        got = TileSearch(None, "k", SearchConfig(rand=2))._outside(None, 0, mask, slot, cands)
        self.assertEqual([k for _, k in got], ["random", "random"])
        self.assertEqual(len({a for a, _ in got} | set(cands)), 4)
        self.assertTrue(all(mask[a] for a, _ in got))
        many = TileSearch(None, "k", SearchConfig(rand=9))._outside(None, 0, mask, slot, cands)
        self.assertEqual(len(many), 4)                                              # (only 4 left)
        self.assertEqual(TileSearch(None, "k", SearchConfig())._outside(None, 0, mask, slot, cands), [])


class MoveChoice(unittest.TestCase):
    """The move-choice teacher option (--teach-choice; user 2026-12-06): wait vs ability vs save up
    vs each card, searched as the network's own top move of each kind and taught as a ranking."""

    def test_top_move_within_a_kind(self):
        """("top", lo, hi): the most likely legal move among lo..hi-1; the overall top if none is legal."""
        import torch
        from rl.model import pick_moves
        logits = torch.tensor([[0.0, 3.0, 1.0, 2.0, 5.0, 4.0]])
        mask = torch.tensor([[True, False, True, True, True, False]])
        self.assertEqual(int(pick_moves(logits, mask, ("top", 0, 4))[0][0]), 3)     # (1 is illegal)
        self.assertEqual(int(pick_moves(logits, mask, ("top", 5, 6))[0][0]), 4)     # (none legal: the overall top)

    def test_choice_search_tries_each_kind_of_move(self):
        """One candidate per kind of move with a legal move, the network's pick standing for its own
        kind; the row names each candidate's kind; a decision with one kind isn't searched."""
        import types
        from rl.env import CELLS, PLAY_BASE, SAVE_BASE
        from rl.search import MOVE_GROUPS, ChoiceSearch, SearchConfig, move_group
        n = PLAY_BASE + 4 * CELLS
        mask = np.zeros(n, bool)
        mask[[0, 3, SAVE_BASE + 1, PLAY_BASE + 7, PLAY_BASE + 9, PLAY_BASE + 2 * CELLS + 5]] = True
        s = ChoiceSearch(None, "k", SearchConfig(keep_rows=True))
        asked = []

        def ask(obs_list, mask_list, hows):
            asked.extend(hows)
            return [int(np.flatnonzero(mask[lo:hi])[-1]) + lo for _, lo, hi in hows], [0.0] * len(hows)
        s._ask = ask
        s._score = lambda env, team, cands: [0.1 * i for i in range(len(cands))]
        env = types.SimpleNamespace(battle=types.SimpleNamespace(tick=100))
        picked = PLAY_BASE + 7
        got = s.choose(env, 0, {}, mask, picked)
        row = s.rows[-1]
        self.assertEqual([MOVE_GROUPS[g][0] for g in row["groups"]], ["wait", "save", "card0", "card2"])
        self.assertEqual(row["cands"], [3, SAVE_BASE + 1, picked, PLAY_BASE + 2 * CELLS + 5])   # (its own pick, not 9)
        self.assertEqual((row["kind"], got), ("choice", PLAY_BASE + 2 * CELLS + 5))
        self.assertEqual([move_group(a) for a in row["cands"]], row["groups"])
        self.assertEqual(len(asked), 4)
        one = np.zeros(n, bool)
        one[[0, 3]] = True
        self.assertEqual(s.choose(env, 0, {}, one, 3), 3)
        self.assertEqual(len(s.rows), 1)

    def test_offer_routes_by_the_kind_asked_for(self):
        """A teacher free for a move-choice search takes any decision with 2+ kinds of move, a wait
        too; one free for a tile search takes only a card play."""
        import multiprocessing as mp
        import pickle
        import types
        from rl.env import CELLS, PLAY_BASE, SAVE_BASE
        from rl.teach import TeachLink
        n = PLAY_BASE + 4 * CELLS
        mask = np.zeros(n, bool)
        mask[[0, 3, PLAY_BASE + 7]] = True
        sent = []
        env = types.SimpleNamespace(battle=types.SimpleNamespace(fork_port=lambda seed, hide: 1234))
        q = types.SimpleNamespace(put=sent.append)
        want, want_c = mp.Value("i", 1), mp.Value("i", 0)
        link = TeachLink(want, q, want_c)
        self.assertFalse(link.offer(env, 0, {}, mask, 3, "d", 0))                  # (a wait: tile teachers skip it)
        self.assertTrue(link.offer(env, 0, {}, mask, PLAY_BASE + 7, "d", 0))
        self.assertEqual(pickle.loads(sent[-1])[-1], "tile")
        want_c.value = 1
        self.assertTrue(link.offer(env, 0, {}, mask, 3, "d", 0))
        self.assertEqual((pickle.loads(sent[-1])[-1], want_c.value, want.value), ("choice", 0, 0))
        want_c.value = 1
        only = np.zeros(n, bool)
        only[[0, 3]] = True
        self.assertFalse(link.offer(env, 0, {}, only, 3, "d", 0))                  # (one kind of move: nothing to compare)
        only[SAVE_BASE] = True
        self.assertFalse(link.offer(env, 0, {}, only, 3, "d", 0))                  # (wait vs save up, nothing to play)
        self.assertEqual(want_c.value, 1)

    def test_low_elixir_choice_searches(self):
        """A teacher free for a low-elixir move-choice search takes only a card play that leaves it
        LOW_LEFT elixir or less; the other decisions stay with the rest."""
        import multiprocessing as mp
        import pickle
        import types
        from rl.env import CELLS, PLAY_BASE
        from rl.teach import TeachLink
        n = PLAY_BASE + 4 * CELLS
        mask = np.zeros(n, bool)
        mask[[0, 3, PLAY_BASE + 7, PLAY_BASE + CELLS + 7]] = True
        sent, free = [], [7.0]
        pl = types.SimpleNamespace(cost=[3, 5, 2, 4])
        env = types.SimpleNamespace(battle=types.SimpleNamespace(fork_port=lambda seed, hide: 1234,
                                                                 players=[pl, pl], free_elixir=lambda t: free[0]))
        q = types.SimpleNamespace(put=sent.append)
        want, want_c, want_low = mp.Value("i", 0), mp.Value("i", 0), mp.Value("i", 1)
        link = TeachLink(want, q, want_c, want_low)
        self.assertFalse(link.offer(env, 0, {}, mask, PLAY_BASE + 7, "d", 0))            # (7 - 3 = 4 left: not low)
        self.assertFalse(link.offer(env, 0, {}, mask, 3, "d", 0))                        # (a wait)
        self.assertTrue(link.offer(env, 0, {}, mask, PLAY_BASE + CELLS + 7, "d", 0))     # (7 - 5 = 2 left)
        self.assertEqual((pickle.loads(sent[-1])[-1], want_low.value), ("choice_low", 0))
        want_c.value = 1
        self.assertTrue(link.offer(env, 0, {}, mask, PLAY_BASE + 7, "d", 0))             # (the rest: any decision)
        self.assertEqual(pickle.loads(sent[-1])[-1], "choice")

    def test_choice_lesson_ranks_kinds_of_move(self):
        """Clear pairs name kinds of move; the lesson lifts the better kind's moves together (each by
        its share of the kind) and lowers the worse kind's, until the margin."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        se = [0.1 / 2 ** 0.5] * 3
        hi, lo, w = train_selfplay.choice_pairs({"groups": [0, 2, 3], "scores": [0.8, 0.0, 0.1], "se": se}, 3.0)
        self.assertEqual((list(hi), list(lo)), ([0, 0], [2, 3]))
        n = PLAY_BASE + N_SLOTS * CELLS
        logits = torch.zeros(1, n, requires_grad=True)
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, [0, 3, PLAY_BASE + 7]] = True                                       # (waits 0 and 3; one card tile)
        loss = train_selfplay.choice_lesson(logits, mask, torch.tensor([[0, 0]]), torch.tensor([[3, 2]]),
                                            torch.tensor([[1.0, 1.0]]), 0.5)
        # wait kind: log(2); card0: 0; save kind has no legal move (that pair counts for nothing)
        self.assertAlmostEqual(loss.item(), max(0.0, 0.5 - float(np.log(2))), places=5)
        loss2 = train_selfplay.choice_lesson(logits, mask, torch.tensor([[3]]), torch.tensor([[0]]),
                                             torch.tensor([[1.0]]), 0.5)
        loss2.sum().backward()
        g = logits.grad[0]
        self.assertAlmostEqual(g[PLAY_BASE + 7].item(), -1.0, places=5)            # (gradient descent: up)
        self.assertAlmostEqual(g[0].item(), 0.5, places=5)                          # (each wait down by its share)
        self.assertAlmostEqual(g[3].item(), 0.5, places=5)

    def test_choice_graded_lesson(self):
        """Graded move-choice lessons: each searched kind's gap to the network's own pick (not the
        first candidate), past the noise; the lesson tilts the kinds' odds toward the better ones,
        and its progress reads 0 at the starting point and 1 at the target."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        from rl.env import CELLS, N_SLOTS, PLAY_BASE
        train_selfplay.torch = torch
        se = [0.1 / 2 ** 0.5] * 3
        lab = {"groups": [0, 2, 3], "cands": [0, 5, PLAY_BASE + 7], "picked": 5, "scores": [0.25, 0.0, 0.1], "se": se}
        gs, z = train_selfplay.choice_graded_target(lab, 2.0, 3.0)
        self.assertEqual(list(gs), [0, 2, 3])
        np.testing.assert_allclose(z, [0.5, 0.0, 0.0], atol=1e-5)       # (2.5 SEs above the pick; 1 SE: noise)
        self.assertIsNone(train_selfplay.choice_graded_target(dict(lab, scores=[0.1, 0.0, 0.05]), 2.0, 3.0))
        n = PLAY_BASE + N_SLOTS * CELLS
        logits = torch.zeros(1, n, requires_grad=True)
        mask = torch.zeros(1, n, dtype=torch.bool)
        mask[0, [0, 3, PLAY_BASE + 7]] = True                                       # (waits 0 and 3; one card tile)
        g = torch.tensor([[0, 3]])                                                  # (wait, card0)
        zz, ok = torch.tensor([[1.0, -1.0]]), torch.tensor([[True, True]])
        loss = train_selfplay.choice_graded_lesson(logits, mask, g, zz, ok, 1.0)
        loss.sum().backward()
        gr = logits.grad[0]
        self.assertLess(gr[0].item(), 0)                                            # (each wait up)
        self.assertAlmostEqual(gr[0].item(), gr[3].item(), places=6)
        self.assertGreater(gr[PLAY_BASE + 7].item(), 0)                             # (the card down)
        with torch.no_grad():
            g0, _ = train_selfplay.group_logodds(logits, mask)
            anc = g0.gather(1, g)
            has = torch.tensor([True])
            moved, nudge = train_selfplay.choice_graded_progress(logits, mask, g, zz, ok, 1.0, anc, has)
            self.assertAlmostEqual(float(moved / nudge), 0.0, places=5)
            there = logits.detach().clone()
            there[0, PLAY_BASE + 7] -= 2.0                                          # (card0 log-odds - 2: the tilt)
            moved, nudge = train_selfplay.choice_graded_progress(there, mask, g, zz, ok, 1.0, anc, has)
            self.assertAlmostEqual(float(moved / nudge), 1.0, places=4)

    def test_choice_label_learned_beside_tile_labels(self):
        """A move-choice label and a tile label in the same update: each lesson moves its own odds
        (the kind of move for one, the tile for the other), measured first when new."""
        import copy
        import types
        import torch
        from rl.env import CELLS, PLAY_BASE, Vocab
        from rl.model import ClashNet
        from rl.search import move_group
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
        plays = np.flatnonzero(mask[PLAY_BASE:]) + PLAY_BASE
        waits = [a for a in np.flatnonzero(mask) if a < PLAY_BASE and move_group(int(a)) == 0]
        n = 8
        seg = {"obs": {k: np.stack([obs[k]] * n) for k in obs}, "act": np.full(n, plays[0]),
               "logp": np.full(n, -3.0, np.float32), "val": np.zeros(n, np.float32),
               "rew": np.zeros(n, np.float32), "done": np.zeros(n, bool), "mask": np.stack([np.packbits(mask)] * n),
               "last_val": 0.0, "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": ["Hog"] * n}
        wait, play = int(waits[0]), int(plays[0])
        # (the untrained network favors waiting here by ~3.5 log-odds: the search says play)
        choice = {"obs": obs, "mask": np.packbits(mask), "best": play, "picked": wait, "cands": [wait, play],
                  "groups": [0, move_group(play)], "kind": "choice", "scores": [0.0, 0.9], "se": [0.01, 0.01],
                  "version": 0, "seconds": 1.0, "fresh": True}
        torch.manual_seed(0)
        net0 = ClashNet(len(vocab.units), len(vocab.cards))

        def waits_after(rows, cw=0.5, mode="rank"):
            net = copy.deepcopy(net0)
            a = types.SimpleNamespace(teach_choice_mode=mode, teach_shrink=2.0, teach_zmax=3.0, teach_beta=1.0,
                                      teach_anchor=1, epochs=2, minibatch=4, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0,
                                      card_floor=0.0, save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0,
                                      xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, gamma=0.996,
                                      lam=0.98, target_kl=None, teach_weight=20.0, teach_z=2.0, _teach_rows=rows,
                                      teach_mode="rank", teach_pair_z=3.0, teach_margin=0.5, teach_choice_weight=cw)
            np.random.seed(0)
            torch.manual_seed(0)
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), [seg], a, N_ACTIONS)
            with torch.no_grad():
                ob = {k: torch.as_tensor(np.stack([v])) for k, v in obs.items()}
                ob = {k: v.float() if v.dtype == torch.float16 else v for k, v in ob.items()}
                m = torch.as_tensor(mask)[None]
                g, _ = train_selfplay.group_logodds(net(ob, m)[0], m)
            return float(g[0, move_group(play)] - g[0, 0]), a._times

        without, t0 = waits_after([])
        self.assertNotIn("teach_c_learn", t0)
        taught, times = waits_after([choice])
        self.assertLess(without, -0.5)
        self.assertEqual((times["teach_c_learn"], times["teach_c_graded"], times["teach_c_pairs"]), (1, 1.0, 0.0))
        self.assertEqual((times["teach_c_quiet"], times["teach_c_new"]), (0.0, 1))
        # (surprise at the search's best kind, before learning: it favored waiting by ~3.5 log-odds)
        self.assertGreater(times["teach_c_ce"], 3.0)
        self.assertEqual((times["teach_c_best_play"], times["teach_c_picked_play"], times["teach_c_moved"]), (1.0, 0.0, 1.0))
        self.assertTrue(np.isfinite(times["teach_c_loss"]))
        self.assertNotIn("teach_learn", times)
        self.assertGreater(taught, without + 0.01)
        off, times = waits_after([choice], cw=0.0)                     # (weight 0: no lesson)
        self.assertAlmostEqual(off, without, places=4)
        slot = (play - PLAY_BASE) // CELLS
        tiles = [t for t in plays if (t - PLAY_BASE) // CELLS == slot]
        tile = {"obs": obs, "mask": np.packbits(mask), "best": int(tiles[len(tiles) // 2]), "picked": int(tiles[0]),
                "cands": [int(tiles[0]), int(tiles[len(tiles) // 2])], "scores": [0.0, 0.9], "se": [0.01, 0.01],
                "version": 0, "seconds": 1.0}
        both, times = waits_after([choice, tile])
        self.assertEqual((times["teach_c_learn"], times["teach_learn"]), (1, 1))
        self.assertTrue(np.isfinite(times["teach_loss"]) and np.isfinite(times["teach_c_loss"]))
        # graded (--teach-choice-mode graded): the same label lifts playing too, from a fixed starting point
        g_label = {k: v for k, v in choice.items() if k != "anchor"}
        graded, times = waits_after([g_label], mode="graded")
        self.assertGreater(graded, without + 0.01)
        self.assertEqual((times["teach_c_learn"], times["teach_c_graded"]), (1, 1.0))
        self.assertNotIn("teach_c_quiet", times)
        self.assertEqual(len(g_label["anchor"]), 2)
        self.assertTrue(np.isfinite(times["teach_c_loss"]))
        # (the next update: an older label with its anchor - how much of its nudge it has made)
        g_label["fresh"] = False
        _, times = waits_after([g_label], mode="graded")
        self.assertAlmostEqual(times["teach_c_done"], 0.0, places=4)    # (a fresh copy of the untrained network)
        self.assertEqual(len(times["teach_c_done_parts"]), 2)                # (its two sums, for the viewer)


class StagePass(unittest.TestCase):
    def test_no_second_gpu_server_while_training(self):
        """A move server on the GPU refuses to start while training runs in another process (2026-12-13:
        a stand-alone exam filled the 4 GB card and an update took 544 s); the CPU is fine, and
        CR_GPU_SHARE=1 lets it through on purpose."""
        import os
        from unittest import mock
        import rl.infer as inf
        with mock.patch.object(inf, "training_elsewhere", return_value=4242), \
                mock.patch.dict(os.environ, {"CR_GPU_SHARE": ""}):
            with self.assertRaisesRegex(RuntimeError, "process 4242"):
                inf.PolicyServer(lambda: [], lambda: None, device="cuda")
            inf.PolicyServer(lambda: [], lambda: None, device="cpu")     # (no check on the CPU)
        self.assertNotIn(os.getpid(), [inf.training_elsewhere("no-such-script-name.py")])

    def test_stage_start_roll_back(self):
        """A stage begins from the AI that passed the stage before (user 2026-12-13; stage 8 began at
        25684 from the network trained on past the winner 25450 and opened at 47.7% against it): the
        start finds the stage left and its kept winner, and moves that aren't a pass roll nothing back."""
        import json
        import tempfile
        from examples.train_selfplay import stage_left, stage_start_snapshot
        names = ["6", "7", "8"]
        # passed in the run just before --stop-on-pass stopped it: the stage already moved on, since = start
        self.assertEqual(stage_left(None, {"stage": 2, "since": 25684}, 25684, names, {"7": 25683}, 25684), ("7", 0))
        # ... but a later start of the same stage (updates done since) is no stage start
        self.assertEqual(stage_left(None, {"stage": 2, "since": 25684}, 25700, names, {"7": 25683}, 25684), (None, 0))
        # (nor a stage whose start has no fresh pass of the one before: moved there long after)
        self.assertEqual(stage_left(None, {"stage": 2, "since": 25684}, 25684, names, {"7": 20000}, 25684), (None, 0))
        # moved on by hand, after a hand pass: the stage left, from the run's time in it
        self.assertEqual(stage_left(("by hand", "7"), {"stage": 2, "since": 25690}, 25690, names, {}, 21530), ("7", 21530))
        self.assertEqual(stage_left("7", {"stage": 2, "since": 25690}, 25690, names, {}, 21530), ("7", 21530))
        self.assertEqual(stage_left(("switch", "7"), {"stage": 2, "since": 25690}, 25690, names, {}, 21530), (None, 0))
        with tempfile.TemporaryDirectory() as tmp:
            snaps = Path(tmp) / "snapshots"
            snaps.mkdir()
            (snaps / "run3_stage7_passed_snap025450.pt").write_bytes(b"")
            (snaps / "index.jsonl").write_text(
                json.dumps({"file": "run3_stage7_passed_snap025450.pt", "run": "run3", "passed": "7"}) + "\n",
                encoding="utf-8")
            run = Path(tmp) / "run3"
            self.assertEqual(stage_start_snapshot(run, "7", 21530).name, "run3_stage7_passed_snap025450.pt")
            self.assertIsNone(stage_start_snapshot(run, "7", 25500))     # (a pass from before the run came back)
            self.assertIsNone(stage_start_snapshot(run, "6", 0))         # (moved on without a pass)
        # the trainer does it unless switched off
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertIn('"--stage-start-roll-back", action=argparse.BooleanOptionalAction, default=True', src)

    def test_each_deck_needs_its_mark_in_one_of_the_recent_exams(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        lines = {"A": 0.7, "B": 0.5}
        self.assertTrue(train_selfplay.decks_met([{"A": 0.75, "B": 0.4}, {"A": 0.6, "B": 0.5}], lines))   # each once
        self.assertFalse(train_selfplay.decks_met([{"A": 0.75, "B": 0.4}, {"A": 0.8, "B": 0.49}], lines))  # B never
        self.assertFalse(train_selfplay.decks_met([{"A": 0.75, "B": 0.4}], lines))      # (one exam: the old rule)
        self.assertFalse(train_selfplay.decks_met([{"A": 0.9}], lines))                 # a deck without a score

    def test_overall_needs_the_recent_average(self):
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        self.assertTrue(train_selfplay.overall_met([0.78, 0.80, 0.79], 0.80, 0.015))   # 79.0 >= 78.5
        self.assertFalse(train_selfplay.overall_met([0.70, 0.75, 0.86], 0.80, 0.015))  # one good exam isn't enough
        self.assertTrue(train_selfplay.overall_met([0.80], 0.80, 0.0))
        self.assertFalse(train_selfplay.overall_met([], 0.5, 0.015))


class ViewerEffects(unittest.TestCase):
    """The viewer's effect table covers every card kind (2026-12-18: base cards were complete, but 24
    evolution, champion and hero effects were missing - drawn at a default 1.3-tile size, with no
    countdown ring or no frozen / slowed look - and the game's helper areas were drawn as real ones; then
    hidden, which dropped the Bush marker, Goblinstein's leftover etc.: now drawn as small markers)."""

    def test_every_card_kind_has_its_effects(self):
        if not (ROOT / "decoded" / "csv_logic").is_dir():
            self.skipTest("no decoded game data on this machine")
        sys.path.insert(0, str(ROOT / "tools"))
        import copy
        import json
        import fill_effects
        fx = json.loads((ROOT / "tools" / "effect_radius.json").read_text(encoding="utf-8"))
        missing = fill_effects.fill(copy.deepcopy(fx))
        self.assertEqual(missing, [], "run python -I tools/fill_effects.py")
        self.assertEqual(fx["radius"]["Tesla_EV1_AppearStun"], 6.0)            # (a growing ring: its full size)
        self.assertIn("SuspiciousBush_DummyAEO", fx["marker"])
        self.assertNotIn("hide", fx)
        self.assertIn("IceWizardHero_FreezeBuff", fx["buff_speed"])
        # an area that lives as long as its troop: that troop's life, never the game's "for ever"
        # (2026-12-20: the hero Ice Wizard's freeze ring never emptied), and the troop's own clock
        links = fill_effects.linked_lives()
        self.assertEqual(links.get("IceWizardHero_FreezeAeo"), ("IceWizardHero_IceCube", 5000))
        self.assertEqual(fx["life"]["IceWizardHero_FreezeAeo"], 5000)
        size = json.loads((ROOT / "tools" / "unit_size.json").read_text(encoding="utf-8"))
        self.assertEqual(fill_effects.fill_units(copy.deepcopy(size), links), [], "run python -I tools/fill_effects.py")
        self.assertEqual(size["life"]["IceWizardHero_IceCube"], 5000)
        # every building of the game's has its footprint, evolved and hero ones too, and no bomb has one
        # (2026-12-31: the reworked Goblin Hut and the evolved Cannon, Tesla... were drawn as troops)
        for name, side in (("GoblinHut_Rework", 3), ("Cannon_EV1", 3), ("Tesla_EV1", 2), ("Mortar_EV1", 3), ("GoblinDrill_EV1", 2),
                           ("GoblinCage_EV1_TEMPNAME", 3), ("TombstoneHero", 3), ("KingTower", 4), ("GiantSkeletonBomb", None), ("RageBottle", None)):
            self.assertEqual(size["tiles"].get(name), side, name)
        self.assertIn("SIZE.life[name]", (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8"))

    def test_ai_sees_every_area_time_the_viewer_has(self):
        """The AI's own area times (rl/effects.json, written by tools/make_effects.py) are the viewer's
        (tools/effect_radius.json "life"). (2026-12-20: 22 hero / evo / Bush areas filled into the
        viewer's file on 12-18 never reached the AI, which saw no time left on them.)"""
        import json
        view = json.loads((ROOT / "tools" / "effect_radius.json").read_text(encoding="utf-8"))["life"]
        ai = json.loads((ROOT / "rl" / "effects.json").read_text(encoding="utf-8"))["area_life"]
        # (the ones the game ends by an event have no time left to tell: exactly those, as "for ever". 2026-12-30)
        sys.path.insert(0, str(ROOT / "tools"))
        from make_effects import NO_CLOCK
        self.assertEqual({k: v for k, v in (view | {n: 999999 for n in NO_CLOCK}).items() if ai.get(k) != v}, {},
                         "run python -I tools/make_effects.py")
        buffs = json.loads((ROOT / "rl" / "effects.json").read_text(encoding="utf-8"))["buffs"]
        self.assertEqual(buffs["BlowdartPoisonBuff"].get("dot"), 1)      # (its area does the damage)

    def test_ai_has_numbers_for_every_unit_it_can(self):
        """Every name in rl/unit_ids.json the game's data has numbers for has them in rl/card_stats.json,
        as tools/make_card_stats.py writes them. (2026-12-20: the table was last made 12-05; the hero and
        evo pieces given ids on 12-15 - every hero troop among them - read as all zeros.)"""
        if not (ROOT / "decoded" / "csv_logic").is_dir() or not (ROOT / "archive").is_dir():
            self.skipTest("no decoded game data on this machine")
        sys.path.insert(0, str(ROOT / "tools"))
        import json
        import make_card_stats as m
        d = m.Data(m.ROOT)
        have = json.loads((ROOT / "rl" / "card_stats.json").read_text(encoding="utf-8"))["units"]
        lacking = []
        for n in json.loads((ROOT / "rl" / "unit_ids.json").read_text(encoding="utf-8"))["names"]:
            if n not in have and m.thing_cols(d, n) is not None:
                lacking.append(n)
        self.assertEqual(lacking, [], "run python -I tools/make_card_stats.py")
        # damage dealt through the game's own actions (evo Blowdart poison, evo Executioner's axe)
        extra = {**m.action_damage(), **m.granted_charge()}
        self.assertGreaterEqual(len(extra), 7)
        self.assertEqual(have["Prince"].get("charge_dist"), 0.25)      # (2.5 tiles: ChargeRange x 10)
        # the numbers read from 2026-12-20 on, spot checks (a stop-and-go walker at its real speed)
        cols = json.loads((ROOT / "rl" / "card_stats.json").read_text(encoding="utf-8"))["cols"]
        self.assertEqual(cols[-2:], ["brings_air", "fresh_first"])
        self.assertEqual(cols[:3], ["hp", "shield", "speed"])        # (new columns only ever go last)
        for n, c, v in (("Giant", "speed", 0.45), ("Giant", "walk_for", 0.128), ("Giant", "stand_for", 0.1),
                        ("electro_dragon_ev1", "chain_endless", 1.0), ("Knight", "finish_wait", 0.25), ("Tesla", "up_time", 0.16),
                        ("GoblinGiant_EV1", "trig_hp", 0.5), ("GoblinGiant_EV1", "loop_every", 0.22), ("ElectroGiant_EV1", "act_delevel", 1 / 3),
                        ("GoblinCage_EV1_TEMPNAME", "act_capture_radius", 0.3), ("Monk", "act_self_armor", 0.65), ("Tesla_EV1", "act_stop", 0.1),
                        ("MegaKnight_EV1", "act_every_hits", 0.4), ("Bat", "attack_dart", 0.15), ("Hunter", "shot_jitter", 0.2),
                        ("SkeletonKingSkeleton", "hp", 0.001), ("LittlePrince", "hit_time", 0.0), ("Witch_EV1", "spawn_every", 0.7),
                        ("Archer_EV1", "far_from", 0.45), ("DaggerDuchess", "burst_n", 0.8), ("BabyDragon_EV1", "act_area_life", 0.6),
                        ("ArcherQueen", "act_self_slow", 0.25), ("ArcherQueen", "act_slow", 0.0), ("KnightHero", "act_taunt", 0.4),
                        ("AxeMan_EV1", "near_strong", 0.25), ("Pekka_EV1", "act_overheal", 1.5), ("MinionHorde_EV1", "act_self_slow", 0.33),
                        # (2026-12-20, measured in 180 recorded engine battles, watch/scripted_record.py +
                        # watch/table_vs_battles.py: a unit's damage is its ORDINARY attack's, never its strongest)
                        ("Musketeer_EV1", "dmg", 0.217), ("Musketeer_EV1", "far_dmg", 0.391), ("Archer_EV1", "dmg", 0.112),
                        ("Archer_EV1", "far_dmg", 0.14), ("BowlerHero", "dmg", 0.289), ("ElectroWizardHero", "dmg", 0.117),
                        ("InfernoDragon_EV1", "dmg", 0.035), ("InfernoDragon_EV1", "ramp_dmg", 0.422), ("InfernoDragon_EV1", "ramp_last", 0.844),
                        ("AxeMan_EV1", "dmg", 0.179), ("AxeMan_EV1", "far_dmg", 0.24), ("GiantHero", "act_stop", 0.4),
                        ("Cannoneer", "hp", 2.616), ("DaggerDuchess", "hp", 2.768), ("ChefTower", "hp", 2.703), ("ChefTowerKing", "hp", 4.824), ("MegaKnight", "dash_every", 0.18),
                        # (2026-12-20, every card staged in the engine, watch/table_vs_engine.py: crown towers'
                        # damage, the Executioner's real throw, the Electro Giant's zap on a tower, the
                        # Firecracker's 5 sparks, the hero Berserker as a bear, the evo Dart Goblin's first poison)
                        ("KingTower", "dmg", 0.109), ("KingTower", "hp", 4.824), ("ChefTower", "dmg", 0.109), ("ChefTowerKing", "dmg", 0.109),
                        ("Cannoneer", "dmg", 0.32), ("DaggerDuchess", "dmg", 0.107), ("AxeMan", "hit_every", 0.48), ("AxeMan", "dps", 0.1493),
                        ("ElectroGiant", "reflect_tower", 0.097), ("Firecracker", "shots", 0.5), ("Firecracker", "dps", 0.1067),
                        ("BerserkerHero_BearForm", "dmg", 0.167), ("BerserkerHero_BearForm", "hit_every", 0.04),
                        ("BerserkerHero_BearForm", "speed", 1.35), ("BlowdartGoblin_EV1", "act_area_dmg", 0.064),
                        ("BlowdartGoblin_EV1", "act_area_mid", 0.128), ("BlowdartGoblin_EV1", "act_area_top", 0.307),
                        ("GoblinDrill_EV1", "trig_hp", 0.66), ("GoblinDrill_EV1", "trig_hp2", 0.33),
                        # (2026-12-20, user: health and damage are the engine's whole numbers, rounded DOWN - an
                        # evolved Musketeer's 85 x 256 / 100 is 217, not 217.6; the Archer Queen read 1001 for 1000)
                        ("ArcherQueen", "hp", 1.0), ("Miner", "hp", 1.21), ("Knight", "dmg", 0.202), ("Knight", "dps", 0.1685),
                        ("ElectroDragonProjectile", "chain_reach", 0.4), ("Graveyard", "spawn_delay", 0.44),
                        ("ZapMachine", "load_first", 1.0),
                        # (2026-12-22, each button pressed in the engine and not, watch/ability_audit.py; the Skeleton
                        # King's skeletons come up at random spots, Graveyard's in a fixed pattern)
                        ("SkeletonKingGraveyard", "spawn_n", 0.6), ("SkeletonKingGraveyard", "spawn_min", 0.25),
                        ("SkeletonKingGraveyard", "spawn_random", 1.0), ("Graveyard_rework", "spawn_random", 0.0),
                        ("Graveyard_rework", "spawn_min", 0.35), ("Graveyard_rework", "spawn_delay", 0.44),
                        ("SkeletonKing", "act_spawn_n", 0.6), ("SkeletonKing", "spawn_random", 1.0), ("LittlePrince", "act_spawn_hp", 1.6),
                        ("MightyMiner", "act_area_dmg", 0.332), ("BalloonHero", "act_spawn_hp", 0.473),
                        ("MusketeerHero", "act_spawn_hp", 1.536), ("ArcherQueen", "act_self_invis", 0.7), ("GiantBuffer", "ability", 0.0),
                        # (2026-12-25, every card played under a flyer in the engine, watch/air_check.py)
                        ("GoblinCurse", "air", 1.0), ("GoblinCurse", "gnd", 1.0), ("Golem", "air", 0.0), ("Golem", "splash_air", 1.0),
                        ("Golemite", "air", 0.0), ("IceGolemite", "air", 0.0), ("IceGolemite", "splash_air", 1.0), ("IceGolemiteHero", "air", 0.0),
                        ("LavaHound", "air", 0.0), ("LavaHound", "brings_air", 1.0), ("Ram", "brings_air", 1.0), ("GoblinGiant", "brings_air", 1.0),
                        ("GoblinHut_Rework", "brings_air", 1.0), ("DarkWitch", "brings_air", 1.0), ("Furnace_rework", "brings_air", 1.0),
                        ("MusketeerHero", "brings_air", 1.0), ("Witch", "brings_air", 0.0), ("Tombstone", "brings_air", 0.0),
                        ("Cannon_EV1_barrage_aeo_fast", "air", 1.0), ("AOE_goblinstein_ability", "air", 1.0), ("SkeletonBalloon_EV1", "splash_air", 1.0),
                        ("MightyMiner", "splash_air", 1.0), ("ElectroGiant_EV1", "splash_air", 1.0), ("RoyalGiant_EV1", "splash_air", 0.0),
                        ("RoyalGiant_EV1", "hit_stop", 0.0), ("Rage", "air", 1.0), ("Earthquake", "air", 0.0),
                        ("RamRider", "fresh_first", 1.0), ("RamRider", "air", 1.0), ("Ram", "fresh_first", 0.0), ("IceWizard", "fresh_first", 0.0)):
            self.assertAlmostEqual(have[n].get(c, 0.0), v, 4, f"{n} {c}: run python -I tools/make_card_stats.py")
        for n, cols in extra.items():
            for c, v in m.finish(cols).items():       # (as the table stores them: points rounded down)
                self.assertAlmostEqual(have.get(n, {}).get(c, 0.0), v, 4, f"{n} {c}: run python -I tools/make_card_stats.py")
        whole = [(n, c) for n, row in have.items() for c, v in row.items() if c in m.WHOLE and abs(v * 1000 - round(v * 1000)) > 1e-6]
        self.assertEqual(whole, [], "health / damage with a fraction of a point: run python -I tools/make_card_stats.py")
        # a card's own row (2026-12-20): its kind is what the engine makes of it - the evolved Giant, the
        # evolved Elite Barbarians and the hero Tombstone read as spells, the Heal Spirit too, the Furnace
        # (it walks) as a building - and its a_ numbers are its unit's FINISHED row: 79 card rows had none
        # of their unit's scripted-move numbers or hand corrections
        table = json.loads((ROOT / "rl" / "card_stats.json").read_text(encoding="utf-8"))
        kinds = {k: [x for x in ("troop", "building", "spell") if table["cards"][k].get(x)]
                 for k in ("Giant_EV1", "AngryBarbarians_EV1", "Heal", "FirespiritHut", "Tombstone_hero", "Rage", "GoblinBarrel_EV1", "Cannon")}
        self.assertEqual(kinds, {"Giant_EV1": ["troop"], "AngryBarbarians_EV1": ["troop"], "Heal": ["troop"], "FirespiritHut": ["troop"],
                                 "Tombstone_hero": ["building"], "Rage": ["spell"], "GoblinBarrel_EV1": ["spell"], "Cannon": ["building"]})
        apart = []
        for tb in ("spells_characters", "spells_buildings", "spells_other", "spells_evolved", "spells_hero_form"):
            for name, row in table["cards"].items():
                r = d.row(tb, name)
                if not r or (tb == "spells_other" and row.get("spell")):
                    continue
                lead = r.get("SummonCharacter") or next((x for x in r.get("SummonCharactersList") or [] if isinstance(x, str) and x), None)
                u = table["units"].get(lead)
                if u and any(abs((row.get("a_" + k) or 0) - (u.get(k) or 0)) > 1e-4 for k in table["cols"] if k != "fresh_first"):
                    apart.append(name)                       # (fresh_first: the Ram Rider's card says it of the ram's rider)
        self.assertEqual(apart, [], "card rows that differ from their unit's row: run python -I tools/make_card_stats.py")

    def test_viewer_marks_helper_areas_and_draws_boxes(self):
        html = (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8")
        self.assertIn("if (MARK.has(name)) {", html)
        self.assertNotIn("HIDE", html)            # (helpers are drawn, never skipped)
        self.assertIn("MARK = new Set(n.marker || [])", html)
        self.assertIn("BOX = n.box || {}", html)
        src = (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8")
        self.assertIn('"box": BOX, "marker": MARK', src)


def viewer_stage_sets() -> dict:
    sys.path.insert(0, str(ROOT / "tools"))
    import viewer
    return viewer._STAGE_SETS


class ViewerStages(unittest.TestCase):
    """Every stage the trainer has (its largest --stages set) has its entries in the viewer: an exam
    graph, a stage text, and for a stage against a frozen winner its opponent's name and the Bot check
    and frozen-wins graphs (2026-12-12: stage 8 began without them and every old exam graph showed)."""

    def test_every_stage_known_to_the_viewer(self):
        import json
        import re
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        html = viewer_page()
        table = lambda name: json.loads(re.search(r"const %s = (\{.*?\});" % name, html).group(1))  # noqa: E731
        stage_exam, foe = table("STAGE_EXAM"), table("FROZEN_FOE")
        text = re.search(r"const STAGE_TEXT = \{(.*?)\n\};", html, re.S).group(1)
        texts = set(re.findall(r'^  "([\d.]+)":', text, re.M))
        metrics = {m.group(1): m.group(0) for m in re.finditer(r'\{key: "(\w+)"[^\n]*', html)}
        only = lambda key: set(json.loads(re.search(r'only: (\[[^\]]*\])', metrics[key]).group(1)))  # noqa: E731
        sets = set(re.findall(r'"(with-[\d.]+)":', (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8")))
        self.assertEqual(sets, set(train_selfplay.STAGE_SETS), "tools/viewer.py _STAGE_SETS")
        for name, stages in viewer_stage_sets().items():
            self.assertEqual([p.split("=", 1)[0] for p in train_selfplay.expand_stages(name).split(",")], stages, name)
        for part in train_selfplay.expand_stages(train_selfplay.STAGE_SETS[-1]).split(","):
            stage, spec = part.split("=", 1)
            with self.subTest(stage=stage):
                self.assertIn(stage, stage_exam, "viewer.html STAGE_EXAM")
                self.assertIn(stage_exam[stage], metrics, "viewer.html METRICS: the stage's exam graph")
                self.assertIn(stage, texts, "viewer.html STAGE_TEXT")
                won = re.match(r"winner@([\d.]+):", spec)
                if won:
                    self.assertIn(stage, foe, "viewer.html FROZEN_FOE")
                    self.assertIn(f'vs: "stage{won.group(1)}"', metrics[stage_exam[stage]])
                    for key in ("vs_bot", "win_vs_frozen"):
                        self.assertIn(stage, only(key), f"viewer.html {key} only: [...]")


    def test_run5_stages_known_to_the_viewer(self):
        """run5's stages count from 1 again (user 2026-12-25): the viewer keeps them as "run5:1"... Each needs its
        exam graph, text and opponent, and none of run3's stage graphs may show for it (they hide by a stage
        number, which "run5:1" isn't)."""
        import json
        import re
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        html = viewer_page()
        self.assertIn('> 3 ? "run5:" + stage : stage;', html)
        stage_exam = json.loads(re.search(r"const STAGE_EXAM = (\{.*?\});", html).group(1))
        metrics = {m.group(1): m.group(0) for m in re.finditer(r'\{key: "(\w+)"[^\n]*', html)}
        newest = [s for s in viewer_stage_sets() if s.startswith("run5")][-1]
        for part in train_selfplay.expand_stages(newest).split(","):
            stage, spec = "run5:" + part.split("=", 1)[0], part.split("=", 1)[1]
            with self.subTest(stage=stage):
                graph = metrics[stage_exam[stage]]
                won = re.match(r"winner@([\d.]+):", spec)
                self.assertIn(f'vs: "run5_stage{won.group(1)}"' if won else 'vs: "human_copy"', graph)
                self.assertEqual(html.count(f'"{stage}": '), 5)      # STAGE_EXAM, STAGE_TEXT, FROZEN_FOE, the wins graph's name and text
                self.assertIn(stage, metrics["win_vs_frozen"])
                self.assertNotIn(stage, metrics["vs_bot"])
        # (a stage whose exam can be on human decks, --exam-decks, has a graph for those too: the key + "h")
        ours, human = metrics["exam_run5_1"], metrics["exam_run5_1h"]
        self.assertIn('decks: "human:"', human)
        self.assertEqual(re.search(r'vs: "\w+"', ours).group(0), re.search(r'vs: "\w+"', human).group(0))
        self.assertEqual(re.findall(r"STAGE_EXAM\[", html), ["STAGE_EXAM["])               # (asked through examKey only)
        self.assertIn("!(+stage <= +m.until)", html)
        from rl.decks import HUMAN_LABEL
        self.assertIn(f'const HUMAN = "{HUMAN_LABEL}";', html)
        for key in ("hold_far", "held_exam", "avg_match"):                       # (hidden for a run without them)
            self.assertIn("optional: true", metrics[key])


class ViewerFolder(unittest.TestCase):
    def test_a_missing_run_folder_stops_the_viewer(self):
        """(2026-12-26: started on a folder that wasn't there, the viewer made it and showed an empty page)"""
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "viewer.py"), "--run", "run_not_there", "--port", "0"], cwd=d,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, list(Path(d).iterdir())), (2, []), r.stderr[-400:])
            self.assertIn("no folder", r.stderr)


class ViewerPerDeckSections(unittest.TestCase):
    def _parts_make_the_whole(self, html):
        """The page's own code over made-up battles: at every update of every wins graph, All decks is exactly Deck families and
        Human decks put together, over the same updates (2026-12-26: it stood above both, each tab reaching back its own way)."""
        import json
        import random
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("no node on this PC")
        rnd = random.Random(1)
        rows = []
        for it in range(1, 161):
            tabs = {}
            for deck, n in (("Human decks", rnd.randint(0, 9)), ("LavaLoon", rnd.randint(0, 2)), ("Miner WB", rnd.randint(0, 1))):
                tabs[deck] = {o: [sum(rnd.random() < (0.3 if it < 90 else 0.8) for _ in range(n)), n, 0.0] for o in ("frozen", "self") if n}
            rows.append({"it": it, "deck_stats": tabs, "stage": "1" if it < 90 else "2"})
        grab = lambda a, b: html[html.index(a):html.index(b, html.index(a))]     # noqa: E731
        js = "\n".join((grab("const HUMAN = ", "\n"), grab("const FAMS = ", "\n"), grab("function addUp(", "// the stages of run5"),
                        grab("const deckOf = ", "\n};") + "\n};", grab("function pooled(", "// a deck's graphs"),
                        grab("const MIN_BATTLES = ", "\n"), grab("const WIN_BATTLES = ", "// the battle graphs by deck")))
        js += """
const rows = JSON.parse(require("fs").readFileSync(0, "utf8")); rows.forEach(groupFamilies);
const out = [];
for (const opp of ["frozen", "self"]) for (let k = 20; k <= rows.length; k += 7) {
  const s = [null, HUMAN, FAMS].map(d => winSeries(rows.slice(0, k), d, opp));
  if (s.every(x => x.xs.length)) out.push(s.map(x => [x.ys[x.ys.length - 1] * x.count, x.count, x.n, opp, k, x.xs[0].it]));
}
console.log(JSON.stringify(out));"""
        r = subprocess.run([node, "-e", js], input=json.dumps(rows), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        got = json.loads(r.stdout)
        self.assertGreater(len(got), 30)
        for whole, human, fams in got:
            self.assertEqual(whole[1], human[1] + fams[1])
            self.assertAlmostEqual(whole[0], human[0] + fams[0], places=6)
            self.assertEqual(whole[2], human[2])
            self.assertEqual(whole[2], fams[2])
            # (the stage's own opponent changes with the stage: the last one's battles don't count for it, 2026-12-26)
            self.assertEqual(whole[5], 90 if whole[3] == "frozen" and whole[4] >= 90 else 1)

    def test_a_section_fills_in_when_its_numbers_arrive(self):
        """A section drawn with no rows yet gets them once there are numbers, though nothing else about it changed (2026-12-26:
        a page open before a run's first numbers stopped drawing the whole panel at "How battles end")."""
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("no node on this PC")
        html = (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8")
        made = html[html.index("function dynRows("):]
        made = made[:made.index("\n}\n") + 3]
        js = """
const els = {}, el = () => ({addEventListener() {}, dataset: {}, parentElement: {dataset: {}}});
const box = {set innerHTML(h) { for (const k in els) delete els[k]; for (const m of h.matchAll(/id="([^"]+)"/g)) els[m[1]] = el(); }};
const $ = id => id === "box" ? box : els[id] || null, esc = x => x;
let rows_now = [{it: 1}];
const MIN_BATTLES = 1, MAX_WINDOW = 9, pooled = () => ({xs: [1], ys: [0.5], count: 1, n: 1}), widened = () => "", lastSpan = s => s;
const spark = () => {}, stageMarks = () => [];
const item = l => ({label: l, get: () => null, desc: () => "", fmt: v => "" + v});
""" + made + """
const go = its => dynRows("box", "e", "ends|", its, [], []);
go([]); go([item("a"), item("b")]);
console.log(Object.keys(els).filter(k => k.startsWith("ev_")).length);"""
        r = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "2"), r.stderr[-600:])

    def test_the_page_reads(self):
        """The page's own scripts and its graph list read without an error (2026-12-26: a name used twice left the whole page
        empty, and every other test passed)."""
        import re
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("no node on this PC")
        page = (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8")
        parts = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertTrue(parts)
        check = lambda src: subprocess.run([node, "--check", "-"], input=src.encode("utf-8"), capture_output=True)     # noqa: E731
        done = check("\n".join(parts))
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-600:])
        self.assertNotEqual(check("\n".join(parts) + "\nconst CARDS = 1;").returncode, 0)           # (the check does see such a mistake)

    def test_the_averaged_matches_are_one_score(self):
        """The averaged AI's graph: every point is all matches so far together, none before the third, and anew after a swap (user
        2026-12-29); the same score and proof as rl.averaged.judge, which decides the swap."""
        import json
        import tempfile
        from rl.averaged import MATCH_LOG, judge
        from tools.viewer import RunStats
        with tempfile.TemporaryDirectory() as d:
            put = lambda by: (Path(d) / MATCH_LOG).write_text("".join(json.dumps(       # noqa: E731
                {"player": f"snap_{n:06d}.pt", "games": 400, "score": s, "pairs": [200, 200 * s, 200 * (s * s + .1)]}) + "\n" for n, s in by), encoding="utf-8")
            st = RunStats(Path(d))
            pts = lambda: st._together(st._matches(MATCH_LOG))              # noqa: E731
            put([(1150, .53), (1125, .5)])
            self.assertEqual(pts(), [])
            # (after a swap none is due before 200 updates later, as the trainer plays them: the page said 1200, user 2026-12-29)
            (Path(d) / "averaged").mkdir()
            for n in (1200, 1300, 1400):
                (Path(d) / f"snap_{n:06d}.pt").touch()
                (Path(d) / "averaged" / f"avg_{n:06d}.pt").touch()
            st._start_prev = {"settings": {"avg_match_every": 100, "avg_match_games": 400}}
            due = lambda: (st._match_due("avg_match", []) or {}).get("player")                 # noqa: E731
            self.assertEqual(due(), "snap_001400.pt")
            st.swaps = [1169]
            self.assertEqual((due(), st._first_match()), ("snap_001400.pt", 1369))
            (Path(d) / "snap_001400.pt").unlink()
            self.assertIsNone(due())
            st.swaps = []
            put([(1150, .53), (1125, .5), (1100, .56), (1200, .57), (1500, .6), (1600, .6), (1700, .6)])
            p, j = pts(), judge(d)
            self.assertEqual([x["it"] + 1 for x in p], [1150, 1200, 1500, 1600, 1700])
            self.assertAlmostEqual(p[0]["score"], .53)
            for k, name in (("score", "score"), ("games", "battles"), ("matches", "matches"), ("need", "need")):
                self.assertAlmostEqual(p[-1][k], j[name], msg=k)
            st.swaps = [1250]
            self.assertEqual([(x["it"] + 1, x["matches"]) for x in pts()], [(1150, 3), (1200, 3), (1700, 3)])
            st.gaps = [(1550, 1650)]                                        # (1600 was dropped by a roll back)
            self.assertEqual([x["it"] + 1 for x in pts()], [1150, 1200])

    def test_result_times_count_the_pause_for_the_averaged_match(self):
        """Training waits while the averaged AI plays its snapshot, before that one's exam: its own result time, and every result
        behind it comes that much later, none before it does (user 2026-12-29)."""
        import json
        import shutil
        import subprocess
        html = viewer_page()
        self.assertEqual(html.count("avgM.held("), 3)                    # (both ways a stage exam comes next, and the extra exams)
        if not shutil.which("node"):
            self.skipTest("no node")
        cut = lambda a: html[html.index(a):html.index("\n}\n", html.index(a)) + 3]                # noqa: E731
        js = "const snapOf = e => e.sn;" + cut("function avgMatch(") + cut("function runState(") + """
const base = {now: 1000, it: 1489, up: 60, every: 300, first: 1369, games: 1200, per: .8, y: null, due: null, eta: 0};
const say = (o, ...t) => { const m = avgMatch({...base, ...o}); return [m.sn, m.at, ...t.map(x => m.held(x))]; };
const now = {now: 1000, updated: 990, trainer: {running: true}};
console.log(JSON.stringify([
  say({}, 1500, 1700), say({it: 1168}, 5000),
  say({y: {sn: 1500, done: 300, games: 1200, started: 700}}, 1100), say({y: {sn: 1500, done: 0, games: 1200, started: 1000}}, 1100),
  say({due: {sn: 1500, done: 0}, eta: 1200}, 1100, 2000), say({every: 0}, 1100),
  runState(now, 60), runState({...now, updated: 100, exam_now: {waiting: true, yardstick: {log: "avg_match.jsonl"}}}, 60),
  runState({...now, exam_now: {waiting: true, yardstick: {log: "held_exam.jsonl"}}}, 60)]));"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
        self.assertEqual(out[0], [1500, 2560, 1500, 2660])          # (saved in 10 updates at 1600, 960 s of battles)
        self.assertEqual(out[1][0], 1500)                           # (none before 200 updates after the swap at 1169)
        self.assertEqual(out[2:6], [[1500, 1900, 2000], [1500, 1960, 2060], [1500, 2160, 1100, 2960], [0, None, 1100]])
        self.assertEqual(out[6:], [["on", "Running"], ["off", "Paused · averaged vs normal AI"], ["on", "Running"]])

    def test_a_starts_first_update_is_out_of_the_speed_graphs(self):
        """The first update after a start waits for every battle to begin, ~3x as long: marked, and out of every speed graph (user
        2026-12-28). The updates after it, and the run's totals, count it as before."""
        import json
        import re
        import shutil
        import subprocess
        import tempfile
        from tools.viewer import RunStats
        upd = lambda it, sps: {"it": it, "episodes": 2, "steps": 100, "sps": sps, "update_s": 5, "wait_s": 1}      # noqa: E731
        start = lambda it: {"start": it, "settings": {"name": "x"}, "changes": {}}      # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            # (3 was begun twice: the first of the two starts trained nothing)
            (Path(d) / "log.jsonl").write_text("\n".join(json.dumps(r) for r in [
                start(0), upd(0, 1), upd(1, 10), upd(2, 10), start(3), start(3), upd(3, 1), upd(4, 10)]) + "\n", encoding="utf-8")
            st = RunStats(Path(d))
            st._read_log()
            rows = list(st.rows)
            self.assertEqual([r["it"] for r in rows if r.get("first")], [0, 3])
            self.assertEqual(st.totals["seconds"], 230)
        html, node = viewer_page(), shutil.which("node")
        if not node:
            self.skipTest("no node")
        code = re.search(r"const rows = d\.rows\.map\(.*?\}\)\);\n", html, re.S).group(0)
        speed = re.findall(r'\{key: "(\w+)"', re.search(r'\["Speed", \[(.*?)\n  \], ', html, re.S).group(1))
        self.assertIn("bph", speed)
        js = f"const d = {json.dumps({'rows': [r | {'worker_time': {'moves': .5}} for r in rows]})}; {code} console.log(JSON.stringify(rows));"
        r = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        for x in json.loads(r.stdout):
            self.assertEqual([k for k in speed if k in x], [] if x["it"] in (0, 3) else speed, x["it"])

    def test_every_exam_words_its_counter_alike(self):
        """The line under an exam ("Snapshot 175: 120/600 battles in · result ~3:49 PM", before it plays "Snapshot 175: result
        ~3:49 PM") has one source: the held-back decks' said "Next match: snapshot 200, from ~4 PM" (user 2026-12-26, 12-27)."""
        import json
        import shutil
        import subprocess
        html = viewer_page()
        server = (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8")       # (how long the last one took, for the next's time)
        self.assertIn('"seconds")', server[server.index("def _matches("):].split("\n    def ", 1)[0])
        self.assertEqual([html.count(x) for x in ("battles in`, at", '"Next result"', "Next match", "resultLine(")], [1, 0, 0, 5])
        self.assertNotIn("resultLine(null", html)                                                   # (always names its snapshot)
        if not shutil.which("node"):
            self.skipTest("no node")
        at = html.index("const resultLine = ")
        js = "const clock = t => 'T' + t;" + html[at:html.index(";", html.index('.join(" · ")', at)) + 1] + """
console.log(JSON.stringify([resultLine({sn: 425}, 9), resultLine({sn: 400, done: 74, games: 600}, 9), resultLine({sn: 300, older: true, done: 0, games: 400}, null)]));"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
        self.assertEqual(out, ["Snapshot 425: result ~T9", "Snapshot 400: 74/600 battles in · result ~T9", "Snapshot 300 (older): 0/400 battles in"])

    def test_extra_matches_keep_every_point(self):
        """The unseen decks graph shows every result, as the exams do: its first was gone 300 updates later (user 2026-12-27)."""
        html = viewer_page()
        self.assertEqual(html.count("lastSpan(ser,"), 1)
        self.assertIn("m.yard ? ser : lastSpan(ser,", html)

    def test_extra_match_ends_when_the_trainer_would_end_it(self):
        """matchEnd: batches between the stage's exams, one begun always finished. The night of 2026-12-26 as recorded: from
        1:16:31, a snapshot at 1:24:03, exams of 1283 s, 28.4 min between snapshots: ~160 battles in the first gap, ~280 by
        the end of the second (273 when training was stopped there)."""
        import inspect
        import json
        import re
        import shutil
        import subprocess
        from rl.exam import yardstick
        html = viewer_page()
        self.assertEqual(int(re.search(r"const MATCH_BATCH = (\d+);", html).group(1)), inspect.signature(yardstick).parameters["chunk"].default)
        if not shutil.which("node"):
            self.skipTest("no node")
        code = html[html.index("const MATCH_BATCH"):html.index("// a trend line. data")]
        ask = lambda **k: json.loads(subprocess.run(["node", "-e", code + f"\nconsole.log(JSON.stringify(matchEnd({json.dumps(k)})))"],  # noqa: E731
                                                    capture_output=True, text=True, timeout=60, check=True).stdout)
        night = dict(t=0, next=452, cycle=1704, exam=1283, done=0, per=3.57)
        gap2 = (452 + 1283, 452 + 1704 + 143)                       # (the second gap, and one batch past its end)
        self.assertLess(ask(**night, games=160), 452 + 143)
        self.assertTrue(gap2[0] < ask(**night, games=273) < gap2[1], ask(**night, games=273))
        self.assertGreater(ask(**night, games=400), gap2[1] + 1283 - 143)
        self.assertEqual(ask(t=0, next=100, cycle=100, exam=500, done=0, games=400, per=3), None)     # (no time left for it)
        self.assertEqual(ask(t=0, next=1000, cycle=1000, exam=500, done=30, games=40, per=3), 30)     # (under way)
        # the afternoon before, from the updates as logged (every 4th one twice as long: the usual update left no gap at all and
        # the page showed nothing, user 2026-12-27): begun 4:15:26 PM, the next exam 4:19:35, exams of 1458-1604 s, done 6:41:48
        pace = html[html.index("function updatePace"):html.index("// when an extra match")]
        rows = [{"steps": s, "sps": 1} for s in ([58, 58, 58, 104] * 25)[:99] + [322]]
        up = float(subprocess.run(["node", "-e", pace + f"\nconsole.log(updatePace({json.dumps(rows)}))"], capture_output=True, text=True, timeout=60, check=True).stdout)
        self.assertAlmostEqual(up, 69.2, delta=0.5)
        self.assertAlmostEqual(ask(t=0, next=249, cycle=25 * up, exam=1539, done=0, games=400, per=2.68), 8782, delta=25 * up)     # (one gap more or less: one slow exam moves it by that)

        # 3:22 PM on 2026-12-27: 360 of 400 played, snapshot 400 saved a minute before, its exam not begun: the rest comes after it
        js = code + "\nconst nx = due => nextExam(1000, 400, 25, 72, due);\nconsole.log(JSON.stringify([nx(false), nx(true), nextExam(1000, 399, 25, 72, true)," + \
            " ...[false, true].map(q => matchEnd({t: 1000, next: nx(q), cycle: 1800, exam: 1450, done: 360, games: 400, per: 2.7}))]));"
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        self.assertEqual(out[:3], [1000 + 24 * 72, 1000 - 72, 1000])
        self.assertAlmostEqual(out[3], 1108); self.assertAlmostEqual(out[4], 1000 + 1450 + 108)
        self.assertIn("nextExam(d.now, last.it, SNAP_EVERY, up, due)", html)

    def test_cards_played_fill_their_height(self):
        """The Cards played list has as many rows as come closest to its height, and they fill it (user 2026-12-27: room for most
        of one more was left under the last on a tall screen)."""
        import json
        import re
        import shutil
        import subprocess
        html = viewer_page()
        self.assertIn('log.style.setProperty("--row", rowH + "px")', html)
        self.assertIn("if (log.style.height !== was) lastShown = -1;", html)                         # (also paused, or at a battle's end)
        if not shutil.which("node"):
            self.skipTest("no node")
        js = "\n".join(re.search(rf"^const {k} = .*$", html, re.M).group(0) for k in ("LOG_ROW", "logRows")) + \
            "\nconsole.log(JSON.stringify([...Array(900).keys()].map(i => [i + 100, ...logRows(i + 100)]).concat([[511, ...logRows(511)]])))"
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        for high, n, row in out:
            self.assertAlmostEqual(n * row, high)
            self.assertTrue(19.2 < row < 24.1, (high, n, row))
        self.assertEqual(out[-1][1], 24)                                                            # (the user's screen: 23 rows before)

    def test_battles_play_without_standing_still(self):
        """The page's own choice of battle and speed over the finishing times and lengths recorded on 2026-12-27 (a battle every ~63 s,
        22-152 s apart; followed live, the picture stood still for 28-74 s in most of them): no wait worth seeing, none skipped,
        an unfinished one never played while a whole one is there."""
        import json
        import re
        import shutil
        import subprocess
        html = viewer_page()
        self.assertEqual(html.count(".wall"), 3)                                    # (playedAt only: training's speed without its standstills)
        if not shutil.which("node"):
            self.skipTest("no node")
        code = "const TICK_MS = 50, HOLD_MS = 2500;\n" + html[html.index("const BEHIND = "):html.index("async function refreshList()")]
        gaps = [62, 147, 22, 49, 152, 24, 113, 48, 18, 101, 69, 59, 62, 21, 105, 52, 52, 22, 53, 94, 22, 47]
        secs = [188, 298, 183, 184, 285, 184, 310, 155, 151, 184, 245, 184, 248, 184, 225, 183, 183, 184, 190, 184, 184, 183]
        js = code + """
const G = %s.map((x, i) => ({id: i, file: "f", ended: x[0], ticks: x[1] * 20}));
const seen = t => playable(G.filter(g => g.ended - 60 <= t).map(g => ({...g, done: g.ended <= t})), null);
let t = G[5].ended, g = nextBattle(seen(t), null, true), wait = 0, longest = 0, speeds = [], shown = [];
for (;;) {
  shown.push(g.id); const v = autoSpeed(seen(t), g); speeds.push(v); t += g.ticks / 20 / v + 2.5;
  let n = nextBattle(seen(t), g.id, true), w = 0;
  while (!n && t < G[G.length - 1].ended) { t += 0.5; w += 0.5; n = nextBattle(seen(t), g.id, true); }
  wait += w; longest = Math.max(longest, w);
  if (!n || t >= G[G.length - 1].ended) break;
  if (!n.done) throw new Error("an unfinished battle");
  g = n;
}
const walls = [0, 0.1, 0.4, 72.4, 72.5].map(wall => ({wall})); walls.forEach((f, i) => { f.at = playedAt(f, walls[i - 1]); });
const one = [{id: 1, file: "a", done: false}], own = [{id: 1, done: false}];
console.log(JSON.stringify({at: walls.map(f => +f.at.toFixed(3)), noWall: playedAt({tick: 1}, undefined) === undefined, wait, longest, slow: Math.min(...speeds), fast: Math.max(...speeds), skipped: shown.filter((x, i) => i && x !== shown[i - 1] + 1).length,
  n: shown.length, one: playable(one, null).length, own: playable(own, null).length, none: nextBattle([], null, true), any: autoSpeed(one, one[0]),
  paused: [0, 600, 3600, 10800].map(p => { const l = [...Array(15).keys()].map(i => ({id: i, file: "f", done: true, ticks: 3600, ended: 1000 + 65 * i + (i > 12 ? p : 0)}));
    return autoSpeed(l, l[14]).toFixed(2); }),
  far: nextBattle([1, 2, 3, 4, 5].map(id => ({id})), 1, true).id, order: nextBattle([1, 2, 3, 4, 5].map(id => ({id})), 1, false).id}));""" % json.dumps(
            [[1000 + sum(gaps[:i + 1]), x] for i, x in enumerate(secs)])
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        self.assertEqual([out["at"], out["noWall"]], [[0, 0.1, 0.4, 0.5, 0.6], True])
        self.assertGreater(out["n"], 12)
        self.assertLessEqual(out["longest"], 10, out)
        self.assertLessEqual(out["skipped"], 1, out)
        self.assertTrue(1 <= out["slow"] and out["fast"] <= 8, out)
        self.assertEqual([out[k] for k in ("one", "own", "none", "any", "far", "order")], [1, 1, None, 4, 3, 2])
        self.assertEqual(len(set(out["paused"])), 1, out["paused"])                 # (a pause in training doesn't change it: 2026-12-29)

    def test_a_waiting_extra_match_is_still_told(self):
        """The begun match (its battles so far) while a stage exam plays; else the newest snapshot due; none: None."""
        import tempfile
        from tools.viewer import RunStats
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            for n in (100, 200, 300, 350, 400):
                (run / f"snap_{n:06d}.pt").touch()
            st = RunStats(run)
            st._start_prev = {"settings": {"held_exam_every": 100, "held_exam_games": 400}}
            ask = lambda *had: st._match_due("held_exam", [{"it": n - 1} for n in had])                # noqa: E731
            self.assertEqual(ask(100, 200), {"player": "snap_000400.pt", "done": 0, "games": 400})
            (run / "exam_partial_held").mkdir()
            (run / "exam_partial_held" / "snap_000300_ab.jsonl").write_text("{}\n" * 82)
            self.assertEqual(ask(100, 200), {"player": "snap_000300.pt", "done": 82, "games": 400})
            self.assertEqual(ask(100, 200, 300)["player"], "snap_000400.pt")
            self.assertIsNone(ask(100, 200, 300, 400))
            self.assertIsNone(st._match_due("rf_exam", []))                                            # (switched off)

    def test_distance_lines_are_where_the_pull_changes(self):
        """The two dashed lines of Distance from human play stand exactly where the pull starts to double and to halve."""
        import re
        from rl.learn import next_strength
        js = (ROOT / "tools" / "viewer_metrics.js").read_text(encoding="utf-8")
        up, down = re.search(r"goalLines: aim => \[\{at: ([\d.]+) \* aim, .*?\{at: aim / ([\d.]+),", js).groups()
        for aim in (0.1, 0.2):
            hi, lo = float(up) * aim, aim / float(down)
            self.assertEqual([next_strength(0.5, [x, 0, 0], aim) for x in (hi * 1.01, hi * 0.99, lo * 1.01, lo * 0.99)],
                             [1.0, 0.5, 0.5, 0.25])

    def test_per_deck_sections_pool_alike(self):
        """The per-deck card sections (Cards played, Champions; Spells, Win conditions and Buildings until 2026-12-25) add
        up counts over their window, widened until MIN_BATTLES, and show a family's lists that hold a
        card: until 2026-12-12 the placements averaged each update's share (one with 5 decisions as
        one with 500) and Spells had no list tag (user: "make sure ... consistent")."""
        html = viewer_page()
        self.assertNotIn("pooled(rows, get, n)", html)              # (a window with no widening)
        for fn in ("renderCards", "renderChamps"):
            head = html[html.index(f"function {fn}("):].split("\n", 1)[0]
            self.assertIn("listCards", head, fn)                     # (the family's lists: "in k of n lists")
        self.assertIn(': goal !== undefined ? `${lineName || "Limit"} (dashed line)', html)   # (every floor, ceiling or mark is
        # named with its number on hovering, whichever graph it is on: run5's distance limit wasn't, 2026-12-25)
        self.assertIn('const PAGE_VER = "__PAGE_VER__"', html)                   # (the page loads itself again when it changes)
        server = (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8")
        self.assertIn('.replace("__PAGE_VER__", page)', server)
        self.assertEqual(server.count('"page_ver": page_ver()'), 2)              # (sent with both kinds of answer)
        for gone in ("Win conditions", "Buildings", "renderSpells", "% of battles`", "of ${famN} lists"):   # (user 2026-12-25)
            self.assertNotIn(gone, html)
        # (one tab for every list, card and ability; the other tabs of a run with human decks don't have them: user 2026-12-25)
        self.assertIn('deckPicker(grouped ? tabs', html)
        self.assertIn('tabs = [...(oneKind ? [] : [FAMS, HUMAN]), LAYERS_TAB, CARDS_TAB]', html)
        self.assertIn('withCards = !grouped || onCards', html)
        card = html[html.index('<div id="cardSec">'):][:260]
        for part in ("Wins by list", "Cards played", "Abilities used"):
            self.assertIn(part, card)
        # (run5's wins graphs, on every tab: battles added up until 350, not each update's share averaged - its 20-update
        # points were off by 8 points and a drop from 69% to 58% was luck: 2026-12-26)
        self.assertIn('grouped && m.key.startsWith("win_vs_")', html)
        self.assertIn("const s = winSeries(rows, deck, m.key.slice(7))", html)
        self._parts_make_the_whole(html)
        ends = html[html.index("function renderEnds("):][:400]                   # (How battles end: on All decks only)
        self.assertIn('$("endSec").hidden = !!deck', ends)
        self.assertIn('it.none || "none yet"', html)                             # (a card no drawn deck held yet says so)
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertIn('setdefault("place_n", {})', src)
        self.assertIn('setdefault("champ", {})', src)


class AbilityFloor(unittest.TestCase):
    def test_pushes_each_champion_only_below_the_floor(self):
        """--ability-floor, per champion over every deck holding it (like the card floor): a
        champion pressed on 0.03% of the moves it could is pushed up (the press logit's gradient
        negative); a champion with fewer than ability_min pressable moves isn't judged; at 50%,
        or with the floor off, nothing."""
        import types
        import torch
        import importlib
        sys.path.insert(0, str(ROOT / "examples"))
        T = importlib.import_module("train_selfplay")
        from rl.env import ABILITY, N_ACTIONS
        B = 40
        lut = torch.full((20,), -1, dtype=torch.long)
        lut[7], lut[9] = 0, 1                          # (card ids 7 and 9: two champions)
        deck = torch.zeros(B, 8, dtype=torch.long)
        deck[:, :3] = torch.tensor([3, 4, 5])
        deck[:20, 5] = 7                               # (rows 0-19: champion 7; 20-21: champion 9; rest none)
        deck[20:22, 5] = 9
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, 0] = True
        mask[:30, ABILITY] = True                      # (rows 22-29 pressable but no champion: ignored)
        a = types.SimpleNamespace(ability_floor=0.02, ability_coef=0.01, ability_min=3, champ_lut=lut, n_champs=2)
        logits = torch.zeros(B, N_ACTIONS, requires_grad=True)
        low_press = torch.where(torch.arange(N_ACTIONS) == ABILITY, -8.0, 0.0)
        pr = torch.softmax((logits + low_press).masked_fill(~mask, -1e9), -1)
        loss, low = T.ability_term(pr, mask, a, deck)
        loss.backward()
        self.assertEqual(int(low), 1)                  # (champion 9: 2 moves, under ability_min)
        self.assertLess(float(logits.grad[0, ABILITY]), 0)
        self.assertEqual(float(logits.grad[21, ABILITY]), 0.0)
        self.assertEqual(float(logits.grad[25, ABILITY]), 0.0)
        even = torch.softmax(torch.zeros(B, N_ACTIONS).masked_fill(~mask, -1e9), -1)
        self.assertEqual(float(T.ability_term(even, mask, a, deck)[0]), 0.0)
        a.ability_floor = 0.0
        self.assertEqual(float(T.ability_term(pr.detach(), mask, a, deck)[0]), 0.0)


class LaneDefense(unittest.TestCase):
    def test_play_counted_by_push_lane_in_its_view(self):
        """_count_lane_def: a play while enemy troops are on its half counts under the lane holding
        more of their hit points (as its view shows it, flip included) and as on that lane or not;
        middle columns and towers are left out; the episode logs lane_defense and the trainer sums it."""
        import types
        from rl.env import _Base, Encoder, ARENA_H, TILE
        U = lambda team, x, y, hp, tower=False: types.SimpleNamespace(team=team, x=x, y=y, hp=hp, tower=tower)
        for flip in (False, True):
            enc = types.SimpleNamespace(view_y=Encoder.view_y, flip=[flip, False])
            enc.view_col = lambda team, col, e=enc: 17 - col if e.flip[team] else col
            units = [U(1, 15 * TILE, 10 * TILE, 900), U(1, 2 * TILE, 12 * TILE, 200),
                     U(1, 2 * TILE, 25 * TILE, 5000), U(1, 3 * TILE, 6 * TILE, 3000, tower=True)]
            env = types.SimpleNamespace(enc=enc, battle=types.SimpleNamespace(units=units), lane_def=[[0] * 4, [0] * 4])
            for x in (14 * TILE, 3 * TILE, 8 * TILE + 500):        # (push lane, other lane, middle column)
                _Base._count_lane_def(env, 0, x)
            # arena right holds the push: its view right unflipped, its view left flipped
            self.assertEqual(env.lane_def[0], [2, 1, 0, 0] if flip else [0, 0, 2, 1])
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertIn('"lane_def": s["env"].lane_defense(me)', src)
        self.assertIn('row["lane_def_right"]', src)
        page = viewer_page()
        self.assertNotIn("lane_answer", page)    # (its graph went 2026-12-25, user; still logged)
        self.assertNotIn('key: "lane_view_left"', page)

    def test_every_line_under_a_graph_is_drawn(self):
        # a graph whose 'm.key === X' block pushes a line under it needs sub: true, or the line never
        # shows (the lane graph went live without it, 2026-12-12)
        import re

        def lined(lines):
            keys = set()
            for i, l in enumerate(lines):
                if "subText.push" not in l:
                    continue
                for j in range(i, max(i - 26, -1), -1):
                    m = re.search(r'if \(m\.(?:key === "(\w+)"|\w+)', lines[j])
                    if m:
                        if m.group(1):
                            keys.add(m.group(1))
                        break
            return keys

        self.assertEqual(lined(['if (m.key === "x") {', '  subText.push("a");', '}',
                                'if (m.back) {', '  subText.push("b");', '}']), {"x"})
        lines = viewer_page().split("\n")
        for k in lined(lines):
            row = next(l for l in lines if '{key: "%s",' % k in l)
            self.assertIn("sub: true", row, k)
        # (each prediction's push goes under it: a part training measures, by its name in the log)
        pushes = [l for l in lines if ' push: "' in l and "{key:" in l]
        self.assertEqual({re.search(r'push: "(\w+)"', l).group(1) for l in pushes},
                         {"value", "damage", "dealt", "next_play", "next_where", "next_when"})
        for l in pushes:
            self.assertIn("sub: true", l)

    def test_switched_off_feature_has_no_graphs(self):
        # a feature the start command turns off takes its viewer graphs and section with it (user
        # 2026-12-12: the Search teacher section stayed after --teach 0). Add new features here.
        import shlex
        cmd = ROOT / "plan" / "start_command.txt"
        if not cmd.exists():
            self.skipTest("no plan/start_command.txt here")
        args = shlex.split(cmd.read_text(encoding="utf-8"))
        html = viewer_page()
        graphs = {"--teach": ('{key: "teach_', '["Search teacher"')}
        for flag, marks in graphs.items():
            if flag in args and args[args.index(flag) + 1] in ("0", "0.0"):
                for mark in marks:
                    self.assertNotIn(mark, html, f"{flag} is off but the viewer still has {mark}")


class ChampionIn(unittest.TestCase):
    def test_champion_found_by_internal_name(self):
        """The champion of a deck (internal card names, as a battle's deck holds them): the one
        the trainer logs ability presses under (deck_battles[deck].champ); None without one."""
        import importlib
        sys.path.insert(0, str(ROOT / "examples"))
        T = importlib.import_module("train_selfplay")
        from rl.decks import CHAMPIONS, to_internal
        names = to_internal(CARDS, list(CHAMPIONS))
        self.assertEqual(len(names), len(CHAMPIONS))
        for c in names:
            self.assertEqual(T._champion_in(["Knight", c, "Zap"]), c)
        self.assertIsNone(T._champion_in(["Knight", "Zap", "HogRider"]))


class StillBoost(unittest.TestCase):
    """--still-boost: only the weights equal in both saved networks move k times as far as the
    optimizer moves them; every other weight steps as before."""

    def test_still_weights_move_k_times(self):
        import tempfile
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay as T
        torch.manual_seed(0)
        make = lambda: torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2))  # noqa: E731
        old = make().state_dict()
        new = {k: v.clone() for k, v in old.items()}
        new["0.weight"][1:] += 0.5                      # rows 1-2 moved, row 0 sat still
        new["2.bias"] += 0.5                            # all moved
        with tempfile.TemporaryDirectory() as d:
            torch.save(old, Path(d) / "a.pt")
            torch.save({"net": new}, Path(d) / "b.pt")
            net = make()
            net.load_state_dict(new)
            still = T.still_weights(net, Path(d) / "a.pt", Path(d) / "b.pt", skip=["2"], born=7)
        self.assertEqual(still["born"], 7)
        self.assertEqual(sorted(still["idx"]), ["0.bias", "0.weight"])        # (layer "2" skipped)
        self.assertEqual(still["idx"]["0.weight"].tolist(), [0, 1, 2, 3])        # row 0
        twin = make()
        twin.load_state_dict(net.state_dict())
        x = torch.randn(16, 4)
        moved = []
        for k, m in ((1.0, twin), (5.0, net)):
            opt = torch.optim.Adam(m.parameters(), lr=0.01)
            m(x).pow(2).sum().backward()
            b0 = {n: q.detach().clone() for n, q in m.named_parameters()}
            named = dict(m.named_parameters())
            T._STILL.update(x=k, w=[(named[n], T.still_places(named[n], ix)) for n, ix in still["idx"].items()] if k != 1 else [])
            T.still_step(opt.step)
            moved.append({n: q.detach() - b0[n] for n, q in m.named_parameters()})
        T._STILL.update(x=1.0, w=[])
        one, five = moved
        torch.testing.assert_close(five["0.weight"][0], 5 * one["0.weight"][0])
        torch.testing.assert_close(five["0.bias"], 5 * one["0.bias"])
        torch.testing.assert_close(five["0.weight"][1:], one["0.weight"][1:])
        torch.testing.assert_close(five["2.weight"], one["2.weight"])
        self.assertGreater(float(one["0.weight"][0].abs().sum()), 0)
        # a parameter whose memory isn't one plain block (a transposed one): the same
        w = torch.nn.Parameter(torch.randn(3, 4).t())
        self.assertFalse(w.is_contiguous())
        at = T.still_places(w, torch.tensor([0, 5]))
        opt = torch.optim.SGD([w], lr=0.1)
        w.sum().backward()
        b0 = w.detach().clone()
        T._STILL.update(x=5.0, w=[(w, at)])
        T.still_step(opt.step)
        T._STILL.update(x=1.0, w=[])
        moved = (w.detach() - b0).reshape(-1)
        torch.testing.assert_close(moved[[0, 5]], torch.full((2,), -0.5))
        torch.testing.assert_close(moved[[1, 2, 3, 4]], torch.full((4,), -0.1))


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
        from rl.env import MAX_PLAYS, OBS_KEYS, PLAY_F
        self.assertEqual((o["plays"].shape, o["play_ids"].shape), ((MAX_PLAYS, PLAY_F), (MAX_PLAYS,)))
        self.assertFalse(o["plays"].any() or o["play_ids"].any())         # (no history given: no plays)
        from rl.env import FX_F
        self.assertEqual((o["unit_fx"].shape, o["unit_bits"].shape), ((MAX_UNITS, FX_F), (MAX_UNITS, 2)))
        self.assertFalse(o["unit_fx"].any() or o["unit_bits"].any())      # (no effects, every unit idle)
        self.assertEqual(set(o), set(OBS_KEYS))

    def test_mirroring(self):
        b, enc = FakeBattle(), Encoder(CARDS)
        g0, g1 = enc.observe(b, 0)["grid"], enc.observe(b, 1)["grid"]
        # team 0's own towers (channel 3) at the bottom; team 1 sees its own there too
        self.assertGreater(g0[3, :16].sum(), 0)
        self.assertGreater(g1[3, :16].sum(), 0)
        self.assertEqual(g0[3, 16:].sum(), 0)

    def test_mask(self):
        # the tiles come from the backend's drop check (EngineBattle.zones; see WithBackend.test_drop_zones)
        b, enc = FakeBattle(elixir=3.0), Encoder(CARDS)
        m = enc.action_mask(b, 0)
        self.assertEqual(m.shape, (N_ACTIONS,))
        self.assertTrue(m[:ABILITY].all() and ABILITY == len(WAITS))     # the waits: all, a card is playable
        self.assertFalse(m[ABILITY])
        b0 = FakeBattle(elixir=0.0)                                       # nothing playable: one wait, the longest
        m0 = enc.action_mask(b0, 0)
        self.assertFalse(m0[PLAY_BASE:].any())
        self.assertFalse(m0[:IDLE_WAIT].any())
        self.assertTrue(m0[IDLE_WAIT] and IDLE_WAIT == ABILITY - 1 and WAITS[IDLE_WAIT] == max(WAITS))
        self.assertTrue(m0[SAVE_BASE:PLAY_BASE].any())                    # (the save-ups stay)
        bd = FakeBattle(elixir=10.0)                                      # the battle decided: that wait alone
        bd.towers[3].hp = 0
        md = enc.action_mask(bd, 0)
        self.assertTrue(Encoder.decided(bd) and md[IDLE_WAIT] and md.sum() == 1)
        knight = tile_mask(m, 0).reshape(H, W)
        self.assertTrue((knight == b.zones[0][0]).all())                  # exactly the zone
        self.assertTrue(m[play_action(0, 9, 9)] and not m[play_action(0, 9, 20)])
        self.assertFalse(tile_mask(m, 1).any())                           # Fireball unaffordable at 3
        b.players[0].elixir = 10.0
        self.assertTrue(tile_mask(enc.action_mask(b, 0), 1).all())        # its zone: anywhere
        b.zones[0][2] = None                                              # no zone reported: not offered
        self.assertFalse(tile_mask(enc.action_mask(b, 0), 2).any())

    def test_policy_server(self):
        """Moves picked by the main process for a worker (rl/infer.py): legal, one per observation."""
        import multiprocessing as mp
        from rl.env import Vocab
        from rl.infer import PolicyClient, PolicyServer
        from rl.model import ClashNet
        enc, b = Encoder(CARDS), FakeBattle(elixir=10.0)
        vocab = Vocab(CARDS)
        mine, theirs = mp.Pipe()
        server = PolicyServer(lambda: [theirs], lambda: ClashNet(len(vocab.units), len(vocab.cards)))
        server.set_net("play", ClashNet(len(vocab.units), len(vocab.cards)).state_dict())
        server.start()
        try:
            obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
            acts, logps, vals = PolicyClient(mine).policy("play", [obs, obs, obs], [mask, mask, mask])
            self.assertEqual((len(acts), len(logps), len(vals)), (3, 3, 3))
            self.assertTrue(all(mask[a] for a in acts) and all(lp <= 0 for lp in logps))
            with self.assertRaises(RuntimeError):                     # an unknown network: reported, not hung
                PolicyClient(mine).policy("no_such_file.pt", [obs], [mask])
        finally:
            server.stop()
        # a request read from a pipe whose block the server no longer has (an exam's, closed as it ended)
        # is dropped; the others asking the same network in that round are answered (2026-12-18: it
        # failed the whole round)
        mine, theirs = mp.Pipe()
        gone_w, gone_s = mp.Pipe()
        server = PolicyServer(lambda: [theirs, gone_s], lambda: ClashNet(len(vocab.units), len(vocab.cards)))
        server.set_net("play", ClashNet(len(vocab.units), len(vocab.cards)).state_dict())
        client = PolicyClient(mine)
        gone_w.send([("play", 0, 0, 1, False)])                     # (no "hello": no block for it)
        client.send([("play", [obs, obs], [mask, mask])])
        server.start()
        try:
            acts, logps, vals = client.recv()[0]
            self.assertEqual(len(acts), 2)
            self.assertTrue(all(mask[a] for a in acts))
        finally:
            server.stop()

    def test_saved_on_cpu(self):
        """--saved-on-cpu: a saved policy's sampled moves come from the CPU threads, the same as the
        server's own pass gives with the same draws; "play" and picks made another way (an exam's)
        stay with the server; a worker's answers still come back in the order it asked."""
        import multiprocessing as mp
        import tempfile
        import torch
        from rl.env import Vocab
        from rl.infer import PolicyClient, PolicyServer
        from rl.model import ClashNet
        enc, b = Encoder(CARDS), FakeBattle(elixir=10.0)
        vocab = Vocab(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))     # noqa: E731
        torch.manual_seed(3)
        saved = make()
        with torch.no_grad():
            for prm in saved.parameters():
                prm.normal_(0, 0.05)
        play_sd = make().state_dict()                       # (one "play" network for both servers)
        obs, m = enc.observe(b, 0), enc.action_mask(b, 0)
        with tempfile.TemporaryDirectory() as tmp:
            key = str(Path(tmp) / "snap_000100.pt")
            torch.save({"net": saved.state_dict()}, key)
            got = {}
            for cpu in (0, 2):
                mine, theirs = mp.Pipe()
                server = PolicyServer(lambda: [theirs], make, device="cpu", cpu_saved=cpu)
                server.set_net("play", play_sd)
                if cpu:                                     # (the CPU answer comes last: the later requests are ready first)
                    import time as _t
                    slow = server._cpu_answer
                    server._cpu_answer = lambda *x: (_t.sleep(0.4), slow(*x))[1]
                server.start()
                try:
                    c = PolicyClient(mine, slots=3)
                    # three requests before any answer: the first waits on the CPU, the later ones
                    # must not overtake it
                    c.send([("play", [obs], [m], False, [5]), (key, [obs, obs], [m, m], False, [1, 2])], slot=0)
                    c.send([("play", [obs, obs, obs], [m, m, m], False, [7, 8, 9])], slot=1)
                    c.send([(key, [obs], [m], True, None)], slot=2)       # (a greedy pick: not sampled)
                    got[cpu] = [c.recv(), c.recv(), c.recv()]
                    self.assertEqual(server.timing["obs_cpu"], 2 if cpu else 0)   # (the greedy pick: not on the CPU)
                finally:
                    server.stop()
                self.assertEqual([len(x) for x in got[cpu]], [2, 1, 1])
                self.assertEqual([len(x[0][0]) for x in got[cpu]], [1, 3, 1])
                self.assertEqual(len(got[cpu][0][1][0]), 2)
            for x, y in zip(got[0], got[2]):
                for px, py in zip(x, y):
                    self.assertEqual(px[0], py[0])                  # the same moves
                    for a1, a2 in zip(px[1] + px[2], py[1] + py[2]):
                        self.assertAlmostEqual(a1, a2, places=5)    # (odds and value: the same pass on the CPU)

    def test_shared_move_draws(self):
        """Shared move draws (paired search copies, rl.model.draw_table): rows with the same draw pick
        the same move from the same odds, on the server as in pick_moves; over many draws the moves
        still follow the network's odds; -1 is a draw of its own."""
        import math
        import multiprocessing as mp
        import torch
        from rl.env import N_ACTIONS, Vocab
        from rl.infer import PolicyClient, PolicyServer
        from rl.model import ClashNet, pick_moves
        logits = torch.zeros(2000, N_ACTIONS)
        logits[:, 1] = math.log(3)
        mask = torch.zeros(2000, N_ACTIONS, dtype=torch.bool)
        mask[:, :2] = True
        a, _ = pick_moves(logits, mask, False, draw=torch.arange(2000) % 1024)
        self.assertTrue(torch.equal(a[:976], a[1024:]))
        self.assertAlmostEqual(float((a == 1).float().mean()), 0.75, delta=0.05)
        a, _ = pick_moves(logits, mask, False, draw=torch.full((2000,), -1))
        self.assertAlmostEqual(float((a == 1).float().mean()), 0.75, delta=0.05)
        enc, b = Encoder(CARDS), FakeBattle(elixir=10.0)
        vocab = Vocab(CARDS)
        mine, theirs = mp.Pipe()
        server = PolicyServer(lambda: [theirs], lambda: ClashNet(len(vocab.units), len(vocab.cards)))
        server.set_net("play", ClashNet(len(vocab.units), len(vocab.cards)).state_dict())
        server.start()
        try:
            obs, m = enc.observe(b, 0), enc.action_mask(b, 0)
            c, picked = PolicyClient(mine), []
            # (64 draws: a fresh network takes the usual wait ~87% of the time, so 8 fixed draws could all
            # pick it - they did once the move list grew by one, 2026-12-20, the draw table's numbers moving)
            for d in range(64):
                c.send([("play", [obs, obs], [m, m], False, [d, d]), ("play", [obs], [m], False, None)])
                (x, _, _), _ = c.recv()
                self.assertEqual(x[0], x[1])
                picked.append(x[0])
            self.assertTrue(all(m[x] for x in picked) and len(set(picked)) > 1)
        finally:
            server.stop()

    def test_entropy_floor(self):
        """The exploration bonus pushes the choice entropy up only below --ent-floor; with no
        floor it always does (the constant bonus of run2 / run3)."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch                  # (the script loads torch in main)
        for floor, ent, push in ((0.4, 0.3, True), (0.4, 0.9, False), (None, 0.9, True)):
            x = torch.tensor(ent, requires_grad=True)
            loss, on = train_selfplay.entropy_term(x, types.SimpleNamespace(ent_floor=floor))
            loss.backward()
            self.assertEqual(on, 1.0 if push else 0.0)
            self.assertEqual(x.grad.item(), -1.0 if push else 0.0)   # lower loss = higher entropy

    def test_lane_summary(self):
        """lane_summary: its troop and building plays by lane, left as the game shows the board from its
        seat (red: the arena's right) and as its own view showed it (flipped or not); spells, the
        middle two columns, the other side's plays and plays before a part-way start left out."""
        import types
        from rl.env import _Base, Encoder
        enc = Encoder(CARDS)
        kind = {"Knight": "troop", "Cannon": "building", "Fireball": "spell"}
        fake = types.SimpleNamespace(cards=types.SimpleNamespace(kind=lambda c: kind.get(c, "troop")), enc=enc,
                                     started_at=10)
        fake.play_log = [(5, 0, "Knight", 2, 20),           # (before the start: out)
                         (20, 0, "Knight", 2, 20), (30, 0, "Cannon", 15, 20), (40, 0, "Knight", 3, 20),
                         (50, 0, "Fireball", 2, 10),        # (a spell: out)
                         (60, 0, "Knight", 8, 20),          # (a middle column: out)
                         (70, 1, "Knight", 2, 20), (80, 1, "Knight", 14, 20)]
        enc.flip = [False, False]
        self.assertEqual(_Base.lane_summary(fake, 0), [2, 1, 2, 1])
        self.assertEqual(_Base.lane_summary(fake, 1), [1, 1, 1, 1])
        fake.play_log.append((90, 1, "Cannon", 16, 20))     # (red, the arena's right: its left in the game)
        self.assertEqual(_Base.lane_summary(fake, 1), [2, 1, 1, 2])
        enc.flip = [True, True]                             # (each view flipped left-right)
        self.assertEqual(_Base.lane_summary(fake, 0), [2, 1, 1, 2])
        self.assertEqual(_Base.lane_summary(fake, 1), [2, 1, 2, 1])

    def test_next_play_guess(self):
        """--aux-next: the opponent's next-play output is built only when asked for (ClashNet.use_next),
        changes no move and no value, is read only while learning, loads from a network without it and
        is dropped by one without it; each decision's answer is the opponent's next card within 10 s (0:
        none, -1: the battle ended first), and the loss skips decisions with none."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay as t
        from rl.env import Vocab, TICK_MS
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 3)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(3, 1)
        torch.manual_seed(2)
        plain = ClashNet(len(vocab.units), len(vocab.cards))
        self.assertIsNone(plain.nxt)
        try:
            ClashNet.use_next = True
            withn = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_next = False
        before = withn.nxt.weight.detach().clone()
        withn.load_state_dict(plain.state_dict())                     # (none saved: keeps its own)
        self.assertTrue(torch.equal(withn.nxt.weight, before))
        with torch.no_grad():
            la, va = plain(obs, mask)
            lb, vb = withn(obs, mask)
        self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
        self.assertIsNone(withn.last_next)                             # (not read when playing)
        withn(obs, mask)
        self.assertEqual(tuple(withn.last_next.shape), (3, len(vocab.cards)))
        withn.last_next.sum().backward()
        self.assertGreater(float(withn.nxt.weight.grad.abs().sum()), 0)
        self.assertGreater(float(withn.trunk[0].weight.grad.abs().sum()), 0)     # (it shapes the decision vector)
        plain.load_state_dict(withn.state_dict())                      # (a network without it ignores it)
        self.assertFalse(any(k.startswith("nxt.") for k in plain.state_dict()))
        # answers: the opponent's first play after the decision, if within NEXT_AHEAD_MS; none by then: 0; the
        # battle over first: -1; the rest wait
        ahead = t.NEXT_AHEAD_MS // TICK_MS
        ids = {"Knight": 5, "Fireball": 9}
        out = [-1] * 4
        wait = [(0, 100, 0), (1, 100, 1), (2, 150, 2), (3, 160, 2)]
        played = [(110, "Knight", 3), (100 + ahead + 1, "Fireball", 4)]
        t.settle_next(wait, out, played, 100 + ahead + 1, ids.get)
        self.assertEqual(out, [5, 0, -1, -1])
        self.assertEqual([w[0] for w in wait], [2, 3])
        t.settle_next(wait, out, played, 150 + ahead, ids.get)
        self.assertEqual(out, [5, 0, 0, -1])
        t.settle_next(wait, out, played, 170, ids.get, final=True)
        self.assertEqual((out, wait), ([5, 0, 0, -1], []))
        # the loss: decisions without an answer left out
        lg = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
        loss, ok = t.aux_next_loss(lg, torch.tensor([0, -1, 2]))
        self.assertEqual(ok.tolist(), [True, False, True])
        want = float(torch.nn.functional.cross_entropy(lg[[0, 2]], torch.tensor([0, 2])))
        self.assertAlmostEqual(float(loss), want, places=6)
        self.assertEqual(float(t.aux_next_loss(lg, torch.tensor([-1, -1, -1]))[0]), 0.0)

    def test_where_and_when_guess(self):
        """--aux-where / --aux-when: the two outputs are built only when asked for, change no move and no
        value, are read only while learning, load from a network without them and are dropped by one
        without them. Answers: the area of the opponent's next play in the deciding player's own view
        (lane x depth) from where it was sent, and the time bin from the decision to that sending; none
        in 10 s: the last bin and no area; the battle over first: -1."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay as t
        from rl.engine import ARENA_W, ARENA_H
        from rl.env import Vocab, TICK_MS
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 3)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(3, 1)
        torch.manual_seed(4)
        plain = ClashNet(len(vocab.units), len(vocab.cards))
        self.assertIsNone(plain.nxt_where)
        try:
            ClashNet.use_where = ClashNet.use_when = True
            withw = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_where = ClashNet.use_when = False
        withw.load_state_dict(plain.state_dict())                     # (none saved: keeps its own)
        with torch.no_grad():
            la, va = plain(obs, mask)
            lb, vb = withw(obs, mask)
        self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
        self.assertIsNone(withw.last_where)                            # (not read when playing)
        withw(obs, mask)
        self.assertEqual((tuple(withw.last_where.shape), tuple(withw.last_when.shape)), ((3, t.WHERE_N), (3, t.WHEN_N)))
        (withw.last_where.sum() + withw.last_when.sum()).backward()
        self.assertGreater(float(withw.trunk[0].weight.grad.abs().sum()), 0)     # (they shape the decision vector)
        plain.load_state_dict(withw.state_dict())                      # (a network without them ignores them)
        self.assertFalse(any(k.startswith("nxt_") for k in plain.state_dict()))
        # areas in the deciding player's view: lane by x, depth by y (its own back row at y 0)
        L, R = ARENA_W * 0.25, ARENA_W * 0.75
        self.assertEqual([t.where_class(L, 28000), t.where_class(L, 20000), t.where_class(L, 8000),
                          t.where_class(R, 28000), t.where_class(R, 20000), t.where_class(R, 8000)], [0, 1, 2, 3, 4, 5])
        # the top player's view of a bottom-side point: y turned round (and x when its view is flipped)
        enc.flip = [False, True]
        self.assertEqual(t.where_class(enc.view_x(1, L), enc.view_y(1, 8000)), 3)      # (its right, its back)
        # answers
        sec = 1000 // TICK_MS
        view = lambda x, y: t.where_class(x, y)                        # noqa: E731
        where, when = [-1] * 5, [-1] * 5
        wait = [(0, 100, 0), (1, 95, 0), (2, 300, 1), (3, 300, 1), (4, 300 + 2 * sec, 1)]
        played = [(100 + 3 * sec, "Knight", 3), (300 + 12 * sec, "Fireball", 4)]
        sent = [(100 + 3 * sec - 20, "Knight", L, 20000, False), (300 + 12 * sec - 20, "Fireball", R, 8000, False)]
        t.settle_where_when(wait, where, when, played[:1], sent[:1], 300 + 10 * sec, view)   # (the Fireball not yet)
        # (0: sent 2 s after - bin 2-5 s, left front; 1: from tick 95 - the same; 2 and 3: none in 10 s;
        # 4 waits)
        self.assertEqual(when[:4], [2, 2, 4, 4])
        self.assertEqual(where[:4], [1, 1, -1, -1])
        self.assertEqual([w[0] for w in wait], [4])
        t.settle_where_when(wait, where, when, played, sent, 300 + 12 * sec, view)
        self.assertEqual((where[4], when[4]), (5, 3))                  # (sent ~9 s after it: 5-10 s, right, its side)
        w2, n2 = [-1], [-1]
        t.settle_where_when([(0, 300 + 12 * sec - 30, 1)], w2, n2, played, sent, 300 + 12 * sec, view)
        self.assertEqual((w2, n2), ([5], [0]))                         # (sent 10 ticks after: under 1 s, right, its side)
        w3, n3, wt = [-1], [-1], [(0, 2000, 2)]
        t.settle_where_when(wt, w3, n3, played, sent, 2050, view, final=True)
        self.assertEqual((w3, n3, wt), ([-1], [-1], []))
        # a champion's ability press counts as a play: its area where its unit stood (here the
        # Archer Queen on the left, their back); the first of a card play and a press answers
        presses = [(100 + sec, "ArcherQueen", 1, L, 28000)]
        w4, n4 = [-1, -1], [-1, -1]
        wt = [(0, 100, 0, 0), (1, 100 + 2 * sec, 0, 1)]                # (the 2nd from after the press)
        t.settle_where_when(wt, w4, n4, played[:1], sent[:1], 100 + 4 * sec, view, presses=presses)
        self.assertEqual((w4, n4), ([0, 1], [1, 0]))   # (the press 1 s after: 1-2 s, left back; then the Knight)
        # no card play known yet: the press answers unless a card was sent between the decision and it
        w5, n5, wt = [-1], [-1], [(0, 100, 0, 0)]
        t.settle_where_when(wt, w5, n5, [], [], 100 + 2 * sec, view, presses=presses)
        self.assertEqual((w5, n5, wt), ([0], [1], []))
        w6, n6, wt = [-1], [-1], [(0, 100, 0, 0)]
        t.settle_where_when(wt, w6, n6, [], [(100 + 10, "Knight", L, 20000, False)], 100 + 2 * sec, view, presses=presses)
        self.assertEqual((w6, n6, len(wt)), ([-1], [-1], 1))           # (the Knight on its way: wait for it)

    def test_damage_taken_prediction(self):
        """--aux-damage: the damage-taken output is built only when asked for (ClashNet.use_dmg),
        changes no move and no value, is read only while learning, loads from a network without it
        and is dropped by one without it; each decision's target is its own towers' health lost in
        the next 30 s (or to the battle's end), and the loss skips decisions with none."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay as t
        t.torch = torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 3)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(3, 1)
        torch.manual_seed(2)
        plain = ClashNet(len(vocab.units), len(vocab.cards))
        self.assertIsNone(plain.dmg)
        try:
            ClashNet.use_dmg = True
            withd = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_dmg = False
        before = withd.dmg.weight.detach().clone()
        withd.load_state_dict(plain.state_dict())                     # (none saved: keeps its own)
        self.assertTrue(torch.equal(withd.dmg.weight, before))
        with torch.no_grad():
            la, va = plain(obs, mask)
            lb, vb = withd(obs, mask)
        self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
        self.assertIsNone(withd.last_dmg)                              # (not read when playing)
        withd(obs, mask)
        self.assertEqual(tuple(withd.last_dmg.shape), (3,))
        withd.last_dmg.sum().backward()
        self.assertGreater(float(withd.dmg.weight.grad.abs().sum()), 0)
        plain.load_state_dict(withd.state_dict())                      # (a network without it ignores it)
        self.assertFalse(any(k.startswith("dmg.") for k in plain.state_dict()))
        # targets: 30 s on, or the battle's end; the rest wait
        out = [float("nan")] * 3
        wait = [(0, 1000, 1.0), (1, 20000, 0.9), (2, 40000, 0.9)]
        t.settle_dmg(wait, out, 31000, 0.8)
        self.assertAlmostEqual(out[0], 0.2, places=6)
        self.assertEqual([w[0] for w in wait], [1, 2])
        t.settle_dmg(wait, out, 45000, 0.7, final=True)
        self.assertAlmostEqual(out[1], 0.2, places=6)
        self.assertAlmostEqual(out[2], 0.2, places=6)
        self.assertEqual(wait, [])
        # the loss: decisions without a target left out
        loss, ok = t.aux_damage_loss(torch.tensor([0.1, 0.5, 0.0]), torch.tensor([0.3, float("nan"), 0.0]))
        self.assertEqual(ok.tolist(), [True, False, True])
        self.assertAlmostEqual(float(loss), 0.02, places=6)
        loss, ok = t.aux_damage_loss(torch.tensor([0.1]), torch.tensor([float("nan")]))
        self.assertEqual(float(loss), 0.0)

    def test_damage_dealt_prediction(self):
        """--aux-dealt (user 2026-12-19): the damage-dealt output is built only when asked for
        (ClashNet.use_dealt), beside or without the damage-taken one; changes no move and no value, is
        read only while learning, loads from a network without it (the live one) and is dropped by one
        without it."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 3)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(3, 1)
        torch.manual_seed(2)
        try:
            ClashNet.use_dmg = True
            old = ClashNet(len(vocab.units), len(vocab.cards))          # (as the live network: damage taken only)
            ClashNet.use_dealt = True
            new = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_dmg = ClashNet.use_dealt = False
        self.assertIsNone(old.dealt)
        before = new.dealt.weight.detach().clone()
        new.load_state_dict(old.state_dict())                         # (none saved: keeps its own)
        self.assertTrue(torch.equal(new.dealt.weight, before))
        self.assertTrue(torch.equal(new.dmg.weight, old.dmg.weight))  # (the damage-taken one carried over)
        with torch.no_grad():
            la, va = old(obs, mask)
            lb, vb = new(obs, mask)
        self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
        self.assertIsNone(new.last_dealt)                             # (not read when playing)
        new(obs, mask)
        self.assertEqual(tuple(new.last_dealt.shape), (3,))
        new.last_dealt.sum().backward()
        self.assertGreater(float(new.dealt.weight.grad.abs().sum()), 0)
        old.load_state_dict(new.state_dict())                         # (a network without it ignores it)
        self.assertFalse(any(k.startswith("dealt.") for k in old.state_dict()))

    def test_slot_scorer(self):
        """The shared slot scorer (rl.model.SlotScore): a network saved before it loads with it off and
        gives exactly the same moves and value (so the move server can hold old networks beside new);
        switched on (start_from), the same hand in any of the 24 slot orders gives the same chance to
        each card (playing and in the learning pass, rows trimmed), the old network does not; saved
        and loaded it stays on; and tools/slot_distill.py puts its targets back in the right order."""
        import torch
        sys.path.insert(0, str(ROOT / "tools"))
        import slot_distill as sd_tool
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        ob1 = enc.observe(b, 0)
        self.assertEqual(len(set(ob1["hand"][:4].tolist()) - {0}), 4)
        obs = to_torch([ob1] * 2)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(2, 1)
        obs["scalars"][1, 13:21] = torch.tensor([0.3, 0.5, 0.2, 0.4, 1, 0, 1, 1])     # (costs and ready flags apart)
        mask[1, sd_tool.SAVE_BASE + 1] = False
        torch.manual_seed(2)
        try:
            ClashNet.use_core = True
            plain = ClashNet(len(vocab.units), len(vocab.cards))
            ClashNet.use_slots = True
            withs = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = ClashNet.use_slots = False
        # (as if trained: the heads and the core shaped. 0.1, not 0.5: at 0.5 one card took every chance
        # in every order on about half the seeds - an input added on 2026-12-18 moved the draws there)
        with torch.no_grad():
            for lin in (plain.pi_type, plain.core.x_out, plain.core.u_out):
                lin.weight.normal_(0, 0.1)
            for q in plain.queries:
                q.weight.normal_(0, 0.1)
        self.assertIsNone(plain.slots)
        withs.load_state_dict(plain.state_dict())               # a network from before it: off
        self.assertEqual(float(withs.slots.on), 0.0)
        self.assertNotIn("slots", withs.added_layers)           # (not boosted: it is started by slot_distill)
        plain.eval(), withs.eval()

        def by_card(net, grad=False):
            """[24, 2, 11] the chances by slot, put back in the first order's slots; and [24, 2] values."""
            outs, vals = [], []
            for p in sd_tool.PERMS:
                with torch.set_grad_enabled(grad):
                    pr, v = sd_tool.chances(net, sd_tool.permute_obs(obs, p), sd_tool.permute_mask(mask, p))
                pr = pr.detach()
                back = torch.zeros_like(pr).scatter_add_(1, torch.as_tensor(sd_tool.perm_index(p))[None].expand(2, -1), pr)
                outs.append(sd_tool.by_slot(back))
                vals.append(v.detach())
            return torch.stack(outs), torch.stack(vals)

        with torch.no_grad():
            la, va = plain(obs, mask)
            lb, vb = withs(obs, mask)
        self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
        old_cards, _ = by_card(plain)
        self.assertGreater(float((old_cards - old_cards[0]).abs().max()), 1e-3)      # (the old one minds the order)
        withs.slots.start_from(withs)
        with torch.no_grad():
            withs.slots.score[2].weight.normal_(0, 0.5)         # (as if it had learned which card to play)
        for grad in (False, True):
            cards, vals = by_card(withs, grad)
            self.assertLess(float((cards - cards[0]).abs().max()), 1e-5, grad)
            self.assertLess(float((vals - vals[0]).abs().max()), 1e-5, grad)
        with torch.no_grad():                                   # (and the cards' scores do differ)
            x = withs._body(obs)[0]
            s = withs.slots.scores(x, withs.slots.slot_in(withs._body(obs)[3], obs["scalars"]))
        self.assertGreater(float((s - s.mean(1, keepdim=True)).abs().max()), 1e-3)
        again = ClashNet(len(vocab.units), len(vocab.cards))    # saved with it on: built for it, on
        again.load_state_dict(withs.state_dict())
        self.assertEqual(float(again.slots.on), 1.0)
        with torch.no_grad():
            self.assertTrue(torch.allclose(again.eval()(obs, mask)[0], withs(obs, mask)[0], atol=1e-5))
        # the targets: every order's chances averaged back in the first order's slots
        tgt, val, kl_own = sd_tool.targets(plain, [(ob1, mask[0].numpy())] * 3, "cpu", chunk=2)
        self.assertTrue(torch.allclose(tgt.float().sum(1), torch.ones(3), atol=1e-2))
        self.assertTrue(torch.allclose(sd_tool.by_slot(tgt[:1].float())[0], old_cards[:, 0].mean(0), atol=2e-3))
        self.assertTrue((kl_own >= 0).all() and torch.isfinite(val).all())

    def test_attention_core(self):
        """The attention core (rl.model.Core) is built only when asked for (ClashNet.use_core) or
        when a saved network has one; added to a trained network it changes no move and no value
        until it learns, comes last among the parameters (a saved optimizer lines up), and once it
        has learned something it moves the odds (and use_core in input_use measures that)."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        train_selfplay.torch = torch
        from rl.env import Vocab
        from rl.model import ClashNet, masked_dist, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 4)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(4, 1)
        torch.manual_seed(1)
        plain = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            plain.pi_type.weight.normal_(0, 0.5)                      # (a fresh move head is flat: give it a shape)
        self.assertIsNone(plain.core)
        try:
            ClashNet.use_core = True
            withc = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        self.assertIsNotNone(withc.core)
        withc.load_state_dict(plain.state_dict())                     # a trained network, the core added
        self.assertEqual(withc.added_layers, ["core", "core3"])        # (its third layer with it)
        last = list(withc.core.parameters()) + list(withc.core3.parameters())
        n_core = len(list(withc.core.parameters()))
        self.assertEqual([id(p) for p in list(withc.parameters())[-len(last):]][:n_core], [id(p) for p in withc.core.parameters()])
        self.assertEqual([id(p) for p in list(withc.parameters())[-len(withc.core3.state_dict()):]],
                         [id(p) for p in withc.core3.parameters()])
        with torch.no_grad():
            la, va = plain(obs, mask)
            lb, vb = withc(obs, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
            for lin in (withc.core.x_out, withc.core.u_out):         # (as if it had learned something)
                lin.weight.normal_(0, 0.5)
            lc, vc = withc(obs, mask)
        self.assertFalse(torch.allclose(la, lc, atol=1e-3))
        self.assertFalse(torch.allclose(va, vc, atol=1e-3))
        self.assertGreater(train_selfplay.input_use(withc.eval(), obs, mask)["use_core"], 0)
        again = ClashNet(len(vocab.units), len(vocab.cards))           # a saved network with a core: built for it
        self.assertIsNone(again.core)
        again.load_state_dict(withc.state_dict())
        self.assertIsNotNone(again.core)
        with torch.no_grad():
            self.assertTrue(torch.allclose(again(obs, mask)[0], lc, atol=1e-5))
        self.assertTrue(torch.isfinite(masked_dist(lc, mask).probs).all())

    def test_core_third_layer(self):
        """The core's third layer (ClashNet.core3, 2026-12-13): a network saved with the 2-layer core
        loads with it added (ADDED_LAYERS: its own 5x boost) and plays exactly as before; once it
        has learned something it moves the odds, the learning step's trimmed pass still gives the
        playing pass's numbers, and input_use's use_core leaves all three layers out."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay
        train_selfplay.torch = torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        torch.manual_seed(3)
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        bs = [FakeBattle(elixir=e) for e in (3.0, 6.0, 10.0)]
        obs = to_torch([enc.observe(b, 0) for b in bs])
        mask = torch.as_tensor(np.stack([enc.action_mask(b, 0) for b in bs]))
        try:
            ClashNet.use_core = True
            old = ClashNet(len(vocab.units), len(vocab.cards))
            new = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        with torch.no_grad():                                        # (a trained 2-layer core)
            for lin in (old.core.x_out, old.core.u_out, old.pi_type):
                lin.weight.normal_(0, 0.5)
        sd = {k: v for k, v in old.state_dict().items() if not k.startswith("core3.")}
        new.load_state_dict(sd)
        self.assertEqual(new.added_layers, ["core3"])
        with torch.no_grad():
            la, va = old.eval()(obs, mask)
            lb, vb = new.eval()(obs, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-5))
            for lin in (new.core3.proj, new.core3.ff[2]):            # (as if it had learned something)
                lin.weight.normal_(0, 0.3)
            lc, vc = new(obs, mask)
        self.assertFalse(torch.allclose(la, lc, atol=1e-3))
        lt, vt = new.train()(obs, mask)                              # (grad on: the trimmed pass)
        self.assertTrue(torch.allclose(lt.detach(), lc, atol=1e-4) and torch.allclose(vt.detach(), vc, atol=1e-4))
        (lt[mask].sum() + vt.sum()).backward()
        self.assertGreater(float(new.core3.proj.weight.grad.abs().sum()), 0)
        new.core_off = True
        with torch.no_grad():
            off = new.eval()(obs, mask)[0]
        new.core_off = False
        try:
            ClashNet.use_core = True
            bare = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        bare.load_state_dict({k: v for k, v in new.state_dict().items()})
        bare.core_off = True
        with torch.no_grad():
            self.assertTrue(torch.allclose(off, bare.eval()(obs, mask)[0], atol=1e-5))
        self.assertGreater(train_selfplay.input_use(new.eval(), obs, mask)["use_core"], 0)
        again = ClashNet(len(vocab.units), len(vocab.cards))           # a saved network with all three: built for it
        again.load_state_dict(new.state_dict())
        self.assertEqual(again.added_layers, [])
        with torch.no_grad():
            self.assertTrue(torch.allclose(again.eval()(obs, mask)[0], lc, atol=1e-5))

    def test_core_worked_out_again_on_the_way_back(self):
        """Learning in full precision on the GPU recomputes the attention core on the way back
        (ClashNet.core_checkpoint, set by ppo_update) to fit the 4 GB card: the same loss and the
        same gradient for every weight as keeping its in-between results."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, masked_dist, to_torch
        torch.manual_seed(5)
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        obs = to_torch([enc.observe(FakeBattle(elixir=e), 0) for e in (3.0, 6.0, 10.0)])
        mask = torch.as_tensor(np.stack([enc.action_mask(FakeBattle(elixir=e), 0) for e in (3.0, 6.0, 10.0)]))
        try:
            ClashNet.use_core = True
            net = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        with torch.no_grad():
            for lin in (net.core.x_out, net.core.u_out, net.pi_type):
                lin.weight.normal_(0, 0.5)
        act = torch.stack([torch.nonzero(m)[0, 0] for m in mask])
        out = []
        for ck in (False, True):
            net.core_checkpoint = ck
            net.zero_grad()
            logits, v = net(obs, mask)
            loss = -masked_dist(logits, mask).log_prob(act).sum() + v.pow(2).sum()
            loss.backward()
            out.append((loss.detach(), [p.grad.clone() if p.grad is not None else None for p in net.parameters()]))
        self.assertTrue(torch.allclose(out[0][0], out[1][0], rtol=1e-6, atol=1e-6))
        moved = 0
        for g0, g1 in zip(out[0][1], out[1][1]):
            self.assertEqual(g0 is None, g1 is None)
            if g0 is not None:
                self.assertTrue(torch.allclose(g0, g1, rtol=1e-5, atol=1e-7))
                moved += int(g0.abs().sum() > 0)
        self.assertGreater(moved, 10)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.core.parameters()))

    def test_attention_core_without_its_empty_rows(self):
        """While learning the core leaves its list's empty rows out (Core.forward's trim: each
        decision's own items moved to the front, the decisions in groups of like size, the last
        layer only on the rows read after it): the same numbers come out as with every row, with
        the units in any rows, for a decision with no unit or play at all, and through the whole
        network there and back (ClashNet.core_trim)."""
        import torch
        from rl.env import Vocab
        from rl.model import Core, ClashNet, PLAY_F, masked_dist, to_torch
        torch.manual_seed(3)
        core = Core(256).double()
        with torch.no_grad():
            for lin in (core.x_out, core.u_out):                      # (as if it had learned something)
                lin.weight.normal_(0, 0.5)
        B, N, P = 11, 64, 32
        x, u, h = torch.randn(B, 256).double(), torch.randn(B, N, 64).double(), torch.randn(B, 16, 16).double()
        pc, plays = torch.randn(B, P, 16).double(), torch.rand(B, P, PLAY_F).double() + 0.1
        is_unit, ids = torch.zeros(B, N, dtype=torch.bool), torch.zeros(B, 16, dtype=torch.long)
        for i in range(B):
            is_unit[i, torch.randperm(N)[:3 * i]] = True              # (0..30 units, in any rows)
            ids[i, :5 + i] = 1 + i
            plays[i, 2 * i:, 0] = 0.0                                 # (0..20 plays, the newest first)
        is_unit[1], plays[1, :, 0] = False, 0.0                       # (nothing on the board, nothing played)
        for groups in (1, 3, 40):
            core.GROUPS = groups
            with torch.no_grad():
                dx, du = core(x, u, is_unit, h, ids, pc, plays)
                tx, tu = core(x, u, is_unit, h, ids, pc, plays, True)
                nx, nu = core(x, u, is_unit, h, ids, None, None, True)   # (an observation without the plays)
                fx, fu = core(x, u, is_unit, h, ids, None, None)
            self.assertTrue(torch.allclose(dx, tx, atol=1e-9) and torch.allclose(du, tu, atol=1e-9), groups)
            self.assertTrue(torch.allclose(fx, nx, atol=1e-9) and torch.allclose(fu, nu, atol=1e-9), groups)
            self.assertTrue((tu[~is_unit] == 0).all() and tu[is_unit].abs().sum() > 0)
        del core.GROUPS
        # the whole network: learning (trimmed) against playing (every row), and the learning signal
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs = to_torch([enc.observe(b, 0)] * 4)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(4, 1)
        try:
            ClashNet.use_core = True
            net = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        with torch.no_grad():
            net.pi_type.weight.normal_(0, 0.5)
            for lin in (net.core.x_out, net.core.u_out):
                lin.weight.normal_(0, 0.5)
        grads = {}
        for trim in (True, False):
            net.core_trim = trim
            logits, v = net(obs, mask)
            net.zero_grad()
            (masked_dist(logits, mask).log_prob(torch.zeros(4, dtype=torch.long)).sum() + v.sum()).backward()
            grads[trim] = (logits.detach(), torch.cat([p.grad.reshape(-1) for p in net.parameters() if p.grad is not None]))
        ok = mask.bool()
        self.assertTrue(torch.allclose(grads[True][0][ok], grads[False][0][ok], atol=1e-4))
        # (the gradients also within 1e-4 of their size: float32 rounding, which the trimmed and full
        # passes do in other orders, grows with depth - with the third layer, core3, one weight of
        # ~1M was 1.3e-4 apart at 2.77 with 4 CPU threads, 2026-12-13; sums of large parts round by the large parts'
        # size, so the bound goes by the largest gradient, ~450: 1.2e-4 apart at 0.3 with 4 threads, 2026-12-25)
        most = float(grads[False][1].abs().max())
        self.assertLess(float((grads[True][1] - grads[False][1]).abs().max()), 2e-6 * max(most, 50.0))
        self.assertGreater(float(grads[True][1].abs().sum()), 0)

    def test_learning_without_the_empty_unit_and_play_rows(self):
        """While learning the unit list's and the play history's empty rows are left out
        (ClashNet.row_trim, rl.model.filled): the same numbers come out as with every row, and the
        same learning signal for every weight - with the units and the plays in any rows, for a
        decision with no unit, with no play or with no older play, and for a batch with no play
        at all; with the attention core on too (its own rows left out, Core.forward trim). Playing
        (nothing learned) keeps every row."""
        import copy
        import torch
        from rl.env import Vocab, RECENT_PLAYS, N_STATES
        from rl.model import ClashNet, PlayHist, PLAY_F, filled, masked_dist, to_torch
        torch.manual_seed(5)
        same = lambda a, b: torch.allclose(a, b, rtol=1e-9, atol=1e-9)        # noqa: E731

        # the play history alone, in double precision
        ph = PlayHist(256).double()
        with torch.no_grad():
            ph.out.weight.normal_(0, 0.5)
            ph.out.bias.normal_(0, 0.5)
        B, N = 9, 32
        x = torch.randn(B, 256).double().requires_grad_()
        cards = torch.randn(B, N, 16).double().requires_grad_()
        plays = torch.rand(B, N, PLAY_F).double() + 0.1
        there = torch.zeros(B, N, dtype=torch.bool)
        for i in range(B):
            there[i, torch.randperm(N)[:4 * i]] = True                        # (0..32 plays, in any rows)
        for case in ("some", "none"):
            plays[..., 0] = there.double() if case == "some" else 0.0
            got = {}
            for trim in (False, True):
                at = filled(plays[..., 0] > 0, True)
                y = ph(x, cards.reshape(-1, 16)[at[0]], plays, at) if trim else ph(x, cards, plays)
                got[trim] = [y] + list(torch.autograd.grad((y * y).sum(), [x, cards] + list(ph.parameters())))
            self.assertTrue(all(same(a, c) for a, c in zip(got[False], got[True])), case)
            self.assertGreater(float(got[True][0].detach().abs().sum()), 0)
        self.assertTrue(same(got[True][0], ph.out.bias.expand(B, -1)))        # (no play: the last layer's constant)

        # the whole network
        enc, bt, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        B = 8
        obs = to_torch([enc.observe(bt, 0)] * B)
        mask = torch.as_tensor(enc.action_mask(bt, 0))[None].repeat(B, 1)
        nu, nc = len(vocab.units), len(vocab.cards)
        is_unit = torch.zeros(B, 64, dtype=torch.bool)
        for i in range(B):
            is_unit[i, torch.randperm(64)[:6 * i]] = True                     # (0..42 units, in any rows)
        obs["unit_ids"] = torch.randint(1, nu, (B, 64)) * is_unit
        for k in ("units", "unit_fx", "unit_state"):
            obs[k] = torch.rand(obs[k].shape)                                 # (the empty rows too: nothing reads them)
        obs["unit_bits"] = torch.stack([torch.randint(0, 2 ** 20, (B, 64)), torch.randint(0, N_STATES, (B, 64))], -1)
        P = obs["plays"].shape[1]
        there = torch.zeros(B, P, dtype=torch.bool)
        there[1, :5] = True                                                   # a few, the newest first
        there[2, :RECENT_PLAYS] = True                                        # exactly the newest ones
        there[3, :RECENT_PLAYS + 8] = True                                    # some older ones too
        there[4] = True                                                       # every row
        there[5, torch.randperm(P)[:20]] = True                               # in any rows
        there[6, RECENT_PLAYS + 3:RECENT_PLAYS + 6] = True                    # only older ones
        there[7, :60] = True                                                  # (decision 0: none)
        obs["plays"] = torch.rand(obs["plays"].shape) + 0.1
        obs["play_ids"] = torch.randint(1, nc, (B, P))
        for core in (False, True):             # (and with the attention core: its own rows left out too)
            ClashNet.use_core = core
            try:
                net = ClashNet(nu, nc)
            finally:
                ClashNet.use_core = False
            self.assertEqual(net.core is not None, core)
            with torch.no_grad():                                                 # (as if every added layer had learned something)
                for lin in (net.pi_type, net.unit_attn.out, net.unit_fx.net[-1], net.unit_state.net[-1],
                            net.play_hist.out, net.play_long.out, net.unit_tiles.net[-1]):
                    lin.weight.normal_(0, 0.3)
                    lin.bias.normal_(0, 0.3)
                    for q in (net.core.parameters() if core else ()):
                        if not q.any():
                            q.normal_(0, 0.3)                 # (the core starts as a no-op: give it a say)
            for case in ("some plays", "no plays"):
                obs["plays"][..., 0] = there.float() if case == "some plays" else 0.0
                # its body in double precision: what the heads read, and every weight's learning signal
                netd = copy.deepcopy(net).double()
                obsd = {k: v.double() if v.is_floating_point() else v for k, v in obs.items()}
                got = {}
                for trim in (False, True):
                    netd.row_trim = netd.core_trim = trim
                    xb, f1, u, h = netd._body(obsd)
                    loss = (xb * xb).sum() + (u[is_unit] ** 2).sum() + (h * h).sum()
                    grads = torch.autograd.grad(loss, list(netd.parameters()), allow_unused=True)
                    got[trim] = (xb, u, grads)
                self.assertTrue(same(got[False][0], got[True][0]), (case, core))
                self.assertTrue(same(got[False][1][is_unit], got[True][1][is_unit]), case)
                self.assertTrue((got[True][1][~is_unit] == 0).all())
                for (name, _), g0, g1 in zip(netd.named_parameters(), got[False][2], got[True][2]):
                    self.assertEqual(g0 is None, g1 is None, name)
                    if g0 is not None:
                        self.assertTrue(same(g0, g1), (case, name))
                for name in ("unit_mlp.0.weight", "unit_fx.net.0.weight", "unit_state.net.0.weight", "unit_attn.qkv.weight"):
                    g = dict(zip((n for n, _ in netd.named_parameters()), got[True][2]))[name]
                    self.assertGreater(float(g.abs().sum()), 0, name)
                # learning (the rows left out) against every row, there and back, as the learning step runs it
                got = {}
                for trim in (True, False):
                    net.row_trim = net.core_trim = trim
                    logits, v = net(obs, mask)
                    net.zero_grad()
                    (masked_dist(logits, mask).log_prob(torch.zeros(B, dtype=torch.long)).sum() + v.sum()).backward()
                    got[trim] = (logits.detach(), v.detach(), torch.cat([p.grad.reshape(-1) for p in net.parameters() if p.grad is not None]))
                ok = mask.bool()
                self.assertTrue(torch.allclose(got[True][0][ok], got[False][0][ok], atol=1e-4), case)
                self.assertTrue(torch.allclose(got[True][1], got[False][1], atol=1e-4), case)
                # (the gradients reach ~120, and float rounding moves with how the CPU splits the sums:
                # 4 threads gave gaps to 0.00019 - a millionth or two of the largest - so the allowance
                # is a share of the largest; the exact check is the double-precision one above)
                tol = max(1e-4, 1e-5 * float(got[False][2].abs().max()))
                self.assertTrue(torch.allclose(got[True][2], got[False][2], atol=tol), case)
                self.assertGreater(float(got[True][2].abs().sum()), 0)
                # playing: every row, whatever the switch
                with torch.no_grad():
                    play = net(obs, mask)
                    net.row_trim = net.core_trim = True
                    again = net(obs, mask)
                self.assertTrue(torch.equal(play[0], again[0]) and torch.equal(play[1], again[1]))

    def test_tile_positions(self):
        """The tile head has learned per-tile position features. A network from before them
        loads and plays exactly as it did; once the features move, empty tiles can differ."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = to_torch(enc.observe(b, 0)), torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(1)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)                     # (a fresh tile head is flat: give it a shape)
        old = {k: v for k, v in net.state_dict().items() if k != "tile_pos.pos"}
        for i in range(len(net.cells)):                      # the layout before position features
            old[f"cells.{i}.0.weight"] = old[f"cells.{i}.0.weight"][:, :64]
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.state_dict()["cells.0.0.weight"].shape, net.state_dict()["cells.0.0.weight"].shape)
        with torch.no_grad():
            la, _ = net(obs, mask)
            lb, _ = net2(obs, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5))
            net2.tile_pos.pos.normal_()
            lc, _ = net2(obs, mask)
        self.assertFalse(torch.allclose(la, lc, atol=1e-3))
        self.assertGreater(sum(p.numel() for p in net2.tile_pos.parameters()), 0)
        # added parameters come last, in the order they were added (a saved optimizer lines up):
        # the position features, then the unit attention's, then the units on tiles', then the cards' tile maps
        # ... then the play history's, then the effects on units', then the units' timers,
        # then the cards' numbers, the units' numbers, the shots in flight, the evolution cycles,
        # the tower troops, its deck, the card levels, the older plays (the attention core after them
        # when there is one: test_attention_core)
        newest = [*net2.card_stat.parameters(), *net2.unit_stat.parameters(), *net2.shots.parameters(),
                  *net2.card_live.parameters(), *net2.tower_kind.parameters(), *net2.own_deck.parameters(),
                  *net2.card_level.parameters(), *net2.play_long.parameters()]
        n_num = len(newest)
        self.assertEqual([id(p) for p in list(net2.parameters())[-n_num:]], [id(p) for p in newest])
        before = list(net2.parameters())[:-n_num]
        n_us = len(list(net2.unit_state.parameters()))
        self.assertEqual([id(p) for p in before[-n_us:]], [id(p) for p in net2.unit_state.parameters()])
        n_fx = len(list(net2.unit_fx.parameters()))
        self.assertEqual([id(p) for p in before[-n_us - n_fx:-n_us]],
                         [id(p) for p in net2.unit_fx.parameters()])
        rest = before[:-n_us - n_fx]
        n_hist = len(list(net2.play_hist.parameters()))
        self.assertEqual([id(p) for p in rest[-n_hist:]], [id(p) for p in net2.play_hist.parameters()])
        self.assertIs(rest[-1 - n_hist], net2.card_tile.weight)
        ps = rest[:-1 - n_hist]
        n_attn, n_ut = len(list(net2.unit_attn.parameters())), len(list(net2.unit_tiles.parameters()))
        self.assertIs(ps[-1 - n_attn - n_ut], net2.tile_pos.pos)
        self.assertEqual([id(p) for p in ps[-n_attn - n_ut:-n_ut]], [id(p) for p in net2.unit_attn.parameters()])
        self.assertEqual([id(p) for p in ps[-n_ut:]], [id(p) for p in net2.unit_tiles.parameters()])

    def test_units_on_tiles(self):
        """Each unit's features land on its own tile (units sharing one add up, an empty slot adds
        nothing). A network from before them loads and plays exactly as it did; once its last
        layer moves, the tiles' odds change."""
        import torch
        from rl.env import H, W, Vocab
        from rl.model import UNIT_TILE_F, ClashNet, UnitTiles, to_torch
        torch.manual_seed(2)
        m = UnitTiles(8)
        u = torch.randn(1, 4, 8)
        present = torch.tensor([[True, True, True, False]])
        xy = torch.tensor([[[3.5 / W, 10.5 / H], [3.2 / W, 10.9 / H], [17.99 / W, 0.0], [5.5 / W, 5.5 / H]]])
        with torch.no_grad():
            g = m.board(u, present, xy)
            p = m.proj(u)
        self.assertEqual(tuple(g.shape), (1, UNIT_TILE_F, H, W))
        self.assertTrue(torch.allclose(g[0, :, 10, 3], p[0, 0] + p[0, 1], atol=1e-6))     # two on one tile
        self.assertTrue(torch.allclose(g[0, :, 0, 17], p[0, 2], atol=1e-6))
        self.assertEqual(int((g.abs().sum(1) > 0).sum()), 2)                              # (the empty slot: nothing)
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = to_torch(enc.observe(b, 0)), torch.as_tensor(enc.action_mask(b, 0))[None]
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)                     # (a fresh tile head is flat: give it a shape)
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("unit_tiles.")}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        with torch.no_grad():
            la, va = net(obs, mask)
            lb, vb = net2(obs, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-6))
            net2.unit_tiles.net[-1].weight.normal_(0, 0.5)
            lc, vc = net2(obs, mask)
        self.assertFalse(torch.allclose(la, lc, atol=1e-3))                               # the tiles' odds moved
        self.assertTrue(torch.allclose(va, vc, atol=1e-6))                                # (the win guess doesn't read it)

    def test_tile_pickers_per_kind(self):
        """Each card scores tiles with its own kind's picker (troop / building / spell, from the card
        data) plus its own tile map: moving one kind's picker or one card's map moves only the hand
        slots holding that kind or that card."""
        import torch
        from rl.env import Vocab
        from rl.model import CELLS, KINDS, N_SLOTS, ClashNet, card_kinds, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = to_torch(enc.observe(b, 0)), torch.as_tensor(enc.action_mask(b, 0))[None]
        net = ClashNet(len(vocab.units), len(vocab.cards))
        kinds = card_kinds(len(vocab.cards))
        self.assertTrue(torch.equal(kinds, net.card_kind))
        self.assertEqual([KINDS[int(kinds[vocab.card_id[c]])] for c in ("Knight", "Cannon", "Fireball", "Miner")],
                         ["troop", "building", "spell", "troop"])
        hand = obs["hand"][0, :N_SLOTS]
        torch.manual_seed(3)
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)

            def slots_moved(change):
                """Which hand slots' play odds move when `change()` is applied."""
                la, _ = net(obs, mask)
                change()
                lb, _ = net(obs, mask)
                pa, pb = la[0, PLAY_BASE:].reshape(N_SLOTS, CELLS), lb[0, PLAY_BASE:].reshape(N_SLOTS, CELLS)
                return [not torch.allclose(pa[i], pb[i], atol=1e-5) for i in range(N_SLOTS)]
            for k in range(len(KINDS)):                       # one kind's picker: that kind's slots
                self.assertEqual(slots_moved(lambda: net.queries[k].weight.normal_(0, 0.5)),
                                 [int(kinds[int(c)]) == k for c in hand])
            card = int(hand[0])                               # one card's map: that card's slots
            self.assertEqual(slots_moved(lambda: net.card_tile.weight[card].normal_()),
                             [int(c) == card for c in hand])

    def test_tile_scores_only_for_playable_rows(self):
        """While learning, tiles are scored only for the rows with a playable slot (ClashNet.sparse_tiles):
        every legal move's chance, the value and every weight's learning signal come out as with every
        row scored - also for a batch where no card can be played at all."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, masked_dist, to_torch
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        bs = [FakeBattle(elixir=e, hand=h) for e, h in ((0.0, ("Knight", "Fireball", "Archer", "Cannon")),
                                                       (10.0, ("Cannon", "Knight", "Fireball", "Archer")),
                                                       (3.0, ("Archer", "Cannon", "Knight", "Fireball")),
                                                       (0.5, ("Fireball", "Archer", "Cannon", "Knight")),
                                                       (4.0, ("Knight", "Archer", "Fireball", "Cannon")))]
        obs = to_torch([enc.observe(b, 0) for b in bs])
        mask = torch.as_tensor(np.stack([np.asarray(enc.action_mask(b, 0)) for b in bs]))
        playable = mask[:, PLAY_BASE:].any(1)
        self.assertTrue(bool(playable.any()) and not bool(playable.all()))     # (rows of both sorts)
        torch.manual_seed(4)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for p in net.parameters():              # (every layer in play: the added ones start at zero)
                p.add_(torch.randn_like(p) * 0.05)
        act = torch.stack([m.nonzero()[-1, 0] for m in mask])                  # (a play where one is legal)

        def run(sparse, rows):
            net.sparse_tiles = sparse
            net.zero_grad()
            m = mask[rows]
            logits, v = net({k: x[rows] for k, x in obs.items()}, m)
            d = masked_dist(logits, m)
            (-d.log_prob(act[rows]).mean() + v.pow(2).mean() - 0.01 * d.entropy().mean()).backward()
            lp = torch.log_softmax(logits.masked_fill(~m, -1e9), -1).masked_fill(~m, 0.0)
            return lp.detach(), v.detach(), [None if p.grad is None else p.grad.clone() for p in net.parameters()]

        for rows in (torch.arange(len(bs)), (~playable).nonzero().squeeze(1)):
            a, b = run(True, rows), run(False, rows)
            self.assertTrue(torch.allclose(a[0], b[0], atol=1e-4))
            self.assertTrue(torch.allclose(a[1], b[1], atol=1e-6))
            moved = 0
            for ga, gb in zip(a[2], b[2]):
                self.assertEqual(ga is None, gb is None)
                if ga is not None:
                    self.assertTrue(torch.allclose(ga, gb, atol=1e-5, rtol=1e-3))
                    moved += int(bool(gb.abs().sum() > 0))
            self.assertGreater(moved, 10)
        # playing (no learning signal asked for) scores every row, as the move server's fixed passes do
        net.sparse_tiles = True
        with torch.no_grad():
            la, _ = net(obs, mask)
            net.sparse_tiles = False
            lb, _ = net(obs, mask)
        self.assertTrue(torch.equal(la, lb))

    def test_unit_attention_starts_as_nothing(self):
        """A network saved before the unit attention loads with it and plays exactly as before
        (its output layer starts at zero); a list with no units gives no NaN."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, UnitAttn, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        x, mask = to_torch(enc.observe(b, 0)), torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(0)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("unit_attn.")}
        net.load_state_dict(old)
        with torch.no_grad():
            net.unit_attn.norm.weight.normal_()                 # (its other parts may be anything)
            la, va = net(x, mask)
            real = net.unit_attn.forward
            net.unit_attn.forward = lambda u, present: u
            lb, vb = net(x, mask)
            net.unit_attn.forward = real
        self.assertTrue(torch.allclose(la, lb) and torch.allclose(va, vb))
        m = UnitAttn()
        torch.nn.init.normal_(m.out.weight)
        self.assertFalse(bool(torch.isnan(m(torch.randn(2, 64, 64), torch.zeros(2, 64, dtype=torch.bool))).any()))

    def test_mirror_is_named_after_what_it_copies(self):
        """A Mirror copies the last card down when it runs: sent right behind another card it is that one, not
        the card that was last down when it was sent (2026-12-30)."""
        import types
        from rl.engine import MIRROR
        from rl.env import PlayHistory
        b = types.SimpleNamespace(tick=100, played=[[(50, "Log", 2)], []], refused=[], units=[])
        h = PlayHistory(CARDS)
        h.update(b)
        h.sent(b, 0, "Archer", "Archer", 3500, 8500)
        b.tick = 105
        h.sent(b, 0, MIRROR, "Log", 14500, 8500)                    # (the battle still says Log: Archer isn't down yet)
        self.assertEqual([r[1] for r in h.seen_by(0, 105)][:2], ["Archer", "Archer"])
        b.tick = 126
        b.played[0] += [(120, "Archer", 3), (125, MIRROR, 4)]
        h.update(b)
        for t in (0, 1):
            self.assertEqual(h.seen_by(t, 126)[0][1:3] + (h.seen_by(t, 126)[0][6],), ("Archer", 14500, True))
        # the card before it refused: it copies what was really down
        h.sent(b, 0, "Giant", "Giant", 3500, 8500)
        h.sent(b, 0, MIRROR, "Archer", 14500, 9500)
        b.tick = 150
        b.refused.append((146, 0, "Giant", 1))
        b.played[0].append((147, MIRROR, 4))
        h.update(b)
        self.assertEqual(h.seen_by(1, 150)[0][1], "Archer")

    def test_hero_abilities_that_speed_up_attacks_say_so(self):
        """(2026-12-30) The Bowler's and Electro Wizard's: told as faster attacks, as the game's attack clocks
        run; the ice block and the rocket's mark end by an event, so no time left is told for them."""
        from rl.env import Effects, FX, FX_F
        fx, i = Effects(), FX.index
        for name, more in (("BowlerHero_ability_buff", 0.3), ("ElectroWizardHero_Ability_Buff", 2.6)):
            out, u = np.zeros(FX_F, np.float32), Unit(1, 0, "Knight", 9000, 9000, 100, 100)
            u.buffs = ((name, 1000),)
            fx.unit(out, u)
            self.assertAlmostEqual(float(out[i("hit_faster")]), more, places=4)
        for name in ("IceWizardHero_FreezeAeo", "goblin_machine_rocket_target_signal"):
            out = np.zeros(FX_F, np.float32)
            fx.area(out, name, 500.0)
            self.assertEqual((float(out[i("area_left")]), float(out[i("area_secs")])), (0.0, 0.0))

    def test_play_history_as_each_player_saw_it(self):
        """Both sides' plays with their place and age: its own from the moment it is sent, the
        opponent's once the card is out, a digger's place only once it has come up; a play that is
        refused or never lands is forgotten. The observation lists them newest first in the
        player's own view."""
        import types
        from rl.engine import ARENA_H, ARENA_W, MIRROR
        from rl.env import MAX_PLAYS, PLAY_EXPIRES, PlayHistory, Vocab
        b = types.SimpleNamespace(tick=100, played=[[], []], refused=[], units=[])
        h = PlayHistory(CARDS)            # (each entry's last number: its card's play number, 0 = the first)
        h.sent(b, 0, "Knight", "Knight", 9500, 8500)
        h.update(b)
        self.assertEqual(h.seen_by(0, 100), [(True, "Knight", 9500, 8500, 0, True, False, 0)])    # its own: at once, on its way
        self.assertEqual(h.seen_by(1, 100), [])                                           # the opponent: not yet
        b.tick = 120
        b.played[0].append((120, "Knight", 3))
        h.update(b)
        self.assertEqual(h.seen_by(0, 130), [(True, "Knight", 9500, 8500, 30, False, False, 0)])
        self.assertEqual(h.seen_by(1, 130), [(False, "Knight", 9500, 8500, 10, False, False, 0)])  # (seen 10 ticks ago)
        # a Miner: the opponent sees the card when it is out, where only when it has come up
        h.sent(b, 1, "Miner", "Miner", 3500, 6500)
        b.tick = 140
        b.played[1].append((140, "Miner", 3))
        b.units = [Unit(7, 1, "Miner", 9000, 25000, 1000, 1000, state=6)]
        h.update(b)
        self.assertEqual(h.seen_by(0, 140)[0], (False, "Miner", None, None, 0, False, False, 0))
        self.assertEqual(h.seen_by(1, 140)[0], (True, "Miner", 3500, 6500, 20, False, False, 0))
        b.tick, b.units = 170, [Unit(7, 1, "Miner", 3500, 6500, 1000, 1000, state=1)]
        h.update(b)
        self.assertEqual(h.seen_by(0, 170)[0], (False, "Miner", 3500, 6500, 30, False, False, 0))
        # a mirrored Miner shows where it is going (as on the board); the list has the card it plays as,
        # marked as played through a Mirror for both players (the game shows it: user 2026-12-09)
        h.sent(b, 1, MIRROR, "Miner", 14500, 6500)
        b.tick = 190
        b.played[1].append((190, MIRROR, 4))
        b.units = [Unit(8, 1, "Miner", 9000, 25000, 1000, 1000, state=6)]
        h.update(b)
        self.assertEqual(h.seen_by(0, 190)[0], (False, "Miner", 14500, 6500, 0, False, True, 0))
        self.assertEqual(h.seen_by(1, 190)[0], (True, "Miner", 14500, 6500, 20, False, True, 0))   # (its own: from when sent)
        # refused at once, and one that never lands: both forgotten
        h.sent(b, 0, "Cannon", "Cannon", 8500, 9500)
        b.refused.append((190, 0, "Cannon", 3))
        h.update(b)
        self.assertEqual([r[1] for r in h.seen_by(0, 190)], ["Miner", "Miner", "Knight"])
        h.sent(b, 0, "Fireball", "Fireball", 9500, 20500)
        b.tick = 190 + PLAY_EXPIRES
        h.update(b)
        self.assertEqual(h.seen_by(0, b.tick)[0][1], "Fireball")
        b.tick += 1
        h.update(b)
        self.assertEqual([r[1] for r in h.seen_by(0, b.tick)], ["Miner", "Miner", "Knight"])
        # a play sent to the battle directly (not through the env): listed without a place
        b.played[0].append((b.tick, "Archer", 3))
        h.update(b)
        self.assertEqual(h.seen_by(1, b.tick)[0], (False, "Archer", None, None, 0, False, False, 0))
        # the observation: newest first, each player's own view (rows mirrored for team 1, columns not)
        enc, fb, vocab = Encoder(CARDS), FakeBattle(), Vocab(CARDS)
        fb.tick = b.tick
        o0, o1 = enc.observe(fb, 0, None, h), enc.observe(fb, 1, None, h)
        n = len(h.seen_by(0, b.tick))
        self.assertEqual(int(o0["plays"][:, 0].sum()), n)
        self.assertEqual([int(i) for i in o0["play_ids"][:n]],
                         [vocab.card_id[c] for c in ("Archer", "Miner", "Miner", "Knight")])
        knight0, knight1 = o0["plays"][n - 1], o1["plays"][n - 1]
        self.assertEqual((knight0[1], knight1[1], knight0[4], knight1[4]), (1.0, 0.0, 1.0, 1.0))     # whose, place known
        self.assertAlmostEqual(float(knight0[2]), 9500 / ARENA_W, places=5)
        self.assertAlmostEqual(float(knight1[2]), 9500 / ARENA_W, places=5)
        self.assertAlmostEqual(float(knight0[3]), 8500 / ARENA_H, places=5)
        self.assertAlmostEqual(float(knight1[3]), (ARENA_H - 8500) / ARENA_H, places=5)
        self.assertEqual(float(o1["plays"][0, 4]), 0.0)                                   # the Archer: no place
        self.assertTrue(0.0 < float(knight0[6]) < float(knight0[5]) <= 1.0)               # its age on the scales
        self.assertTrue(0.0 < float(knight0[8]) < float(knight0[6]))                      # (the 5-minute one)
        # the Mirror mark, last: the mirrored Miner (second newest) only, both players
        self.assertEqual([float(o0["plays"][i, 9]) for i in range(n)], [0.0, 1.0, 0.0, 0.0])
        self.assertEqual([float(o1["plays"][i, 9]) for i in range(n)], [0.0, 1.0, 0.0, 0.0])
        for k in range(MAX_PLAYS + 5):                         # more plays than the list holds: the newest kept
            h.sent(b, 0, "Knight", "Knight", 500 + 1000 * (k % 18), 8500)
        o = enc.observe(fb, 0, None, h)
        self.assertEqual(int(o["plays"][:, 0].sum()), MAX_PLAYS)
        self.assertAlmostEqual(float(o["plays"][0, 2]), (500 + 1000 * ((MAX_PLAYS + 4) % 18)) / ARENA_W, places=5)

    def test_play_history_starts_as_nothing(self):
        """A network saved before the play history loads with it and plays exactly as before (its
        last layer starts at zero) whatever the history holds; once that layer moves, the history
        changes its choices and its win guess; no plays at all give no NaN."""
        import types
        import torch
        from rl.env import PlayHistory, Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        h = PlayHistory(CARDS)
        fake = types.SimpleNamespace(tick=60, played=[[], []], refused=[], units=[])
        h.sent(fake, 0, "Knight", "Knight", 9500, 8500)
        h.sent(fake, 1, "Fireball", "Fireball", 9500, 8500)
        fake.played[1].append((80, "Fireball", 4))
        fake.tick = 80
        h.update(fake)
        with_plays, without = to_torch(enc.observe(b, 0, None, h)), to_torch(enc.observe(b, 0))
        self.assertEqual(int(with_plays["plays"][0, :, 0].sum()), 2)
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(4)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("play_hist.")}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["play_hist"])
        with torch.no_grad():
            la, va = net(with_plays, mask)
            lb, vb = net2(with_plays, mask)
            lc, vc = net2(without, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            self.assertTrue(torch.equal(la, lc) and torch.equal(va, vc))            # (the history: no effect yet)
            net2.play_hist.out.weight.normal_(0, 0.05)
            ld, vd = net2(with_plays, mask)
            le, ve = net2(without, mask)
        self.assertFalse(torch.allclose(ld, le, atol=1e-4) or torch.allclose(vd, ve, atol=1e-5))
        self.assertTrue(torch.allclose(le, la, atol=1e-5))                           # no plays: still as before
        self.assertFalse(bool(torch.isnan(ld).any() or torch.isnan(le).any()))
        # an observation built without the history's parts plays as with an empty one
        bare = {k: v for k, v in without.items() if k not in ("plays", "play_ids")}
        with torch.no_grad():
            lf, _ = net2(bare, mask)
        self.assertTrue(torch.allclose(lf, le, atol=1e-6))

    def test_number_lookup_as_embedding(self):
        """The card/unit number tables looked up as embeddings: the same as indexing them, the same
        learning signal for the layers that make them (row 0, padding, is 0 and takes none)."""
        import torch
        import torch.nn.functional as Fn
        torch.manual_seed(7)
        table = torch.randn(30, 16, requires_grad=True)
        real = torch.ones(30, 1); real[0] = 0
        ids = torch.randint(0, 30, (8, 96)); ids[:, 50:] = 0
        a = (table * real)[ids]
        b = Fn.embedding(ids, table * real, padding_idx=0)
        self.assertTrue(torch.equal(a, b))
        w = torch.randn(8, 96, 16)
        ga, = torch.autograd.grad((a * w).sum(), table)
        gb, = torch.autograd.grad((b * w).sum(), table)
        self.assertTrue(torch.allclose(ga, gb, atol=1e-5))

    def test_side_input_taken_out(self):
        """The side input (true blue / red, the last number, updates 15395-~15400) is gone: a network
        saved with it loads without that column and chooses as it did on the bottom side (0)."""
        import torch
        from rl.env import N_SCALARS, Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        self.assertEqual(N_SCALARS, 27)
        o = to_torch(enc.observe(b, 1))
        mask = torch.as_tensor(enc.action_mask(b, 1))[None]
        torch.manual_seed(6)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        saved = dict(net.state_dict())
        saved["trunk.0.weight"] = torch.cat([saved["trunk.0.weight"], torch.randn(saved["trunk.0.weight"].shape[0], 1)], 1)
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(saved)
        with torch.no_grad():
            la, va = net(o, mask)
            lb, vb = net2(o, mask)
        self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))

    def test_mirror_mark_loads_into_older_networks(self):
        """The play rows' Mirror mark (PLAY_F 9 -> 10, user 2026-12-09): a network saved with 9
        numbers per play loads with a zero weight for the mark in every layer that reads a play row
        (the newest plays', the older plays', the core's), so it plays exactly as before, mark or
        not; once those weights move, a mirrored play reads differently from a plain one."""
        import types
        import torch
        from rl.engine import MIRROR
        from rl.env import PLAY_F, PlayHistory, Vocab
        from rl.model import ClashNet, to_torch
        self.assertEqual(PLAY_F, 14)                            # (9 before the mark; 11th-13th: evolutions; 14th: heroes)
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        h = PlayHistory(CARDS)
        fake = types.SimpleNamespace(tick=60, played=[[], []], refused=[], units=[])
        for k, (team, hand, real) in enumerate([(0, "Knight", "Knight"), (1, "Fireball", "Fireball"),
                                                (1, MIRROR, "Fireball"), (0, "Hog Rider", "Hog Rider")]):
            fake.tick = 60 + 40 * k
            h.sent(fake, team, hand, real, 4500 + 1000 * k, 20500)
            fake.played[team].append((fake.tick, hand, 4))
            h.update(fake)
        b.tick = fake.tick + 10
        obs = to_torch(enc.observe(b, 0, None, h))
        self.assertEqual([float(x) for x in obs["plays"][0, :4, 9]], [0.0, 1.0, 0.0, 0.0])
        plain = {**obs, "plays": obs["plays"].clone()}
        plain["plays"][..., 9] = 0
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(6)
        try:
            ClashNet.use_core = True
            net = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        names = ("play_hist.inp.0.weight", "play_long.inp.0.weight", "core.p_in.weight")
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            for lin in (net.play_hist.out, net.play_long.out, net.core.x_out, net.core.u_out):
                lin.weight.normal_(0, 0.05)                     # (trained layers that matter)
            sd = net.state_dict()
            for k in names:
                sd[k][:, -(PLAY_F - 9):] = 0                    # (a network from before the mark: the play numbers are last)
        old = {k: (v[:, :-(PLAY_F - 9)].clone() if k in names else v) for k, v in net.state_dict().items()}
        self.assertTrue(all(old[k].shape[1] == sd[k].shape[1] - (PLAY_F - 9) for k in names))
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)                               # (the core built for it, as saved)
        self.assertEqual(net2.added_layers, [])
        p2 = net2.state_dict()
        for k in names:
            self.assertEqual(p2[k].shape, sd[k].shape)
            self.assertFalse(bool(p2[k][:, -(PLAY_F - 9):].any()), k)
            self.assertTrue(torch.equal(p2[k][:, :-(PLAY_F - 9)], old[k]), k)
        net.eval(), net2.eval()
        with torch.no_grad():
            la, va = net(obs, mask)
            lb, vb = net2(obs, mask)
            lc, vc = net2(plain, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-5))
            self.assertTrue(torch.allclose(lb, lc, atol=1e-5) and torch.allclose(vb, vc, atol=1e-5))
            for k in names:                                     # (as if it had learned to read the mark)
                net2.get_parameter(k)[:, 9 - PLAY_F].normal_(0, 0.5)
            ld, vd = net2(obs, mask)
            le, ve = net2(plain, mask)
        self.assertFalse(torch.allclose(ld, le, atol=1e-4) and torch.allclose(vd, ve, atol=1e-4))

    def test_play_rows_evolution_numbers(self):
        """Each play row's place in its card's evolution cycle (PLAY_F 10 -> 13, user 2026-12-19): came out
        evolved, plays into the cycle (/the cycle: 1 = the evolved one), the cycle's length (/3) - so a
        1-cycle and a 2-cycle evolution read apart. Play k (0 = the first) is evolved when k % (cycle + 1)
        == cycle (watch/evo_play_check.py: the engine agreed on every play it could see). The opponent's
        only once their evo slot showed (its diamond); a card with no evo slot, a mirrored play: zeros.
        An own play on its way counts as the next. A network saved with 10 numbers loads with zero weights
        for the three and plays exactly as before; the reading-direction rule ignores them."""
        import types
        import torch
        from rl.engine import MIRROR
        from rl.env import PLAY_F, PLAY_F_OLD, PlayHistory, Vocab
        from rl.model import ClashNet, to_torch
        self.assertEqual(PLAY_F, 14)
        nn_ = PLAY_F - PLAY_F_OLD                           # (the numbers added since: evolutions, then heroes)
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        kc, cc = CARDS.evo_cycles("Knight"), CARDS.evo_cycles("Cannon")
        self.assertEqual(kc, 2)
        self.assertGreater(cc, 0)
        h = PlayHistory(CARDS)
        fake = types.SimpleNamespace(tick=60, played=[[], []], refused=[], units=[])
        seq = [(0, "Knight", "Knight"), (1, "Cannon", "Cannon"), (0, "Knight", "Knight"), (1, "Archer", "Archer"),
               (0, "Knight", "Knight"), (0, MIRROR, "Knight"), (1, "Cannon", "Cannon")]
        for k, (team, hand, real) in enumerate(seq):
            fake.tick = 60 + 40 * k
            h.sent(fake, team, hand, real, 4500, 20500 if team else 9500)
            fake.played[team].append((fake.tick, hand, 3))
            h.update(fake)
        h.sent(fake, 0, "Knight", "Knight", 4500, 9500)     # (on its way: not landed)
        b.played, b.first_sent, b.tick = fake.played, [{}, {}], fake.tick + 10
        b.evo_slot, b.hero_slot = ({"Knight"}, {"Cannon"}), (set(), set())
        rows = lambda: enc.observe(b, 0, None, h)["plays"][:9, 10:13].tolist()   # noqa: E731 (newest first)
        k3 = kc / 3.0
        want = [[0.0, 0.0, k3],                             # the Knight on its way: its 4th, starting a new cycle
                None,                                       # the opponent's 2nd Cannon (filled in below)
                [0.0, 0.0, 0.0],                            # the mirrored Knight: zeros
                [1.0, 1.0, k3],                             # the 3rd Knight: evolved
                [0.0, 0.0, 0.0],                            # the Archer: no evo slot
                [0.0, 0.5, k3],                             # the 2nd Knight: 1 of 2
                None,                                       # the 1st Cannon (filled in below)
                [0.0, 0.0, k3],                             # the 1st Knight
                [0.0, 0.0, 0.0]]                            # (no more plays)
        st = 1 % (cc + 1)
        want[1] = [float(st == cc), st / cc, cc / 3.0]       # the opponent's Cannon: their evo slot, diamond seen
        want[6] = [0.0, 0.0, cc / 3.0]
        np.testing.assert_allclose(rows(), want, rtol=1e-6)
        b.evo_slot = ({"Knight"}, set())                     # (the Cannon not in their evo slot: nothing shown)
        got = rows()
        self.assertEqual((got[1], got[6]), ([0.0] * 3, [0.0] * 3))
        b.evo_slot = (set(), set())                          # no evolutions at all: every row's three are 0
        self.assertFalse(any(any(r) for r in rows()))
        # a network saved with 10 numbers a play: zero weights for the three, the same moves
        b.evo_slot = ({"Knight"}, {"Cannon"})
        obs = to_torch(enc.observe(b, 0, None, h))
        plain = {**obs, "plays": obs["plays"].clone()}
        plain["plays"][..., 10:] = 0
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(7)
        try:
            ClashNet.use_core = True
            net = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        names = ("play_hist.inp.0.weight", "play_long.inp.0.weight", "core.p_in.weight")
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            for lin in (net.play_hist.out, net.play_long.out, net.core.x_out, net.core.u_out):
                lin.weight.normal_(0, 0.05)
        old = {k: (v[:, :-nn_].clone() if k in names else v) for k, v in net.state_dict().items()}   # (play numbers last)
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        for k in names:
            self.assertFalse(bool(net2.state_dict()[k][:, -nn_:].any()), k)
            self.assertTrue(torch.equal(net2.state_dict()[k][:, :-nn_], old[k]), k)
        self.assertFalse(bool(net2._cw_play[10:].any()))     # (the reading-direction rule: unchanged by them)
        net2.eval()
        with torch.no_grad():
            la, va = net2(obs, mask)
            lb, vb = net2(plain, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-5))
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(net2._canon_q(obs), net2._canon_q(plain))))
            for k in names:                                  # (as if it had learned to read them)
                net2.get_parameter(k)[:, -nn_:].normal_(0, 0.5)
            lc, vc = net2(obs, mask)
            ld, vd = net2(plain, mask)
        self.assertFalse(torch.allclose(lc, ld, atol=1e-4) and torch.allclose(vc, vd, atol=1e-4))

    def test_play_rows_hero_mark(self):
        """Each play row's hero mark (PLAY_F 13 -> 14, user 2026-12-19): 1 when the play's card is in its
        team's hero slot (every play of it comes out as the hero) - its own and the opponent's alike,
        since the opponent's shows as it lands; a mirrored play and a card outside the hero slot: 0.
        A network saved with 13 numbers loads with a zero weight for it and plays exactly as before."""
        import types
        import torch
        from rl.engine import MIRROR
        from rl.env import PLAY_F, PlayHistory, Vocab
        from rl.model import ClashNet, to_torch
        self.assertEqual(PLAY_F, 14)
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        h = PlayHistory(CARDS)
        fake = types.SimpleNamespace(tick=60, played=[[], []], refused=[], units=[])
        seq = [(0, "Knight", "Knight"), (1, "Cannon", "Cannon"), (0, "Archer", "Archer"), (0, MIRROR, "Archer"),
               (1, "Knight", "Knight")]
        for k, (team, hand, real) in enumerate(seq):
            fake.tick = 60 + 40 * k
            h.sent(fake, team, hand, real, 4500, 20500 if team else 9500)
            fake.played[team].append((fake.tick, hand, 3))
            h.update(fake)
        h.sent(fake, 0, "Knight", "Knight", 4500, 9500)     # (on its way: not landed)
        b.played, b.first_sent, b.tick = fake.played, [{}, {}], fake.tick + 10
        b.evo_slot, b.hero_slot = (set(), set()), ({"Knight", "Archer"}, {"Cannon"})
        col = lambda: enc.observe(b, 0, None, h)["plays"][:7, 13].tolist()     # noqa: E731 (newest first)
        # newest first: own Knight on its way, their Knight (not their hero), own mirrored Archer, own Archer,
        # their Cannon (their hero), own Knight, (no more plays)
        self.assertEqual(col(), [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        b.hero_slot = (set(), set())
        self.assertFalse(any(col()))
        # a network saved with 13 numbers a play: a zero weight for the mark, the same moves
        b.hero_slot = ({"Knight", "Archer"}, {"Cannon"})
        obs = to_torch(enc.observe(b, 0, None, h))
        plain = {**obs, "plays": obs["plays"].clone()}
        plain["plays"][..., 13] = 0
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(8)
        try:
            ClashNet.use_core = True
            net = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_core = False
        names = ("play_hist.inp.0.weight", "play_long.inp.0.weight", "core.p_in.weight")
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            for lin in (net.play_hist.out, net.play_long.out, net.core.x_out, net.core.u_out):
                lin.weight.normal_(0, 0.05)
        old = {k: (v[:, :-1].clone() if k in names else v) for k, v in net.state_dict().items()}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        for k in names:
            self.assertFalse(bool(net2.state_dict()[k][:, -1].any()), k)
        net2.eval()
        with torch.no_grad():
            la, va = net2(obs, mask)
            lb, vb = net2(plain, mask)
            self.assertTrue(torch.allclose(la, lb, atol=1e-5) and torch.allclose(va, vb, atol=1e-5))
            for k in names:
                net2.get_parameter(k)[:, -1].normal_(0, 0.5)
            lc, vc = net2(obs, mask)
            ld, vd = net2(plain, mask)
        self.assertFalse(torch.allclose(lc, ld, atol=1e-4) and torch.allclose(vc, vd, atol=1e-4))

    def test_older_plays_start_as_nothing(self):
        """The whole battle's plays (96, was 32: stall plan step 1, 2026-12-03). A network saved
        with the 32-play history loads with PlayLong copied from its trained PlayHist (its output at
        zero) and a zero weight for the 5-minute age, and plays exactly as before: PlayHist still
        reads the newest 32 only. Once PlayLong's output moves, the older plays change its choices."""
        import types
        import torch
        from rl.env import MAX_PLAYS, RECENT_PLAYS, PlayHistory, Vocab
        from rl.model import ClashNet, to_torch
        self.assertEqual((MAX_PLAYS, RECENT_PLAYS), (96, 32))
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        h = PlayHistory(CARDS)
        fake = types.SimpleNamespace(tick=60, played=[[], []], refused=[], units=[])
        cards = ("Knight", "Fireball", "Hog Rider", "Musketeer", "Cannon", "Zap")
        for k in range(50):
            fake.tick = 60 + 40 * k
            h.sent(fake, k % 2, cards[k % 6], cards[k % 6], 500 + 1000 * (k % 18), 8500 + 1000 * (k % 7))
            fake.played[k % 2].append((fake.tick, cards[k % 6], 4))
            h.update(fake)
        b.tick = fake.tick
        obs = to_torch(enc.observe(b, 0, None, h))
        self.assertEqual(int(obs["plays"][0, :, 0].sum()), 50)
        recent = {**obs, "plays": obs["plays"].clone(), "play_ids": obs["play_ids"].clone()}
        recent["plays"][:, RECENT_PLAYS:], recent["play_ids"][:, RECENT_PLAYS:] = 0, 0
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(5)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            net.play_hist.out.weight.normal_(0, 0.05)              # (a trained history that matters)
            net.play_hist.inp[0].weight[:, -2:] = 0                # (a 32-play network has no 5-minute age
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("play_long.")}      # nor Mirror mark)
        old["play_hist.inp.0.weight"] = old["play_hist.inp.0.weight"][:, :-2]
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["play_long"])
        p2 = dict(net2.named_parameters())
        for k, v in net2.play_hist.named_parameters():
            if not k.startswith("out."):
                self.assertTrue(torch.equal(p2["play_long." + k], v), k)
        self.assertFalse(bool(net2.play_long.out.weight.any() or net2.play_long.out.bias.any()))
        with torch.no_grad():
            la, va = net2(obs, mask)
            lb, vb = net2(recent, mask)
            lr = la.clone()
            self.assertTrue(torch.allclose(la, lb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6))
            net.play_long.load_state_dict(net2.play_long.state_dict())
            lc, vc = net(recent, mask)                              # (the 32-play network's own choices)
            self.assertTrue(torch.allclose(la, lc, atol=1e-5) and torch.allclose(va, vc, atol=1e-5))
            net2.play_long.out.weight.normal_(0, 0.05)
            ld, _ = net2(obs, mask)
            le, _ = net2(recent, mask)
        self.assertFalse(torch.allclose(ld, le, atol=1e-4))          # now the older plays count
        self.assertFalse(bool(torch.isnan(lr).any() or torch.isnan(ld).any()))

    def test_effects_on_units(self):
        """What the observation says about the effects on each unit: its buffs by what they do,
        its shield, its game tags and state; a spell area's time left; nothing about an enemy
        underground but that it is."""
        from rl.env import FX, FX_F, UNDERGROUND, Effects
        enc, b, fx = Encoder(CARDS), FakeBattle(), Effects.shared()
        I = FX.index
        self.assertEqual(FX_F, len(FX))
        self.assertEqual((fx.tag("MOVING"), fx.tag("CHARGING"), fx.tag("INACTIVE"), fx.tag("HAS_SHIELD")),
                         (1, 1 << 3, 1 << 20, 1 << 22))
        # every buff the game has is in the data; a made-up one still shows as "other"
        self.assertGreater(len(fx.buffs), 150)
        knight, minion = b.units[-2], b.units[-1]
        knight.buffs = (("Freeze", 2500), ("Poison", 6000), ("NotInTheData", 100))
        knight.shield, knight.shield_max = 150, 300
        knight.tags, knight.state = fx.tag("CHARGING") | fx.tag("HAS_SHIELD"), 5
        minion.buffs = (("Rage", 4000), ("Invisibility", 999999), ("IceWizardSlowDown", 1000))
        minion.tags, minion.state = fx.tag("UNTARGETABLE"), 2
        b.effects = [(3000001, 3, 1, "Poison", 9000, 9000, 0.0, 0.0, None),
                     (3000002, 3, 0, "NotAnArea", 5000, 9000, 0.0, 0.0, None)]
        b.fx_born = {3000001: b.tick - 40, 3000002: b.tick - 20}             # 2 s and 1 s ago
        o = enc.observe(b, 0)
        row = lambda name: int(np.flatnonzero(o["unit_ids"] == enc.vocab.unit(name))[0])     # noqa: E731
        k, m = o["unit_fx"][row("Knight")], o["unit_fx"][row("Minion")]
        self.assertEqual((k[I("stopped")], k[I("hit_stopped")], k[I("hurting")], k[I("other")]), (1.0, 1.0, 1.0, 1.0))
        self.assertAlmostEqual(float(k[I("stop_left")]), 0.5, places=6)          # 2.5 of 5 s
        self.assertAlmostEqual(float(k[I("buff_left")]), 0.6, places=6)          # its longest: 6 of 10 s
        self.assertAlmostEqual(float(k[I("slowed")]), 0.15, places=6)            # Poison slows a little
        self.assertAlmostEqual(float(k[I("buffs")]), 0.75, places=6)
        self.assertAlmostEqual(float(k[I("shield")]), 0.15, places=6)
        self.assertAlmostEqual(float(k[I("shield_share")]), 0.5, places=6)
        self.assertEqual((float(k[I("invisible")]), float(k[I("faster")])), (0.0, 0.0))
        self.assertEqual(o["unit_bits"][row("Knight")].tolist(), [(1 << 3) | (1 << 22), 5])
        self.assertEqual((m[I("invisible")], m[I("stopped")], m[I("buff_left")]), (1.0, 0.0, 1.0))
        self.assertAlmostEqual(float(m[I("faster")]), 0.3, places=6)             # Rage: 30% faster
        self.assertAlmostEqual(float(m[I("hit_faster")]), 0.3, places=6)
        self.assertAlmostEqual(float(m[I("slowed")]), 0.3, places=6)             # and the Ice Wizard's slow
        self.assertEqual(o["unit_bits"][row("Minion")].tolist(), [fx.tag("UNTARGETABLE"), 2])
        # the areas: Poison lasts 8 s (the game's data), 2 s down; one the data doesn't know: its age only
        p, q = o["unit_fx"][row("Poison")], o["unit_fx"][row("NotAnArea")]
        life = fx.area_life["Poison"]
        self.assertAlmostEqual(float(p[I("area_left")]), (life - 2000) / life, places=6)
        self.assertAlmostEqual(float(p[I("area_secs")]), (life - 2000) / 10000, places=6)
        self.assertAlmostEqual(float(p[I("area_age")]), 0.2, places=6)
        self.assertEqual((float(q[I("area_left")]), float(q[I("area_secs")])), (0.0, 0.0))
        self.assertAlmostEqual(float(q[I("area_age")]), 0.1, places=6)
        self.assertFalse(o["unit_bits"][row("Poison")].any())
        # the towers: nothing on them
        self.assertFalse(o["unit_fx"][row("PrincessTower")].any() or o["unit_fx"][row("KingTower")].any())
        # a damage ramp (Inferno Tower: stages at 2 and 4 s on one target) and a deploy running down
        self.assertEqual(fx.ramp["InfernoTower"], [2000, 4000])
        b.units += [Unit(5000020, 1, "InfernoTower", 5000, 20000, 800, 800, building=True, state=2, clock=3000),
                    Unit(5000021, 1, "InfernoDragon", 6000, 20000, 800, 800, air=True, state=1, clock=3000),
                    Unit(5000022, 0, "Golem", 7000, 9000, 4000, 4000, state=4),
                    Unit(5000023, 1, "Tombstone", 8000, 21000, 400, 400, building=True, spawn=3500),
                    Unit(5000024, 1, "Archer", 8000, 22000, 240, 300, enchant=2, enchant_n=3,
                         incoming=120, incoming_ms=300)]
        b.deploy_from = {5000022: b.tick - 15}                              # 0.75 s of its 3 s
        o = enc.observe(b, 0)
        self.assertAlmostEqual(float(o["unit_fx"][row("InfernoTower")][I("ramp")]), 0.75, places=6)
        self.assertEqual(float(o["unit_fx"][row("InfernoDragon")][I("ramp")]), 0.0)      # (not attacking)
        self.assertAlmostEqual(float(o["unit_fx"][row("Golem")][I("deploy_left")]),
                               1 - 750 / fx.deploy["Golem"], places=6)
        self.assertEqual(float(o["unit_fx"][row("InfernoTower")][I("deploy_left")]), 0.0)
        # a spawner and the time to its next spawn (3.5 s); the others are no spawners
        self.assertEqual(float(o["unit_fx"][row("Tombstone")][I("spawner")]), 1.0)
        self.assertAlmostEqual(float(o["unit_fx"][row("Tombstone")][I("spawn_clock")]), 0.35, places=6)
        self.assertEqual(float(o["unit_fx"][row("Golem")][I("spawner")]), 0.0)
        # enchanted by a Rune Giant with two attacks counted: its next one gets the extra damage;
        # and 120 damage on its way to its 240 HP, landing in 0.3 s
        ar = o["unit_fx"][row("Archer")]
        self.assertEqual(float(ar[I("third_hit")]), 1.0)
        self.assertAlmostEqual(float(ar[I("shot_dmg")]), 0.5, places=6)
        self.assertAlmostEqual(float(ar[I("shot_time")]), 0.3, places=6)
        self.assertEqual([float(o["unit_fx"][row("Golem")][I(k)]) for k in ("third_hit", "shot_dmg", "shot_time")],
                         [0.0, 0.0, 0.0])
        # an engine helper with huge HP (the hero Tombstone's, 2,559,997): read at most HP_CAP (2026-12-19:
        # read as 2560 it made training's first update NaN in half precision)
        # (any piece not listed as graphics-only or filler: here a Cannon given that HP)
        before = {k: v.copy() for k, v in o.items() if isinstance(v, np.ndarray)}
        b.units.append(Unit(5000030, 0, "Cannon", 14500, 13500, 2559997, 2559997, building=True))
        o = enc.observe(b, 0)
        from rl.env import HP_CAP, GRAPHICS_ONLY
        self.assertLessEqual(float(o["units"][row("Cannon")][3]), HP_CAP / 1000.0)
        self.assertLessEqual(float(np.abs(o["units"]).max()), 100.0)
        self.assertLessEqual(float(np.abs(o["grid"]).max()), 100.0)
        del b.units[-1]
        # the hero Tombstone's graphics-only pieces (2026-12-20, user): not in the inputs at all - with one
        # on the board every input is what it was without it (the AI had it as a unit with 20,000 HP and as
        # 20,000 building health on its tile of the board picture)
        self.assertEqual(GRAPHICS_ONLY, {"TombstoneHero_visual_dummy", "TombstoneHero_broken_visual_dummy"})
        for i, name in enumerate(sorted(GRAPHICS_ONLY)):
            b.units.append(Unit(5000031 + i, i, name, 14500, 13500, 2559997, 2559997, building=True))
        o = enc.observe(b, 0)
        for k, v in before.items():
            self.assertTrue(np.array_equal(o[k], v), f"a graphics-only piece changed the input {k!r}")
        self.assertNotIn(enc.vocab.unit("TombstoneHero_visual_dummy"), o["unit_ids"].tolist())
        del b.units[-2:]
        del b.units[-5:]
        # an enemy underground: that it is underground, nothing else (as for its HP and target)
        minion.state = UNDERGROUND
        o = enc.observe(b, 0)
        self.assertEqual(o["unit_bits"][row("Minion")].tolist(), [0, UNDERGROUND])
        self.assertFalse(o["unit_fx"][row("Minion")].any())
        # (2026-12-20, user: its own player the same - no health, no target, nothing but the trail)
        minion.target = knight.id
        for team in (0, 1):
            ou = enc.observe(b, team)
            mine = int(np.flatnonzero(ou["unit_ids"] == enc.vocab.unit("Minion"))[0])
            self.assertEqual(ou["unit_bits"][mine].tolist(), [0, UNDERGROUND], f"seen by {team}")
            self.assertFalse(ou["unit_fx"][mine].any())
            self.assertFalse(ou["unit_state"][mine].any())
            r = ou["units"][mine]
            # health share, health, max health, has a target, target offset x / y, target is a tower
            self.assertEqual([float(r[k]) for k in (2, 3, 8, 16, 17, 18, 19)], [0.0] * 7, f"seen by {team}")
            self.assertEqual(float(r[24]), 1.0)
        minion.target = -1
        # a Goblin Drill underground is a piece of its own with 2,560 filler health (2026-12-20): no health
        # shown to its OWNER either, in its row or in the board picture; nor a Miner's (its 2,560 here), to anyone
        from rl.env import FILLER_HP
        self.assertEqual(FILLER_HP, {"GoblinDrillDig", "GoblinDrill_EV1_Dig"})
        grid0 = enc.observe(b, 1)["grid"].copy()
        for k, name in enumerate(("GoblinDrillDig", "GoblinDrill_EV1_Dig", "Miner")):
            b.units.append(Unit(5000040 + k, 1, name, 3500 + 2000 * k, 9500, 2560, 2560, state=UNDERGROUND))
        for team in (0, 1):
            o = enc.observe(b, team)
            for name in sorted(FILLER_HP):
                r = o["units"][int(np.flatnonzero(o["unit_ids"] == enc.vocab.unit(name))[0])]
                self.assertEqual([float(r[2]), float(r[3]), float(r[8]), float(r[24])], [0.0, 0.0, 0.0, 1.0], f"{name} seen by {team}")
        for team in (0, 1):
            ou = enc.observe(b, team)
            miner = ou["units"][int(np.flatnonzero(ou["unit_ids"] == enc.vocab.unit("Miner"))[0])]
            self.assertEqual([float(miner[k]) for k in (2, 3, 8)], [0.0, 0.0, 0.0], f"an underground Miner seen by {team}")
        self.assertTrue(np.array_equal(enc.observe(b, 1)["grid"][:8], grid0[:8]))      # (no health in the board picture)
        b.units[-1].state = 1                                                         # (the Miner up and walking: all of it)
        o1 = enc.observe(b, 1)
        miner = o1["units"][int(np.flatnonzero(o1["unit_ids"] == enc.vocab.unit("Miner"))[0])]
        self.assertAlmostEqual(float(miner[3]), 2.56, places=5)
        self.assertAlmostEqual(float((o1["grid"][:8] - grid0[:8]).sum()), 2.56, places=4)
        del b.units[-3:]

    def test_unit_timers(self):
        """The R line's numbers become UNIT_STATE: repeats and timed effects as time left (/10 s)
        and share left, a quest bar's fill and stage, waiting, an ability's cooldown share and
        charges; visual repeats (< 0.5 s) and "for good" effects (>= 60 s) are left out; a unit
        without an R line reads all 0."""
        from rl.env import UNIT_STATE, US_F, unit_timers
        I = UNIT_STATE.index
        out = np.zeros(US_F, np.float32)
        unit_timers(out, (1000, 4000, 1650, 3300, 11000, 22000, 1, 3, 1, 2000, 8000, 2))
        self.assertTrue(np.allclose(out[[I("rep_left"), I("rep_share"), I("timed_left"), I("timed_share")]],
                                    [0.1, 0.25, 0.165, 0.5]))
        self.assertTrue(np.allclose(out[[I("quest"), I("quest_stage"), I("waiting")]], [0.5, 1 / 3, 1.0]))
        self.assertTrue(np.allclose(out[[I("ability_cd"), I("ability_charges")]], [0.25, 2 / 3]))
        out = np.zeros(US_F, np.float32)
        unit_timers(out, (50, 100, 99000, 99999, -1, 22000, 0, 3, 0, 0, 0, 1))
        self.assertTrue(np.allclose(out, [0, 0, 0, 0, 0, 0, 0, 0, 1 / 3] + [0] * (US_F - 9)))  # (visual / for good: out; delay: 0)
        # the card-specific part: cooldown 1000 of 5000 ms, 2 of 8 charges, 3 of 5 uses, bar 40%
        out = np.zeros(US_F, np.float32)
        unit_timers(out, (-1,) * 8 + (0, -1, -1, -1) + (1000, 5000, 2, 8, 3, 5, 400))
        self.assertTrue(np.allclose(out[[I("cd_left"), I("cd_share"), I("charges"), I("uses_made"), I("build_up")]],
                                    [0.1, 0.2, 0.25, 0.6, 0.4]))
        self.assertEqual(float(out[:9].sum()), 0.0)
        out = np.zeros(US_F, np.float32)                   # an ability the game would take a press of now
        unit_timers(out, (-1,) * 8 + (0, 0, 0, 1) + (-1,) * 7 + (0, 3))
        self.assertEqual(float(out[I("ability_ready")]), 1.0)
        out = np.zeros(US_F, np.float32)                   # ... and one on its way (9999) / used up
        unit_timers(out, (-1,) * 8 + (0, 0, 0, 1) + (-1,) * 7 + (9999, 3))
        self.assertEqual(float(out[I("ability_ready")]), 0.0)
        b = FakeBattle(elixir=10.0)
        b.units[-1].timers = (2000, 4000, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1)
        o = Encoder(CARDS).observe(b, 0)
        self.assertEqual(o["unit_state"].shape, (64, US_F))
        self.assertEqual(int((o["unit_state"][:, I("rep_share")] == 0.5).sum()), 1)
        self.assertEqual(int((o["unit_state"] != 0).any(1).sum()), 1)

    def test_unit_vars(self):
        """V-line variables by kind: a counter as its share of the top, a cycle as where it stands
        in it, a timer as ms left (/10 s), yes/no ones counted (/2); unknown hashes skipped; the
        keys are the game's (Java String hashCode with the top bit cleared, as the battle program
        reports them)."""
        from rl.env import UNIT_STATE, US_F, _java_hash, unit_vars
        I = UNIT_STATE.index
        self.assertEqual(_java_hash("InfernoDragon_EV1_AttackCount"), 1846274699)       # seen in the game
        self.assertEqual(_java_hash("MegaKnight_EV1_Do_Uppercut_Counter"), 748739730)
        out = np.zeros(US_F, np.float32)
        unit_vars(out, ((1846274699, 25), (_java_hash("InfernoDragon_EV1_AttackDecayCounter"), 5000), (12345, 7)))
        self.assertTrue(np.allclose(out[[I("var_count"), I("var_timer"), I("var_flags")]], [0.5, 0.5, 0.0]))
        out = np.zeros(US_F, np.float32)
        self.assertEqual(_java_hash("Princess_EV1_attack_count"), 285633677)          # (top bit cleared)
        self.assertEqual(_java_hash("LP_AttackCount"), 736561484)
        unit_vars(out, ((285633677, 3), (_java_hash("WizardHero_is_flying"), 1)))         # Princess evo: 3 % 2
        self.assertTrue(np.allclose(out[[I("var_count"), I("var_timer"), I("var_flags")]], [1.0, 0.0, 0.5]))
        b = FakeBattle(elixir=10.0)
        b.units[-1].variables = ((748739730, 1),)
        o = Encoder(CARDS).observe(b, 0)
        self.assertEqual(int((o["unit_state"][:, I("var_count")] == 1.0).sum()), 1)

    def test_custom_timers_reach_inputs(self):
        """The timers the game keeps in card-specific actions (2026-12-15) reach inputs the AI has:
        the Dart Goblin evo's darts on a unit as a counter (top 7) under the name the battle
        program reports, and - once tools/parity/host/scen.c reports them - the Goblin Hut,
        Ronin, Goblin Machine, Goblinstein, Mega Minion hero and grounding timers, with timed
        effects of a minute or more skipped there as rl/env.py skips them (TIMED_MAX_MS: kept,
        they hid a shorter real one)."""
        from rl.env import TIMED_MAX_MS, UNIT_STATE, US_F, UNIT_VARS, _java_hash, unit_vars
        I = UNIT_STATE.index
        self.assertEqual(UNIT_VARS["BlowdartEvo_Hits"], ("count", 7))
        self.assertEqual(UNIT_VARS["SkeletonKing_ResurrectCharges"], ("count", 10))     # (6 skeletons + 1 a soul, 16 at most)
        h = _java_hash("BlowdartEvo_Hits")
        out = np.zeros(US_F, np.float32)
        unit_vars(out, ((h, 7),))
        self.assertEqual(float(out[I("var_count")]), 1.0)
        unit_vars(out, ((h, 3),))
        self.assertAlmostEqual(float(out[I("var_count")]), 3 / 7, places=5)
        scen = ROOT / "tools" / "parity" / "host" / "scen.c"
        if not scen.exists():
            self.skipTest("no battle program source here (tools/parity is kept local)")
        src = scen.read_text(encoding="utf-8")
        self.assertIn(f" {h}:%d", src)                          # the same name hash
        self.assertIn(f"full < {TIMED_MAX_MS}", src)            # the same "for good" cutoff
        for vt in ("0x1c19ac8", "0x1c18b10", "0x1c1b8f0", "0x1c19bd0", "0x1c177c0", "0x1c1a518", "0x1c17ce8"):
            self.assertIn(vt, src)                              # Hut, Ronin, Machine, tether, grounding, hero, dart

    def test_card_and_unit_numbers(self):
        """The game's numbers for cards and units (rl/card_stats.json): the tables line up with the
        ids the AI is given; a network saved before them loads with both layers switched off and
        plays the same; once a layer moves, the numbers count; a table with more columns than the
        saved layer knew starts those columns at zero."""
        import json
        import torch
        from rl.env import Vocab
        from rl.model import STATS_FILE, ClashNet, stat_tables, to_torch
        raw = json.loads(STATS_FILE.read_text(encoding="utf-8"))
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        tabs = stat_tables(len(vocab.units), len(vocab.cards))
        col = raw["cols"].index
        own = [c for c in raw["card_cols"] if not c.startswith(("a_", "b_"))]
        knight, fireball = vocab.unit("Knight"), vocab.card_id["Fireball"]
        # a Knight in a battle has 1766 hitpoints; a Fireball does 77% less to a crown tower
        self.assertAlmostEqual(float(tabs["unit"][knight, col("hp")]), 1.766, places=4)
        self.assertEqual(float(tabs["unit"][knight, col("melee")]), 1.0)
        self.assertAlmostEqual(float(tabs["card_a"][fireball, col("tower_cut")]), 0.77, places=3)
        self.assertEqual(float(tabs["card_own"][fireball, own.index("spell")]), 1.0)
        self.assertAlmostEqual(float(tabs["card_own"][vocab.card_id["Golem"], own.index("cost")]), 0.8, places=3)
        # Earthquake hits buildings harder, a Royal Ghost goes invisible 2 s after its last hit,
        # a Goblin Gang brings a second kind of goblin, a Miner does a fifth to towers
        self.assertGreater(float(tabs["unit"][vocab.unit("Earthquake"), col("bld_bonus")]), 0.5)
        # who an area hits, from its target filter: Earthquake the ground only, Zap air + ground
        quake, zap = vocab.unit("Earthquake"), vocab.card_id["Zap"]
        self.assertEqual((float(tabs["unit"][quake, col("gnd")]), float(tabs["unit"][quake, col("air")])), (1.0, 0.0))
        self.assertEqual((float(tabs["card_a"][zap, col("gnd")]), float(tabs["card_a"][zap, col("air")])), (1.0, 1.0))
        # a splash that reaches flying units though the unit's own attack doesn't (a Balloon's death
        # bomb, Wall Breakers' blast), and one that doesn't (Bowler's boulder, Mega Knight's jump)
        for name, want in (("Balloon", 1.0), ("Wallbreakers", 1.0), ("BombTower", 1.0), ("Wizard", 1.0),
                           ("Bowler", 0.0), ("MegaKnight", 0.0), ("Valkyrie", 0.0)):
            self.assertEqual(float(tabs["card_a"][vocab.card_id[name], col("splash_air")]), want, name)
        self.assertAlmostEqual(float(tabs["unit"][vocab.unit("Ghost"), col("idle_after")]), 0.2, places=3)
        self.assertEqual(float(tabs["unit"][vocab.unit("Ghost"), col("idle_invis")]), 1.0)
        self.assertGreater(float(tabs["card_b"][vocab.card_id["GoblinGang"], col("range")]), 0.3)
        self.assertAlmostEqual(float(tabs["unit"][vocab.unit("Miner"), col("tower_cut")]), 0.8, places=3)
        self.assertEqual((float(tabs["unit"][0].abs().sum()), float(tabs["unit_real"][0]), float(tabs["card_real"][0])), (0.0, 0.0, 0.0))
        # every card the AI can be dealt has numbers; so has every unit it has met
        self.assertTrue(all(float(tabs["card_own"][i].abs().sum()) > 0 for n, i in vocab.card_id.items() if i))
        for n in ("Knight", "PrincessTower", "KingTower", "Poison", "GoblinBarrelSpell", "BalloonBomb", "Golemite"):
            self.assertGreater(float(tabs["unit"][vocab.unit(n)].abs().sum()), 0, n)
        obs = to_torch(enc.observe(b, 0))
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(11)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        self.assertFalse(any(k.startswith("stats_") for k in net.state_dict()))     # (the tables aren't saved)
        old = {k: v for k, v in net.state_dict().items() if not k.startswith(("card_stat.", "unit_stat."))}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["card_stat", "unit_stat"])
        with torch.no_grad():
            la, va = net(obs, mask)
            lb, vb = net2(obs, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            # switched off, it is the network without them: the numbers zeroed change nothing
            keep = {k: getattr(net2, k).clone() for k in ("stats_unit", "stats_card_own", "stats_card_a", "stats_card_b")}
            for k in keep:
                getattr(net2, k).zero_()
            lz, _ = net2(obs, mask)
            self.assertTrue(torch.equal(lb, lz))
            for k, v in keep.items():
                getattr(net2, k).copy_(v)
            net2.unit_stat.out.weight.normal_(0, 0.05)
            lu, _ = net2(obs, mask)
            self.assertFalse(torch.allclose(lb, lu))
            net2.unit_stat.out.weight.zero_()
            net2.card_stat.out.weight.normal_(0, 0.05)
            lc, _ = net2(obs, mask)
            self.assertFalse(torch.allclose(lb, lc))
        # and it learns: the layers' last weights get a gradient from the start
        net3 = ClashNet(len(vocab.units), len(vocab.cards))
        logits, v = net3(obs, mask)
        (logits.masked_fill(~mask, 0).pow(2).mean() + v.sum()).backward()
        self.assertGreater(float(net3.unit_stat.out.weight.grad.abs().sum()), 0)
        self.assertGreater(float(net3.card_stat.out.weight.grad.abs().sum()), 0)
        # saved when the data had fewer columns: the new ones start at zero, the rest as saved
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        for k in ("card_stat.own.weight", "card_stat.a.weight", "card_stat.b.weight", "unit_stat.inp.weight"):
            sd[k] = sd[k][:, :-3]
        net4 = ClashNet(len(vocab.units), len(vocab.cards))
        net4.load_state_dict(sd)
        self.assertEqual(net4.added_layers, [])
        w = net4.unit_stat.inp.weight
        self.assertTrue(torch.equal(w[:, :-3], net.unit_stat.inp.weight[:, :-3]) and float(w[:, -3:].abs().sum()) == 0.0)

    def test_shots_idle_charge_and_evo_cycles(self):
        """Shots that land where they were aimed, a unit's wait to its not-attacking buff, a charge's
        run-up and the cards' evolution cycles are read from the battle; a network saved before
        them loads with all of it switched off and plays exactly as before; once the layers move,
        they count; without evolutions the cycle layer gives exactly nothing."""
        import torch
        from rl.env import CARD_SLOTS, CL_F, MAX_SHOTS, SHOT_F, UNIT_STATE, Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        plain = enc.observe(b, 0)
        self.assertEqual(plain["shots"].shape, (MAX_SHOTS, SHOT_F))
        self.assertEqual(plain["card_live"].shape, (CARD_SLOTS, CL_F))
        self.assertFalse(plain["shots"].any() or plain["card_live"].any() or plain["shot_ids"].any())
        # an enemy Mortar shell on its way down (it lands where it was aimed), and a shot that
        # follows its target (not listed: it is in its target's shot_dmg / shot_time)
        b.effects = [(4000001, 4, 1, "MortarProjectile", 8000, 20000, -20.0, -400.0, None),
                     (4000002, 4, 1, "MusketeerProjectile", 8000, 20000, 0.0, -600.0, None),
                     (4000003, 4, 0, "BowlerProjectile", 9000, 9000, 0.0, 150.0, None),
                     (4000004, 4, 1, "PrincessProjectileDeco", 8000, 20000, 0.0, -600.0, None)]     # (for show only)
        b.shot_to = {4000001: (7000, 10000, False), 4000002: (9000, 8000, True), 4000003: (9000, 12000, False),
                     4000004: (9000, 8000, False)}
        ghost, prince = b.units[-2], b.units[-1]
        ghost.idle, ghost.idle_full, ghost.state = 500, 2000, 1
        prince.charge = 2500
        seen = enc.observe(b, 0)
        sh = seen["shots"]
        self.assertEqual(int((sh[:, 0] > 0).sum()), 2)                  # (the homing one is left out)
        self.assertEqual(float(sh[0, 3]), 0.0)                           # the enemy's first
        self.assertEqual(float(sh[1, 3]), 1.0)
        self.assertAlmostEqual(float(sh[0, 6]), (7000 - 8000) / 18000, places=5)     # where it lands, from where it is
        self.assertAlmostEqual(float(sh[0, 7]), (10000 - 20000) / 32000, places=5)
        secs = (1000 ** 2 + 10000 ** 2) ** 0.5 / (20 ** 2 + 400 ** 2) ** 0.5 * 0.05
        self.assertAlmostEqual(float(sh[0, 9]), secs / 5.0, places=4)    # and when
        self.assertEqual(int(seen["shot_ids"][0]), vocab.unit("MortarProjectile"))
        us = {n: i for i, n in enumerate(UNIT_STATE)}
        rows = {int(i): k for k, i in enumerate(seen["unit_ids"])}
        g, p = rows[vocab.unit(ghost.name)], rows[vocab.unit(prince.name)]
        self.assertAlmostEqual(float(seen["unit_state"][g, us["idle_prog"]]), 0.75, places=5)
        self.assertAlmostEqual(float(seen["unit_state"][g, us["idle_left"]]), 0.1, places=5)
        self.assertAlmostEqual(float(seen["unit_state"][p, us["charge"]]), 0.25, places=5)
        ghost.state = 2                                                  # attacking: the wait starts after
        self.assertEqual(float(enc.observe(b, 0)["unit_state"][g, us["idle_prog"]]), 0.0)
        ghost.state = 1
        # evolution cycles: a Knight (2 plays between evolved ones) played twice comes out evolved next
        self.assertEqual(CARDS.evo_cycles("Knight"), 2)
        self.assertEqual(CARDS.evo_cycles("NoSuchCard"), 0)
        b.played = [[(10, "Knight", 3), (40, "Knight", 3), (50, "Cannon", 3)], [(20, "Knight", 3)]]
        self.assertFalse(enc.observe(b, 0)["card_live"].any())           # (evolutions off: nothing)
        b.evo_cards = {"Knight", "Cannon"}          # (as the battle program reports them)
        live = enc.observe(b, 0)["card_live"]
        self.assertEqual(live[0].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])    # slot 0, the Knight: evolved next
        cyc = CARDS.evo_cycles("Cannon")
        for got, want in zip(live[3].tolist(), [1.0, float(cyc == 1), 1.0 / cyc, (cyc - 1) / 3.0, 0.0]):
            self.assertAlmostEqual(got, want, places=6)
        self.assertFalse(live[1].any())                                  # the Fireball has none
        self.assertFalse(live[8:].any())                                 # the opponent's: not seen evolved yet
        # per-slot forms (2026-12-18): only the evo slot's card cycles; the opponent's shows after its
        # diamond (at once for a Knight); a hero slot is its own column, the opponent's once played
        b.evo_cards = set()
        b.evo_slot, b.hero_slot = ({"Knight"}, {"Knight"}), ({"Cannon"}, set())
        b.first_sent = [{}, {}]
        live = enc.observe(b, 0)["card_live"]
        self.assertEqual(live[0].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(live[3].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0])    # the Cannon: hero slot, no cycle
        kid, cid = vocab.card_id["Knight"], vocab.card_id["Cannon"]
        opp_rows = lambda: enc.card_live(b, 0, [0] * 5, [0] * 3, [kid, cid] + [0] * 6)[8:10]
        np.testing.assert_allclose(opp_rows()[0], [1.0, 0.0, 0.5, 1 / 3, 0.0], rtol=1e-6)   # diamond seen, 1 of 2
        b.hero_slot = ({"Cannon"}, {"Cannon"})
        self.assertEqual(opp_rows()[1].tolist(), [0.0] * 5)              # its hero Cannon: not played, unknown
        b.played[1] = [(20, "Knight", 3), (30, "Cannon", 3)]
        self.assertEqual(opp_rows()[1].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0])
        b.hero_slot = ({"Cannon"}, set())
        b.played[1] = []                                                 # not played yet: no diamond, hero unknown
        self.assertFalse(opp_rows().any())
        b.played[1] = [(20, "GoblinBarrel", 3)]                          # the barrel: only once it lands
        b.evo_slot = ({"Knight"}, {"GoblinBarrel"})
        gid = vocab.card_id["GoblinBarrel"]
        b.first_sent = [{}, {"GoblinBarrel": (20, "GoblinBarrel", 9000, 23000)}]
        k = b.towers[3]
        land = 20 + 20 + math.hypot(9000 - k.x, 23000 - k.y) / 400
        b.tick = int(land) - 1
        self.assertFalse(enc.card_live(b, 0, [0] * 5, [0] * 3, [gid] + [0] * 7)[8].any())
        b.tick = int(land) + 1
        self.assertEqual(enc.card_live(b, 0, [0] * 5, [0] * 3, [gid] + [0] * 7)[8, 0], 1.0)
        b.played[1] = [(20, "Knight", 3)]
        b.evo_slot, b.hero_slot = (set(), set()), (set(), set())
        b.evo_cards = {"Knight", "Cannon"}          # (back to the all-cards switch for what follows)
        seen = enc.observe(b, 0)
        # the network: one saved before all of this
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(11)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            net.unit_state.net[-1].weight.normal_(0, 0.05)               # (the timers layer already in use)
        old = {k: v.clone() for k, v in net.state_dict().items()
               if not k.startswith(("shots.", "card_live.", "tower_kind.", "own_deck.", "card_level."))}
        n_new = 14                                                       # idle_prog, idle_left, charge, level x5, next_* / last_* x6
        old["unit_state.net.0.weight"] = old["unit_state.net.0.weight"][:, :-n_new]
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["shots", "card_live", "tower_kind", "own_deck", "card_level"])
        self.assertFalse(bool(net2.unit_state.net[0].weight[:, -n_new:].any()))
        # (the same moment without the new parts: no shots, no cycles, the three new timer columns 0)
        plain = {**seen, "shots": np.zeros_like(seen["shots"]), "shot_ids": np.zeros_like(seen["shot_ids"]),
                 "card_live": np.zeros_like(seen["card_live"]), "unit_state": seen["unit_state"].copy()}
        plain["unit_state"][:, -n_new:] = 0.0
        tp, ts = to_torch(plain), to_torch(seen)
        bare = {k: v for k, v in ts.items() if k not in ("shots", "shot_ids", "card_live")}
        with torch.no_grad():
            la, va = net2(tp, mask)
            lb, vb = net2(ts, mask)
            lc, _ = net2(bare, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            self.assertTrue(torch.equal(la, lc))
            net2.shots.out.weight.normal_(0, 0.05)
            ld, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, ld, atol=1e-4))
            self.assertTrue(torch.equal(net2(tp, mask)[0], la))          # no shots: still nothing
            net2.shots.out.weight.zero_()
            net2.card_live.out.weight.normal_(0, 0.5)
            le, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, le, atol=1e-4))
            self.assertTrue(torch.equal(net2(tp, mask)[0], la))          # no evolutions: exactly nothing
            net2.card_live.out.weight.zero_()
            net2.unit_state.net[0].weight[:, -n_new:].normal_(0, 0.5)
            lf, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, lf, atol=1e-4))
        self.assertFalse(bool(torch.isnan(ld).any() or torch.isnan(le).any() or torch.isnan(lf).any()))

    def test_waiting_layers(self):
        """The layers whose boost waits for their input are added layers, each with its own part."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import OBS_KEYS
        from rl.model import ADDED_LAYERS
        for n, k in train_selfplay.WAITING_LAYERS.items():
            self.assertIn(n, ADDED_LAYERS)
            self.assertIn(k, OBS_KEYS)
        # a waiting layer's clock starts with the first update that has its input, and runs on
        # through later updates without it (card_level: mixed levels in only some battles)
        born, seen = {"card_level": 100, "card_live": 100}, []
        for it, has in zip(range(100, 108), (False, False, True, False, True, False, False, False)):
            train_selfplay.wait_for_input(born, it, {"card_level": has})
            seen.append(born["card_level"])
        self.assertEqual(seen, [101, 102, 102, 102, 102, 102, 102, 102])
        self.assertEqual(born["card_live"], 108)                     # never had its input: still waiting

    def test_tower_troops(self):
        """Each side's tower troop is an input of its own (0 for the Tower Princess); a network
        saved before it loads with it switched off and plays as before; once the layer moves a
        Cannoneer or a Dagger Duchess counts, and Tower Princesses still give exactly nothing."""
        import torch
        from rl.decks import ARCHETYPE_TOWERS, TOWER_TROOPS, DeckError, tower_row
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        self.assertIsNone(tower_row(""))
        self.assertIsNone(tower_row("Tower Princess"))
        self.assertEqual(tower_row("Cannoneer"), "King_CannonTowers")
        self.assertRaises(DeckError, tower_row, "Tower Wizard")
        self.assertEqual(HOG.tower, "")
        self.assertTrue(set(ARCHETYPE_TOWERS.values()) <= set(TOWER_TROOPS))
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        plain = enc.observe(b, 0)
        self.assertEqual(plain["tower_kind"].tolist(), [0, 0])
        for tw in b.towers[1:3]:
            tw.name = "Cannoneer"
        for tw in b.towers[4:6]:
            tw.name = "DaggerDuchess"
        seen = enc.observe(b, 0)
        self.assertEqual(seen["tower_kind"].tolist(), [vocab.unit("Cannoneer"), vocab.unit("DaggerDuchess")])
        self.assertEqual(enc.observe(b, 1)["tower_kind"].tolist(), [vocab.unit("DaggerDuchess"), vocab.unit("Cannoneer")])
        names = {row for row, _ in TOWER_TROOPS.values()}, {unit for _, unit in TOWER_TROOPS.values()}
        self.assertEqual(len(names[0]), len(TOWER_TROOPS))
        self.assertEqual(len({vocab.unit(u) for u in names[1]}), len(TOWER_TROOPS))     # an id each
        b.towers[1].hp = 0                                               # fallen: still known
        self.assertEqual(enc.observe(b, 0)["tower_kind"].tolist(), seen["tower_kind"].tolist())
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(12)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        old = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith(("tower_kind.", "own_deck.", "card_level."))}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["tower_kind", "own_deck", "card_level"])
        # (the same moment with Tower Princesses on both sides)
        tp, ts = to_torch({**seen, "tower_kind": np.zeros_like(seen["tower_kind"])}), to_torch(seen)
        bare = {k: v for k, v in ts.items() if k != "tower_kind"}
        with torch.no_grad():
            la, va = net2(tp, mask)
            lb, vb = net2(ts, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            self.assertTrue(torch.equal(la, net2(bare, mask)[0]))
            net2.tower_kind.out.weight.normal_(0, 0.5)
            lc, vc = net2(ts, mask)
            self.assertFalse(torch.allclose(la, lc, atol=1e-4))
            self.assertFalse(torch.allclose(va, vc, atol=1e-6))
            self.assertTrue(torch.equal(net2(tp, mask)[0], la))          # Tower Princesses: exactly nothing
            only_opp = to_torch({**seen, "tower_kind": np.array([0, seen["tower_kind"][1]], np.int64)})
            ld, _ = net2(only_opp, mask)                                 # the opponent's alone counts too
            self.assertFalse(torch.allclose(la, ld, atol=1e-4) or torch.allclose(lc, ld, atol=1e-4))
        self.assertFalse(bool(torch.isnan(lc).any()))

    def test_mirror_reads_the_level_it_plays_at(self):
        """A Mirror plays its player's last card one level up, and the game shows that on the card:
        wherever it is read (hand, cycle, the opponent's seen cards) its level is the copied card's
        + 1 - with every card at one level the only card level that isn't 0."""
        from rl.engine import MIRROR
        from rl.env import Vocab
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        deck = list(HOG.cards[:7]) + [MIRROR]
        b = FakeBattle(hand=(deck[0], MIRROR, deck[1], deck[2]), cost=(4, 5, 4, 1), elixir=10.0)
        b.decks = (list(deck), list(HOG.cards))
        self.assertFalse(enc.observe(b, 0)["card_level"].any())            # (a backend that gives no levels)
        b.deck_lvls = [[enc.card_index(c, 11) for c in b.decks[t]] for t in (0, 1)]
        for pl in b.players:
            pl.levels = [enc.card_index(c, 11) for c in pl.hand]
        o = enc.observe(b, 0)
        name = {i: c for c, i in vocab.card_id.items()}
        m = [name.get(int(i)) for i in o["hand"]].index(MIRROR)
        self.assertEqual(o["card_level"][m].tolist(), [np.float32(1 / 3), 0.0])   # nothing to copy yet: its own + 1
        self.assertFalse(np.delete(o["card_level"], m, 0).any())            # every other card: the one level
        # it copies its last card: a level 12 one comes at 13 (the average is over the 8 it knows)
        b.mirrored = lambda team: deck[0]
        b.deck_lvls[0][0] = enc.card_index(deck[0], 12)
        b.players[0].levels[0] = b.deck_lvls[0][0]
        mean = (7 * 10 + 11) / 8
        o = enc.observe(b, 0)
        self.assertAlmostEqual(float(o["card_level"][m, 0]), (12 - mean) / 3, places=5)
        self.assertAlmostEqual(float(o["card_level"][0, 0]), (11 - mean) / 3, places=5)
        # the opponent's Mirror, among its seen cards: its last card (seen at level 11) one level up;
        # a last card whose level this player doesn't know: the average + 1
        own, opp_lv = {c: 10 for c in deck}, {HOG.cards[1]: 10}
        ids = lambda cs: [vocab.card_id[c] for c in cs]                    # noqa: E731
        b.mirrored = lambda team: HOG.cards[1] if team == 1 else None
        lv = enc.card_levels(b, 0, ids(b.players[0].hand), ids(deck[3:6]), ids([HOG.cards[1], MIRROR]), own, opp_lv, 10.0)
        self.assertEqual(lv[4 + 3 + 1].tolist(), [np.float32(1 / 3), 0.0])
        self.assertEqual(lv[4 + 3].tolist(), [0.0, 0.0])
        b.mirrored = lambda team: "Knight" if team == 1 else None
        lv = enc.card_levels(b, 0, ids(b.players[0].hand), ids(deck[3:6]), ids([HOG.cards[1], MIRROR]), own, opp_lv, 10.0)
        self.assertEqual(lv[4 + 3 + 1].tolist(), [np.float32(1 / 3), 0.0])

    def test_own_deck_and_levels(self):
        """Its whole deck is an input from the start, sorted (the same whatever the cycle order);
        each unit's level and how far above or below its side's standard; a network saved before
        loads with both switched off and plays as before, and once they move they count."""
        import torch
        from rl.env import DECK_N, UNIT_STATE, Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        seen = enc.observe(b, 0)
        want = sorted(vocab.card_id[c] for c in HOG.cards)
        self.assertEqual(seen["deck"].tolist(), want)
        self.assertEqual(len(want), DECK_N)
        b.decks = (list(reversed(HOG.cards)), b.decks[1])
        self.assertEqual(enc.observe(b, 0)["deck"].tolist(), want)        # (no order information)
        us = {n: i for i, n in enumerate(UNIT_STATE)}
        self.assertFalse(seen["unit_state"][:, us["level"]].any())        # (a backend that doesn't say: 0)
        from rl.env import CARD_SLOTS, CLV_F
        self.assertFalse(seen["card_level"].any())                       # (a backend that doesn't say)
        # tournament standard: every card at level 11 (each card's own index: 10 for a common, 8 a rare...)
        b.deck_lvls = [[enc.card_index(c, 11) for c in b.decks[t]] for t in (0, 1)]
        self.assertEqual({enc.unified_level(c, i) for c, i in zip(b.decks[0], b.deck_lvls[0])}, {10})
        for u in b.units:
            u.level = 10
        knight, minion = b.units[-2], b.units[-1]
        knight.level, minion.level = 11, 9                               # Mirrored / fed pancakes; de-levelled
        b.level_first = {knight.id: 10, minion.id: 10}
        o = enc.observe(b, 0)
        self.assertEqual(o["card_level"].shape, (CARD_SLOTS, CLV_F))
        self.assertFalse(o["card_level"].any())                          # (one level for all: nothing)
        rows = {int(i): k for k, i in enumerate(o["unit_ids"])}
        k, m = o["unit_state"][rows[vocab.unit("Knight")]], o["unit_state"][rows[vocab.unit("Minion")]]
        self.assertAlmostEqual(float(k[us["level"]]), 12 / 16, places=6)
        self.assertAlmostEqual(float(k[us["level_up"]]), 1 / 3, places=6)
        self.assertEqual(float(k[us["level_down"]]), 0.0)
        self.assertAlmostEqual(float(k[us["level_gain"]]), 1 / 3, places=6)
        self.assertAlmostEqual(float(m[us["level_down"]]), 1 / 3, places=6)
        self.assertAlmostEqual(float(m[us["level_loss"]]), 1 / 3, places=6)
        t = o["unit_state"][rows[vocab.unit("PrincessTower")]]
        self.assertAlmostEqual(float(t[us["level"]]), 11 / 16, places=6)
        self.assertEqual(float(t[us["level_up"]] + t[us["level_down"]] + t[us["level_gain"]]), 0.0)
        # mixed levels (a ladder game): its Hog Rider at 14, the rest at 11; the opponent's Fireball
        # seen at 9 - the average is over the cards it knows
        hog = b.decks[0].index("HogRider")
        b.deck_lvls[0][hog] = enc.card_index("HogRider", 14)
        b.played = [[], [(50, "Fireball", 4)]]
        b.played_lvls = [[], [enc.card_index("Fireball", 9)]]
        mean = (7 * 10 + 13 + 8) / 9
        mixed = enc.observe(b, 0)
        name = {i: c for c, i in vocab.card_id.items()}
        hand_names = [name.get(int(i)) for i in mixed["hand"]]
        f = hand_names.index("Fireball")                                 # (a hand card, own: level 11)
        self.assertAlmostEqual(float(mixed["card_level"][f, 1]), (mean - 10) / 3, places=5)
        opp_names = [name.get(int(i)) for i in mixed["opp"]]
        if "Fireball" in opp_names:                                      # the opponent's, as seen
            self.assertAlmostEqual(float(mixed["card_level"][8 + opp_names.index("Fireball"), 1]), (mean - 8) / 3, places=5)
        self.assertAlmostEqual(float(mixed["unit_state"][rows[vocab.unit("Knight")], us["level_up"]]), (11 - mean) / 3, places=5)
        o = mixed
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(13)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
            net.unit_state.net[-1].weight.normal_(0, 0.05)
        old = {k_: v.clone() for k_, v in net.state_dict().items() if not k_.startswith(("own_deck.", "card_level."))}
        n_new = 11                                                       # level x5, next_* / last_* x6
        old["unit_state.net.0.weight"] = old["unit_state.net.0.weight"][:, :-n_new]
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["own_deck", "card_level"])
        plain = {**o, "deck": np.zeros_like(o["deck"]), "card_level": np.zeros_like(o["card_level"]),
                 "unit_state": o["unit_state"].copy()}
        plain["unit_state"][:, -n_new:] = 0.0
        tp, ts = to_torch(plain), to_torch(o)
        with torch.no_grad():
            la, va = net2(tp, mask)
            lb, vb = net2(ts, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            self.assertTrue(torch.equal(la, net2({k_: v for k_, v in ts.items() if k_ not in ("deck", "card_level")}, mask)[0]))
            net2.own_deck.out.weight.normal_(0, 0.05)
            lc, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, lc, atol=1e-4))
            net2.own_deck.out.weight.zero_()
            net2.card_level.inp.weight.fill_(1.0)                        # (small inputs: a clear effect)
            net2.card_level.out.weight.normal_(0, 2.0)
            le, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, le, atol=1e-4))
            self.assertTrue(torch.equal(net2(tp, mask)[0], la))          # one level for all: exactly nothing
            net2.card_level.out.weight.zero_()
            net2.unit_state.net[0].weight[:, -n_new:].normal_(0, 0.5)
            ld, _ = net2(ts, mask)
            self.assertFalse(torch.allclose(la, ld, atol=1e-4))
        self.assertFalse(bool(torch.isnan(lc).any() or torch.isnan(ld).any()))

    def test_unit_timers_start_as_nothing(self):
        """A network saved before the units' timers loads with them switched off: the same play
        whatever the timers say, and without the part too; once the layer moves, they count."""
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        plain = to_torch(enc.observe(b, 0))
        for u in b.units:
            u.timers = (1500, 4000, 2000, 3300, 5000, 22000, 1, 3, 1, 1000, 8000, 1)
        timed = to_torch(enc.observe(b, 0))
        self.assertTrue(bool(timed["unit_state"].any()))
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(7)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("unit_state.")}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["unit_state"])
        bare = {k: v for k, v in timed.items() if k != "unit_state"}
        with torch.no_grad():
            la, va = net(plain, mask)
            lb, vb = net2(timed, mask)
            lc, _ = net2(bare, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))
            self.assertTrue(torch.equal(la, lc))
            net2.unit_state.net[-1].weight.normal_(0, 0.05)
            ld, _ = net2(timed, mask)
            le, _ = net2(plain, mask)
        self.assertFalse(torch.allclose(ld, le, atol=1e-4))
        self.assertFalse(bool(torch.isnan(ld).any()))

    def test_effects_start_as_nothing(self):
        """A network saved before the effects on units loads with them and plays exactly as before
        (the layer's output starts at zero) whatever the effects are; once it moves, they change
        its choices; an observation without those parts plays as with none."""
        import torch
        from rl.env import Effects, Vocab
        from rl.model import ClashNet, to_torch
        enc, b, vocab, fx = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS), Effects.shared()
        plain = to_torch(enc.observe(b, 0))
        b.units[-1].buffs = (("Freeze", 3000),)
        b.units[-1].tags, b.units[-1].state = fx.tag("COMBAT_DISABLED"), 0
        b.units[-2].shield, b.units[-2].shield_max, b.units[-2].tags = 200, 200, fx.tag("HAS_SHIELD")
        frozen = to_torch(enc.observe(b, 0))
        self.assertTrue(bool(frozen["unit_fx"].any()) and bool(frozen["unit_bits"].any()))
        mask = torch.as_tensor(enc.action_mask(b, 0))[None]
        torch.manual_seed(5)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for q in net.queries:
                q.weight.normal_(0, 0.5)
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("unit_fx.")}
        net2 = ClashNet(len(vocab.units), len(vocab.cards))
        net2.load_state_dict(old)
        self.assertEqual(net2.added_layers, ["unit_fx"])
        from rl.env import FX_F, FX_RESERVED                                # (the inputs kept free: weights at 0)
        w0 = net2.unit_fx.net[0].weight
        self.assertFalse(bool(w0[:, 16 + FX_F - FX_RESERVED:16 + FX_F].any()))
        self.assertTrue(bool(w0[:, 16:16 + FX_F - FX_RESERVED].any()))
        bare = {k: v for k, v in frozen.items() if k not in ("unit_fx", "unit_bits")}
        with torch.no_grad():
            la, va = net(plain, mask)
            lb, vb = net2(frozen, mask)
            lc, vc = net2(bare, mask)
            self.assertTrue(torch.equal(la, lb) and torch.equal(va, vb))            # (the effects: no change yet)
            self.assertTrue(torch.equal(la, lc) and torch.equal(va, vc))
            net2.unit_fx.net[-1].weight.normal_(0, 0.05)
            ld, vd = net2(frozen, mask)
            le, ve = net2(plain, mask)
            lf, _ = net2(bare, mask)
        self.assertFalse(torch.allclose(ld, le, atol=1e-4) or torch.allclose(vd, ve, atol=1e-5))
        self.assertTrue(torch.allclose(lf, la, atol=1e-6))                           # without the parts: as before
        self.assertFalse(bool(torch.isnan(ld).any()))
        # in half precision too (the learning step's --half): the same choices to rounding
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            lh, _ = net2(frozen, mask)
        self.assertFalse(bool(torch.isnan(lh.float()).any()))

    def test_saved_policy_weights_copied_once(self):
        """A saved policy's weights go into the spare network (the one its graphs are recorded on)
        only when the spare doesn't hold them already; new weights for it, or the same file loaded
        afresh, are copied again."""
        import tempfile
        import torch
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet
        vocab = Vocab(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))                 # noqa: E731
        server = PolicyServer(lambda: [], make)
        server.spare = make().eval()
        same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(2):
                torch.manual_seed(10 + i)
                paths.append(str(Path(tmp) / f"snap{i}.pt"))
                torch.save({"net": make().state_dict()}, paths[-1])
            for key, copies in ((paths[0], 1), (paths[0], 1), (paths[1], 2), (paths[1], 2), (paths[0], 3)):
                server._to_spare(key, server._net(key))
                self.assertEqual(server.spare_copies, copies)
                self.assertTrue(same(server.spare, server._net(key)))
            torch.manual_seed(20)
            server.set_net(paths[0], make().state_dict())                    # new weights under the same name
            server._to_spare(paths[0], server._net(paths[0]))
            self.assertEqual(server.spare_copies, 4)
            self.assertTrue(same(server.spare, server._net(paths[0])))
            server.nets.pop(paths[0])                                        # dropped and loaded afresh
            server._to_spare(paths[0], server._net(paths[0]))
            self.assertEqual(server.spare_copies, 5)
            self.assertTrue(same(server.spare, server._net(paths[0])))
        self.assertIsNone(server.own_stream())                               # (no GPU here: the default stream)

    def test_networks_answered_on_their_own_streams(self):
        """A round asking the playing policy and one saved policy more than there are slots: the
        playing policy and one saved one a slot are answered on their own streams, the last left for
        the one-after-another way; each answer is what its network gives (value, the move's
        log-chance, a legal move), in every batch size (a slot's buckets share one memory pool).
        Asked again, no weights are copied; new weights for one empty its slot."""
        import os
        import tempfile
        import torch
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        if os.environ.get("CRSTREAMS") == "0":
            # (until each network's graphs had their own capture stream this test failed about half
            # its runs: the side-by-side answers were wrong, 2026-12-04)
            self.skipTest("networks side by side are off (CRSTREAMS=0)")
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet
        vocab = Vocab(CARDS)
        enc = Encoder(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))                 # noqa: E731
        server = PolicyServer(lambda: [], make, device="cuda")
        torch.manual_seed(3)
        server.set_net("play", make().state_dict())
        n = len(server.slots)
        self.assertTrue(server.SLOTS <= n <= server.SLOTS_MAX)
        self.assertGreaterEqual(n, 8)                   # (never fewer than the 8 every start made before 2026-12-20)
        self.assertEqual(list(server.slots[0]["graphs"]), sorted(server.SLOT_BUCKETS))
        print(f"slots: {n}, {sum(server.slot_mb):.0f} MB ({', '.join(f'{x:.0f}' for x in server.slot_mb)})", flush=True)
        self.assertEqual(len(server.slot_mb), n)
        self.assertTrue(n == server.SLOTS or sum(server.slot_mb) <= server.SLOT_BUDGET_MB)
        b = FakeBattle()
        o, m = enc.observe(b, 0), enc.action_mask(b, 0)
        views = {k: np.repeat(np.asarray(v)[None, None], 64, axis=1) for k, v in o.items()}
        views["mask"] = np.repeat(np.asarray(m)[None, None], 64, axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            keys = []
            for i in range(n + 1):
                torch.manual_seed(30 + i)
                keys.append(str(Path(tmp) / f"snap{i}.pt"))
                torch.save({"net": make().state_dict()}, keys[-1])
            groups = {(k, False): [(0, 0, (views, 0, 0, 2 + j))] for j, k in enumerate(["play"] + keys)}
            with server.lock:
                done, rest = server._answer_streams(groups)
            self.assertEqual(len(done), n + 1)
            self.assertEqual(list(rest), [(keys[n], False)])
            ob = {k: torch.as_tensor(np.asarray(v)[None], device="cuda") for k, v in o.items()}
            mk = torch.as_tensor(np.asarray(m)[None], device="cuda")
            for (k, _), (a, lp, val) in done.items():
                net = server.nets["play"] if k == "play" else server._net(k)
                with torch.inference_mode():
                    logits, v = net(ob, mk)
                    logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
                for x, y in zip(a, lp):
                    self.assertTrue(bool(m[x]))
                    self.assertAlmostEqual(y, float(logp[x]), places=4)
                for y in val:
                    self.assertAlmostEqual(y, float(v.reshape(-1)[0]), places=4)
            copies = server.slot_copies
            self.assertEqual(copies, n)
            with server.lock:
                server._answer_streams({g: groups[g] for g in list(groups)[:n + 1]})
            self.assertEqual(server.slot_copies, copies)                    # (each still in its slot)
            # one slot's buckets one after another (every size it records, then 8 again: one memory pool
            # between them): each answer still its network's
            for rows in (5, 12, 30, 5):
                with server.lock:
                    done, _ = server._answer_streams({(keys[0], False): [(0, 0, (views, 0, 0, rows))]})
                a, lp, val = done[(keys[0], False)]
                with torch.inference_mode():
                    logits, v = server._net(keys[0])(ob, mk)
                    logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
                self.assertEqual(len(a), rows)
                for x, y in zip(a, lp):
                    self.assertTrue(bool(m[x]))
                    self.assertAlmostEqual(y, float(logp[x]), places=4)
                for y in val:
                    self.assertAlmostEqual(y, float(v.reshape(-1)[0]), places=4)
            # more rows than a slot's largest size: left for the one-after-another way (the spare network,
            # all sizes), and its answer there still its network's
            big = server.SLOT_BUCKETS[-1] + 8
            with server.lock:
                done, rest = server._answer_streams({(keys[0], False): [(0, 0, (views, 0, 0, big))]})
            self.assertEqual(list(rest), [(keys[0], False)])
            (a, lp, val), = server._answer(keys[0], False, [(views, 0, 0, big)])
            with torch.inference_mode():
                logits, v = server._net(keys[0])(ob, mk)
                logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
            self.assertEqual(len(a), big)
            for x, y in zip(a, lp):
                self.assertTrue(bool(m[x]))
                self.assertAlmostEqual(y, float(logp[x]), places=4)
            for y in val:
                self.assertAlmostEqual(y, float(v.reshape(-1)[0]), places=4)
            server.set_net(keys[0], make().state_dict())                     # new weights: copied again
            with server.lock:
                server._answer_streams({g: groups[g] for g in list(groups)[:n + 1]})
            self.assertEqual(server.slot_copies, copies + 1)
            # moves picked another way (an exam's split0.1, greedy): a saved policy's on its stream
            # too, the pick made from its logits as a plain pass's pick_moves makes it; the playing
            # policy's picked moves (the searches' forced picks) still go one after another
            from rl.model import pick_moves
            from rl.pick import pick_how
            for how in (pick_how("greedy"), pick_how("split0.1")):
                picked = {(keys[0], how): groups[(keys[0], False)], ("play", how): groups[("play", False)]}
                with server.lock:
                    done, rest = server._answer_streams(picked)
                self.assertEqual(list(done), [(keys[0], how)])
                self.assertEqual(list(rest), [("play", how)])
                a, lp, val = done[(keys[0], how)]
                with torch.inference_mode():
                    logits, v = server._net(keys[0])(ob, mk)
                    torch.manual_seed(0)
                    want = pick_moves(logits, mk, how)
                for x, y in zip(a, lp):
                    self.assertTrue(bool(m[x]))
                    if how is True:
                        self.assertEqual(x, int(want[0][0]))
                    logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
                    self.assertAlmostEqual(y, float(logp[x]), places=4)
                for y in val:
                    self.assertAlmostEqual(y, float(v.reshape(-1)[0]), places=4)
            # one saved policy asked with three picks in one round (the frozen AI: sampled in training,
            # split0.1 and greedy in exams) beside two others: one replay, one slot for it - all three
            # saved policies on their streams, nothing left over - each pick its own rows and kind
            split, greedy = pick_how("split0.1"), pick_how("greedy")
            rows = {(keys[0], False): 2, (keys[0], split): 3, (keys[0], greedy): 1, (keys[1], False): 2, (keys[2], split): 1}
            mixed = {g: [(0, 0, (views, 0, 0, r))] for g, r in rows.items()}
            merged, slot_n, streams_b = server.timing["n_merged"], server.timing["n_slot"], server.timing["b_streams"]
            with server.lock:
                done, rest = server._answer_streams(mixed)
            self.assertEqual(rest, {})
            self.assertEqual(set(done), set(rows))
            self.assertEqual(server.timing["n_merged"], merged + 1)
            self.assertEqual(server.timing["n_slot"] - slot_n, 3)
            self.assertEqual(server.timing["b_streams"] - streams_b, 3)
            for (k, how), (a, lp, val) in done.items():
                self.assertEqual(len(a), rows[(k, how)])
                with torch.inference_mode():
                    logits, v = server._net(k)(ob, mk)
                logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
                for x, y in zip(a, lp):
                    self.assertTrue(bool(m[x]))
                    self.assertAlmostEqual(y, float(logp[x]), places=4)
                    if how is greedy:
                        self.assertEqual(x, int(logp.argmax()))
                for y in val:
                    self.assertAlmostEqual(y, float(v.reshape(-1)[0]), places=4)

    def test_server_answers_one_network_at_a_time(self):
        """The one-after-another way (_answer: CRSTREAMS=0, and what side by side leaves over): every
        answer - the playing policy's and
        each saved one's, sampled or greedy, mixed sizes, saved policies taking turns in the spare - is
        what a plain pass of that network gives: the move's log-chance, the value, a legal move."""
        import os
        import tempfile
        import torch
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet
        vocab = Vocab(CARDS)
        enc = Encoder(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))                 # noqa: E731
        self.assertFalse(PolicyServer(lambda: [], make, device="cpu").streams_on)     # (no graphs on the CPU)
        if not torch.cuda.is_available():
            self.skipTest("the answers need a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        server = PolicyServer(lambda: [], make, device="cuda")
        torch.manual_seed(5)
        server.set_net("play", make().state_dict())
        if os.environ.get("CRSTREAMS") == "0":
            self.assertEqual(server.slots, [])
        rng = np.random.default_rng(0)
        obs = []
        for i in range(12):                                          # (different positions)
            b = FakeBattle(elixir=float(i % 11))
            obs.append((enc.observe(b, 0), enc.action_mask(b, 0)))
        views = {k: np.stack([np.stack([o[k] for o, _ in obs])] * 2) for k in obs[0][0]}
        views["mask"] = np.stack([np.stack([m for _, m in obs])] * 2)
        ob = {k: torch.as_tensor(np.stack([o[k] for o, _ in obs]), device="cuda") for k in obs[0][0]}
        mk = torch.as_tensor(np.stack([m for _, m in obs]), device="cuda")
        with tempfile.TemporaryDirectory() as tmp:
            keys = []
            for i in range(3):
                torch.manual_seed(50 + i)
                keys.append(str(Path(tmp) / f"snap{i}.pt"))
                torch.save({"net": make().state_dict()}, keys[-1])
            for r in range(24):
                key = (["play"] + keys)[r % 4]
                greedy = bool(r % 3 == 2)
                n = int(rng.integers(1, 13))
                (a, lp, val), = server._answer(key, greedy, [(views, r % 2, 0, n)])
                net = server.nets["play"] if key == "play" else server._net(key)
                with torch.inference_mode():
                    logits, v = net({k: x[:n] for k, x in ob.items()}, mk[:n])
                    logp = torch.log_softmax(logits.float().masked_fill(~mk[:n], -1e9), -1)
                for j in range(n):
                    self.assertTrue(bool(obs[j][1][a[j]]))
                    self.assertAlmostEqual(val[j], float(v.reshape(-1)[j]), places=4)
                    if greedy:
                        self.assertEqual(a[j], int(logp[j].argmax()))
                    else:
                        self.assertAlmostEqual(lp[j], float(logp[j, a[j]]), places=4)

    def test_graph_batch_of_different_positions(self):
        """A recorded graph's batch (all inputs in one block, one copy): each row's answer is its own
        position's, rows differing (elixir, hand), padded up to the batch size."""
        import torch
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES empty)")
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet
        vocab, enc = Vocab(CARDS), Encoder(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))                 # noqa: E731
        server = PolicyServer(lambda: [], make, device="cuda")
        torch.manual_seed(5)
        server.set_net("play", make().state_dict())
        bs = [FakeBattle(elixir=e, hand=h) for e, h in ((2.0, ("Knight", "Fireball", "Archer", "Cannon")),
                                                       (6.0, ("Cannon", "Knight", "Fireball", "Archer")),
                                                       (9.0, ("Archer", "Cannon", "Knight", "Fireball")))]
        bs[2].units = bs[2].units[:-1]                                  # (one without the Minion)
        obs = [enc.observe(b, 0) for b in bs]
        masks = [enc.action_mask(b, 0) for b in bs]
        views = {k: np.stack([np.asarray(o[k]) for o in obs])[None] for k in obs[0]}
        views["mask"] = np.stack([np.asarray(m) for m in masks])[None]
        with server.lock:
            a, lp, val = server._answer_graph("play", [(views, 0, 0, 3)], 3)
        net = server.nets["play"]
        for i in range(3):
            ob = {k: torch.as_tensor(np.asarray(v)[None], device="cuda") for k, v in obs[i].items()}
            mk = torch.as_tensor(np.asarray(masks[i])[None], device="cuda")
            with torch.inference_mode():
                logits, v = net(ob, mk)
                logp = torch.log_softmax(logits.masked_fill(~mk, -1e9), -1)[0]
            self.assertTrue(bool(masks[i][a[i]]))
            self.assertAlmostEqual(lp[i], float(logp[a[i]]), places=4)
            self.assertAlmostEqual(val[i], float(v.reshape(-1)[0]), places=4)
        self.assertNotAlmostEqual(val[0], val[2], places=6)            # (the rows really differ)

    def test_pieces_keep_row_order(self):
        """_pieces cuts a group's parts into pieces of at most the largest graph's rows, splitting a
        part where it has to, every row once and in order."""
        from rl.infer import _pieces
        parts = [("a", 0, 0, 30), ("b", 1, 2, 50), ("c", 0, 5, 1), ("d", 2, 0, 70)]
        pieces = _pieces(parts, 64)
        self.assertTrue(all(sum(p[3] for p in pc) <= 64 for pc in pieces))
        self.assertEqual([sum(p[3] for p in pc) for pc in pieces], [64, 64, 23])
        rows = [(v, s, i + j) for pc in pieces for v, s, i, n in pc for j in range(n)]
        self.assertEqual(rows, [(v, s, i + j) for v, s, i, n in parts for j in range(n)])
        self.assertEqual(_pieces(parts[:1], 64), [parts[:1]])

    def test_graph_forced_picks_match_plain(self):
        """Since 2026-12-11 every pick goes through the recorded graphs, in pieces of the largest
        when a group has more rows (the searches' forced picks went the plain way before, ~50 ms
        each): the moves are the very ones a plain pass of the network picks - greedy, a search's
        i-th best tile of a card, the best of a kind of move, a shared move draw - and the
        log-chances and values the same, for 1 to 150 rows."""
        import torch
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet, pick_moves
        from rl.search import MOVE_GROUPS
        vocab, enc = Vocab(CARDS), Encoder(CARDS)
        make = lambda: ClashNet(len(vocab.units), len(vocab.cards))                 # noqa: E731
        server = PolicyServer(lambda: [], make, device="cuda")
        torch.manual_seed(7)
        server.set_net("play", make().state_dict())
        self.assertIn("play", server.graphs)
        hands = (("Knight", "Fireball", "Archer", "Cannon"), ("Cannon", "Knight", "Fireball", "Archer"),
                 ("Archer", "Cannon", "Knight", "Fireball"), ("Fireball", "Archer", "Cannon", "Knight"))
        obs = []
        for i in range(150):                                         # (different positions)
            b = FakeBattle(elixir=float(i % 11), hand=hands[i % 4])
            if i % 3 == 0:
                b.units = b.units[:-1]
            obs.append((enc.observe(b, 0), enc.action_mask(b, 0)))
        views = {k: np.stack([np.asarray(o[k]) for o, _ in obs])[None] for k in obs[0][0]}
        views["mask"] = np.stack([np.asarray(m) for _, m in obs])[None]
        views["draw"] = (np.arange(150, dtype=np.int64) * 7 % 1024)[None]   # (every row a shared draw)
        ob = {k: torch.as_tensor(views[k][0], device="cuda") for k in obs[0][0]}
        mk = torch.as_tensor(views["mask"][0], device="cuda")
        with torch.inference_mode():
            logits, v = server.nets["play"](ob, mk)
        hows = [True, ("rank", 0, 0), ("rank", 1, 2), ("rank", 3, 5), False] + [("top", lo, hi) for _, lo, hi in MOVE_GROUPS[:4]]
        before = dict(server.timing)
        for how in hows:
            for n in (1, 9, 64, 65, 150):
                for start in (0, 150 - n):
                    (a, lp, val), = server._answer("play", how, [(views, 0, start, n)])
                    rows = slice(start, start + n)
                    with torch.inference_mode():
                        dr = torch.as_tensor(views["draw"][0, rows], device="cuda")
                        ea, elp = pick_moves(logits[rows], mk[rows], how, draw=dr if how is False else None)
                    self.assertEqual(a, ea.tolist(), f"{how} {n} rows from {start}")
                    np.testing.assert_allclose(lp, elp.tolist(), atol=2e-4, err_msg=f"{how} {n}")
                    np.testing.assert_allclose(val, v.reshape(-1)[rows].tolist(), atol=2e-4, err_msg=f"{how} {n}")
        # (all through the graphs: none the plain way; 65 and 150 rows in pieces)
        self.assertEqual(server.timing["n_plain"], before["n_plain"])
        self.assertGreater(server.timing["n_picked"], before["n_picked"])
        self.assertEqual(server.timing["n_pieces"] - before["n_pieces"], len(hows) * 2 * (1 + 2))
        # several parts in one group, split across pieces: each part gets its own rows back
        parts = [(views, 0, 0, 40), (views, 0, 40, 50), (views, 0, 90, 60)]
        res = server._answer("play", ("rank", 0, 1), parts)
        with torch.inference_mode():
            ea, _ = pick_moves(logits, mk, ("rank", 0, 1))
        self.assertEqual([x for r in res for x in r[0]], ea.tolist())
        self.assertEqual([len(r[0]) for r in res], [40, 50, 60])

    def test_trainer_exit_recorded(self):
        """The restart tool writes every trainer exit to a log: its code, what that means, how long
        it ran (2026-12-13: a stop at 12:57 left no trace once its tab was cleared)."""
        import importlib.util, subprocess, tempfile
        spec = importlib.util.spec_from_file_location("rs_exit", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "exits.log"
            code = subprocess.run([sys.executable, "-c", "raise SystemExit(1)"]).returncode
            rs.record_exit(code, 3.0, log)
            rs.record_exit(3221225786, 9.0, log)
            lines = log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("exit 1 (a Python error", lines[0])
        self.assertIn("Ctrl-C", lines[1])

    def test_restart_needs_a_console(self):
        """The restart tool refuses to run without a console window, before it stops or starts anything
        (2026-12-19: restarts queued from a background shell started trainers that ignored the stop
        tool's Ctrl-C); --dry-run still works anywhere."""
        import importlib.util, tempfile, types
        spec = importlib.util.spec_from_file_location("rs_console", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        touched = []
        rs.gather_old_logs = lambda *a, **k: None
        rs.has_console = lambda: False
        rs.subprocess = types.SimpleNamespace(run=lambda *a, **k: touched.append(a), Popen=lambda *a, **k: touched.append(a))
        rs.trainer_cmd = lambda: touched.append("trainer_cmd")
        with tempfile.TemporaryDirectory() as d:
            rs.ROOT = Path(d)           # (not the real folder: a paused training's hold file there comes first)
            cf = Path(d) / "cmd.txt"
            cf.write_text("python -I examples/train_selfplay.py --name nothing", encoding="utf-8")
            old = sys.argv
            try:
                sys.argv = ["restart_at_snapshot.py", "--cmd-file", str(cf), "--now"]
                with self.assertRaises(SystemExit) as e:
                    rs.main()
            finally:
                sys.argv = old
        self.assertIn("no console window", str(e.exception))
        self.assertEqual(touched, [])

    def test_new_start_crash_not_undone(self):
        """A new trainer that crashes soon after it started is NOT rolled back (user 2026-12-19: fix the
        crash and restart with the fix): the restart tool gets its exit code back, says training is
        STOPPED, and never puts the old files back or starts the old command; only a failed --check
        (the new code never ran) still does."""
        import contextlib, importlib.util, io
        spec = importlib.util.spec_from_file_location("rs_crash", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        rs.record_exit = lambda *a, **k: None               # (not into the real exit log)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rs.run_trainer([sys.executable, "-c", "raise SystemExit(7)"])
        self.assertEqual(code, 7)                           # (not None: None is what rolls back)
        self.assertIn("training is STOPPED with the new files in place", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(rs.run_trainer([sys.executable, "-c", "pass"]), 0)
        self.assertIsNone(rs.run_trainer(["no_such_program_1219"]))   # (never ran: as a failed check)
        src = (ROOT / "tools" / "restart_at_snapshot.py").read_text(encoding="utf-8")
        self.assertNotIn("FALL_BACK_S", src)

    def test_failed_check_never_falls_back(self):
        """A failed --check leaves training STOPPED with the new files in place (user 2026-12-20: fix it and
        restart with the new code, never resume on the old): the restart tool stops the trainer, copies the
        files in, the check fails, and it starts nothing - no old command, no files put back - and says
        so; watch/restart_checks.py puts nothing back either."""
        import contextlib, importlib.util, io, tempfile, types
        spec = importlib.util.spec_from_file_location("rs_nofall", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        started, checked = [], []
        rs.gather_old_logs = lambda *a, **k: None
        rs.has_console = lambda: True
        rs.trainer_running = lambda: False
        rs.last_update = lambda run: 30000
        rs.exam_running = lambda run: False
        rs.subprocess = types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(returncode=0))
        rs.run_check = lambda c: checked.append(c) or False
        rs.run_trainer = lambda cmd: started.append(cmd) or 0
        rs.trainer_cmd = lambda: ["python", "old_trainer.py"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "new").mkdir()
            (d / "new" / "x.txt").write_text("new", encoding="utf-8")
            cf = d / "cmd.txt"
            cf.write_text("python -I examples/train_selfplay.py --name nothing", encoding="utf-8")
            rs.ROOT = d / "root"
            (rs.ROOT / "tools").mkdir(parents=True)
            (rs.ROOT / "x.txt").write_text("old", encoding="utf-8")
            old, out = sys.argv, io.StringIO()
            try:
                sys.argv = ["restart_at_snapshot.py", "--run", str(d / "run"), "--cmd-file", str(cf), "--now",
                            "--check", "fake", "--copy-from", str(d / "new"), "--files", "x.txt"]
                with contextlib.redirect_stdout(out):
                    code = rs.main()
            finally:
                sys.argv = old
            self.assertEqual(code, 1)
            self.assertEqual(checked, ["fake"])
            self.assertEqual(started, [])                                   # (neither the new nor the old command)
            self.assertEqual((rs.ROOT / "x.txt").read_text(encoding="utf-8"), "new")   # (left in place)
            self.assertIn("training is STOPPED with the new files in place", out.getvalue())
        tool = (ROOT / "tools" / "restart_at_snapshot.py").read_text(encoding="utf-8")
        self.assertNotIn("FALLING BACK", tool)
        checks = (ROOT / "watch" / "restart_checks.py").read_text(encoding="utf-8")
        self.assertNotIn("put_back()", checks)

    def test_a_running_training_is_stopped_for_tested_code_only(self):
        """2026-12-28: training was stopped for code of which only some tests had run; another one failed, and it stood still. While
        it runs, the restart tool takes new files only when a rehearsal passed every test on exactly them, or its --check will test them
        (the checks no longer run beside training, user the same day)."""
        import contextlib, importlib.util, io, tempfile
        from unittest import mock
        spec = importlib.util.spec_from_file_location("rs_unreh", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        rs.has_console, rs.last_update, rs.exam_running = (lambda: True), (lambda run: 5), (lambda run: False)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "x.txt").write_text("new", encoding="utf-8")
            cf = d / "cmd.txt"
            cf.write_text("python -I examples/train_selfplay.py --name nothing", encoding="utf-8")

            def go(running, why, *extra):
                rs.trainer_running, rs.unrehearsed = (lambda: running), (lambda src, files: why)
                old, sys.argv = sys.argv, ["x", "--run", str(d / "run"), "--cmd-file", str(cf), "--now", "--dry-run",
                                           "--copy-from", str(d), "--files", "x.txt", *extra]
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        return rs.main()
                except SystemExit as e:
                    return str(e)
                finally:
                    sys.argv = old
            self.assertIn("not rehearsed (code differs)", go(True, "code differs"))
            self.assertEqual([go(True, ""), go(False, "code differs"), go(True, "code differs", "--unrehearsed"),
                              go(True, "code differs", "--check", "x")], [0, 0, 0, 0])
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        with mock.patch.dict(sys.modules):                      # (what it asks the rehearsal's stamp)
            import types
            for stamp, why, want in ((None, "old", "old"), ({"passed": ["inputs"]}, "", "the rehearsal didn't run the test suite"),
                                     ({"passed": ["suite"]}, "", "")):
                asked = []
                sys.modules["code_stamp"] = types.SimpleNamespace(usable=lambda root, over: asked.append(over) or (stamp, why))     # noqa: B023
                self.assertEqual(rs.unrehearsed(Path("new"), ["rl/a.py"]), want)
                self.assertEqual(asked, [{"rl/a.py": Path("new/rl/a.py")}])
            sys.modules["code_stamp"] = types.SimpleNamespace()
            self.assertIn("AttributeError", rs.unrehearsed(Path("new"), ["rl/a.py"]))

    def test_trainer_help_prints(self):
        """--help lists every option: a bare % in an option's help text broke it (2026-12-14, found when
        checking --batch-on-host; argparse reads % as a format code - write %%)."""
        import os
        import subprocess
        r = subprocess.run([sys.executable, "-I", str(ROOT / "examples" / "train_selfplay.py"), "--help"],
                           capture_output=True, text=True, timeout=300, cwd=str(ROOT),
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("--batch-on-host", r.stdout)

    def test_snapshot_spacing_read(self):
        """The next exam's time follows the trainer's own --snapshot-every (2026-12-14: 25 with twice the
        battles per update), never an assumed 50: the trainer saves its settings at each start, the
        restart tool and the viewer read the spacing from there."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        from restart_at_snapshot import snapshot_every
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            self.assertEqual(snapshot_every(run), 50)                    # (a start from before: 50)
            (run / "settings_now.json").write_text(json.dumps({"snapshot_every": 25}), encoding="utf-8")
            self.assertEqual(snapshot_every(run), 25)
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertIn('"settings_now.json"', src)
        tool = (ROOT / "tools" / "restart_at_snapshot.py").read_text(encoding="utf-8")
        self.assertNotIn("it // 50", tool)
        # (2026-12-18: "check failed" had no clock time, so the watcher waiting for
        # "(AM|PM) check (passed|failed)" never saw two failed restarts)
        import re as _re
        for line in [x for x in tool.splitlines() if _re.search(r"say\(.*check (passed|failed)", x)]:
            self.assertIn("strftime", line, line)
        html = (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8")
        self.assertIn("d.snapshot_every", html)
        self.assertIn('"snapshot_every"', (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8"))

    def test_speed_settings_draw_no_line(self):
        """Settings that only change speed (where the batch waits, the CPU answering saved opponents,
        battles per worker...) draw no line on the graphs: lines are for what the AI sees, does or
        learns (2026-12-14: "--saved-on-cpu 2 -> 0" drew one and the user asked why)."""
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        speed_only = {"batch_on_host", "saved_on_cpu", "envs_per_worker", "max_engines", "free_gpu_cache",
                      "graph_learn", "exam_workers", "device"}
        self.assertFalse(speed_only - viewer.RunStats._NOT_TRAINING, "add them to tools/viewer.py _NOT_TRAINING")

    def test_measuring_settings_draw_no_line(self):
        """Settings that only save or measure something beside training draw no line on the graphs either
        (2026-12-17: "--dump-rows 10 -> 120" drew one and the user asked why). Every trainer option whose help
        says "measuring only" must be on the viewer's no-line list, so a new one can't be forgotten."""
        import re
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        found = set()
        for m in re.finditer(r'ap\.add_argument\("--([a-z0-9-]+)"(.*?)(?=\n    ap\.add_argument\(|\n    a = ap\.parse_args)', src, re.S):
            if "measuring only" in m.group(2).lower():
                found.add(m.group(1).replace("-", "_"))
        self.assertIn("dump_rows", found)                               # (the scan itself works)
        need = found | {"dump_rows", "dump_dir", "dump_max_gb", "measure_every"}
        self.assertFalse(need - viewer.RunStats._NOT_TRAINING, "add them to tools/viewer.py _NOT_TRAINING")

    def test_every_setting_has_its_line_decided(self):
        """Each trainer option is either on the viewer's no-line list or here, as one that changes what the AI sees, does or
        learns: a new one fails until that is decided (--allow-helpers, --dump-rows and --saved-on-cpu each drew a line
        nobody could read). And turning the entropy floor on draws its line (2026-12-25: it drew none)."""
        sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "examples")]
        import tempfile
        import json
        import train_selfplay
        import viewer
        V = viewer.RunStats
        learns = set("""ability_coef ability_floor ability_min agree agree_ramp agree_rows aux_damage aux_dealt aux_next aux_when aux_where
            big_card_cost bot_guard bot_mirror_min bot_mirror_prior both_sides calm_tile_cap calm_tile_coef canon
            card_floor_by_deck card_floor_min clip core decks epochs flip gamma half list_focus list_min list_min_battles
            list_prior matchup_prior matchup_source minibatch new_layer_taper opp_real pair_max_share pair_min_battles
            pair_min_share pair_prior pair_teach place_floor_coef place_floor_fade place_floor_until read_dir skip_forced
            snapshot_every snapshot_min snapshot_prior stage_start_roll_back still_boost sym sym_ramp target_kl teach
            teach_beta teach_choice_low teach_choice_mode teach_choice_own teach_choice_search teach_choice_weight teach_keep
            teach_margin teach_pair_z teach_tile_fall teach_z teach_zmax tower_damage vf weights workers""".split())
        decided = V._NOT_TRAINING | V._OWN_LINES | set(V._LABELS) | set(V._PART_OF) | set(V._ADDED_ON)
        options = {x.dest for x in train_selfplay.make_parser()._actions} - {"help"}
        self.assertEqual(options - decided - learns, set(), "a line for it when it changes (learns, above) or none (viewer.py _NOT_TRAINING)?")
        self.assertFalse(learns & V._NOT_TRAINING)
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "log.jsonl"
            rows = [{"start": 0, "settings": {"allow_helpers": "", "ent": 0.0, "ent_floor": 0.4}}, {"it": 0, "steps": 9, "sps": 9, "ent_floor": None},
                    {"start": 1, "settings": {"allow_helpers": "ent", "ent": 0.01, "ent_floor": 0.55}}, {"it": 1, "steps": 9, "sps": 9, "ent_floor": 0.55}]
            log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            stats = V(Path(td))
            self.assertEqual([(e["it"], e["what"]) for e in stats.snapshot()["events"]], [(1, "Choice entropy floor turned on (0.55)")])

    def test_saved_snapshot_is_next_result(self):
        """A snapshot saved but not examined yet (the exam program looks every 30 s) is the next result:
        the page counted to the snapshot after it and read 11:43 PM for an 11:15 result (user 2026-12-14).
        The viewer sends the newest snapshot on both answers; the page checks it before counting on."""
        import tempfile
        import types
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            s = types.SimpleNamespace(folder=run)
            self.assertEqual(viewer.RunStats.newest_snap(s), 0)
            for n in ("snap_028650.pt", "snap_028675.pt", "snap_028675.pt.tmp", "rollback_snap_029000.pt"):
                (run / n).write_bytes(b"")
            self.assertEqual(viewer.RunStats.newest_snap(s), 28675)
        src = (ROOT / "tools" / "viewer.py").read_text(encoding="utf-8")
        self.assertEqual(src.count('"newest_snap": '), 2)               # (full answer and unchanged answer)
        html = (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8")
        self.assertIn("newest_snap: r.newest_snap", html)
        self.assertLess(html.index("d.newest_snap > examined"), html.index("snapAt = d.now + "))

    def test_old_logs_gathered(self):
        """Logs a trainer or restart tool from before 2026-12-17 still writes in runs/ or runs/logs/ are
        moved into watch/logs/ (runs/ holds only runs and kept snapshots): lines added to the end, a newer
        crash report replacing the old one."""
        import importlib.util, os, tempfile
        spec = importlib.util.spec_from_file_location("rs_logs", ROOT / "tools" / "restart_at_snapshot.py")
        rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)
        self.assertEqual(rs.CHECK_LOG.parent, ROOT / "watch" / "logs")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / "watch" / "logs").mkdir(parents=True); (root / "runs" / "logs").mkdir(parents=True)
            (root / "watch" / "logs" / "trainer_exits.log").write_text("a\n", encoding="utf-8")
            (root / "runs" / "trainer_exits.log").write_text("b\n", encoding="utf-8")
            (root / "runs" / "logs" / "trainer_exits.log").write_text("c\n", encoding="utf-8")
            (root / "watch" / "logs" / "last_crash.txt").write_text("old", encoding="utf-8")
            os.utime(root / "watch" / "logs" / "last_crash.txt", (1, 1))
            (root / "runs" / "logs" / "last_crash.txt").write_text("new", encoding="utf-8")
            self.assertEqual(sorted(set(rs.gather_old_logs(root))), ["last_crash.txt", "trainer_exits.log"])
            self.assertEqual((root / "watch" / "logs" / "trainer_exits.log").read_text(encoding="utf-8"), "a\nb\nc\n")
            self.assertEqual((root / "watch" / "logs" / "last_crash.txt").read_text(encoding="utf-8"), "new")
            self.assertFalse((root / "runs" / "trainer_exits.log").exists())
            self.assertFalse((root / "runs" / "logs" / "trainer_exits.log").exists())
            self.assertFalse((root / "runs" / "logs" / "last_crash.txt").exists())
        # (the trainer writes its crash report there too)
        self.assertIn('"watch" / "logs" / "last_crash.txt"', (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8"))
        # (user 2026-12-17: runs/ is for the runs and the kept snapshots only - no tool's own output lands there)
        for tool, where in (("search_test.py", "experiments"), ("hindsight_study.py", "experiments"), ("mistake_study.py", "experiments")):
            self.assertIn(f'OUT = ROOT / "{where}" / ', (ROOT / "tools" / tool).read_text(encoding="utf-8"))

    def test_mirror_loss_bounded(self):
        """A mirrored move the AI found very unlikely whose chance then grows many times over: its
        loss stays finite and bounded (3 x |advantage| when it went badly), its gradient finite, and
        with good-moves-only a bad one teaches nothing (on 2026-12-13 this loss reached 7e23, then inf)."""
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay as ts
        ts.torch = torch                                   # (main() imports it)
        logp = torch.tensor([-2.0, -2.0, -2.0], requires_grad=True)
        old = torch.tensor([-200.0, -60.0, -60.0])
        ad = torch.tensor([-1.0, -0.5, 0.7])
        for good in (False, True):
            pg = ts.mirror_pg(logp, old, ad, 0.2, 1.0, good)
            self.assertTrue(bool(torch.isfinite(pg).all()))
            self.assertTrue(bool((pg[:2] <= 1.2 * ad[:2].abs() + 1e-6).all()))   # (the cap good ones have)
            self.assertAlmostEqual(float(pg[2]), -1.2 * 0.7, places=5)      # (a good one: PPO's clip)
            if good:
                self.assertEqual(float(pg[:2].abs().sum()), 0.0)
            g, = torch.autograd.grad(pg.sum(), logp)
            self.assertTrue(bool(torch.isfinite(g).all()))
        # --mirror-bad: a bad one counts that share of its (capped) loss; good ones unchanged
        full = ts.mirror_pg(logp, old, ad, 0.2)
        half = ts.mirror_pg(logp, old, ad, 0.2, bad=0.5)
        self.assertTrue(torch.allclose(half[:2], full[:2] * 0.5))
        self.assertAlmostEqual(float(half[2]), float(full[2]), places=6)
        # the push each side gets, measured: a good one and a bad one of the same size push the same
        up, down = ts.mirror_push(torch.tensor([-1.0, -1.0]), torch.tensor([-1.05, -1.05]),
                                  torch.tensor([0.5, -0.5]), 0.2)
        self.assertAlmostEqual(float(up), float(down), places=6)
        self.assertGreater(float(up), 0.0)
        # (real rows keep plain PPO)
        self.assertAlmostEqual(float(ts.ppo_pg(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([2.0]), 0.2)[0]), -2.0)

    def test_mirror_training_step(self):
        """--mirror: the update also learns each decision mirrored left-right (rl/mirror.py) as extra
        rows in the minibatches; its numbers per deck stay on the real decisions; the mirrored rows are
        logged (how many, their weight in (0, 1]); and --mirror 0 is the update as it was."""
        import types
        import torch
        from rl.engine import MIRROR
        from rl.env import Vocab
        from rl.mirror import corner_table
        from rl.model import ClashNet
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
        acts = np.flatnonzero(mask)
        acts = np.concatenate([acts[:3], acts[acts >= train_selfplay.PLAY_BASE][::97][:5]]) \
            if hasattr(train_selfplay, "PLAY_BASE") else acts[:8]

        def seg(decks, rs):
            n = len(decks)
            return {"obs": {k: np.stack([obs[k]] * n) for k in obs}, "act": np.resize(acts, n),
                    "logp": np.full(n, -3.0, np.float32), "val": np.zeros(n, np.float32),
                    "rew": rs.normal(size=n).astype(np.float32), "done": np.zeros(n, bool),
                    "mask": np.stack([np.packbits(mask)] * n),
                    "last_val": 0.0, "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": decks}

        def run(mirror, on="all", rest=0.0, weight=1.0, good=False, ratio=False, host=0):
            torch.manual_seed(0)
            np.random.seed(0)
            net = ClashNet(len(vocab.units), len(vocab.cards))
            a = types.SimpleNamespace(epochs=2, minibatch=6, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0,
                                      card_floor=0.0, save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0,
                                      xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, gamma=0.996,
                                      lam=0.98, target_kl=None, mirror=mirror, mirror_on=on, mirror_rest=rest,
                                      mirror_weight=weight, mirror_good=good, mirror_ratio=ratio,
                                      batch_on_host=host)
            if mirror:
                a._mirror_corner, a._mirror_id = corner_table(vocab, CARDS), vocab.card_id.get(MIRROR, 0)
            rs = np.random.default_rng(3)
            segs = [seg(["Hog"] * 5 + ["Golem"] * 3, rs), seg(["Golem"] * 4, rs)]
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            _, n, by_deck = train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
            return net, a, n, by_deck
        plain, a0, n0, d0 = run(0.0)
        again, _, _, _ = run(0.0)
        for (k, x), (_, y) in zip(plain.state_dict().items(), again.state_dict().items()):
            self.assertTrue(torch.equal(x, y), k)                              # (0: the update as it was, exactly)
        self.assertNotIn("mirror_rows", a0._times)
        mir, a1, n1, d1 = run(1.0)
        # (--batch-on-host: the observations kept in normal memory, each minibatch copied over -
        # the same update exactly, with and without mirrored rows; 2026-12-14)
        for m_, want in ((0.0, plain), (1.0, mir)):
            got = run(m_, host=2)[0]
            for (k, x), (_, y) in zip(want.state_dict().items(), got.state_dict().items()):
                self.assertTrue(torch.equal(x, y), (m_, k))
        # (one read-ahead thread for the whole run - 2026-12-18: a new pool each pass left ~9 torch worker
        # threads behind every time, ~15 threads an update, 1,900 after three hours of training)
        import concurrent.futures as _cf
        import threading
        made, real_pool = [], _cf.ThreadPoolExecutor

        class Counted(real_pool):
            def __init__(self, *a_, **k_):
                made.append(1)
                super().__init__(*a_, **k_)
        _cf.ThreadPoolExecutor = Counted
        try:
            for _ in range(3):
                run(0.0, host=2)
        finally:
            _cf.ThreadPoolExecutor = real_pool
        self.assertEqual(made, [], "the learning step made a new thread pool")
        self.assertEqual(len([th for th in threading.enumerate() if th.name.startswith("read-ahead")]), 1)
        self.assertIs(train_selfplay.ahead_pool(), train_selfplay.ahead_pool())
        self.assertEqual(n1, n0)                                               # (decisions: the real ones)
        self.assertEqual((d1["Hog"]["n"], d1["Golem"]["n"]), (5, 7))           # (per deck: the real ones)
        self.assertEqual(a1._times["mirror_rows"] + a1._times["mirror_dropped"], 12)
        self.assertGreater(a1._times["mirror_rows"], 0)
        self.assertTrue(0.0 < a1._times["mirror_w"] <= 1.0)
        moved = any(not torch.equal(x, y) for x, y in zip(plain.state_dict().values(), mir.state_dict().values()))
        self.assertTrue(moved, "the mirrored rows taught something")
        # --mirror-on plays: only the card plays on a tile and ability presses are mirrored; --mirror-rest
        # a share of the rest (waits, save-ups)
        from rl.env import ABILITY
        all_acts = list(np.resize(acts, 8)) + list(np.resize(acts, 4))
        key = sum(int(x >= train_selfplay.PLAY_BASE or x == ABILITY) for x in all_acts)
        _, a2, _, _ = run(1.0, "plays")
        self.assertEqual(a2._times["mirror_rows"] + a2._times["mirror_dropped"], key)
        _, a3, _, _ = run(1.0, "plays", rest=1.0)
        self.assertEqual(a3._times["mirror_rows"] + a3._times["mirror_dropped"], 12)
        # (measured only: the mirrored plays judged against the mirrored situation's own win estimate)
        self.assertIn("mirror_adv2", a3._times)
        self.assertTrue(0.0 <= a3._times["mirror_adv2_good"] <= 1.0)
        # --mirror-weight: how much a mirrored lesson counts (user 2026-12-13: full by default)
        light, _, _, _ = run(1.0, weight=0.25)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(mir.state_dict().values(), light.state_dict().values())))
        # --mirror-good: only the mirrored moves that went well teach; the split is logged
        self.assertTrue(0.0 <= a1._times["mirror_good_share"] <= 1.0)
        good, a4, _, _ = run(1.0, good=True)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(mir.state_dict().values(), good.state_dict().values())))
        self.assertEqual(a4._times["mirror_rows"], a1._times["mirror_rows"])
        # --mirror-ratio: each mirrored lesson also weighted by how likely the mirrored move is
        rat, a5, _, _ = run(1.0, ratio=True)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(mir.state_dict().values(), rat.state_dict().values())))
        self.assertEqual(a5._times["mirror_rows"], a1._times["mirror_rows"])

    def test_learning_by_deck(self):
        """An update also reports its learning numbers per deck (each decision tagged with its
        battle's deck, a segment may hold two); each deck's numbers average its own decisions."""
        import types
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        enc, b, vocab = Encoder(CARDS), FakeBattle(elixir=10.0), Vocab(CARDS)
        obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        acts = np.flatnonzero(mask)[:6]

        def seg(decks):
            n = len(decks)
            return {"obs": {k: np.stack([obs[k]] * n) for k in obs}, "act": np.resize(acts, n),
                    "logp": np.full(n, -3.0, np.float32), "val": np.zeros(n, np.float32),
                    "rew": np.zeros(n, np.float32), "done": np.zeros(n, bool), "mask": np.stack([np.packbits(mask)] * n),
                    "last_val": 0.0, "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": decks}
        segs = [seg(["Hog"] * 5 + ["Golem"] * 3), seg(["Golem"] * 4)]
        a = types.SimpleNamespace(epochs=2, minibatch=6, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0,
                                  card_floor=0.0, save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0,
                                  xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, gamma=0.996,
                                  lam=0.98, target_kl=None)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        _, n, by_deck = train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        self.assertEqual(n, 12)
        self.assertEqual(sorted(by_deck), ["Golem", "Hog"])
        self.assertEqual((by_deck["Hog"]["n"], by_deck["Golem"]["n"]), (5, 7))
        for d in by_deck.values():
            self.assertTrue(all(d[k] is not None and np.isfinite(d[k]) for k in ("ent_choice", "entropy", "vf", "pg", "kl0", "clip0")))
            self.assertGreaterEqual(d["clip0"], 0.0)
        # with a card floor: each deck's own cards under it (here a floor of 100%: every card judged is under)
        a.card_floor, a.card_names = 1.0, {i: c for c, i in vocab.card_id.items()}
        segs = [seg(["Hog"] * 24), seg(["Golem"] * 4)]
        _, _, by_deck = train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        hand = [vocab.cards[int(i)] for i in obs["hand"][:4] if int(i)]
        self.assertEqual(by_deck["Golem"]["cards_low"], 0)                  # (4 decisions: too few to judge)
        self.assertGreater(by_deck["Hog"]["cards_low"], 0)
        self.assertTrue(set(by_deck["Hog"]["cards_low_names"]) <= set(hand))
        # the win prediction is logged as the damage prediction is: its typical miss and the share of
        # the returns' spread it explains (none when every return is the same)
        self.assertIsNone(a._times.get("win_r2"))                         # (no rewards: every return 0)
        rs = np.random.default_rng(3)
        segs = [seg(["Hog"] * 10), seg(["Golem"] * 6)]
        for s in segs:
            s["rew"] = rs.normal(size=len(s["rew"])).astype(np.float32)
        train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        self.assertGreater(a._times["win_err"], 0.0)
        self.assertLessEqual(a._times["win_r2"], 1.0)
        self.assertTrue(np.isfinite(a._times["win_r2"]))
        # update size and policy steering as shares: how far each move's chance moved (first pass),
        # and the part of the push that moved it the right way (later passes), overall and by deck
        _, _, by_deck = train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        self.assertGreater(a._times["move_change"], 0.0)
        self.assertTrue(0.0 <= a._times["pg_right"] <= 1.0)
        for d in by_deck.values():
            self.assertGreaterEqual(d["move_change"], 0.0)
            self.assertTrue(0.0 <= d["pg_right"] <= 1.0)
        # gradient size (measured only): each minibatch's before the clip, and on measured updates
        # each part of the loss's own, whose shares of the push add up to 1
        self.assertGreater(a._times["grad0"], 0.0)
        self.assertGreaterEqual(a._times["grad0_max"], a._times["grad0"])
        self.assertTrue(0.0 <= a._times["grad0_clipped"] <= 1.0)
        a.measure_every, a._measure_n = 1, -1
        train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        gp = a._times["grad_parts"]
        self.assertTrue({"win", "value", "floors"} <= set(gp), gp)
        self.assertAlmostEqual(sum(v[1] for v in gp.values()), 1.0, places=3)
        self.assertTrue(all(v[0] >= 0.0 for v in gp.values()))
        a.epochs = 1                                                        # (one pass: nothing to judge)
        train_selfplay.ppo_update(net, opt, segs, a, N_ACTIONS)
        self.assertIsNone(a._times["pg_right"])

    def test_update_probes(self):
        """An update's measured-only numbers: the passes it made, the waits it took with and without
        something to use, how far the policy is from the one that played before any step and which
        earlier weights explain that (gap_probe), and the Layers numbers by kind of decision."""
        import types
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, masked_dist, to_torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        torch.manual_seed(0)
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        b, b0 = FakeBattle(elixir=10.0), FakeBattle(elixir=0.0)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        rows = [(enc.observe(b, 0), enc.action_mask(b, 0), a_) for a_ in (0, 4, IDLE_WAIT, play_action(0, 9, 9))] * 2 \
            + [(enc.observe(b0, 0), enc.action_mask(b0, 0), IDLE_WAIT)] * 4
        obs = {k: np.stack([o[k] for o, _, _ in rows]) for k in rows[0][0]}
        masks, acts = np.stack([m for _, m, _ in rows]), np.array([x for _, _, x in rows])
        n = len(rows)
        with torch.no_grad():
            t = to_torch([o for o, _, _ in rows])
            mk = torch.as_tensor(masks)
            logp0 = masked_dist(net(t, mk)[0], mk).log_prob(torch.as_tensor(acts)).numpy()
        seg = {"obs": obs, "act": acts, "logp": logp0.astype(np.float32), "val": np.zeros(n, np.float32),
               "rew": np.resize(np.array([1.0, -1.0, 0.5], np.float32), n), "done": np.zeros(n, bool),
               "mask": np.stack([np.packbits(m) for m in masks]), "last_val": 0.0,
               "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": ["Hog"] * n}
        a = types.SimpleNamespace(epochs=2, minibatch=6, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0,
                                  card_floor=0.0, save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0,
                                  xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, gamma=0.996,
                                  lam=0.98, target_kl=None)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        ids = [id(p) for p in net.parameters()]
        train_selfplay.ppo_update(net, opt, [seg], a, N_ACTIONS)
        t1 = a._times
        self.assertFalse(getattr(a, "_gap_off", False))
        self.assertEqual((t1["passes"], t1["stopped_early"]), (2.0, 0))
        can, idle = [0] * ABILITY, [0] * ABILITY
        can[0], can[4], can[IDLE_WAIT], idle[IDLE_WAIT] = 2, 2, 2, 4
        self.assertEqual((t1["wait_can"], t1["wait_idle"]), (can, idle))
        self.assertEqual((t1["dec_idle"], t1["dec_play"], t1["dec_save"], t1["dec_ability"]), (4, 2, 0, 0))
        # the recorded chances are this network's own: all explained by it, nothing to compare yet
        self.assertEqual((t1["gap_fresh"], t1["gap_old"], t1["gap_unexpl"], t1["gap_versions"]), (1.0, 0.0, 0.0, 0))
        self.assertAlmostEqual(t1["gap_start"], 0.0, places=4)
        self.assertNotIn("at_quiet", t1["gap_by"])                         # (no ask times in this batch)
        self.assertEqual([t1["gap_by"][k] for k in ("t_0_60", "t_60_120", "t_over")], [[0, n], [0, 0], [0, 0]])
        a._gap_n = 6                                                        # (past the first 6: every 2nd update)
        train_selfplay.ppo_update(net, opt, [seg], a, N_ACTIONS)            # (not probed)
        self.assertNotIn("gap_fresh", a._times)
        self.assertIn("wait_can", a._times)
        # what ran beside each decision (beside_update): by the workers' clock at the ask
        times, marks = (100.0, 110.0, 112.0), (102.0, 108.0)
        wall = np.array([99.0, 100.0, 101.9, 102.0, 107.0, 108.0, 109.9, 110.0, 111.0, 112.0, 150.0, 99.5])
        self.assertEqual(list(train_selfplay.beside_update(wall, times, marks)), [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0])
        self.assertEqual(list(train_selfplay.beside_update(wall, times)), [0, 2, 2, 2, 2, 2, 2, 4, 4, 5, 5, 0])
        self.assertEqual(set(train_selfplay.beside_update(wall, None)), {5})
        seg = dict(seg, wall=wall)
        a._batch_times, a._upd_marks = times, marks
        # two updates on, the same battles: the weights the first update started from explain them
        train_selfplay.ppo_update(net, opt, [seg], a, N_ACTIONS)
        self.assertEqual([a._times["gap_by"]["at_" + k][1] for k in train_selfplay.BESIDE], [2, 2, 2, 2, 2, 2])
        t3 = a._times
        self.assertEqual(t3["gap_versions"], 2)
        # the earlier weights are copies of their own, kept off the GPU (they pinned its cache there)
        for sd in a._past_nets:
            self.assertTrue(all(v.device.type == "cpu" and not v.requires_grad for v in sd.values()))
        now = net.state_dict()
        self.assertTrue(any(not torch.equal(a._past_nets[-1][k], now[k]) for k in now))
        self.assertTrue(all(a._past_nets[0][k].data_ptr() != now[k].data_ptr() for k in now if now[k].numel()))
        self.assertLess(t3["gap_fresh"], 1.0)
        self.assertEqual(t3["gap_unexpl"], 0.0)
        self.assertAlmostEqual(t3["gap_fresh"] + t3["gap_old"], 1.0, places=3)
        self.assertEqual(t3["gap_age"], 2.0)
        # chances no weights gave: unexplained
        bad = dict(seg, logp=np.full(n, -40.0, np.float32))    # (far below any real chance)
        a._gap_n = 1
        train_selfplay.ppo_update(net, opt, [bad], a, N_ACTIONS)
        self.assertEqual(a._times["gap_unexpl"], 1.0, str({k: a._times[k] for k in ("gap_by", "gap_who", "gap_fresh", "gap_old", "gap_age", "gap_unexpl_by")}))
        # with the damage-taken prediction on (--aux-damage) the probe keeps working past the first
        # update: its last output, left held by the half-precision audit's pass (every update), stopped
        # the network's copy being made (run3 22088-22350: the probe off from each start's second
        # update, unseen)
        # (and with the opponent's next-play guess on too, --aux-next: the same)
        # (the network here the symmetric one, --sym: its learning step, other outputs and probe)
        try:
            ClashNet.use_dmg = ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = ClashNet.use_dealt = True
            netd = ClashNet(len(vocab.units), len(vocab.cards))
            netd.symmetric = True
            netd.sym_on.fill_(1.0)
        finally:
            ClashNet.use_dmg = ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = ClashNet.use_dealt = False
        ad = types.SimpleNamespace(**{k: v for k, v in vars(a).items() if not k.startswith("_")}, aux_damage=1.0,
                                   aux_next=0.1, aux_where=0.1, aux_when=0.1, aux_dealt=0.25)
        optd = torch.optim.Adam(netd.parameters(), lr=3e-3)
        segd = dict(seg, dmg=np.linspace(0.0, 0.3, n).astype(np.float32),
                    dealt=np.where(np.arange(n) % 5 == 0, np.nan, np.linspace(0.4, 0.0, n)).astype(np.float32),
                    nxt=np.array([(-1, 0, 3)[i % 3] for i in range(n)], np.int16),
                    nwhere=np.array([(-1, 1, 4, 4)[i % 4] for i in range(n)], np.int8),
                    nwhen=np.array([(4, 0, 2)[i % 3] for i in range(n)], np.int8))
        for want in (0, 1, 2):
            netd(t, mk)                         # (a pass that can learn, as the half-precision audit's: leaves the output held)
            self.assertIsNotNone(netd.last_dmg)
            self.assertIsNotNone(netd.last_next)
            train_selfplay.ppo_update(netd, optd, [segd], ad, N_ACTIONS)
            self.assertFalse(getattr(ad, "_gap_off", False), getattr(ad, "_gap_off", ""))
            self.assertNotIn("gap_off", ad._times)
            self.assertEqual(ad._times["gap_versions"], want)
            self.assertIsNotNone(ad._times.get("aux_dmg_err"))
            self.assertIsNotNone(ad._times.get("aux_dealt_err"))
            self.assertIsNone(netd.last_dealt)                          # (not left on the network)
            self.assertIsNotNone(ad._times.get("aux_next_acc"))
            self.assertAlmostEqual(ad._times["aux_next_base"], 0.5, places=1)   # (0 and 3 half each)
            self.assertAlmostEqual(ad._times["aux_next_play"], 0.5, places=1)
            self.assertIsNotNone(ad._times.get("aux_where_acc"))      # (--aux-where / --aux-when: the same)
            self.assertAlmostEqual(ad._times["aux_where_base"], 2 / 3, places=1)
            self.assertAlmostEqual(ad._times["aux_when_n"], 1.0, places=2)
        # --agree beside the guesses: they still learn and log (its mirrored pass, after them, overwrites
        # their outputs), and it logs how far the two views disagreed
        try:
            ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = True
            neta = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = False
        with torch.no_grad():                   # (a fresh network scores the tiles alike: its views agree)
            for p_ in neta.parameters():
                p_.add_(0.05 * torch.randn_like(p_))
        aa = types.SimpleNamespace(**{k: v for k, v in vars(a).items() if not k.startswith("_")}, aux_next=0.1,
                                   aux_where=0.1, aux_when=0.1, agree=1.0, agree_rows=256, _agree_w=1.0)
        train_selfplay.ppo_update(neta, torch.optim.Adam(neta.parameters(), lr=3e-3), [segd], aa, N_ACTIONS)
        self.assertGreater(aa._times["agree_kl"], 0.0)
        self.assertEqual(aa._times["agree_w"], 1.0)
        self.assertIsNotNone(aa._times.get("aux_where_acc"))
        self.assertIsNone(neta.last_next)
        aa._agree_w = 0.0                                              # (off: not logged)
        train_selfplay.ppo_update(neta, torch.optim.Adam(neta.parameters(), lr=3e-3), [segd], aa, N_ACTIONS)
        self.assertNotIn("agree_kl", aa._times)
        # --canon (the one-pass symmetric network) learns with the guesses on: they still log
        try:
            ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = ClashNet.canonical = True
            netc = ClashNet(len(vocab.units), len(vocab.cards))
        finally:
            ClashNet.use_next = ClashNet.use_where = ClashNet.use_when = ClashNet.canonical = False
        self.assertEqual(float(netc.canon_on), 1.0)
        ac = types.SimpleNamespace(**{k: v for k, v in vars(a).items() if not k.startswith("_")}, aux_next=0.1,
                                   aux_where=0.1, aux_when=0.1)
        train_selfplay.ppo_update(netc, torch.optim.Adam(netc.parameters(), lr=3e-3), [segd], ac, N_ACTIONS)
        self.assertIsNotNone(ac._times.get("aux_where_acc"))
        self.assertTrue(all(torch.isfinite(q).all() for q in netc.parameters()))
        # a probe that fails says so in every row from then on
        real = train_selfplay.gap_probe
        try:
            train_selfplay.gap_probe = lambda *x, **k: 1 / 0
            train_selfplay.ppo_update(netd, optd, [segd], ad, N_ACTIONS)
        finally:
            train_selfplay.gap_probe = real
        self.assertIn("ZeroDivisionError", ad._times["gap_off"])
        train_selfplay.ppo_update(netd, optd, [segd], ad, N_ACTIONS)
        self.assertIn("ZeroDivisionError", ad._times["gap_off"])
        by, who = a._times["gap_by"], a._times["gap_who"]
        self.assertEqual((by["wait"], by["play"], by["save"], by["idle"]), ([10, 10], [2, 2], [0, 0], [4, 4]))
        self.assertEqual(by["opp_none"], [n, n])                           # (no opponent kind set here)
        self.assertEqual(who["unexpl"], who["all"])
        self.assertEqual((len(who["all"]), who["all"][0]), (4, -40.0))
        self.assertLess(a._times["gap_sign"], 0.0)                         # (recorded lower than any weights give)
        self.assertGreater(a._times["gap_unexpl_by"], 1.0)
        self.assertEqual(len(a._past_nets), train_selfplay.GAP_VERSIONS)
        # the network's weights are still the very ones the optimizer holds (the probe works on a copy)
        self.assertEqual([id(p) for p in net.parameters()], ids)
        self.assertTrue({id(p) for g in opt.param_groups for p in g["params"]} <= set(ids))
        self.assertEqual(len(train_selfplay.opt_layout(opt, net)), len(opt.param_groups))
        # the Layers numbers by kind of decision: plays and the rest apart, the usual ones their mix
        tt, act_t = {k: torch.as_tensor(v) for k, v in obs.items()}, torch.as_tensor(acts)
        got = train_selfplay.input_use(net, tt, mk, act=act_t)
        names = {k[4:] for k in got if k.startswith("use_")}
        self.assertEqual((set(got["layers_play"]), set(got["layers_hold"])), (names, names))
        w = 2 / n
        for k in names:
            self.assertAlmostEqual(got["use_" + k], w * got["layers_play"][k] + (1 - w) * got["layers_hold"][k], places=3)
        self.assertNotIn("layers_play", train_selfplay.input_use(net, tt, mk, act=torch.zeros_like(act_t)))

    def test_ppo_clip_switches_shared(self):
        """The half-precision check's policy term with the clip's switches given (ppo_live) is PPO's own
        signal when the switches are the ratio's own; given full precision's switches, a row at the
        clip's edge pushes the same way in both passes (run3 24747: one row at ratio 0.8029, advantage
        -5.46, swung the comparison to 0.62)."""
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay as ts
        g = torch.Generator().manual_seed(3)
        logit = torch.randn(64, generator=g, requires_grad=True)
        adv = torch.randn(64, generator=g) * 2
        old = torch.randn(64, generator=g) * 0.3
        ratio = torch.exp(logit - old)
        clip = 0.2
        want = torch.autograd.grad(-torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean(), logit,
                                   retain_graph=True)[0]
        live = ts.ppo_live(ratio.detach(), adv, clip)
        self.assertTrue(bool((~live).any()) and bool(live.any()))          # (some rows switched off)
        got = torch.autograd.grad(ts.ppo_policy_loss(ratio, adv, live), logit)[0]
        self.assertTrue(torch.allclose(got, want, atol=1e-6))
        # a row just inside the low edge with a loss, pushed just past it: its own switch turns it off,
        # the shared one keeps its push as it was
        r = torch.tensor([0.8029, 0.7999], requires_grad=True)
        a = torch.tensor([-5.46, -5.46])
        self.assertEqual(ts.ppo_live(r.detach(), a, clip).tolist(), [True, False])
        shared = ts.ppo_live(r.detach()[:1], a[:1], clip).expand(2)
        gr = torch.autograd.grad(ts.ppo_policy_loss(r, a, shared), r)[0]
        self.assertAlmostEqual(float(gr[0]), float(gr[1]))

    def test_half_precision_update(self):
        """--half: an update with the pass through the network in half precision learns (finite
        weights that moved), after a check that its learning signal matches full precision's;
        a failed check leaves the update in full precision."""
        import types
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        torch.manual_seed(3)
        rng = np.random.default_rng(3)

        def seg(n, empty=False):
            b = FakeBattle(elixir=10.0)
            if empty:
                b.units = []                                            # (no units at all: nothing may go wrong)
            obs, mask = enc.observe(b, 0), enc.action_mask(b, 0)
            acts = rng.choice(np.flatnonzero(mask), n)
            return {"obs": {k: np.stack([obs[k]] * n) for k in obs}, "act": acts,
                    "logp": np.full(n, -3.0, np.float32), "val": np.zeros(n, np.float32),
                    "rew": rng.normal(size=n).astype(np.float32), "done": np.zeros(n, bool),
                    "mask": np.stack([np.packbits(mask)] * n), "last_val": 0.0,
                    "t_ms": np.arange(n, dtype=np.int64) * 1000, "t_end": n * 1000, "deck": ["Hog"] * n}
        segs = [seg(10), seg(6, empty=True)]

        def opts():
            return types.SimpleNamespace(
                epochs=2, minibatch=8, clip=0.2, vf=0.5, ent=0.0, ent_floor=None, card_coef=0.0, card_floor=0.0,
                save_coef=0.0, save_floor=0.0, big_floor_coef=0.0, xbow_coef=0.0, xbow_floor=0.0, xbow_id=None,
                card_cost=None, big_card_cost=5, gamma=0.996, lam=0.98, target_kl=None, half=2,
                measure_every=10 ** 9, _measure_n=0)    # (the Layers numbers: not what this checks, ~9 s on the CPU)
        torch.manual_seed(0)       # (2026-12-16: unseeded, the audit agreement fell to 0.978 once in a full run)
        np.random.seed(0)          # (2026-12-22: 0.972 once: the update shuffles its rows with numpy's)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)                      # (nothing left at its zero start)
        before = [p.detach().clone() for p in net.parameters()]
        a = opts()
        train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        chk = a._times["half_check"]
        self.assertTrue(chk["finite"], chk)
        self.assertGreater(chk["grad_cos"], 0.98, chk)
        self.assertEqual(a._times["half_on"], 1)
        self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
        self.assertTrue(any(not torch.equal(p, q) for p, q in zip(net.parameters(), before)))
        train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        self.assertNotIn("half_check", a._times)                            # (the whole check: once)
        self.assertGreater(a._times["half_audit"], 0.98)                    # (then a few rows every update)
        self.assertEqual(a._times["half_on"], 1)
        # a check that fails: that update runs in full precision, the next in half again (checked
        # first, user 2026-12-14); two more minibatches are compared for the record and the one that
        # failed is saved with the network
        import tempfile
        real = train_selfplay.half_check
        for answers in ([0.5, 0.5, 0.5], [0.5, 1.0, 0.99]):                 # (one odd minibatch is enough)
            it = iter(answers)
            train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": next(it)}
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    a = opts()
                    a._half_dump = Path(tmp) / "half_check_fail.pt"
                    train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
                    kept = torch.load(a._half_dump, weights_only=False)
            finally:
                train_selfplay.half_check = real
            self.assertEqual(a._times["half_on"], 0)
            self.assertFalse(getattr(a, "_half_off", False))
            self.assertEqual([c["grad_cos"] for c in a._times["half_check"]["again"]], answers[1:])
            self.assertEqual(kept["check"]["grad_cos"], 0.5)
        # a later update's audit under HALF_COS: compared with full precision against itself one
        # learning step away (step_nudge_cos). No further from full than that: the tile head's own
        # jump, half precision stays on, logged; further: full precision from that update on
        nudge = train_selfplay.step_nudge_cos
        a = opts()
        train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": 0.85}
        train_selfplay.step_nudge_cos = lambda *args, **kw: [0.99, 0.85, 0.97]
        try:
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        finally:
            train_selfplay.half_check, train_selfplay.step_nudge_cos = real, nudge
        self.assertEqual(a._times["half_on"], 1)
        self.assertTrue(a._times["half_check"]["kink"] and a._times["half_check"]["audit"])
        self.assertEqual(a._times["half_check"]["full_nudged"], [0.99, 0.85, 0.97])
        # (within KINK_MARGIN of full precision's own swing still counts: 0.845 against 0.85)
        train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": 0.845}
        train_selfplay.step_nudge_cos = lambda *args, **kw: [0.99, 0.85]
        try:
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        finally:
            train_selfplay.half_check, train_selfplay.step_nudge_cos = real, nudge
        self.assertEqual(a._times["half_on"], 1)
        self.assertTrue(a._times["half_check"]["kink"])
        a = opts()
        train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        self.assertEqual(a._times["half_on"], 1)
        train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": 0.85}
        train_selfplay.step_nudge_cos = lambda *args, **kw: [0.99, 0.95]
        try:
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        finally:
            train_selfplay.half_check, train_selfplay.step_nudge_cos = real, nudge
        self.assertEqual(a._times["half_on"], 0)
        self.assertTrue(a._times["half_check"]["audit"])
        self.assertNotIn("kink", a._times["half_check"])
        self.assertEqual(a._times["half_audit"], 0.85)
        # (the next update: half precision again, checked before it learns - user 2026-12-14; it used
        # to stay in full precision until 10 checks in a row came out clean)
        train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        self.assertEqual(a._times["half_on"], 1)
        self.assertNotIn("half_check", a._times)
        self.assertGreater(a._times["half_audit"], 0.98)
        self.assertNotIn("half_clean", a._times)
        # a pass that is really off fails every check: every update in full precision
        train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": 0.5}
        train_selfplay.step_nudge_cos = lambda *args, **kw: [0.99, 0.95]
        try:
            for _ in range(2):
                train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
                self.assertEqual(a._times["half_on"], 0)
                self.assertEqual(a._times["half_audit"], 0.5)
        finally:
            train_selfplay.half_check, train_selfplay.step_nudge_cos = real, nudge
        # --half-audit 0: nothing would check later updates, so a failed first check keeps full
        # precision for the session
        train_selfplay.half_check = lambda *args: {"finite": True, "grad_cos": 0.5}
        try:
            a = opts()
            a.half_audit = 0
            for _ in range(2):
                train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
                self.assertEqual(a._times["half_on"], 0)
        finally:
            train_selfplay.half_check = real
        self.assertTrue(a._half_off)
        a = opts()
        a.half_audit = 0                                                    # (--half-audit 0: the first check only)
        for _ in range(2):
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        self.assertNotIn("half_audit", a._times)
        self.assertEqual(set(kept["net"]), set(net.state_dict()))
        self.assertEqual(len(kept["act"]), 8)
        self.assertTrue(kept["first_rows"])
        # the first passes: no more are asked
        calls = []
        train_selfplay.half_check = lambda *args: calls.append(1) or {"finite": True, "grad_cos": 1.0}
        try:
            a = opts()
            train_selfplay.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-4), segs, a, N_ACTIONS)
        finally:
            train_selfplay.half_check = real
        self.assertEqual((len(calls), a._times["half_on"]), (1, 1))
        self.assertNotIn("again", a._times["half_check"])

    def test_full_precision_one_step_away(self):
        """step_nudge_cos: full precision's learning signal against itself with every weight nudged by
        its learning rate (`draws` cosines); the weights come back exactly, and with no nudge it is
        the same signal."""
        import types
        import torch
        from rl.env import Vocab
        from rl.model import ClashNet, to_torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        enc, vocab, b = Encoder(CARDS), Vocab(CARDS), FakeBattle(elixir=10.0)
        torch.manual_seed(4)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        ob = to_torch([enc.observe(b, 0)] * 6)
        m = torch.as_tensor(enc.action_mask(b, 0))[None].repeat(6, 1)
        act = torch.as_tensor(np.random.default_rng(4).choice(np.flatnonzero(m[0].numpy()), 6))
        old, adv, ret = torch.full((6,), -3.0), torch.randn(6), torch.randn(6)
        a = types.SimpleNamespace(clip=0.2, vf=0.5, lr=1e-3)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        cos = train_selfplay.step_nudge_cos(net, ob, m, act, old, adv, ret, a, {}, draws=3)
        self.assertEqual(len(cos), 3)
        self.assertTrue(all(-1.0 <= c <= 1.0001 for c in cos) and min(cos) < 0.9999, cos)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in net.state_dict().items()))
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in net.parameters()))
        same = train_selfplay.step_nudge_cos(net, ob, m, act, old, adv, ret, a, {id(p): 0.0 for p in net.parameters()}, draws=2)
        self.assertEqual(len(same), 2)
        self.assertTrue(all(abs(c - 1.0) < 1e-4 for c in same), same)        # (the same signal, to rounding)

    def test_save_actions(self):
        """Saving up for a slot is offered only for a card it can't pay for yet, the bank only
        under 9 elixir; both decode to ("save", slot or None)."""
        from rl.env import BANK, PLAY_BASE, SAVE_BANK, SAVE_BASE, SAVES, save_action
        enc = Encoder(CARDS)
        self.assertEqual((SAVE_BASE + len(SAVES), SAVE_BANK, BANK), (PLAY_BASE, SAVE_BASE + 4, 9))
        self.assertEqual(enc.decode(0, save_action(1)), ("save", 1))
        self.assertEqual(enc.decode(0, save_action()), ("save", None))
        m = enc.action_mask(FakeBattle(elixir=3.0), 0)            # Knight 3, Fireball 4, Archer 3, Cannon 3
        self.assertEqual([bool(m[save_action(s)]) for s in range(4)], [False, True, False, False])
        self.assertTrue(m[save_action()])
        self.assertFalse(enc.action_mask(FakeBattle(elixir=9.0), 0)[SAVE_BASE:PLAY_BASE].any())

    def test_ability_save_action(self):
        """Saving up for an ability's elixir: the last save-up, decoding to ("save", "ability");
        offered when one of its own units' buttons would be taken now (the game's check, timer 19)
        but its cost (timer 20) is above what is free to spend - not when it can pay (the press
        itself is offered then), on cooldown, with a press on its way, for the opponent's unit,
        or before plays are taken. With two, the cheaper one's cost."""
        from rl.engine import Unit
        from rl.env import SAVE_ABILITY, SAVE_BANK, save_action
        enc = Encoder(CARDS)
        self.assertEqual((SAVE_ABILITY, save_action("ability")), (SAVE_BANK + 1, PLAY_BASE - 1))
        self.assertEqual(enc.decode(0, SAVE_ABILITY), ("save", "ability"))

        def champ(team, check, cost, uid=9):
            t = [-1] * 21
            t[19], t[20] = check, cost
            return Unit(id=uid, team=team, name="ArcherQueen", x=9000, y=8000, hp=1000, max_hp=1000, timers=tuple(t))

        def offered(elixir, *units, team=0, tick=100):
            b = FakeBattle(elixir=elixir)
            b.units, b.tick = b.units + list(units), tick
            return bool(enc.action_mask(b, team)[SAVE_ABILITY]), Encoder.ability_save_cost(b, team)
        self.assertEqual(offered(2.0, champ(0, 0, 3)), (True, 3))
        self.assertEqual(offered(3.0, champ(0, 0, 3)), (False, None))          # it can pay: the press itself
        self.assertEqual(offered(2.0, champ(0, 3, 3)), (False, None))          # on cooldown
        self.assertEqual(offered(2.0, champ(0, 9999, 3)), (False, None))       # a press on its way
        self.assertEqual(offered(2.0, champ(1, 0, 3)), (False, None))          # the opponent's
        self.assertEqual(offered(2.0, champ(1, 0, 3), team=1), (True, 3))
        self.assertEqual(offered(0.5, champ(0, 0, 3), champ(0, 0, 1, uid=10)), (True, 1))
        self.assertEqual(offered(2.0), (False, None))                          # no champion or hero out
        self.assertEqual(offered(2.0, champ(0, 0, 3), tick=50), (False, None))  # plays aren't taken yet

    def test_ability_save_row_for_older_networks(self):
        """A network saved before the ability's save-up loads with that move never chosen and
        every other move's chance as it was (a frozen opponent plays as it did). The network in
        training starts the row with no weights and the starting bias (start_ability_save), and
        the optimizer's history gets a row for it: the press's squared average, no momentum."""
        import torch
        from rl.env import SAVES, Vocab
        from rl.model import OWN_SAVE_ABILITY as SAVE_ABILITY       # (that network's own rows: one press)
        from rl.model import ABILITY_SAVE_OFF, ABILITY_SAVE_START, N_TYPES, ClashNet, ability_save_missing
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        vocab = Vocab(CARDS)
        torch.manual_seed(0)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        with torch.no_grad():
            net.pi_type.weight.normal_(0, 0.3)
            net.pi_type.bias.normal_(0, 1.0)
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        keys = [k for k in ("pi_type.weight", "pi_type.bias", "pi.weight", "pi.bias") if k in sd]
        old = dict(sd)
        for k in keys:                              # as saved before the move: one row fewer
            old[k] = torch.cat([sd[k][:SAVE_ABILITY], sd[k][SAVE_ABILITY + 1:]], 0)
        self.assertEqual(old["pi_type.bias"].shape[0], N_TYPES - 1)
        self.assertTrue(ability_save_missing(old))
        self.assertFalse(ability_save_missing(sd))
        new = ClashNet(len(vocab.units), len(vocab.cards))
        new.load_state_dict(old)
        w, b = new.pi_type.weight.detach(), new.pi_type.bias.detach()
        rest = [i for i in range(N_TYPES) if i != SAVE_ABILITY]
        self.assertTrue(torch.equal(w[rest], sd["pi_type.weight"][rest]))
        self.assertTrue(torch.equal(b[rest], sd["pi_type.bias"][rest]))
        self.assertEqual(w[SAVE_ABILITY].abs().sum().item(), 0.0)
        self.assertEqual(b[SAVE_ABILITY].item(), ABILITY_SAVE_OFF)
        # the same chances with the move offered: it takes under a millionth of them
        x = torch.randn(64, w.shape[1])
        p_old = torch.softmax(x @ old["pi_type.weight"].T + old["pi_type.bias"], -1)
        p_new = torch.softmax(x @ w.T + b, -1)
        self.assertLess(p_new[:, SAVE_ABILITY].max().item(), 1e-6)
        self.assertTrue(torch.allclose(p_new[:, rest], p_old, atol=1e-6))
        self.assertEqual(SAVES[-1], "ability")
        # the network in training: tried now and then, every other move's row untouched
        new.start_ability_save()
        w, b = new.pi_type.weight.detach(), new.pi_type.bias.detach()
        self.assertEqual(w[SAVE_ABILITY].abs().sum().item(), 0.0)
        self.assertEqual(b[SAVE_ABILITY].item(), ABILITY_SAVE_START)
        self.assertGreater(ABILITY_SAVE_START, ABILITY_SAVE_OFF + 20)
        self.assertTrue(torch.equal(w[rest], sd["pi_type.weight"][rest]))
        self.assertTrue(torch.equal(b[rest], sd["pi_type.bias"][rest]))
        # the optimizer's history, saved with the shorter head
        opt = torch.optim.Adam(new.parameters(), lr=1e-4)
        hist = {}
        for p, k in ((new.pi_type.weight, "pi_type.weight"), (new.pi_type.bias, "pi_type.bias")):
            hist[k] = {"exp_avg": torch.randn_like(old[k]), "exp_avg_sq": torch.rand_like(old[k]) + 0.1}
            opt.state[p] = {"step": torch.tensor(1000.0), **{n: v.clone() for n, v in hist[k].items()}}
        train_selfplay.fit_save_rows(opt, new)
        for p, k in ((new.pi_type.weight, "pi_type.weight"), (new.pi_type.bias, "pi_type.bias")):
            st = opt.state[p]
            self.assertEqual(st["exp_avg"].shape, p.shape)
            self.assertEqual(st["exp_avg_sq"].shape, p.shape)
            self.assertTrue(torch.equal(st["exp_avg"][rest], hist[k]["exp_avg"]))
            self.assertTrue(torch.equal(st["exp_avg_sq"][rest], hist[k]["exp_avg_sq"]))
            self.assertEqual(st["exp_avg"][SAVE_ABILITY].abs().sum().item(), 0.0)
            self.assertTrue(torch.equal(st["exp_avg_sq"][SAVE_ABILITY], hist[k]["exp_avg_sq"][ABILITY]))
        new.pi_type(x).sum().backward()
        opt.step()                                  # (the shapes line up: a step runs)
        self.assertTrue(torch.isfinite(new.pi_type.weight).all())

    def test_form_ids_from_base(self):
        """Evo / hero forms are paired with their base by name (Bat_EV1 -> Bat, KnightHero -> Knight;
        a form's own pieces like Archer_EV1_Arrow are not); copy_form_ids sets each form's learned id to
        its base's and nothing else, and marks the network (form_ids 1, saved with it); a network saved
        before loads with form_ids 0 and its ids as they were. The trainer's fresh_rows drops those rows'
        momentum only."""
        import torch
        from rl.env import UNIT_IDS, Vocab
        from rl.model import ClashNet, form_base, form_id_pairs
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        names = set(UNIT_IDS["names"])
        self.assertEqual(form_base("Bat_EV1", names), "Bat")
        self.assertEqual(form_base("KnightHero", names), "Knight")
        self.assertEqual(form_base("Giant_EV1", names), "Giant")
        self.assertIsNone(form_base("Archer_EV1_Arrow", names))
        self.assertIsNone(form_base("Bat", names))
        vocab = Vocab(CARDS)
        pairs = form_id_pairs(vocab)
        self.assertGreaterEqual(len(pairs), 60)
        self.assertIn((vocab.unit("Bat_EV1"), vocab.unit("Bat")), pairs)
        self.assertEqual(len({f for f, _ in pairs}), len(pairs))          # (each form once)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        before = net.unit_emb.weight.detach().clone()
        old = {k: v.clone() for k, v in net.state_dict().items()}
        del old["form_ids"]                                               # (as saved before)
        self.assertEqual(net.copy_form_ids(pairs), len(pairs))
        w = net.unit_emb.weight.detach()
        forms = {f for f, _ in pairs}
        for f, b in pairs:
            self.assertTrue(torch.equal(w[f], before[b]))
        rest = [i for i in range(w.shape[0]) if i not in forms]
        self.assertTrue(torch.equal(w[rest], before[rest]))
        self.assertEqual(float(net.form_ids), 1.0)
        self.assertEqual(float(net.state_dict()["form_ids"]), 1.0)
        again = ClashNet(len(vocab.units), len(vocab.cards))
        again.load_state_dict(old)
        self.assertEqual(float(again.form_ids), 0.0)
        self.assertTrue(torch.equal(again.unit_emb.weight.detach(), before))
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        p = net.unit_emb.weight
        opt.state[p] = {"step": torch.tensor(10.0), "exp_avg": torch.ones_like(p), "exp_avg_sq": torch.ones_like(p)}
        train_selfplay.fresh_rows(opt, p, sorted(forms))
        self.assertEqual(float(opt.state[p]["exp_avg"][sorted(forms)].abs().sum()), 0.0)
        self.assertEqual(float(opt.state[p]["exp_avg"][rest].sum()), float(len(rest) * p.shape[1]))
        self.assertEqual(float(opt.state[p]["exp_avg_sq"].sum()), float(p.numel()))

    def test_upgrade_old_network(self):
        """Networks saved with older save-ups load: the other rows stay as they were; from none,
        the new rows have no weights and the least-chosen wait's bias; from the fixed 6/8/10 ones,
        their average, with saving as a whole as likely as before."""
        import math
        import torch
        from rl.env import SAVES, Vocab
        from rl.model import OWN_SAVE as SAVE_BASE, OWN_SAVE_ABILITY as SAVE_ABILITY       # (that network's own rows: one press)
        from rl.model import ABILITY_SAVE_OFF, OLD_SAVES, ClashNet
        vocab = Vocab(CARDS)
        net = ClashNet(len(vocab.units), len(vocab.cards))
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        keys = [k for k in ("pi_type.weight", "pi_type.bias", "pi.weight", "pi.bias") if k in sd]
        after = SAVE_BASE + len(SAVES)
        n_saves = len(SAVES) - 1                    # the hand's and the bank's (the ability's: switched off)
        for n_old in (0, OLD_SAVES):
            old = dict(sd)
            extras = {part: torch.randn((n_old,) + tuple(sd["pi_type." + part].shape[1:])) for part in ("weight", "bias")}
            for k in keys:                      # (pi is the same layer as pi_type: the same values)
                old[k] = torch.cat([sd[k][:SAVE_BASE], extras[k.split(".")[1]], sd[k][after:]], 0)
            new = ClashNet(len(vocab.units), len(vocab.cards))
            new.load_state_dict(old)
            w, b = new.pi_type.weight.detach(), new.pi_type.bias.detach()
            self.assertTrue(torch.equal(w[:SAVE_BASE], sd["pi_type.weight"][:SAVE_BASE]))
            self.assertTrue(torch.equal(w[after:], sd["pi_type.weight"][after:]))
            self.assertEqual(SAVE_ABILITY, after - 1)
            self.assertEqual(w[SAVE_ABILITY].abs().sum().item(), 0.0)
            self.assertEqual(b[SAVE_ABILITY].item(), ABILITY_SAVE_OFF)
            if n_old == 0:
                self.assertEqual(w[SAVE_BASE:after].abs().sum().item(), 0.0)
                self.assertTrue(torch.allclose(b[SAVE_BASE:SAVE_ABILITY], old["pi_type.bias"][:SAVE_BASE - 1].min()))
            else:
                ow, ob = old["pi_type.weight"][SAVE_BASE:SAVE_BASE + n_old], old["pi_type.bias"][SAVE_BASE:SAVE_BASE + n_old]
                self.assertTrue(torch.allclose(w[SAVE_BASE:SAVE_ABILITY], ow.mean(0).expand(n_saves, -1)))
                # the chance of saving at all stays the same: sum of exp(bias) over the save rows
                self.assertAlmostEqual(b[SAVE_BASE:after].exp().sum().item(), ob.mean().exp().item() * n_old, places=4)

    def test_card_floor(self):
        """A card the policy (almost) never plays when it could is pushed up; cards above the floor
        and cards that aren't playable are left alone."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        B = 50
        logits = torch.zeros(B, N_ACTIONS)
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, :PLAY_BASE - 1] = True
        mask[:, PLAY_BASE:PLAY_BASE + 3 * CELLS] = True          # slots 0-2 playable, slot 3 not
        logits[:, PLAY_BASE:PLAY_BASE + CELLS] -= 12             # slot 0's card nearly never played
        logits.requires_grad_(True)
        probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        hand = torch.tensor([[5, 6, 7, 8, 9]] * B)
        loss, low = train_selfplay.card_term(probs, hand, mask, types.SimpleNamespace(card_floor=0.01, card_coef=0.01))
        loss.backward()
        self.assertEqual(low, 1.0)
        self.assertLess(logits.grad[:, PLAY_BASE:PLAY_BASE + CELLS].sum().item(), 0)    # pushed up
        off, _ = train_selfplay.card_term(probs, hand, mask, types.SimpleNamespace(card_floor=0.0, card_coef=0.01))
        self.assertEqual(off.item(), 0.0)

    def test_calm_tile_push(self):
        """Empty-board troops: when their cards all crowd one tile, that tile is pushed down (only its
        tiles, not the choice to play); each card on a tile of its own is left alone, and so is
        anything with a unit on the board or a card that isn't a troop."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.model import KINDS
        train_selfplay.torch = torch
        B = 40
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, :PLAY_BASE - 1] = True
        mask[:, PLAY_BASE:PLAY_BASE + 4 * CELLS] = True
        hand = torch.tensor([[5, 6, 7, 8, 9]] * B)
        card_kind = torch.full((20,), KINDS.index("troop"))
        card_kind[8] = KINDS.index("spell")                      # slot 3: a spell, never judged
        units = torch.zeros(B, 4, 30)
        units[:, 0, 9], units[:, 0, 7] = 1, 1                    # a tower only: an empty board
        a = types.SimpleNamespace(calm_tile_cap=0.5, calm_tile_coef=0.1)

        def run(tiles_of_slot, units=units):
            logits = torch.zeros(B, N_ACTIONS)
            for s, t in enumerate(tiles_of_slot):
                logits[:, PLAY_BASE + s * CELLS + t] += 10       # each slot's card nearly all on tile t
            logits.requires_grad_(True)
            probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
            loss, on = train_selfplay.calm_tile_term(probs, hand, mask, units, card_kind, a)
            sums = train_selfplay.calm_tile_sums(probs, hand, mask, units, card_kind)
            if loss.requires_grad:
                loss.backward()
            return on, logits.grad, sums

        on, grad, sums = run([70, 70, 70, 70])                   # every troop on tile 70
        self.assertEqual(on, 1.0)
        self.assertGreater(float(sums[0] / sums[1]), 0.9)                    # calm_one_tile
        self.assertGreater(float(sums[2:].max() / sums[1]), 0.9)             # calm_shared_tile
        for s in range(3):
            g = grad[:, PLAY_BASE + s * CELLS:PLAY_BASE + (s + 1) * CELLS]
            self.assertGreater(g[:, 70].sum().item(), 0)          # tile 70 pushed down
            self.assertAlmostEqual(g.sum().item(), 0.0, places=5)  # the card's own chance untouched
        self.assertLess(grad[:, PLAY_BASE + 3 * CELLS:PLAY_BASE + 4 * CELLS].abs().sum().item(), 1e-6)  # the spell
        self.assertLess(grad[:, :PLAY_BASE].abs().sum().item(), 1e-6)                                  # waits
        on, _, sums = run([70, 71, 140, 70])                     # each troop on a tile of its own
        self.assertEqual(on, 0.0)
        self.assertGreater(float(sums[0] / sums[1]), 0.9)                    # still sharp per card
        self.assertLess(float(sums[2:].max() / sums[1]), 0.5)                # but no crowd
        busy = units.clone()
        busy[:, 1, 9] = 1                                        # a troop on the board: not judged
        on, grad, _ = run([70, 70, 70, 70], busy)
        # (not judged: the push is there but times 0, so nothing moves - no GPU read decides it)
        self.assertEqual(float(on), 0.0)
        self.assertTrue(grad is None or grad.abs().sum().item() == 0.0)
        a.calm_tile_coef = 0.0
        self.assertEqual(run([70, 70, 70, 70])[0], 0.0)

    def test_card_floor_by_deck(self):
        """By deck, a card one deck neglects is pushed up on that deck's decisions even while another
        deck plays it often enough to lift its average over both above the floor."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        B = 50
        logits = torch.zeros(B, N_ACTIONS)
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, :PLAY_BASE - 1] = True
        mask[:, PLAY_BASE:PLAY_BASE + 3 * CELLS] = True
        logits[:25, PLAY_BASE:PLAY_BASE + CELLS] -= 12           # deck 0: slot 0's card nearly never played
        logits[25:, PLAY_BASE:PLAY_BASE + CELLS] += 3            # deck 1: the same card played a lot
        logits.requires_grad_(True)
        probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        hand = torch.tensor([[5, 6, 7, 8, 9]] * B)
        did = torch.tensor([0] * 25 + [1] * 25)
        both = types.SimpleNamespace(card_floor=0.01, card_coef=0.01, card_floor_by_deck=0)
        _, low = train_selfplay.card_term(probs, hand, mask, both, did)
        self.assertEqual(low, 0.0)                               # over both decks: above the floor
        each = types.SimpleNamespace(card_floor=0.01, card_coef=0.01, card_floor_by_deck=1, card_floor_min=10)
        loss, low = train_selfplay.card_term(probs, hand, mask, each, did)
        loss.backward()
        self.assertEqual(low, 1.0)
        g = logits.grad[:, PLAY_BASE:PLAY_BASE + CELLS].sum(-1)
        self.assertLess(g[:25].sum().item(), 0)                  # pushed up with deck 0
        self.assertEqual(g[25:].abs().sum().item(), 0.0)         # deck 1 left alone

    def test_save_floor(self):
        """Saving up is pushed up when it is rare on decisions with a card it can't play yet, and
        left alone when every card is playable."""
        import types
        import torch
        from rl.env import SAVE_BASE
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        B = 50
        opts = types.SimpleNamespace(save_floor=0.02, save_coef=0.01)
        for stuck, push in ((True, True), (False, False)):
            mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
            mask[:, :SAVE_BASE - 1] = True
            mask[:, SAVE_BASE:PLAY_BASE] = True
            mask[:, PLAY_BASE:PLAY_BASE + (3 if stuck else 4) * CELLS] = True     # slot 3: can't pay for it
            logits = torch.zeros(B, N_ACTIONS)
            logits[:, SAVE_BASE:PLAY_BASE] -= 12                               # saving up: almost never
            logits.requires_grad_(True)
            probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
            loss, on = train_selfplay.save_term(probs, mask, opts)
            self.assertEqual(on, 1.0 if push else 0.0)
            if push:
                loss.backward()
                self.assertLess(logits.grad[:, SAVE_BASE:PLAY_BASE].sum().item(), 0)    # pushed up

    def test_big_floors(self):
        """A big card (5+) that is never saved up for while unaffordable, or never played while
        playable, is pushed up; cheap cards are left alone."""
        import types
        import torch
        from rl.env import SAVE_BASE
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        B = 40
        cost = torch.zeros(20, dtype=torch.long)
        cost[5], cost[6] = 8, 2                                  # card 5: big, card 6: cheap
        opts = types.SimpleNamespace(card_cost=cost, big_card_cost=5, big_save_floor=0.05, big_play_floor=0.10,
                                     big_floor_coef=0.01)
        hand = torch.tensor([[5, 6, 6, 6, 6]] * B)
        for slot_playable in (False, True):
            mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
            mask[:, :SAVE_BASE - 1] = True
            if slot_playable:
                mask[:, PLAY_BASE:PLAY_BASE + 4 * CELLS] = True          # every card playable
            else:
                mask[:, SAVE_BASE] = True                              # saving up for slot 0 offered
                mask[:, PLAY_BASE + CELLS:PLAY_BASE + 4 * CELLS] = True  # slot 0 (the big card) can't be played
            logits = torch.zeros(B, N_ACTIONS)
            logits[:, SAVE_BASE] -= 12                                 # never saves up for it
            logits[:, PLAY_BASE:PLAY_BASE + CELLS] -= 12               # never plays it
            logits.requires_grad_(True)
            probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
            loss, save_low, play_low = train_selfplay.big_floor_term(probs, hand, mask, opts)
            loss.backward()
            if slot_playable:
                self.assertEqual((save_low, play_low), (0.0, 1.0))
                self.assertLess(logits.grad[:, PLAY_BASE:PLAY_BASE + CELLS].sum().item(), 0)
            else:
                self.assertEqual((save_low, play_low), (1.0, 0.0))
                self.assertLess(logits.grad[:, SAVE_BASE].sum().item(), 0)

    def test_place_shares(self):
        """Where it places some cards (logged, no push): uniform over a half of 15 rows puts
        1/3 at the back (5 rows) and 1/5 at the bridge (3 rows); a card not in hand: no entry.
        The tower tiles are on the enemy side, around its three towers."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        tower = train_selfplay.place_tiles("tower", "cpu").any(0).reshape(H, W)            # (one row per tower)
        self.assertTrue(tower[24:31].any() and not tower[:20].any())
        B = 4
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, :PLAY_BASE] = True
        mask[:, PLAY_BASE + CELLS:PLAY_BASE + CELLS + 15 * W] = True          # slot 1: its own half
        probs = torch.softmax(torch.zeros(B, N_ACTIONS).masked_fill(~mask, -1e9), -1)
        opts = types.SimpleNamespace(places={"golem_back": (9, train_selfplay.place_tiles("back", "cpu")),
                                             "golem_bridge": (9, train_selfplay.place_tiles("bridge", "cpu")),
                                             "hog_bridge": (8, train_selfplay.place_tiles("bridge_any", "cpu"))})
        self.assertEqual(int(train_selfplay.place_tiles("bridge", "cpu").sum()), 18)       # 2 bridges x 3 x 3
        self.assertEqual(int(train_selfplay.place_tiles("bridge_any", "cpu").sum()), 54)   # jumpers, fliers: 3 rows
        hand = torch.tensor([[1, 9, 2, 3, 4]] * B)                            # slot 1: the Golem (id 9)
        got = train_selfplay.place_shares(probs, hand, mask, opts)
        self.assertEqual(sorted(got), ["golem_back", "golem_bridge"])          # (no Hog Rider in hand)
        self.assertAlmostEqual(got["golem_back"], 10 / 270, places=4)    # 6 behind the king + 2 x 2 beside it
        self.assertAlmostEqual(got["golem_bridge"], 18 / 270, places=4)  # 2 bridges x 3 columns x 3 rows
        # X-Bow in range counts only the enemy towers still standing: on the own half, 42 tiles
        # (rows 13-14, 6 of row 12) reach a princess tower; with the left one (x 3500) down, the 23
        # that reach the right one (the 4 in the middle reach both)
        opts = types.SimpleNamespace(places={"xbow_in_range": (7, train_selfplay.place_tiles("xbow", "cpu"))})
        hand = torch.tensor([[1, 7, 2, 3, 4]] * B)
        scal = torch.ones(B, N_SCALARS)
        self.assertAlmostEqual(train_selfplay.place_shares(probs, hand, mask, opts, scal)["xbow_in_range"], 42 / 270, places=4)
        scal[:, 9] = 0.0
        self.assertAlmostEqual(train_selfplay.place_shares(probs, hand, mask, opts, scal)["xbow_in_range"], 23 / 270, places=4)
        self.assertEqual(train_selfplay.place_shares(probs, hand, mask, opts), {})      # (no tower HP given)

    def test_place_sums_at_once(self):
        """place_sums (every PLACES name in one matrix product) gives the one-name-at-a-time sums,
        with random chances, hands, legal tiles, decks and standing towers (and none given)."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        g = torch.Generator().manual_seed(4)
        kinds = sorted({k for _, k in train_selfplay.PLACES.values()})
        places = {f"p{i}_{k}": (5 + i % 4, train_selfplay.place_tiles(k, "cpu")) for i, k in enumerate(kinds * 2)}
        opts = types.SimpleNamespace(places=places)
        B, k1 = 64, 6
        mask = torch.rand(B, N_ACTIONS, generator=g) < 0.4
        mask[:, 0] = True
        probs = torch.softmax(torch.randn(B, N_ACTIONS, generator=g).masked_fill(~mask, -1e9), -1)
        hand = torch.randint(5, 9, (B, 5), generator=g)
        did = torch.randint(0, k1, (B,), generator=g)
        scal = torch.ones(B, N_SCALARS)
        scal[:, 8:11] = (torch.rand(B, 3, generator=g) < 0.6).float()
        for sc in (scal, None):
            new = train_selfplay.place_sums(probs, hand, mask, opts, sc, did, k1)
            old = train_selfplay.place_sums_slow(probs, hand, mask, opts, sc, did, k1)
            self.assertTrue(old[:, 1].sum() > 0)
            self.assertTrue(torch.allclose(new, old, rtol=1e-5, atol=1e-6), (new - old).abs().max())

    def test_xbow_floor(self):
        """X-Bow plays aimed away from the tiles that reach a tower are pushed toward them; the
        in-range tiles are the two rows before the river, and in each lane the outer three of the
        row behind them (the reach checked on the real engine: range + X-Bow's + tower's radius)."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        tiles = train_selfplay.xbow_tiles("cpu").reshape(H, W)
        self.assertTrue(tiles[13:15].all() and not tiles[:12].any())         # own half: rows 13-14 all,
        self.assertEqual([c for c in range(W) if tiles[12, c]], [2, 3, 4, 13, 14, 15])     # row 12 by the lanes
        self.assertTrue(tiles[13, 8] and tiles[13, 9])                       # the middle (engine: hits)
        B = 30
        opts = types.SimpleNamespace(big_floor_coef=0.01, xbow_coef=0.05, xbow_floor=0.3, xbow_id=7,
                                     xbow_tile_mask=tiles.reshape(-1))
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, :PLAY_BASE] = True
        mask[:, PLAY_BASE:PLAY_BASE + 15 * W] = True                         # slot 0: its own half
        logits = torch.zeros(B, N_ACTIONS)
        logits[:, PLAY_BASE + 12 * W:PLAY_BASE + 15 * W] -= 12              # never aims in range
        logits.requires_grad_(True)
        probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        hand = torch.tensor([[7, 1, 2, 3, 4]] * B)                           # slot 0: the X-Bow (id 7)
        loss, share = train_selfplay.xbow_floor_term(probs, hand, mask, opts)
        loss.backward()
        self.assertLess(share, 0.01)
        self.assertLess(logits.grad[:, PLAY_BASE + 13 * W:PLAY_BASE + 15 * W].sum().item(), 0)    # pushed there
        other = torch.tensor([[1, 2, 3, 4, 5]] * B)                          # no X-Bow in hand: nothing
        self.assertEqual(train_selfplay.xbow_floor_term(probs, other, mask, opts)[1], -1.0)

    def test_save_wakes_near_towers(self):
        """Saving up for a big win condition (tier 1), only an enemy coming within reach of a
        standing tower (7.5 tiles) wakes the player, not one crossing the river further off, nor
        one of its units dying; for a big spell (tier 2) the crossing wakes it, a unit dying not;
        banking (tier 0) and a normal wait still wake for both."""
        import copy
        import types
        from rl.engine import Unit
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        pl = types.SimpleNamespace(elixir=3.0, cost=[8, 2, 3, 4])
        towers = [Unit(id=5000003 + i, team=1, name="T", x=x, y=y, hp=3000, max_hp=3000, tower=True)
                  for i, (x, y) in enumerate(((9000, 29000), (3500, 25500), (14500, 25500)))]
        enemy = Unit(id=7, team=0, name="Knight", x=3500, y=15000, hp=1000, max_hp=1000)
        mine = Unit(id=8, team=1, name="Skeleton", x=9000, y=20000, hp=50, max_hp=50)
        b = types.SimpleNamespace(players=[pl, pl], played=[[], []], FIRST_PLAY_TICK=90, tick=500,
                                  free_elixir=lambda t: 3.0, units=towers + [enemy, mine], ability_units=lambda t: [])
        env.battle, env.views = b, [types.SimpleNamespace(arrived=False)] * 2

        def woken(save, move=None, kill=False, tier=1):
            env.save_to, env.save_tier = [None, save], [0, tier if save is not None else 0]
            b.units = towers + [enemy, mine]
            before = env._snapshot()
            now = [copy.copy(u) for u in b.units]
            if move:
                now[3].y = move
            if kill:
                now = now[:4]
            b.units = now
            return env._woken(1, before)
        self.assertFalse(woken(8, move=16500))      # saving: crossed the river, 9 tiles from the tower
        self.assertTrue(woken(None, move=16500))    # a normal wait: woken
        self.assertTrue(woken(8, move=18500))       # saving: now 7 tiles from a princess tower
        self.assertFalse(woken(8, kill=True))       # saving: one of its units died
        self.assertTrue(woken(None, kill=True))     # a normal wait: woken
        self.assertTrue(woken(9, move=16500, tier=0))       # banking: crossing the river wakes it
        self.assertTrue(woken(9, kill=True, tier=0))        # banking: one of its units dying too
        self.assertTrue(woken(6, move=16500, tier=2))       # a big spell: the crossing wakes it
        self.assertFalse(woken(6, kill=True, tier=2))       # ...one of its units dying doesn't
        from rl.env import SAVE_TIERS
        self.assertEqual((SAVE_TIERS["Golem"], SAVE_TIERS["Xbow"], SAVE_TIERS["Rocket"], SAVE_TIERS.get("InfernoTower", 0)),
                         (1, 1, 2, 0))
        # (the new families' win conditions, stage 7: named as the battle names them)
        self.assertEqual([SAVE_TIERS.get(c) for c in ("RoyalHogs", "RamRider", "GiantSkeleton")], [1, 1, 1])
        from rl.decks import LISTS, LIST_NAMES
        shown = [LIST_NAMES.get(n, n) for n in LISTS]
        self.assertTrue(set(LIST_NAMES) <= set(LISTS))
        self.assertEqual(len(set(shown)), len(shown))         # every list told apart by its shown name

    def test_ability_ready_ends_a_wait(self):
        """A champion's ability coming off cooldown ends a normal wait on that tick (the run stops
        there: _ability_cd_ticks; the button pressable now: _woken), not a save-up; one off
        cooldown that only lacks elixir is woken at that elixir (_afford_at)."""
        import types
        from rl.engine import EngineBattle, Unit
        from rl.env import TwoPlayerEnv

        def champ(cd_ms, check, cost):
            t = [-1] * 21
            t[9], t[10], t[19], t[20] = cd_ms, 10000, check, cost
            return Unit(id=9, team=1, name="ArcherQueen", x=9000, y=25000, hp=1000, max_hp=1000, timers=tuple(t))
        env = object.__new__(TwoPlayerEnv)
        pl = types.SimpleNamespace(elixir=4.0, cost=[8, 8, 8, 8])
        b = types.SimpleNamespace(players=[pl, pl], played=[[], []], FIRST_PLAY_TICK=90, tick=500, over=False,
                                  free_elixir=lambda t: 4.0, units=[champ(730, 3, 1)])
        b.ability_units = lambda t: EngineBattle.ability_units(b, t)
        env.battle, env.views = b, [types.SimpleNamespace(arrived=False)] * 2
        self.assertEqual(TwoPlayerEnv._ability_cd_ticks(b, 1), 15)          # 730 ms: 15 ticks
        self.assertIsNone(TwoPlayerEnv._ability_cd_ticks(b, 0))             # (no champion of its own)

        def woken(save):
            env.save_to, env.save_tier = [None, save], [0, 0]
            b.units = [champ(730, 3, 1)]
            before = env._snapshot()
            b.units = [champ(0, 0, 1)]                                      # off cooldown
            return env._woken(1, before)
        self.assertTrue(woken(None))
        self.assertFalse(woken(9))                                          # (saving up: only threats)
        env.save_to, env.save_tier = [None, None], [0, 0]
        b.units = [champ(0, 0, 6)]                                          # ready, 6 elixir, 4 free
        self.assertEqual(env._afford_at(1), 6.0)
        self.assertEqual(b.ability_units(1), [])

    def test_big_save_tracking(self):
        """Save-ups for big cards are counted: started, how they ended (reached / interrupted /
        battle over) and what the next decision was. Small cards' save-ups aren't."""
        import types
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        pl = types.SimpleNamespace(hand=["Golem", "Zap", "Knight", "Lightning"], cost=[8, 2, 3, 6])
        state = {"free": 3.0}
        env.battle = types.SimpleNamespace(players=[pl, pl], free_elixir=lambda t: state["free"])
        env.cards = types.SimpleNamespace(cost=lambda c: {"Golem": 8, "Zap": 2, "Knight": 3, "Lightning": 6}[c])
        env.enc = types.SimpleNamespace(save_cost=lambda b, t, s: pl.cost[s])
        env.save_track, env.save_log = [None, None], [{}, {}]
        env._track_save(0, ("save", 0))                 # save for the Golem at 3 elixir
        state["free"] = 5.0
        env._track_save(0, ("save", 0))                 # cut short at 5: saves for it again
        state["free"] = 6.0
        env._track_save(0, (2, 0, 0))                   # cut short again: plays the Knight
        env._track_save(0, ("save", 0))                 # a new one...
        state["free"] = 8.0
        env._track_save(0, (0, 0, 0))                   # ...gets there: plays the Golem
        env._track_save(0, ("save", 1))                 # (the Zap isn't big: not counted)
        env._track_save(0, ("save", 3))                 # a save for Lightning, still going at the end
        got = env.save_summary(0)
        g = got["Golem"]
        self.assertEqual((g["started"], g["reached"], g["interrupted"], g["ended"]), (3, 1, 2, 0))
        self.assertEqual((g["i_resaved"], g["i_other_card"], g["r_played_it"]), (1, 1, 1))
        self.assertEqual((got["Lightning"]["started"], got["Lightning"]["ended"]), (1, 1))
        self.assertNotIn("Zap", got)

    def test_deck_weights(self):
        """Training battles go mostly to the decks furthest below the mark (gap squared), every
        deck keeps its minimum; all at the mark or no exams: all alike (None). A weighted stage
        draws its decks that often."""
        import random
        from rl.decks import DeckStage
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        decks = ["A", "B", "C", "D"]
        exams = [{"A": 0.95, "B": 0.85, "C": 0.40, "D": 0.60}, {"A": 0.90, "B": 0.85, "C": 0.40, "D": 0.60}]
        w = train_selfplay.deck_weights(exams, decks, 0.8, 0.1, 2.0)
        self.assertEqual((w["A"], w["B"]), (0.1, 0.1))
        self.assertAlmostEqual(w["C"], 0.1 + 0.6 * 0.16 / 0.2, places=3)      # gaps .4 and .2, squared
        self.assertAlmostEqual(sum(w.values()), 1.0, places=2)
        self.assertIsNone(train_selfplay.deck_weights([{"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.9}], decks, 0.8, 0.1, 2.0))
        self.assertIsNone(train_selfplay.deck_weights([], decks, 0.8, 0.1, 2.0))
        stage = DeckStage.parse("mirror:Hog 2.6 Cycle|Golem Beatdown", CARDS)
        stage.weights = [0.1, 0.9]
        rng = random.Random(1)
        golem = sum(stage.sample(rng)[0].label == "Golem Beatdown" for _ in range(2000)) / 2000
        self.assertTrue(0.86 < golem < 0.94)

    def test_deck_scores(self):
        """A deck's exam score for the per-deck pass mark: its matchups averaged."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        got = train_selfplay.deck_scores({"Hog vs Hog": 0.9, "Golem vs Golem": 0.5, "Golem vs Hog": 0.7})
        self.assertEqual(got["Hog"], 0.9)
        self.assertAlmostEqual(got["Golem"], 0.6)
        self.assertEqual(train_selfplay.deck_scores(None), {})

    def test_spell_and_xbow_tracking(self):
        """A spell cast counts the enemy units in its area (a circle, or The Log's strip rolling
        toward the enemy) and whether it reaches a tower; one reaching neither is 'empty'. The
        opponent's X-Bows are timed from when they appear to when they are gone."""
        import types
        from rl.engine import Unit
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        foe = [Unit(id=1, team=1, name="Knight", x=3000, y=20000, hp=100, max_hp=100),
               Unit(id=2, team=1, name="Archer", x=4000, y=21000, hp=100, max_hp=100),
               Unit(id=3, team=1, name="PrincessTower", x=3500, y=25500, hp=3000, max_hp=3000, tower=True),
               Unit(id=4, team=0, name="Knight", x=3000, y=20000, hp=100, max_hp=100)]       # (its own: not counted)
        env.battle = types.SimpleNamespace(units=foe, tick=100)
        env.spell_log, env.enemy_xbows = [{}, {}], [{}, {}]
        env._track_spell(0, "Fireball", 3500, 20500)        # both enemy troops within 2.5 tiles, no tower
        env._track_spell(0, "Fireball", 9000, 10000)        # nothing there
        env._track_spell(0, "Rocket", 3500, 25500)          # on the tower
        env._track_spell(0, "Log", 3000, 17000)             # rolls up the lane: both troops within reach
        env._track_spell(0, "Knight", 3000, 17000)          # (not a spell: not counted)
        got = env.spell_summary(0)
        self.assertEqual(got["Fireball"], {"casts": 2, "units": 2, "empty": 1, "tower": 0, "blind": 0, "ahead": 0})
        self.assertEqual(got["Rocket"]["tower"], 1)
        self.assertEqual(got["Log"]["units"], 2)
        self.assertNotIn("Knight", got)
        xb = Unit(id=9, team=1, name="Xbow", x=3500, y=18000, hp=1000, max_hp=1000)
        env.battle.units = [xb]
        for tick in (200, 300, 400):                         # stands 10 s, then is gone
            env.battle.tick = tick
            env._track_xbows()
        env.battle.units, env.battle.tick = [], 900
        env._track_xbows()
        self.assertEqual(env.xbow_summary(0), [1, 10.0, 1])  # one X-Bow, 10 s, fell early
        self.assertEqual(env.xbow_summary(1), [0, 0, 0])

    def test_own_siege_stacked(self):
        """Measured only: each X-Bow / Mortar it plays, whether one of its own of that kind was
        standing then, whether one stood within 3 tiles of the new spot and whether the new one went
        1+ tile nearer the enemy than one, within 3 tiles to its side (a mirrored one counts;
        a refused play, another card, the other kind or the opponent's don't), and the share of the
        enemy's tower HP their units took (split with the other units on the tower)."""
        import types
        from rl.engine import MIRROR, Unit
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        env.cards = CARDS
        env.siege = [{n: [0, 0, 0, 0.0, 0] for n in TwoPlayerEnv.SIEGE} for _ in (0, 1)]
        units = []
        accept = [True]

        def play(team, slot, x, y):
            if accept[0]:
                units.append(Unit(id=len(units) + 1, team=team, name=hand[slot] if hand[slot] != MIRROR else "Xbow",
                                  x=x, y=y, hp=1000, max_hp=1000))
            return accept[0]
        hand = ["Xbow", "Knight", MIRROR, "Mortar"]
        env.battle = types.SimpleNamespace(units=units, players=[types.SimpleNamespace(hand=hand)] * 2,
                                           play=play, mirrored=lambda team: "Xbow")
        env._play_now(0, 0, 9000, 12000)                    # the first: none standing
        env._play_now(0, 0, 9000, 14000)                    # 2 tiles in front of it: standing, near, in front
        env._play_now(0, 2, 3000, 12000)                    # a mirrored one 6 tiles away: standing, not near
        env._play_now(0, 1, 9000, 13000)                    # a Knight: not counted
        env._play_now(0, 3, 9000, 13000)                    # a Mortar by the X-Bows: none of its own kind
        env._play_now(0, 3, 10000, 13000)                   # a Mortar beside it: standing and near
        env._play_now(1, 0, 9000, 12000)                    # the opponent's first, on ours: none of its own
        env._play_now(1, 0, 11000, 10000)                   # its second, 2 tiles nearer us: in front (its view)
        env._play_now(1, 0, 9000, 13000)                    # behind both of its own: standing, near, not in front
        accept[0] = False
        env._play_now(0, 0, 9000, 12500)                    # refused: not counted
        self.assertEqual(env.siege_summary(0), {"Xbow": [3, 2, 1, 0.0, 1], "Mortar": [2, 1, 1, 0.0, 0]})
        self.assertEqual(env.siege_summary(1), {"Xbow": [3, 2, 2, 0.0, 1]})
        for u in units:
            u.hp = 0                                        # (destroyed ones don't count as standing)
        accept[0] = True
        env._play_now(0, 0, 9000, 12000)
        self.assertEqual(env.siege_summary(0)["Xbow"], [4, 2, 1, 0.0, 1])
        # tower damage: an X-Bow and a Knight on a 3000-HP tower take 300 (a tenth of its side's
        # towers): half of that is the X-Bow's
        tower = Unit(id=100, team=1, name="PrincessTower", x=3500, y=25500, hp=2700, max_hp=3000, tower=True)
        xb = Unit(id=101, team=0, name="Xbow", x=3500, y=17000, hp=1000, max_hp=1000, target=100)
        kn = Unit(id=102, team=0, name="Knight", x=3500, y=24000, hp=600, max_hp=600, target=100)
        env.battle = types.SimpleNamespace(units=[tower, xb, kn], towers=[tower], tower_max=[3000])
        env._tower_ids, env.big_units = {100}, [set(), set()]
        before = {100: (1, "PrincessTower", -1, 3000), 101: (0, "Xbow", 100, 1000), 102: (0, "Knight", 100, 600)}
        env._big_damage(before)
        self.assertAlmostEqual(env.siege_summary(0)["Xbow"][3], 0.05)
        self.assertEqual(env.siege_summary(0)["Mortar"][3], 0.0)

    def test_spell_measured_at_landing(self):
        """A spell is measured when it lands: a flying one waits until its projectile is gone,
        and an enemy it killed on the way in still counts as reached."""
        import types
        from rl.engine import Unit
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        knight = Unit(id=1, team=1, name="Knight", x=3000, y=20000, hp=100, max_hp=100)
        env.battle = types.SimpleNamespace(units=[knight], tick=100, played=[[], []], effects=[])
        env.spell_log, env.spell_pending = [{}, {}], [[], []]
        env._queue_spell(0, "Fireball", 3000, 20000)
        before = env_snapshot = ({1: (1, 100, 20000, False, 0, 3000)}, None, None, None)
        env._check_spells(before)                          # not out of hand yet: still pending
        self.assertEqual(len(env.spell_pending[0]), 1)
        env.battle.played[0].append((110, "Fireball", 4))
        env.battle.effects = [(77, 4, 0, "FireballSpell", 9000, 5000, 0.0, 0.0, (3000, 20000))]
        env._check_spells(before)                          # flying: still pending
        self.assertEqual(env._pending_spell_fx(), [77])
        env.battle.effects, env.battle.units = [], []      # landed, and the Knight died from it
        env._check_spells(before)
        self.assertEqual(env.spell_pending[0], [])
        self.assertEqual(env.spell_summary(0)["Fireball"], {"casts": 1, "units": 1, "empty": 0, "tower": 0, "blind": 0, "ahead": 0})
        # Royal Delivery: measured only once its Royal Recruit is out near where it was dropped
        knight = Unit(id=5, team=1, name="Knight", x=4000, y=9000, hp=100, max_hp=100)
        env.battle.units = [knight]
        env._queue_spell(0, "RoyalDelivery", 4500, 9500)
        env.battle.played[0].append((130, "RoyalDelivery", 3))
        env._check_spells(({}, None, None, None))           # out of hand, the box still falling
        self.assertEqual(len(env.spell_pending[0]), 1)
        env.battle.units = [knight, Unit(id=6, team=0, name="DeliveryRecruit", x=4500, y=9500, hp=500, max_hp=500)]
        env._check_spells(({}, None, None, None))
        self.assertEqual(env.spell_summary(0)["RoyalDelivery"], {"casts": 1, "units": 1, "empty": 0, "tower": 0, "blind": 0, "ahead": 0})

    def test_viewer_opponent_shares_from_the_log(self):
        """(2026-12-17) Tooltips give the opponents' shares of the training battles from the log's
        "opponents" mix ({share:KIND}), never typed in: the bot check said "a fifth" while stage 8 had 5%."""
        import re
        js = (ROOT / "tools" / "viewer_metrics.js").read_text(encoding="utf-8")
        self.assertIn("{share:heuristic} of the battles", js)
        self.assertIn("{share:stage} of the", js)
        self.assertIsNone(re.search(r"\b(a|one) (half|third|fifth|tenth|quarter) of the (training )?battles", js, re.I))
        self.assertIn('.replace(/\\{share:(\\w+)\\}/g', (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8"))

    def test_exam_rows_sorted_by_snapshot_number_only(self):
        """(2026-12-17) No list of (snapshot number, exam results) pairs is sorted whole: a snapshot with two
        exam records would compare the results (dicts) and end the trainer."""
        import re
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        i = src.index('rows.append((int(m.group(1)), e["by_matchup"]))')
        self.assertIsNone(re.search(r"rows\.sort\(\)", src[i:i + 600]))
        self.assertIn("rows.sort(key=lambda r: r[0])", src[i:i + 600])
        rows = [(5, {"a": 1}), (3, {"b": 2}), (5, {"c": 3})]
        rows.sort(key=lambda r: r[0])                          # (what the trainer does: no error, order kept)
        self.assertEqual([r[1] for r in rows], [{"b": 2}, {"a": 1}, {"c": 3}])

    def test_ceiling_test_follows_a_battle_across_updates(self):
        """(2026-12-17) tools/ceiling_test.py: a saved decision gets the result of ITS battle - the next battle end
        in its worker slot, in the same update's piece or a later update's - and none across a restart or when the
        slot's battle clock ran backwards (a new battle began)."""
        sys.path.insert(0, str(ROOT / "tools"))
        import ceiling_test as ct

        def upd(it, segs):
            return {"it": it, "sid": np.array([s[0] for s in segs]), "n": np.array([s[1] for s in segs]),
                    "t_end": np.array([s[2] for s in segs]), "done": np.concatenate([s[3] for s in segs]),
                    "rew": np.concatenate([s[4] for s in segs]),
                    "row_seg": np.concatenate([np.full(len(s[5]), j) for j, s in enumerate(segs)]),
                    "row_at": np.concatenate([s[5] for s in segs]), "row_t_ms": np.concatenate([s[6] for s in segs])}

        def ends(n, **at):                  # (which rows end a battle, and with what result)
            d, r = np.zeros(n, bool), np.zeros(n, np.float32)
            for k, v in at.items():
                d[int(k[1:])], r[int(k[1:])] = True, v
            return d, r
        u1 = upd(1, [(1000, 6, 2000, *ends(6, r3=1.0), np.array([0, 3, 5]), np.array([100000, 170000, 1000])),
                     (2000, 4, 9000, *ends(4), np.array([1, 2]), np.array([5000, 7000]))])
        u2 = upd(2, [(1000, 5, 60000, *ends(5), np.array([0, 4]), np.array([2500, 50000])),
                     (2000, 4, 30000, *ends(4, r1=-1.0), np.array([0, 1, 3]), np.array([9500, 12000, 800]))])
        u3 = upd(3, [(1000, 5, 4000, *ends(5, r2=-1.0), np.array([1, 4]), np.array([70000, 3000])),
                     (2000, 4, 20000, *ends(4), np.array([0]), np.array([100]))])
        (z1, b1), (z2, b2), (z3, b3) = ct.results_of([u1, u2, u3])
        self.assertEqual(z1[:3].tolist(), [1.0, 1.0, -1.0])            # slot 1000: battle A, then B's first decision
        self.assertTrue(b1[0] == b1[1] != b1[2])
        self.assertEqual(z2[:2].tolist(), [-1.0, -1.0])                # B goes on through update 2...
        self.assertEqual((z3[0], b3[0], b2[0]), (-1.0, b1[2], b1[2]))  # ...and ends in update 3: one battle id
        self.assertEqual(z1[3:].tolist() + z2[2:4].tolist(), [-1.0] * 4)   # slot 2000's battle ends in update 2
        self.assertTrue(np.isnan(z2[4]) and np.isnan(z3[1]) and np.isnan(z3[2]))   # clock ran backwards / never ended
        (y1, _), _, _ = ct.results_of([u1, u2, u3], breaks=[2])        # a restart at update 2: nothing followed into it
        self.assertTrue(np.isnan(y1[2]) and np.isnan(y1[3]))
        sp = ct.split_of(np.arange(2000))
        self.assertTrue(0.6 < (sp == 0).mean() < 0.8 and (sp == 1).any() and (sp == 2).any())
        self.assertEqual(ct.split_of(np.array([-1]))[0], -1)

    def test_dump_rows_saves_a_sample(self):
        """(2026-12-17, measuring only) --dump-rows: N decisions of each rollout piece saved with the pieces'
        battle-end marks; off by default; stops at its size limit."""
        import tempfile, types
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay as ts
        from rl.env import OBS_KEYS
        rng = np.random.default_rng(0)

        def seg(n, sid):
            return {"obs": {k: (rng.random((n, 3)).astype(np.float32) if i % 2 else rng.integers(0, 9, (n, 2)))
                            for i, k in enumerate(OBS_KEYS)},
                    "act": np.arange(n), "val": rng.random(n).astype(np.float32), "logp": rng.random(n),
                    "mask": rng.integers(0, 255, (n, 4)).astype(np.uint8), "t_ms": np.arange(n) * 500, "t_end": n * 500,
                    "last_val": 0.25, "done": np.arange(n) == n - 2, "rew": (np.arange(n) == n - 2).astype(np.float32),
                    "deck": ["Hog 2.6 Cycle"] * n, "dmg": np.zeros(n, np.float32), "nxt": np.zeros(n, np.int16),
                    "nwhere": np.zeros(n, np.int8), "nwhen": np.zeros(n, np.int8), "sid": sid}
        segs = [seg(10, 1000), seg(3, 1001), seg(7, 2000)]
        with tempfile.TemporaryDirectory() as tmp:
            a = types.SimpleNamespace(dump_rows=0, dump_dir=tmp, dump_max_gb=8.0)
            self.assertIsNone(ts.dump_rows(segs, 5, a))                       # off by default
            a.dump_rows = 4
            self.assertIsNotNone(ts.dump_rows(segs, 5, a, wait=True))
            with np.load(Path(tmp) / "rows_000005.npz") as z:
                self.assertEqual(len(z["row_act"]), 4 + 3 + 4)               # a short piece gives all it has
                self.assertEqual(list(z["seg_sid"]), [1000, 1001, 2000])
                self.assertEqual(list(z["seg_n"]), [10, 3, 7])
                self.assertEqual(len(z["done"]), 20)
                self.assertEqual(int(z["done"].sum()), 3)
                for k in OBS_KEYS:
                    self.assertEqual(len(z["obs_" + k]), 11)
                at, sg = z["row_at"], z["row_seg"]
                self.assertTrue(np.array_equal(z["row_act"], at))             # (act was the row's own index)
                self.assertTrue(np.allclose(z["obs_" + OBS_KEYS[1]][0], segs[0]["obs"][OBS_KEYS[1]][at[0]], atol=1e-3))
                self.assertEqual(int(sg[-1]), 2)
            a.dump_max_gb = 0.0                                               # at its limit: nothing more
            self.assertIsNone(ts.dump_rows(segs, 6, a))
            self.assertFalse((Path(tmp) / "rows_000006.npz").exists())

    def test_gpu_out_of_memory_check(self):
        """(2026-12-17) The measuring passes skip an update on a GPU out-of-memory - torch's own error or
        a CUDA 'out of memory' from a kernel (what ended training at 28874) - and only on that."""
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        oom = train_selfplay.gpu_out_of_memory
        self.assertTrue(oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")))
        self.assertTrue(oom(torch.AcceleratorError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation'")))
        self.assertFalse(oom(RuntimeError("CUDA error: an illegal memory access was encountered")))
        self.assertFalse(oom(ValueError("out of memory")))
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertIn("if not gpu_out_of_memory(e):", src)     # (the measuring block catches it)

    def test_spell_cast_ahead_of_a_play(self):
        """(2026-12-17) A spell cast where no enemy unit stood is 'blind'; it counts 'ahead' when it
        lands on an enemy unit placed after the cast - not one that was already on the board and
        walked in, and not a cast that had a target to begin with."""
        import types
        from rl.engine import Unit
        from rl.env import TwoPlayerEnv
        env = object.__new__(TwoPlayerEnv)
        walker = Unit(id=1, team=1, name="Knight", x=3000, y=26000, hp=100, max_hp=100)     # far from the cast
        env.battle = types.SimpleNamespace(units=[walker], tick=100, played=[[], []], effects=[])
        env.spell_log, env.spell_pending = [{}, {}], [[], []]
        snap = ({}, None, None, None)
        land = lambda: (env.battle.played[0].append((env.battle.tick, "Fireball", 4)), env._check_spells(snap))  # noqa: E731
        env._queue_spell(0, "Fireball", 3000, 20000)                      # 1: empty area; a new unit lands in it
        env.battle.units = [walker, Unit(id=2, team=1, name="Giant", x=3000, y=20000, hp=900, max_hp=900)]
        land()
        env._queue_spell(0, "Fireball", 9000, 20000)                      # 2: empty area; the old Knight walks in
        env.battle.units = [Unit(id=1, team=1, name="Knight", x=9000, y=20000, hp=100, max_hp=100)]
        land()
        env._queue_spell(0, "Fireball", 9000, 20000)                      # 3: the Knight there at the cast
        env.battle.units.append(Unit(id=3, team=1, name="Archer", x=9000, y=20500, hp=100, max_hp=100))
        land()
        got = env.spell_summary(0)["Fireball"]
        self.assertEqual((got["casts"], got["blind"], got["ahead"]), (3, 2, 1))
        # a unit placed after the cast that the spell killed on landing still counts
        env.spell_log, env.battle.units = [{}, {}], []
        env._queue_spell(0, "Fireball", 3000, 20000)
        env.battle.played[0].append((300, "Fireball", 4))
        env._check_spells(({7: (1, 50, 20000, False, 0, 3000)}, None, None, None))       # id 7 died, inside the area
        self.assertEqual(env.spell_summary(0)["Fireball"]["ahead"], 1)

    def test_spell_aim_floor(self):
        """The spell-aim floor: the share of a spell's chance on tiles from which it reaches an
        enemy (a Fireball circle around it; The Log's strip rolling up the rows), pushed up when
        below the floor."""
        import types
        import torch
        from rl.env import Vocab
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        vocab = Vocab(CARDS)
        k = train_selfplay.spell_kernels(vocab, "cpu")
        fb, log = vocab.card_id["Fireball"], vocab.card_id["Log"]
        B = 2
        grid = torch.zeros(B, GRID_C, H, W)
        grid[:, 4, 20, 5] = 0.6                                    # one enemy troop (its HP) at row 20, column 5
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, 0] = True
        mask[:, PLAY_BASE:PLAY_BASE + CELLS] = True                # slot 0: anywhere
        logits = torch.zeros(B, N_ACTIONS, requires_grad=True)
        probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        opts = types.SimpleNamespace(spell_kernels=k, spell_aim_floor=0.5, spell_aim_coef=0.01)
        loss, shares = train_selfplay.spell_aim_term(probs, grid, torch.tensor([[fb, 0, 0, 0, 0]] * B), mask, opts)
        n_reach = sum(1 for r in range(H) for c in range(W) if (r - 20) ** 2 + (c - 5) ** 2 <= 9)   # radius 2.5 + 0.5
        self.assertAlmostEqual(shares["aim_Fireball"], n_reach / CELLS, places=4)
        loss.backward()
        self.assertGreater(-logits.grad[0, PLAY_BASE + 20 * W + 5].item(), 0)   # pushed toward the enemy
        # The Log cast at row 12 rolls up to row ~22: it reaches the enemy at row 20; cast at row 21 it doesn't
        _, s2 = train_selfplay.spell_aim_term(probs.detach(), grid, torch.tensor([[log, 0, 0, 0, 0]] * B), mask, opts)
        self.assertIn("aim_Log", s2)
        _, kk, R, gnd_only = k[log]
        self.assertEqual(kk[0, 0, R + 8, R].item(), 1.0)          # 8 rows ahead: in its strip
        self.assertEqual(kk[0, 0, R - 1, R].item(), 0.0)          # behind it: not
        # ground-only spells (from the game's data): The Log and Earthquake, not Fireball or Zap
        self.assertTrue(gnd_only)
        self.assertTrue(k[vocab.card_id["Earthquake"]][3])
        self.assertFalse(k[fb][3] or k[vocab.card_id["Zap"]][3])
        # a flying enemy is a target for Fireball but not for The Log (the decision is left out)
        air = torch.zeros(B, GRID_C, H, W)
        air[:, 5, 20, 5] = 0.6
        hand_log = torch.tensor([[log, 0, 0, 0, 0]] * B)
        self.assertIn("aim_Fireball", train_selfplay.spell_aim_term(probs.detach(), air, torch.tensor([[fb, 0, 0, 0, 0]] * B), mask, opts)[1])
        self.assertEqual(train_selfplay.spell_aim_term(probs.detach(), air, hand_log, mask, opts)[1], {})
        air[:, 4, 20, 5] = 0.6                                     # and with a ground troop there too, it is
        self.assertIn("aim_Log", train_selfplay.spell_aim_term(probs.detach(), air, hand_log, mask, opts)[1])
        # a healthy tower is no target (the decision is left out); a low one (<= 1000 HP) is
        tower = torch.zeros(B, GRID_C, H, W)
        tower[:, 7, 25, 3] = 3.0                                   # 3000 HP
        hand_fb = torch.tensor([[fb, 0, 0, 0, 0]] * B)
        self.assertEqual(train_selfplay.spell_aim_term(probs.detach(), tower, hand_fb, mask, opts)[1], {})
        tower[:, 7, 25, 3] = 0.8                                   # 800 HP
        self.assertIn("aim_Fireball", train_selfplay.spell_aim_term(probs.detach(), tower, hand_fb, mask, opts)[1])
        # a healthy tower beside a troop: tiles that would only hit the tower are left out of the
        # share (neutral), so it reads the troop's tiles out of the tiles that aren't the tower's only
        both = grid.clone()
        both[:, 7, 5, 15] = 3.0                                    # a healthy tower far from the troop
        _, s3 = train_selfplay.spell_aim_term(probs.detach(), both, hand_fb, mask, opts)
        n_tower = sum(1 for r in range(H) for c in range(W) if (r - 5) ** 2 + (c - 15) ** 2 <= 9)
        self.assertAlmostEqual(s3["aim_Fireball"], n_reach / (CELLS - n_tower), places=4)
        # measured only (no coefficient): the same share, kept as (sum, count) to read later
        off = types.SimpleNamespace(spell_kernels=k, spell_aim_floor=0.5, spell_aim_coef=0.0)
        l0, s0 = train_selfplay.spell_aim_term(probs, both, hand_fb, mask, off)
        tot, cnt = (float(x) for x in s0["aim_Fireball"])
        self.assertAlmostEqual(tot / cnt, s3["aim_Fireball"], places=6)
        self.assertFalse(l0.requires_grad)
        self.assertEqual(float(train_selfplay.spell_aim_term(probs, tower * 0, hand_fb, mask, off)[1]["aim_Fireball"][1]), 0)
        # and the floor's push leaves a tower-only tile alone (no gradient toward or away from it)
        lg = torch.zeros(B, N_ACTIONS, requires_grad=True)
        pr = torch.softmax(lg.masked_fill(~mask, -1e9), -1)
        loss3, _ = train_selfplay.spell_aim_term(pr, both, hand_fb, mask, opts)
        loss3.backward()
        self.assertLess(-lg.grad[0, PLAY_BASE + 5 * W + 15].item(), 1e-9 + abs(lg.grad[0, PLAY_BASE + 0].item()))
        self.assertGreater(-lg.grad[0, PLAY_BASE + 20 * W + 5].item(), 0)

    def test_place_floor(self):
        """The temporary placement floor (Goblin Barrels on a tower): below its floor, the chance
        on the tower's tiles is pushed up; with the push at 0 (or over) nothing; and the push
        fades to 0 after --place-floor-until."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import Vocab
        train_selfplay.torch = torch
        vocab = Vocab(CARDS)
        barrel = vocab.card_id["GoblinBarrel"]
        places = {"barrel_tower": (barrel, train_selfplay.place_tiles("tower", "cpu"))}
        B = 2
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, 0] = True
        mask[:, PLAY_BASE:PLAY_BASE + CELLS] = True
        scalars = torch.ones(B, 40)                                # every enemy tower standing
        hand = torch.tensor([[barrel, 0, 0, 0, 0]] * B)
        logits = torch.zeros(B, N_ACTIONS, requires_grad=True)
        probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        opts = types.SimpleNamespace(places=places, place_floor_ids={"barrel_tower": 0.3}, place_coef_now=0.02)
        loss = train_selfplay.place_floor_term(probs, hand, mask, opts, scalars)
        self.assertGreater(loss.item(), 0)                         # ~5% by chance: below 30%
        loss.backward()
        on = places["barrel_tower"][1].any(0).nonzero()[0].item()
        off = (~places["barrel_tower"][1].any(0)).nonzero()[0].item()
        self.assertGreater(-logits.grad[0, PLAY_BASE + on].item(), 0)     # toward a tower tile
        self.assertLess(-logits.grad[0, PLAY_BASE + off].item(), 0)      # away from the rest
        opts.place_coef_now = 0.0
        self.assertEqual(train_selfplay.place_floor_term(probs, hand, mask, opts, scalars).item(), 0.0)

    def test_card_save_floor(self):
        """A save floor for one card (the Golem): its "save up for it" chance, when offered, is
        pushed up below the floor and left alone above it; other cards aren't affected."""
        import types
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.env import SAVE_BASE
        train_selfplay.torch = torch
        B = 3
        mask = torch.zeros(B, N_ACTIONS, dtype=torch.bool)
        mask[:, 0] = True
        mask[:, SAVE_BASE + 1] = True                              # save for slot 1 offered
        hand = torch.tensor([[1, 9, 2, 3, 4]] * B)                 # slot 1: the Golem (id 9)
        opts = types.SimpleNamespace(card_save_ids={9: 0.06}, card_save_coef=0.01)
        for save_logit, pushed in ((-6.0, True), (0.0, False)):    # ~0.25% vs 50% chance
            logits = torch.zeros(B, N_ACTIONS)
            logits[:, SAVE_BASE + 1] = save_logit
            logits.requires_grad_(True)
            probs = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
            loss = train_selfplay.card_save_term(probs, hand, mask, opts)
            if pushed:
                loss.backward()
                self.assertLess(logits.grad[:, SAVE_BASE + 1].sum().item(), 0)   # pushed up
            else:
                self.assertEqual(float(loss), 0.0)
        other = types.SimpleNamespace(card_save_ids={9: 0.06}, card_save_coef=0.01)
        self.assertEqual(float(train_selfplay.card_save_term(probs, torch.tensor([[1, 2, 3, 4, 5]] * B), mask, other)), 0.0)

    def test_card_counts(self):
        """Each battle counts how often each card of its deck was played, 0 for one never played."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        got = train_selfplay._card_counts(["Golem", "Lightning", "Tornado"], [(10, "Lightning", 6), (90, "Lightning", 6)])
        self.assertEqual(got, {"Golem": 0, "Lightning": 2, "Tornado": 0})

    def test_viewer_start_lines(self):
        """Each training start logs its settings and CHANGES; the viewer marks, at that start's
        first update, every setting that differs from the start before (not those with lines of
        their own, not the run's name, not one just added: its CHANGES entry is its line) and every
        change new since then."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        rows = [{"start": 0, "settings": {"name": "x", "lr": 0.0003, "card_floor": 0.005}, "changes": {"a": "A"}},
                {"it": 0, "episodes": 1, "steps": 10, "sps": 10},
                {"start": 1, "settings": {"name": "y", "lr": 0.0001, "card_floor": 0.01, "new_flag": True},
                 "changes": {"a": "A", "b": "B", "graph-learn": "speed only: no line"}},
                {"it": 1, "episodes": 1, "steps": 10, "sps": 10}]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        self.assertEqual([e["what"] for e in rs.events], ["Learning rate 0.0003 → 0.0001 (smaller, steadier steps)", "B"])
        self.assertTrue(all(e["it"] == 1 for e in rs.events))

    def test_viewer_line_for_a_changed_number(self):
        """A change logged under the same name with another number in its text ("in the next 5 s" -> "10 s") gets a line of its own at
        that start, and each line keeps the text of its time; a line only reworded gets none (user 2026-12-27: the next card's
        10 s had no line at 641)."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        on = {"name": "x", "aux_next": 0.15}
        say = lambda s, b: {"aux-next": f"Guesses the next card in the next {s} s", "b": b}  # noqa: E731
        rows = [{"start": 0, "settings": {"name": "x", "aux_next": 0.0}, "changes": {}}]
        for it, (s, b) in enumerate(((5, "All 20 decks, long"), (10, "20 decks"), (5, "20 decks"), (5, "20 decks")), 1):
            rows += [{"it": it - 1, "episodes": 1, "steps": 10, "sps": 10}, {"start": it, "settings": on, "changes": say(s, b)}]
        rows.append({"it": 4, "episodes": 1, "steps": 10, "sps": 10})
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        lines = [(e["it"], e["what"]) for e in rs._events()]
        text = "Guesses the next card in the next {} s".format
        self.assertEqual([x for x in lines if x[1].startswith("Guesses")], [(1, text(5)), (2, text(10)), (3, text(5))])
        self.assertEqual([x for x in lines if "decks" in x[1]], [(1, "20 decks")])

    def test_viewer_exam_eta_early(self):
        """An exam's finish early on leans on the usual length, not its slow first minutes (a 26-minute
        exam read ~52 at 56 of 1458 battles, right after a start); near its end, its own pace."""
        import json
        import tempfile
        import time
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "exam.jsonl").write_text("".join(json.dumps({"seconds": 1560}) + "\n" for _ in range(3)), encoding="utf-8")
            rs = viewer.RunStats(run)
            now = time.time()
            for done, ago, lo, hi in ((56, 125, 1500, 1800), (1400, 1500, 1540, 1620)):
                (run / "exam_now.json").write_text(json.dumps({"player": "snap_026100.pt", "games": 1458, "done": done,
                                                               "started": now - ago, "time": now}), encoding="utf-8")
                eta = rs._exam_now()["eta"] - (now - ago)
                self.assertTrue(lo <= eta <= hi, (done, eta))

    def test_viewer_one_line_per_change(self):
        """A start that trained no update (it died, the restart fell back) draws no lines: the next
        start is compared with the one before it (still-boost drew two, 25715 and 25731); and a
        CHANGES line that says a setting's change hides that setting's own line (--teach 4 -> 0)."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        upd = lambda it: {"it": it, "episodes": 1, "steps": 10, "sps": 10}      # noqa: E731
        rows = [{"start": 0, "settings": {"name": "x", "teach": 4}, "changes": {}}, upd(0),
                {"start": 1, "settings": {"name": "x", "teach": 4}, "changes": {"boost": "Boost"}},
                {"start": 1, "settings": {"name": "x", "teach": 4}, "changes": {}}, upd(1), upd(2),
                {"start": 3, "settings": {"name": "x", "teach": 0}, "changes": {"boost": "Boost", "teachers-off": "Off"}},
                upd(3)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        self.assertEqual([(e["it"], e["what"]) for e in rs._events()], [(3, "Boost"), (3, "Off")])
        # a feature switched off draws one line: its own options' changes are left out (user 2026-12-13:
        # "--mirror-on plays -> all" and "--mirror-rest 0.1 -> 0" beside "--mirror 1 -> 0")
        on = {"name": "x", "mirror": 1.0, "mirror_on": "plays", "mirror_rest": 0.1}
        off = {"name": "x", "mirror": 0.0, "mirror_on": "all", "mirror_rest": 0.0}
        rows = [{"start": 0, "settings": on, "changes": {}}, upd(0), {"start": 1, "settings": off, "changes": {}}, upd(1)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        self.assertEqual([(e["it"], e["what"]) for e in rs._events()], [(1, "Mirror training off")])
        # a roll back draws its own line; not a second one when a CHANGES line at that start says it
        note = lambda at, n: {"note": "network rolled back", "rolled_back": f"rollback_snap_{n:06d}.pt", "at_update": at}  # noqa: E731
        rows = [{"start": 0, "settings": on, "changes": {}}, upd(0),
                {"start": 1, "settings": on, "changes": {"fix": "Rolled back to 0: a fix"}}, note(1, 0), upd(1),
                {"start": 2, "settings": on, "changes": {"fix": "Rolled back to 0: a fix"}}, note(2, 1), upd(2)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        self.assertEqual([(e["it"], e["what"]) for e in rs._events()],
                         [(1, "Rolled back to 0: a fix"), (2, "Rolled back to snapshot 1")])

    def test_viewer_requests_time_out(self):
        # (2026-12-14: a page stopped updating; a /stats request that never answers must not hold
        # the page's polling for good)
        import re
        page = viewer_page()
        for call in re.findall(r'fetch\("/stats"[^;]*;', page):
            self.assertIn("AbortSignal.timeout(", call)
        self.assertTrue(re.search(r'fetch\("/stats"', page))

    def test_viewer_metrics_file_reads(self):
        """tools/viewer_metrics.js is one array literal the page reads as an expression (an open page
        swaps in a changed copy without a refresh, user 2026-12-14): a copy that doesn't read would
        leave a fresh page with no graphs."""
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("no node here")
        js = ("const fs = require('fs'); const pct = v => v;"
              "const m = new Function('pct', 'return (' + fs.readFileSync(process.argv[1], 'utf8') + '\\n)')(pct);"
              "if (!Array.isArray(m) || !m.every(g => typeof g[0] === 'string' && Array.isArray(g[1]))) process.exit(3);"
              "console.log(m.reduce((a, g) => a + g[1].length, 0));")
        r = subprocess.run([node, "-e", js, str(ROOT / "tools" / "viewer_metrics.js")], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertGreater(int(r.stdout.strip()), 50)

    def test_viewer_training_flag_without_new_rows(self):
        """The page's "no new rows" answer also says whether training runs: a stopped trainer writes
        no rows, and without it the page kept the old flag and showed "Next result" through a stop
        (user 2026-12-13)."""
        import json
        import tempfile
        import threading
        import types
        import urllib.request
        from http.server import ThreadingHTTPServer
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        rows = [{"start": 0, "settings": {"name": "x"}, "changes": {}}, {"it": 0, "episodes": 1, "steps": 10, "sps": 10}]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            old = viewer.training_running
            viewer.training_running = lambda run: False
            srv = ThreadingHTTPServer(("127.0.0.1", 0), viewer.make_handler(None, types.SimpleNamespace(run=tmp, speed=1)))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}/stats"
                first = json.loads(urllib.request.urlopen(url, timeout=30).read())
                self.assertIs(first["training"], False)
                again = json.loads(urllib.request.urlopen(f"{url}?v={first['version']}&since={first['seq']}",
                                                          timeout=30).read())
                self.assertTrue(again.get("same"))
                # (the graphs: their version on both answers, /metrics serves them, the page has them in)
                self.assertEqual(first["metrics_ver"], viewer.metrics_ver())
                self.assertEqual(again["metrics_ver"], viewer.metrics_ver())
                base = f"http://127.0.0.1:{srv.server_address[1]}"
                got = json.loads(urllib.request.urlopen(base + "/metrics", timeout=30).read())
                self.assertEqual(got["version"], viewer.metrics_ver())
                self.assertIn('{key: "exam8"', got["js"])
                page = urllib.request.urlopen(base + "/", timeout=30).read().decode("utf-8")
                for mark in ("/*METRICS*/[]", "__METRICS_VER__", "__SPEED__"):
                    self.assertNotIn(mark, page)
                self.assertIn('{key: "exam8"', page)
                self.assertIs(again["training"], False)
                self.assertEqual([x["trainer"]["running"] for x in (first, again)], [False, False])         # (no such run)
            finally:
                srv.shutdown()
                srv.server_close()
                viewer.training_running = old
        page = viewer_page()
        same = page[page.index("if (r.same) {"):][:400]
        self.assertIn("training: r.training, trainer: r.trainer", same)   # (the page takes it)
        self.assertLess(page.index("showState(runState(lastStats"), page.index("if (!flipped && !swapped"))  # (before it leaves early)

    def test_paused_exam_keeps_its_battles_in_view(self):
        """Training stopped in the middle of a stage exam: the page still says how far it is, without a time (user 2026-12-27)."""
        import tempfile
        import types
        from unittest import mock
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        with tempfile.TemporaryDirectory() as tmp:
            half = Path(tmp) / "exam_partial"
            half.mkdir()
            st = types.SimpleNamespace(folder=Path(tmp), _start_prev={"settings": {"exam_games": 600}})
            with mock.patch.object(viewer, "training_running", lambda run: False):
                self.assertIsNone(viewer.RunStats._half_exam(st))
                (half / "snap_000425_0123456789ab.jsonl").write_text("{}\n" * 179, encoding="utf-8")
                self.assertEqual(viewer.RunStats._half_exam(st), {"player": "snap_000425.pt", "done": 179, "games": 600})
            for running in (True, None):                                    # (exam_now.json tells then)
                with mock.patch.object(viewer, "training_running", lambda run: running):
                    self.assertIsNone(viewer.RunStats._half_exam(st))
        page = viewer_page()
        self.assertEqual((ROOT / "tools" / "viewer.py").read_text(encoding="utf-8").count('"exam_half": '), 2)    # (full answer and unchanged answer)
        self.assertIn("exam_half: r.exam_half", page)
        self.assertIn("resultLine({sn: snapOf(half), done: half.done, games: half.games}, null)", page)

    def test_tabs_show_and_playable_cards_look_alike(self):
        """The tab row shows whenever a tab adds something to the first one: with Decks & cards alone too (2026-12-27: it was
        hidden). A card that can be played has the same green outline whether plain, evolved or a hero."""
        import json
        import shutil
        import subprocess
        html = viewer_page()
        css = [ln.strip() for ln in html.splitlines() if ln.strip().startswith(".card") and "border-color" in ln]
        self.assertEqual(css, [".card.ready { opacity: 1; border-color: var(--ok); }"])
        self.assertIn("box.hidden = !tabsShown(decks);", html)
        if not shutil.which("node"):
            self.skipTest("no node")
        code = "".join(ln + "\n" for ln in html.splitlines() if ln.startswith(("const CARDS_TAB =", "const tabsShown =")))
        js = code + 'console.log(JSON.stringify([[], ["Hog EQ"], [CARDS_TAB], ["Hog EQ", "LavaLoon"], ["Deck families", "Human decks", CARDS_TAB]].map(tabsShown)));'
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
        self.assertEqual(out, [False, False, True, True, True])
        # (each section of graphs is on exactly one of the tabs, and all together in a run without them)
        line = next(ln for ln in html.splitlines() if "const onTab = group =>" in ln)
        js = "const at = (grouped, onCards, onLayers) => {" + line + 'return ["Progress", "Layers", "ends"].map(onTab)};' \
            "console.log(JSON.stringify([at(true, false, false), at(true, true, false), at(true, false, true), at(false, false, false)]));"
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
        self.assertEqual(out, [[True, False, True], [False, False, False], [False, True, False], [True, True, True]])

    def test_page_says_whether_training_runs(self):
        """Beside "Training · run5": running, paused, at the checks before a start, starting, or without an update for
        long (user 2026-12-27: "so i know when it actually is"). The server tells them apart by the programs running."""
        import json
        import shutil
        import subprocess
        import types
        from unittest import mock
        sys.path.insert(0, str(ROOT / "tools"))
        import psutil
        import viewer
        prog = lambda *c, at=5.0: types.SimpleNamespace(info={"name": "python.exe", "cmdline": ["python", "-I", *c], "create_time": at})   # noqa: E731
        train, tool = prog("examples/train_selfplay.py", "--name", "r9"), prog("tools/restart_at_snapshot.py", "--run", "r9", "--files", "train_selfplay.py")
        other = prog("examples/train_selfplay.py", "--name", "r8")
        alone, check = prog("watch\\rehearse.py"), prog("C:/x/watch/restart_checks.py")        # (checks on their own, 2026-12-28: it said only "Paused")
        for procs, want in (([other], [False, None, False]), ([tool, other], [False, None, True]), ([tool, train], [True, 5.0, False]), ([train], [True, 5.0, False]),
                            ([other, alone], [False, None, True]), ([train, alone], [True, 5.0, False]), ([check], [False, None, True])):
            viewer._TRAINING_SEEN.pop("r9", None)
            with mock.patch.object(psutil, "process_iter", lambda *a, **k: iter(procs)):
                self.assertEqual(list(viewer.training_state("r9").values()), want)
                self.assertIs(viewer.training_running("r9"), want[0])
        viewer._TRAINING_SEEN.pop("r9", None)
        # (when the checks end: as long as the newest passed ones about as large took, past midnight too; not told before their size is)
        import tempfile
        import time
        run = lambda day, at, n, end="": f"{day} {at} check 1: python x\n" + (f"3 of 9 tests passed before, 1 failed last time, {n} others to run\n" if n is not None else "") + end  # noqa: E731
        past = (run("2026-12-27", "11:58:00 PM", 340, "12:10:00 AM check passed\n") + run("2026-12-28", "01:00:00 AM", 350, "01:06:00 AM check passed\n") +
                run("2026-12-28", "02:00:00 AM", 349, "02:01:00 AM check failed (exit 1)\n") + run("2026-12-28", "03:00:00 AM", 12, "03:00:40 AM check passed\n"))
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "x.log"
            self.assertIsNone(viewer.checks_end(log))
            for new, want in ((run("2026-12-29", "01:00:00 AM", 352), "01:06:00"), (run("2026-12-29", "01:00:00 AM", 14), "01:00:40"),
                              (run("2026-12-29", "01:00:00 AM", None), None), (run("2026-12-29", "01:00:00 AM", 150), None), ("", None)):
                log.write_text(past + new, encoding="utf-8")
                end = viewer.checks_end(log)
                self.assertEqual(end and time.strftime("%H:%M:%S", time.localtime(end)), want)
        if not shutil.which("node"):
            self.skipTest("no node")
        html = viewer_page()
        code = html[html.index("function runState("):html.index("function showState(")]
        js = code + """
const at = new Date(2026, 11, 27, 15, 50).getTime() / 1000, T = (running, began, checks) => ({running, began, checks});
console.log(JSON.stringify([{trainer: T(false), updated: at, now: at + 600}, {trainer: T(false), updated: at, now: at + 86400},
  {trainer: T(false, null, true), updated: at, now: at + 60}, {trainer: T(false), updated: null, now: at}, {trainer: T(true, at + 60), updated: at, now: at + 90},
  {trainer: T(true, at - 900), updated: at, now: at + 300}, {trainer: T(true, at - 900), updated: at, now: at + 720},
  {trainer: T(null), updated: at, now: at}, {updated: at, now: at},
  ...[300, -40].map(s => ({trainer: {...T(false, null, true), checks_end: at + s}, updated: at, now: at}))].map(d => runState(d, 70))));"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
        self.assertEqual([x and x[1] for x in out], ["Paused", "Paused", "Paused · checks before starting",
                         "Not started", "Starting", "Running", "No update for 12 min", None, None,
                         "Paused · checks before starting · done ~3:55 PM", "Paused · checks before starting · done soon"])
        self.assertEqual([x and x[0] for x in out], ["off", "off", "off", "off", "on", "on", "off", None, None, "off", "off"])

    def test_deck_types_no_longer_played_have_no_graph(self):
        """Wins by list leaves out a deck type with no battle in the newest 50 updates (2026-12-27: Rune Giant's graph stood still
        after our own decks left training)."""
        import json
        import re
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node isn't installed")
        html = (Path(__file__).parent.parent / "tools" / "viewer.html").read_text(encoding="utf-8")
        part = re.search(r"    const WIN = pairWindow \|\| 250, end = .*?    const list = .*?\n", html, re.S).group(0)
        row = lambda i, kinds, fam: json.dumps({"it": i, "human_kinds": kinds, "deck_stats": fam})
        rows = ([row(i, {"Miner": [1, 2]}, {"Rune Giant Berserker": {"self": [1, 2, 0]}}) for i in range(100)]
                + [row(i, {"Miner": [1, 2]} if i % 9 else {"Hog Cycle": [0, 1]}, {}) for i in range(100, 160)])
        sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
        import deck_types as T

        def shown(rows, say="list"):
            js = ("const familyLists = {'Rune Giant Berserker': []}, pairWindow = 0, dn = f => 'Rune Giant', DECKTYPES = "
                  + json.dumps({"of": T.TYPE_OF, "same": T.SAME}) + ", rows = [" + ",".join(rows) + "];\n"
                  + part + f"console.log(JSON.stringify({say}));")
            out = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr[-500:])
            return json.loads(out.stdout)

        self.assertEqual(shown(rows), ["Hog Cycle", "Miner"])
        # counted by kind from here on: put together into types, and an older row counts only for a type with the same decks
        new = ([row(i, {"Miner": [1, 2], "Hog Control": [1, 1]}, {}) for i in range(10)]
               + [json.dumps({"it": i, "deck_stats": {}, "human_rules": {"Hog EQ": [1, 1], "Hog": [0, 1], "Hog Exenado": [1, 1],
                                                                         "Miner WB": [0.5, 1], "Never seen": [0, 1]}}) for i in (10, 11)])
        self.assertEqual(shown(new), ["Hog Control", "Hog EQ", "Miner", "Other"])
        self.assertEqual(shown(new, "[at(rows[0], 'Miner'), at(rows[0], 'Hog Control'), at(rows[10], 'Hog Control'), at(rows[10], 'Miner')]"),
                         [[1, 2], None, [1, 2], [0.5, 1]])

    def test_deck_win_graphs_show_whichever_way_battles_are_counted(self):
        """Wins by list shows when the updates the page holds have battles counted by deck type only (2026-12-29: it hid itself once
        the last update with our own lists, 422, was too old to be loaded)."""
        import json
        import re
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node isn't installed")
        html = (Path(__file__).parent.parent / "tools" / "viewer.html").read_text(encoding="utf-8")
        line = re.search(r"  const any = rows\.some\([^\n]*\n", html).group(0)
        for key, want in (("list_all", True), ("list_frozen", True), ("human_rules", True), ("human_kinds", True), ("steps", False)):
            js = f"const rows = [{{it: 1}}, {json.dumps({'it': 2, key: {'Miner': [1, 2]}})}];\n{line}console.log(JSON.stringify(any));"
            out = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr[-500:])
            self.assertIs(json.loads(out.stdout), want, key)

    def test_predictions_have_plain_names_on_the_graphs(self):
        """Every side prediction switched on shows in words, not as its command option (2026-12-27: '--aux-damage 0.0 -> 1.0')."""
        import re
        from tools import viewer
        src = Path(viewer.__file__).parent.parent / "examples" / "train_selfplay.py"
        names = {n.replace("-", "_") for n in re.findall(r'"--(aux-[a-z]+)"', src.read_text(encoding="utf-8"))}
        self.assertGreaterEqual(len(names), 5)
        words = viewer.RunStats._LABELS
        for k in sorted(names):
            self.assertIn(k, words)
            self.assertNotIn("--", words[k](0.0, 1.0) + words[k](1.0, 0.0) + words[k](0.5, 1.0))
        self.assertEqual(words["aux_damage"](0.0, 1.0), "Predicts tower damage taken: on")

    def test_exam_time_skips_exams_played_alone(self):
        """Exams played with training stopped (no "seconds": three times as fast) don't stand for how long one takes beside
        training, however many were filled in last (2026-12-27: eight at once would have left only the fixed guess)."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"seconds": v} for v in (900, 1500, 1520, 1480, 1510, 1490)] + [{"seconds_alone": 430}] * 8
            (Path(tmp) / "exam.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual(viewer.RunStats(Path(tmp))._usual_exam_s(), 1500)

    def test_restart_timing(self):
        """--after-exam restarts as soon as the running exam lands, no snapshot wait (user 2026-12-13:
        changes no longer wait for an x00/x50 snapshot); with no flag it waits for the next snapshot."""
        import json
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            (run / "log.jsonl").write_text("".join(json.dumps({"it": i}) + "\n" for i in (26286, 26287)),
                                           encoding="utf-8")
            (run / "exam_now.json").write_text(json.dumps({"waiting": True}), encoding="utf-8")
            cmd = Path(tmp) / "cmd.txt"
            cmd.write_text("python -I examples/train_selfplay.py --name run3", encoding="utf-8")

            def said(*extra):
                r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "restart_at_snapshot.py"), "--run",
                                    str(run), "--cmd-file", str(cmd), "--dry-run", *extra],
                                   capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.splitlines()[0]
            self.assertIn("nothing (no exam running)", said("--after-exam"))
            self.assertIn("nothing (--now)", said("--now"))
            self.assertIn("snap_026300.pt", said())
            (run / "exam_now.json").write_text(json.dumps({"done": 5, "games": 1458}), encoding="utf-8")
            self.assertIn("the running exam to land;", said("--after-exam"))

    def test_viewer_mix_lines(self):
        """A battle-mix change shows one line: the per-update mix line is left out when a worded
        --stage-opponents line gives the same shares at the same restart (24531 had both), and kept
        when nothing worded gives its shares, so a change never goes without a line."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        mix = lambda m: m.replace("7=", "")                                          # noqa: E731
        old = "7=self:0.55,stage:0.2,heuristic:0.15,snapshot:0.1"
        new = "7=self:0.4,stage:0.2,heuristic:0.15,snapshot:0.25"
        upd = lambda it, o: {"it": it, "episodes": 1, "steps": 10, "sps": 10, "opponents": mix(o)}   # noqa: E731
        rows = [{"start": 0, "settings": {"name": "x", "stage_opponents": old}, "changes": {}}, upd(0, old), upd(1, old),
                {"start": 2, "settings": {"name": "x", "stage_opponents": new}, "changes": {}}, upd(2, new), upd(3, new),
                # (a mix change with no worded line: a stage moved on, say)
                upd(9, "stage:0.7,self:0.2,snapshot:0.1")]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        lines = [(e["it"], e["what"]) for e in rs._events()]
        self.assertEqual([w for it, w in lines if it in (2, 3)],
                         ["Stage 7 battle mix: 40% itself, 20% the stage's opponent, 15% the bot, 25% older snapshots"])
        self.assertEqual([w for it, w in lines if it == 9], ["Battle mix: stage 70%, self 20%, snapshot 10%"])

    def test_viewer_setting_only_entry(self):
        """A CHANGES entry that only repeats a setting's own line ("bot-5pct" beside the battle-mix line
        drawn from --stage-opponents, 2026-12-15) draws no second line: the mix line stays, alone."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        old = "8=self:0.4,stage:0.2,heuristic:0.15,snapshot:0.25"
        new = "8=self:0.5,stage:0.2,heuristic:0.05,snapshot:0.25"
        upd = lambda it, o: {"it": it, "episodes": 1, "steps": 10, "sps": 10, "opponents": o.replace("8=", "")}   # noqa: E731
        rows = [{"start": 0, "settings": {"name": "x", "stage_opponents": old}, "changes": {}}, upd(0, old), upd(1, old),
                {"start": 2, "settings": {"name": "x", "stage_opponents": new},
                 "changes": {"bot-5pct": "Bot battles 15% -> 5% of training"}}, upd(2, new), upd(3, new)]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        self.assertEqual([e["what"] for e in rs._events() if e["it"] in (2, 3)],
                         ["Stage 8 battle mix: 50% itself, 20% the stage's opponent, 5% the bot, 25% older snapshots"])

    def test_viewer_rollback_time(self):
        """A roll back sets the training time, battles and decisions back to what the snapshot it went
        back to had (snap_N: after update N-1), past ones too; the update count carries on."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "tools"))
        import viewer
        upd = lambda it: {"it": it, "episodes": 2, "steps": 100, "sps": 10}            # noqa: E731 (10 s each)
        rows = ([upd(i) for i in range(6)]
                + [{"note": "network rolled back to snap_000003.pt by hand", "rolled_back": "snap_000003.pt", "at_update": 6}]
                + [upd(i) for i in range(6, 9)]
                + [{"note": "network rolled back to snap_000008.pt by hand", "rolled_back": "snap_000008.pt", "at_update": 9}]
                + [upd(9)])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        t = rs.totals
        # updates 0-2 (snap 3), then 6-7 (snap 8, on top of them), then 9: 6 updates of training behind it
        self.assertEqual((t["updates"], t["seconds"], t["battles"], t["decisions"]), (10, 60.0, 12, 600))
        self.assertEqual(rs.at[9], (60, 12))

    def test_keep_milestones(self):
        """A stage pass in a run's log copies that snapshot to runs/snapshots once, with an index line."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "runX"
            run.mkdir()
            (run / "snap_000250.pt").write_bytes(b"net")
            (run / "log.jsonl").write_text(json.dumps({"it": 1}) + "\n" + json.dumps(
                {"note": "stage 0.5 passed (snap_000250.pt: 97.0% against the random@0.2 bot); stage 1 begins",
                 "time": "22:01:35", "stage": "1", "passed": "0.5", "at_update": 352}) + "\n")
            made = train_selfplay.keep_milestones(run)
            self.assertEqual([p.name for p in made], ["runX_stage0.5_passed_snap000250.pt"])
            self.assertEqual(made[0].read_bytes(), b"net")
            self.assertEqual(train_selfplay.keep_milestones(run), [])          # already kept
            row = json.loads((Path(d) / "snapshots" / "index.jsonl").read_text())
            self.assertEqual((row["passed"], row["score"], row["at_update"]), ("0.5", 0.97, 352))

    def test_log_reading(self):
        """The trainer reads its log a line at a time (log_lines) or from its end (log_tail), the same
        lines as reading it whole; the viewer carries the newest pairing tables (logged every 10th
        update) on to the updates between, until one logs them gone (null)."""
        import json
        import tempfile
        sys.path.insert(0, str(ROOT / "examples"))
        sys.path.insert(0, str(ROOT / "tools"))
        import train_selfplay
        import viewer
        rows = [{"it": 0, "episodes": 1, "steps": 10, "sps": 10, "pair_marks": {"A vs B": 0.6}, "pair_weights": {"A vs B": 1.0}},
                {"it": 1, "episodes": 1, "steps": 10, "sps": 10},
                {"it": 2, "episodes": 1, "steps": 10, "sps": 10, "pair_weights": None}]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.jsonl"
            log.write_bytes(b"".join(json.dumps(r).encode() + b"\r\n" for r in rows) + b"not json\n")
            whole = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(list(train_selfplay.log_lines(log)), whole)
            self.assertEqual(train_selfplay.log_tail(log, 2), whole[-2:])
            self.assertEqual(train_selfplay.log_tail(log, 400), whole)
            self.assertEqual(list(train_selfplay.log_lines(Path(tmp) / "none.jsonl")), [])
            rs = viewer.RunStats(Path(tmp))
            rs._read_log()
        last = rs.rows[-1]
        self.assertEqual(last["pair_marks"], {"A vs B": 0.6})
        self.assertIsNone(last["pair_weights"])
        self.assertTrue(all("pair_marks" not in r for r in rs.rows[:-1]))
        self.assertEqual(rs._pair_marks(), {"A vs B": 0.6})

    def test_decode_round_trip(self):
        enc = Encoder(CARDS)
        a = play_action(1, 4, 7)
        self.assertEqual(a, PLAY_BASE + 1 * CELLS + 7 * W + 4)
        self.assertEqual(enc.decode(0, a), (1, 4500, 7500))
        self.assertEqual(enc.decode(1, a), (1, 4500, 32000 - 7500))
        self.assertEqual(enc.decode(0, N_ACTIONS - 1), (3, 17500, 31500))
        self.assertEqual(N_ACTIONS, PLAY_BASE + 4 * CELLS)
        self.assertEqual(enc.decode(0, wait_action(20)), ("wait", 20))
        self.assertEqual(enc.decode(1, WAIT), ("wait", 10))
        self.assertEqual(enc.decode(0, ABILITY), ("ability", 0))
        self.assertEqual(enc.decode(0, ABILITY2), ("ability", 1))
        self.assertEqual((ABILITY2, SAVE_BASE), (ABILITY + 1, ABILITY + 2))

    def test_two_ability_buttons(self):
        """Two different heroes out with both abilities ready: a move for each, and each presses its own (2026-12-23: one
        move stood for both and the engine picked). With one of them ready it is ABILITY, whichever it is. The network's
        share for each button comes from that hero's own row: the two swapped on the board, the same chances."""
        import random
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        deck = ["Knight", "Giant", "Skeletons", "Arrows", "Zap", "Archer", "Cannon", "Fireball"]
        seen = {}
        for pick in (ABILITY, ABILITY2):
            env = TwoPlayerEnv(seed=3)
            e = DeckEntry(list(deck), "t", "", forms={"Knight": "h", "Giant": "h"})
            env.reset(seed=3, decks=(e, e))
            b, enc = env.battle, env.enc
            for _ in range(1500):
                m = env.action_masks()[0] if env._acting(0) else None
                if m is not None and m[ABILITY2]:
                    break
                move = wait_action(1)
                if m is not None and b.free_elixir(0) >= 0:
                    self.assertFalse(m[ABILITY2])
                    hand, out = b.players[0].hand[:4], {u.name for u in b.units if u.team == 0}
                    on_way = [c for c in ("Knight", "Giant") if any(c in n for n in out) or any(c == x[1] for x in b.played[0])]
                    # (the two heroes at the back; the rest only to bring them round)
                    for s, c in enumerate(hand):
                        t = np.flatnonzero(m[PLAY_BASE + s * CELLS:PLAY_BASE + (s + 1) * CELLS])
                        if len(t) and (c in ("Knight", "Giant") and c not in on_way or not {"Knight", "Giant"} - set(on_way) - set(hand) == set() and c not in ("Knight", "Giant")):
                            move = PLAY_BASE + s * CELLS + int(t[(t // W).argmin()])
                            break
                env.step([move, wait_action(1)])
                if b.over: break
            self.assertTrue(m is not None and m[ABILITY] and m[ABILITY2], "both heroes never ready at once")
            two = enc.ability_buttons(b, 0)
            self.assertEqual([enc.vocab.unit(u.name) for u in two], sorted(enc.vocab.unit(u.name) for u in two))
            self.assertEqual(len({u.name for u in two}), 2)
            obs, before = env._obs(0), len(b.abilities[0])
            env.step([pick, wait_action(1)])
            self.assertEqual([a[1] for a in b.abilities[0][before:]], [two[pick - ABILITY].name])
            env.step([wait_action(20), wait_action(20)])
            left = env.enc.ability_buttons(b, 0)
            self.assertNotIn(two[pick - ABILITY].name, [u.name for u in left])       # (that one was pressed, not the other)
            m2 = enc.action_mask(b, 0)
            self.assertEqual((bool(m2[ABILITY]), bool(m2[ABILITY2])), (len(left) > 0, False))
            seen[pick] = two[pick - ABILITY].name
            env.close()
        self.assertEqual(len(set(seen.values())), 2)
        # the network's side of it
        import torch
        from rl.symnet import SymNet
        torch.manual_seed(0)
        net = SymNet(len(enc.vocab.units), len(enc.vocab.cards), "tiny").eval()
        with torch.no_grad():
            net.button[-1].weight.normal_(0, 2.0)
        o = {k: torch.as_tensor(np.asarray(v))[None] for k, v in obs.items()}
        mk = torch.as_tensor(m)[None]
        with torch.no_grad(): p = net(o, mk)[0].softmax(1)[0]
        row = {i: [r for r in range(o["unit_ids"].shape[1]) if o["unit_ids"][0, r] == i and o["units"][0, r, 4] > 0.5] for i in (enc.vocab.unit(n) for n in seen.values())}
        self.assertTrue(all(len(r) == 1 for r in row.values()), row)
        self.assertGreater(abs(float(p[ABILITY] - p[ABILITY2])), 1e-6)
        order = list(range(o["unit_ids"].shape[1])); (a,), (c,) = row.values(); order[a], order[c] = c, a
        o2 = {k: (v[:, order] if k.startswith("unit") else v) for k, v in o.items()}
        with torch.no_grad(): p2 = net(o2, mk)[0].softmax(1)[0]
        self.assertLess(float((p - p2).abs().max()), 1e-5)
        one = mk.clone(); one[0, ABILITY2] = False
        with torch.no_grad(): p1 = net(o, one)[0].softmax(1)[0]
        self.assertAlmostEqual(float(p1[ABILITY]), float(p[ABILITY] + p[ABILITY2]), places=5)

    def test_old_helpers_off_and_named(self):
        """The old run's pushes, shares and bots are off unless asked for, and a start with one on that isn't named is
        refused (2026-12-24: seven were on by default). Every setting is either a helper's or on the plain list: a new one
        fails here until someone says which."""
        import subprocess
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay as T
        ap = T.make_parser()
        a = ap.parse_args([])
        self.assertEqual([n for n, on in T.HELPERS if on(a)], [])
        turn_on = {"ent": "--ent 0.01", "card-floor": "--card-floor 0.01", "ability-floor": "--ability-floor 0.02", "calm-tile": "--calm-tile-coef 0.1",
                   "save-floor": "--save-floor 0.1", "save-floors": "--save-floors Golem:0.06", "big-floors": "--big-floor-coef 0.01",
                   "place-floors": "--place-floors x:0.1", "xbow-floor": "--xbow-floor 0.1", "spell-aim": "--spell-aim-coef 0.1", "big-damage": "--big-damage 1",
                   "tower-damage": "--tower-damage 0.1", "deck-focus": "--deck-focus 1", "pair-shares": "--pair-min-share 0.01", "list-focus": "--list-focus 2",
                   "snapshot-focus": "--snapshot-focus 2", "new-layer-boost": "--new-layer-boost 5", "still-boost": "--still-boost a,b", "mirror": "--mirror 1",
                   "sym": "--sym 1", "canon": "--canon 1", "agree": "--agree 1", "teach": "--teach 1", "real-starts": "--real-start-share 0.1",
                   "loss-starts": "--loss-start-share 0.1", "bot-guard": "--bot-guard 0.75", "bot": "--opponents self:0.9,heuristic:0.1",
                   "royalefish": "--stage-opponents 7=self:0.9,royalefish:0.1", "others": "--opponents self:0.9,v275:0.1"}
        self.assertEqual(set(turn_on), {n for n, _ in T.HELPERS})
        for name, flags in turn_on.items():
            self.assertEqual(T.helpers_on(ap.parse_args(flags.split())), [name])
            self.assertEqual(T.helpers_on(ap.parse_args(flags.split() + ["--allow-helpers", name])), [])
        with self.assertRaises(SystemExit): T.helpers_on(ap.parse_args(["--allow-helpers", "cam-tile"]))
        self.assertEqual([T.bot_stage(a, o) for o in ("heuristic", "random@0.2", "runs/x/snap_1.pt")], [True, True, False])
        self.assertFalse(T.bot_stage(ap.parse_args(["--allow-helpers", "bot"]), "heuristic"))
        r = subprocess.run([sys.executable, "-I", str(ROOT / "examples" / "train_selfplay.py"), "--name", "never_starts", "--smoke", "--calm-tile-coef", "0.1"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 2, r.stderr[-300:]); self.assertIn("helpers are on: calm-tile", r.stderr)
        self.assertFalse((ROOT / "runs" / "never_starts").exists())
        known = set((ROOT / "tests" / "trainer_settings.txt").read_text(encoding="utf-8").split())
        now = {x.dest for x in ap._actions}
        self.assertEqual(now - known, set(), "new settings: a helper for HELPERS, or plain? then add them to tests/trainer_settings.txt")

    def test_every_slow_stun_and_poison_has_a_look(self):
        """Each buff that by the game's data slows, speeds up, stops or poisons a unit gets its ring in the viewer (2026-12-29: 23 had
        none, as the viewer kept a list of its own)."""
        import json
        import shutil
        import subprocess
        from tools.viewer import BUFF_SPEED
        buffs = json.loads((Path(__file__).parent.parent / "rl" / "effects.json").read_text(encoding="utf-8"))["buffs"]
        want = [k for k, v in buffs.items() if v.get("speed") or "Poison" in k]
        self.assertGreater(len(want), 60)
        self.assertEqual([k for k in want if buffs[k].get("speed") and BUFF_SPEED.get(k) != buffs[k]["speed"]], [])
        if not shutil.which("node"):
            self.skipTest("no node")
        html = viewer_page()
        js = f"const BUFF_SPEED = {json.dumps(BUFF_SPEED)};" + html[html.index("function buffKind("):html.index("// an ability on its unit while it lasts")]
        js += f"console.log(JSON.stringify({json.dumps(want)}.map(buffKind)));"
        kinds = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        look = dict(zip(want, kinds))
        self.assertEqual([k for k in want if look[k] is None], [])
        self.assertEqual([look[k] for k in ("BlowdartPoisonBuff", "IceWizardHeroSlow", "electro_dragon_hit_buff")], ["poisoned", "slowed", "stunned"])

    def test_counters_on_units_are_recorded_and_drawn(self):
        """The counters a player sees on a unit (damage stages, hits until a special attack, daggers, souls, cooking) are recorded with the
        values measured in the game, only on units that have one, and the viewer fills its boxes by them (user 2026-12-29)."""
        import json
        import re
        import shutil
        import subprocess
        from types import SimpleNamespace
        from rl.env import _java_hash
        from rl.replay import frame_of, gauges

        def unit(name, var=(), t=None, **kw):
            timers = [-1] * 21
            for k, v in (t or {}).items():
                timers[k] = v
            u = Unit(70, 0, name, 9000, 9000, 100, 100, state=kw.pop("state", 2), timers=tuple(timers),
                     variables=tuple((_java_hash(n), v) for n, v in var))
            for k, v in kw.items():
                setattr(u, k, v)
            return u
        inf, lp, mk = "InfernoDragon_EV1_AttackCount", "LP_AttackCount", "MegaKnight_EV1_Do_Uppercut_Counter"
        for u, want in (
                (unit("InfernoTower", clock=1950), ["stage", 1.98, 3]), (unit("InfernoTower", clock=2050), ["stage", 2.02, 3]),
                (unit("MightyMiner", clock=9000), ["stage", 3.0, 3]), (unit("InfernoDragon_EV1", [(inf, 4)], clock=100), ["stage", 2.0, 3]),
                (unit("InfernoDragon_EV1", [(inf, 9)], state=1), ["stage", 3.0, 3]), (unit("LittlePrince", [(lp, 3)]), ["stage", 2.0, 3]),
                (unit("LittlePrince", [(lp, 14)]), ["stage", 3.0, 3]), (unit("MiniPekkaHero", t={4: 11000, 5: 22000, 6: 1, 7: 3}), ["stage", 1.5, 3]),
                (unit("Golem", enchant=2, enchant_n=3), ["next", 2, 2]), (unit("MegaKnight_EV1", [(mk, 1)]), ["next", 1, 1]),
                (unit("Princess_EV1", [("Princess_EV1_attack_count", 4)]), ["next", 1, 1]), (unit("DaggerDuchess", t={14: 5, 15: 8}), ["ammo", 5, 8]),
                (unit("SkeletonKing", [("SkeletonKing_ResurrectCharges", 6)]), ["souls", 6, 10]), (unit("ChefTowerKing", t={18: 500}), ["cook", 500, 1000])):
            self.assertEqual(gauges(u), [want], u.name)
        for u in (unit("InfernoTower", clock=3000, state=1), unit("Knight", clock=3000), unit("LittlePrince", [(lp, 0)])):
            self.assertEqual(gauges(u), [], u.name)
        b = FakeBattle()
        b.units = list(b.units) + [unit("InfernoTower", clock=2000)]
        rows = frame_of(SimpleNamespace(battle=b), [])["units"]
        self.assertEqual([len(r) for r in rows], [13] * (len(rows) - 1) + [14])
        html = viewer_page()
        colors = set(re.findall(r"(\w+): \"#", re.search(r"const GAUGE_COL = \{(.*?)\};", html).group(1)))
        src = (Path(__file__).parent.parent / "rl" / "replay.py").read_text(encoding="utf-8")
        self.assertEqual(colors, set(re.findall(r'out\.append\(\["(\w+)"', src)))              # (every kind recorded has its color)
        if not shutil.which("node"):
            self.skipTest("no node")
        js = html[html.index("function gaugeParts("):html.index("function drawGauges(")]
        js += 'console.log(JSON.stringify([["stage", 1.5, 3], ["cook", 250, 1000], ["ammo", 2, 3]].map(gaugeParts)));'
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        self.assertEqual(out, [[1, 0.5, 0], [0.25], [1, 1, 0]])

    def test_an_ability_shows_on_the_unit_that_pressed_it(self):
        """The viewer finds the unit whose ability was pressed (of two alike the last placed one, Goblinstein's doctor), takes Mighty
        Miner's dig for one, and every ability it draws a clock for is a buff the game has (2026-12-29)."""
        import json
        import re
        import shutil
        import subprocess
        html = viewer_page()
        ms = re.search(r"const ABILITY_MS = \{(.*?)\};", html, re.S).group(1)
        names = re.findall(r"(\w+): \d+", ms)
        self.assertGreaterEqual(len(names), 10)
        known = json.dumps(json.loads((Path(__file__).parent.parent / "rl" / "effects.json").read_text(encoding="utf-8")))
        self.assertEqual([n for n in names if f'"{n}"' not in known], [])
        if not shutil.which("node"):
            self.skipTest("no node")
        js = html[html.index("function pressed("):html.index("const BUFF_COL")] + "\n".join(
            re.search(rf"^const {k} = .*$", html, re.M).group(0) for k in ("UNDERGROUND", "LANE_SWITCH", "digs")) + """
const U = [[5, 0, "MightyMiner"], [9, 0, "MightyMiner"], [11, 1, "MightyMiner"], [3, 1, "goblinstein_doctor"], [4, 1, "GoblinMonster"]];
const id = (t, n) => (pressed(U, t, n) || [null])[0];
console.log(JSON.stringify([id(0, "Mighty Miner"), id(0, "MightyMiner"), id(1, "Mighty Miner"), id(1, "Goblinstein"), id(0, "Monk"), [1, 6, 7, 10].map(digs)]));"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=60, check=True).stdout)
        self.assertEqual(out, [9, 9, 11, 3, None, [False, True, True, False]])

    def test_mighty_miner_digs_like_a_miner(self):
        """Mighty Miner digging with his ability (state 7) is shown to both players as a Miner underground is: no health, not where
        he aims; and where he comes up, which is in plain sight (user 2026-12-29)."""
        from rl.env import ARENA_W, LANE_SWITCH
        enc, b = Encoder(CARDS), FakeBattle()
        u = Unit(70, 0, "MightyMiner", 6000, 11500, 2000, 2250, state=1); b.units = list(b.units) + [u]
        row = lambda t: (lambda o: o["units"][list(o["unit_ids"]).index(enc.vocab.unit("MightyMiner"))])(enc.observe(b, t))    # noqa: E731
        for t in (0, 1):
            self.assertEqual((float(row(t)[24]), float(row(t)[2]) > 0), (0.0, True))
        full = enc.observe(b, 0)["grid"][:8].sum()
        u.state, u.target, b.dig_target = LANE_SWITCH, b.units[0].id, {70: (14500, 11500)}
        for t in (0, 1):
            r = row(t)
            self.assertEqual([float(v) for v in r[[2, 3, 8, 16, 18, 24]]], [0, 0, 0, 1, 0, 1])
            self.assertAlmostEqual(float(r[17]), 8500 / ARENA_W, places=5)
        self.assertLess(enc.observe(b, 0)["grid"][:8].sum(), full)

    def test_evo_drill_next_spots(self):
        """The evolved Goblin Drill's next two spots: the game's rule, shown to both players from when it is first up (never before),
        gone as it takes them, turned with the view, weighing nothing in a network taught without them (2026-12-24)."""
        import torch
        from rl.engine import drill_path
        from rl.env import ARENA_H, ARENA_W, UNDERGROUND, UNIT_STATE, US_F
        from rl.mirror import mirror_obs
        from rl.symnet import ID_F, SymNet
        # real ones (human games: watch/drill_moves.py)
        red, blue = [(9000, 29000), (3500, 25500), (14500, 25500)], [(9000, 3000), (3500, 6500), (14500, 6500)]
        self.assertEqual(drill_path(14000, 23000, red, red[0]), ((17000, 25000), (15000, 28000)))
        self.assertEqual(drill_path(1000, 6000, blue, blue[0]), ((3000, 9000), (6000, 7000)))
        self.assertEqual(drill_path(15000, 9000, red, red[0]), ((15000, 9000), (15000, 9000)))
        for t in red[1:] + blue[1:]:                                 # left and right, blue and red: the same rule
            for x, y in ((t[0] - 2500, t[1] + 1500), (t[0] + 500, t[1] - 2500), (t[0] + 2500, t[1] + 2500)):
                tw = red if t in red else blue
                a = drill_path(x, y, tw, tw[0]); self.assertEqual(a[1], (2 * t[0] - x, 2 * t[1] - y))       # (the third: opposite the first)
                self.assertEqual(drill_path(ARENA_W - x, y, tw, tw[0]), tuple((ARENA_W - p, q) for p, q in a))
        enc, I = Encoder(CARDS), UNIT_STATE.index
        b = FakeBattle()
        used = lambda n: (-1,) * 16 + (n, 5, -1)                                                                # noqa: E731
        u = Unit(70, 0, "GoblinDrill_EV1", 14000, 23000, 1000, 1000, state=0); u.timers = used(1); b.units = list(b.units) + [u]
        rows = lambda o: [r for r in range(len(o["unit_ids"])) if o["unit_ids"][r] == enc.vocab.unit("GoblinDrill_EV1")]          # noqa: E731
        self.assertFalse(any(enc.observe(b, t)["unit_state"][rows(enc.observe(b, t))[0], I("next_on"):].any() for t in (0, 1)))   # (not known: nothing)
        b.drill_next = {70: drill_path(14000, 23000, red, red[0])}
        for n, state, left in ((1, 0, 2), (2, UNDERGROUND, 2), (3, 0, 1), (4, UNDERGROUND, 1), (5, 0, 0)):
            u.timers, u.state = used(n), state
            for t in (0, 1):
                for flip in (False, True):
                    enc.flip = [flip, flip]; o = enc.observe(b, t); s = o["unit_state"][rows(o)[0], I("next_on"):]
                    sx, sy = -1 if flip else 1, 1 if t == 0 else -1
                    want = [v for p in b.drill_next[70][2 - left:] for v in (1.0, sx * (p[0] - u.x) / ARENA_W, sy * (p[1] - u.y) / ARENA_H)]
                    np.testing.assert_allclose(s, want + [0.0] * (6 - len(want)), atol=1e-6)
        enc.flip = [False, False]; u.timers, u.state = used(1), 0; o = enc.observe(b, 0); enc.flip = [True, True]; f = enc.observe(b, 0); enc.flip = [False, False]
        tt = lambda x: {k: torch.as_tensor(np.asarray(v))[None] for k, v in x.items()}                          # noqa: E731
        self.assertTrue(torch.allclose(mirror_obs(tt(o))["unit_state"], tt(f)["unit_state"], atol=1e-6))
        # a network taught before them plays exactly as it did, whatever they say
        torch.manual_seed(3); net = SymNet(len(enc.vocab.units), len(enc.vocab.cards), "tiny").eval(); sd = net.state_dict()
        with torch.no_grad():
            for m in (net.kind[-1], net.slot[-1]): m.weight.normal_(0, 1.0)
        from rl.env import FX_F, N_TAG_BITS
        at = ID_F + FX_F + N_TAG_BITS + 8 + US_F - 6; w = sd["unit.0.weight"]
        old = {**sd, "unit.0.weight": torch.cat([w[:, :at], w[:, at + 6:]], 1)}
        net2 = SymNet(len(enc.vocab.units), len(enc.vocab.cards), "tiny").eval(); net2.load_state_dict(old)
        self.assertFalse(bool(net2.unit[0].weight[:, at:at + 6].any())); self.assertTrue(torch.equal(net2.unit[0].weight[:, at + 6:], w[:, at + 6:]))
        bare = {**o, "unit_state": o["unit_state"].copy()}; bare["unit_state"][:, I("next_on"):] = 0
        mk = torch.as_tensor(enc.action_mask(b, 0))[None]
        with torch.no_grad():
            self.assertTrue(torch.equal(net2(tt(o), mk)[0], net2(tt(bare), mk)[0])); self.assertFalse(torch.equal(net(tt(o), mk)[0], net(tt(bare), mk)[0]))
            p, q = net(tt(o), None)[0].softmax(1)[0], net(tt(f), None)[0].softmax(1)[0]
        self.assertLess(float((p[:PLAY_BASE] - q[:PLAY_BASE]).abs().max()), 1e-5)          # (and the mirrored view: the same choice)

    def test_symnet_never_saves_to_nine(self):
        """'Save up to 9 elixir' is offered by the game code but never chosen by the new network; no other chance moves."""
        import torch
        from rl.env import SAVE_ABILITY, SAVE_BANK, TwoPlayerEnv
        from rl.symnet import SymNet
        torch.manual_seed(0)
        enc = Encoder(CardTable()); net = SymNet(len(enc.vocab.units), len(enc.vocab.cards), "tiny").eval()
        with torch.no_grad(): net.kind[-1].bias.normal_(0, 2.0)
        env = TwoPlayerEnv(CardTable()); obs, _ = env.reset(seed=1)
        o = {k: torch.as_tensor(np.asarray(v))[None] for k, v in obs[0].items()}; env.close()
        on = torch.zeros(1, N_ACTIONS, dtype=torch.bool); on[0, :SAVE_ABILITY + 1] = True; off = on.clone(); off[0, SAVE_BANK] = False
        with torch.no_grad(): p, q = (net(o, m)[0].softmax(1)[0] for m in (on, off))
        self.assertEqual(float(p[SAVE_BANK]), 0.0); self.assertTrue(bool((p[SAVE_BASE:SAVE_BANK] > 0).all()) and float(p[SAVE_ABILITY]) > 0)
        self.assertLess(float((p - q).abs().max()), 1e-7)
        # taught without save-ups: none chosen, whatever is offered, and loaded back that way
        from rl.symnet import from_saved
        st = {"net": net.state_dict(), "size": "tiny"}; w = on.clone(); w[0, SAVE_BASE:SAVE_ABILITY + 1] = False
        with torch.no_grad(): a, b, c = from_saved({**st, "no_saves": True}).eval()(o, on)[0].softmax(1)[0], net(o, w)[0].softmax(1)[0], from_saved(st).eval()(o, on)[0].softmax(1)[0]
        self.assertEqual(float(a[SAVE_BASE:SAVE_ABILITY + 1].sum()), 0.0); self.assertLess(float((a - b).abs().max()), 1e-6); self.assertTrue(torch.equal(c, p))

    def test_old_network_never_second_button(self):
        """run3's design has one press: ABILITY2 is there for it but never chosen, and no other chance moves."""
        import torch
        from rl.env import N_ACTIONS
        from rl.model import N_TYPES
        self.assertEqual(N_TYPES, PLAY_BASE - 1 + 4)
        net, o, mk = self._old_net()
        a, b = mk.clone(), mk.clone()
        a[:, ABILITY], b[:, ABILITY], a[:, ABILITY2], b[:, ABILITY2] = True, True, False, True
        with torch.no_grad(): p, q = (net(o, x)[0].masked_fill(~x, -1e30).softmax(1) for x in (a, b))
        self.assertEqual(p.shape[1], N_ACTIONS)
        self.assertEqual(float(q[:, ABILITY2].max()), 0.0)
        self.assertGreater(float(q[:, ABILITY].min()), 0.0)
        self.assertTrue(torch.equal(p, q))

    @staticmethod
    def _old_net():
        import torch
        from rl.env import TwoPlayerEnv
        from rl.model import ClashNet
        env = TwoPlayerEnv(seed=1); env.reset(seed=1)
        o = {k: torch.as_tensor(np.asarray(v))[None] for k, v in env._obs(0).items()}
        mk = torch.as_tensor(env.action_masks()[0])[None]
        torch.manual_seed(0)
        net = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
        env.close()
        return net, o, mk


class MovePick(unittest.TestCase):
    """Play-time move picks (rl.model.pick_how / pick_moves): training keeps sampling as is."""

    def test_pick_text(self):
        from rl.exam import policy_spec
        from rl.model import pick_how
        self.assertIs(pick_how(""), False)
        self.assertIs(pick_how("t1"), False)                # (temperature 1: the training pick)
        self.assertIs(pick_how("t0"), True)
        self.assertIs(pick_how("greedy"), True)
        self.assertEqual(pick_how("t0.3"), 0.3)
        self.assertEqual(pick_how("split0.1"), ("split", 0.1))
        self.assertRaises(ValueError, pick_how, "x")
        # an exam's battle programs read the pick ("snap.pt@split0.1") and must not load torch for
        # it: 20 of them reserved ~16 GB more in the first stage 8 dry run (2026-12-12)
        import subprocess
        out = subprocess.run([sys.executable, "-I", "-c",
                              "import sys; sys.path.insert(0, '.'); import rl.exam, rl.infer, rl.env, rl.agents; "
                              "print(rl.exam.policy_spec('a.pt@split0.1'), 'torch' in sys.modules)"],
                             capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(out.stdout.strip().splitlines()[-1], "('a.pt', ('split', 0.1)) False", out.stderr[-300:])
        self.assertEqual(policy_spec("runs/a/snap_1.pt"), ("runs/a/snap_1.pt", False))
        self.assertEqual(policy_spec("runs/a/snap_1.pt@t0.3"), ("runs/a/snap_1.pt", 0.3))
        self.assertEqual(policy_spec("runs/a/snap_1.pt@split0.1+search:k8,p0.25"), ("runs/a/snap_1.pt", ("split", 0.1)))
        from rl.search import SearchConfig
        c = SearchConfig.parse("k6,c3,h100,p0.5")
        self.assertEqual((c.k, c.copies, c.horizon, c.share), (6, 3, 100, 0.5))
        self.assertEqual(SearchConfig.parse(""), SearchConfig())
        self.assertRaises(ValueError, SearchConfig.parse, "x1")

    def test_picks(self):
        import torch
        from rl.model import pick_moves
        torch.manual_seed(0)
        n = 4000
        logits = torch.zeros(n, N_ACTIONS)
        mask = torch.zeros(n, N_ACTIONS, dtype=torch.bool)
        mask[:, 0] = mask[:, 1] = True                      # two waits, two plays
        p1, p2 = PLAY_BASE + 5, PLAY_BASE + 600
        mask[:, p1] = mask[:, p2] = True
        logits[:, 0], logits[:, 1], logits[:, p1], logits[:, p2] = 1.0, 0.0, 0.5, 0.0
        share = lambda a, i: float((a == i).float().mean())
        a, lp = pick_moves(logits, mask, True)              # the most likely
        self.assertTrue(bool((a == 0).all()))
        p = torch.softmax(logits.masked_fill(~mask, -1e9), -1)
        self.assertTrue(torch.allclose(lp, p[0, 0].log().expand(n)))   # (log-prob at temperature 1)
        a, _ = pick_moves(logits, mask, False)
        self.assertAlmostEqual(share(a, 0), float(p[0, 0]), delta=0.03)
        a, _ = pick_moves(logits, mask, 0.1)                # sharper: almost always the top one
        self.assertGreater(share(a, 0), 0.98)
        a, _ = pick_moves(logits, mask, ("split", 0.1))     # how often it plays as at temperature 1 ...
        self.assertAlmostEqual(share(a, p1) + share(a, p2), float(p[0, p1] + p[0, p2]), delta=0.03)
        self.assertAlmostEqual(share(a, 0), float(p[0, 0]), delta=0.03)
        plays = a[a >= PLAY_BASE]                           # ... but its plays are the top play
        self.assertGreater(float((plays == p1).float().mean()), 0.98)
        a, _ = pick_moves(logits, mask, ("split", 0))
        self.assertTrue(bool((a[a >= PLAY_BASE] == p1).all()))
        self.assertTrue(bool(mask.gather(1, a[:, None]).all()))
        # the tile search's candidates: a card's i-th most likely tile (slot 0: p1; slot 1: p2; past
        # the card's legal tiles, the most likely move)
        for slot, i, want in ((0, 0, p1), (0, 1, 0), (1, 0, p2)):
            a, _ = pick_moves(logits[:2], mask[:2], ("rank", slot, i))
            self.assertEqual(a.tolist(), [want, want])


class CardGuess(unittest.TestCase):
    """rl.search.guess_cards: a battle copy's opponent cards as the searching side knows them."""

    @staticmethod
    def _cycle(plays):
        """The game's cycle: hand deck indices 0-3, queue 4-7; a played card's slot takes the queue's
        front and the card goes to its back. -> (hand, queue) after playing these deck indices."""
        hand, queue = [0, 1, 2, 3], [4, 5, 6, 7]
        for i in plays:
            hand[hand.index(i)] = queue.pop(0)
            queue.append(i)
        return hand, queue

    def test_guess(self):
        import random
        from rl.search import SearchConfig, guess_cards
        deck = list("ABCDEFGH")
        other = list("ACFBHEDX")                    # holds every card played below
        rng = random.Random(1)
        self.assertEqual(SearchConfig.parse("gall").guess, "all")
        for plays in ([], [2], [2, 0, 5], [2, 0, 5, 1], [2, 0, 5, 1, 7, 4, 3]):
            played = [deck[i] for i in plays]
            hand, queue = self._cycle(plays)
            for _ in range(20):
                h, q, swaps = guess_cards(deck, played, queue, rng, [other], list("ABCDEFGHXYZ"))
                self.assertEqual(sorted(h + q), list(range(8)))
                last = plays[-4:]
                self.assertEqual(q[4 - len(last):], last)               # the known back of the queue
                if len(plays) >= 4:
                    self.assertEqual(sorted(h), sorted(hand))           # ... so the hand is known too
                self.assertTrue(all(deck[i] not in played for i in swaps))  # played cards stay
                new = [swaps.get(i, deck[i]) for i in range(8)]
                self.assertEqual(len(set(new)), 8)
                self.assertTrue(set(new) <= set(other))                 # unseen ones from the deck that fits
        # no deck holds what it played: guesses from every card; a record that doesn't fit: None
        h, q, swaps = guess_cards(deck, ["A"], self._cycle([0])[1], rng, [list("XYZQRSTU")], list("ABCDEFGHIJKLMN"))
        self.assertTrue(set(swaps.values()) <= set("BCDEFGHIJKLMN"))
        self.assertIsNone(guess_cards(deck, ["A"], [4, 5, 6, 1], rng, [other]))

    def test_all_means_the_cards_the_decks_hold(self):
        """SearchConfig guess "all" (gall): the unseen cards come from the cards the training decks hold
        between them, in any mix - not from one deck that fits, and never a card outside them."""
        from rl.search import SearchConfig, TileSearch
        deck = list("ABCDEFGH")

        class P:
            queue = [4, 5, 6, 7]

        class B:
            decks, played, players = [deck, deck], [[], []], [P(), P()]

            def recard(self, opp, hand, queue, swaps):
                self.got = swaps

        decks = [list("ABCDEFGH"), list("IJKLMNOP")]
        for how, mixed in (("gall", True), ("gdecks", False)):
            s = TileSearch(None, "play", SearchConfig.parse(how), decks=decks, cards=list("ABCDEFGHIJKLMNOPXYZ"))
            seen, both = set(), 0
            for _ in range(60):
                b = B()
                self.assertTrue(s._hide_cards(b, 1))
                new = {b.got.get(i, deck[i]) for i in range(8)}
                seen |= new
                both += bool(new & set("ABCDEFGH")) and bool(new & set("IJKLMNOP"))
            self.assertTrue(seen <= set("ABCDEFGHIJKLMNOP"))
            self.assertEqual(both > 0, mixed)


def _copy_state(b):
    """What a battle copy must agree on: tick, units (id, name, team, place, hp), towers, hands, elixir."""
    return (b.tick, [(u.id, u.name, u.team, u.x, u.y, u.hp) for u in b.units],
            [(t.id, t.hp) for t in b.towers], [(p.hand, round(p.elixir, 3)) for p in b.players])


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class TwoOfOneChampion(unittest.TestCase):
    """Two of one champion on a side (the card comes back while the first still lives): the ability
    button belongs to the last placed one. Until 2026-12-18 the engine host sent the press for the
    oldest, the game refused it, and the AI pressed again every tick (seen in the viewer: 104 presses
    in a row) - needs tools/parity/host scen.c use_ability trying the last placed first."""

    def test_press_reaches_the_last_placed(self):
        from rl.engine import EngineBattle
        deck = ["Xbow", "Tesla", "ArcherQueen", "Knight", "ElectroSpirit", "Skeletons", "Fireball", "Log"]
        b = EngineBattle(deck, to_internal(CARDS, ARCHETYPES["Golem Beatdown"]), seed=5, zones=())
        try:
            queens = lambda: sorted((u for u in b.units if u.team == 0 and u.name == "ArcherQueen"), key=lambda u: u.id)
            b.advance(100)
            # (the cards between go ahead of her in her lane: the tower shoots those first, so she still lives)
            for _ in range(1500):                      # the Queen at the back, then again while she lives: on a full
                                                       # bar, so the four cards between are played at once
                if len(queens()) >= 2 and b.ability_units(0):
                    break
                hand = b.players[0].hand[:4]
                if "ArcherQueen" in hand:
                    s = hand.index("ArcherQueen")
                    if b.slot_ready(0, s) and (queens() or b.players[0].elixir >= 9.9):
                        b.play(0, s, 2500, 2500)
                else:
                    s = next((s for s in range(4) if b.slot_ready(0, s)), None)
                    if s is not None and len(queens()) == 1:
                        b.play(0, s, 2500, 13500)
                    elif s is not None and not queens() and b.players[0].elixir >= 9.5:
                        b.play(0, s, 2500, 13500)       # (no Queen in the first hand: cycle to her)
                b.advance(5)
            self.assertEqual(len(queens()), 2, (b.tick, b.played[0], b.players[0].hand[:4], b.players[0].elixir))
            old, new = queens()
            self.assertEqual([u.id for u in b.ability_units(0)], [new.id])     # the game's own check: only the newest
            self.assertNotEqual(old.timers[19], 0)
            bar = b.players[0].elixir
            self.assertTrue(b.use_ability(0))
            b.advance(1)
            self.assertEqual(b.ability_units(0), [])   # the press is on its way: not offered again
            b.advance(b.ABILITY_TICKS + 9)             # (the game takes it ~1 s after the press, as a card play)
            old, new = queens()
            self.assertTrue(new.buffs, "the last placed Queen's ability did not start")
            self.assertFalse(old.buffs)
            self.assertEqual(len(b.abilities[0]), 1)
            self.assertLess(b.players[0].elixir, bar + 30 * 0.05 - 0.9)       # its elixir was taken (1, less what the bar gained)
        finally:
            b.close()


    def test_two_buttons_with_a_mirrored_copy(self):
        """A hero out and a champion out twice (the second by Mirror): the two buttons are the hero's and the LAST placed
        champion's, only those two show as ready to the network, and a press reaches exactly the one meant (2026-12-23;
        every hero and champion: watch/two_buttons_copies.py)."""
        from rl.engine import EngineBattle, MIRROR
        fill = ["Zap", "Arrows", "Snowball", "Log", "Fireball"]
        for press in ("ArcherQueen", "KnightHero"):
            b = EngineBattle([MIRROR, "ArcherQueen", "Knight"] + fill, fill + ["Rage", "Poison", "Freeze"], seed=7, zones=(),
                             forms=({"Knight": "h"}, None))
            try:
                b._send(["elixir 1"])                 # (both bars kept full)
                b.advance(b.FIRST_PLAY_TICK + 2)
                enc = Encoder(CARDS)
                todo = [("Knight", 15500), ("ArcherQueen", 2500), (MIRROR, 6500)]
                for _ in range(900):
                    if not todo and len(enc.ability_buttons(b, 0)) == 2 and sum(u.team == 0 and u.name == "ArcherQueen" for u in b.units) == 2: break
                    hand = b.players[0].hand[:4]
                    if todo and todo[0][0] in hand and (todo[0][0] != "ArcherQueen" or MIRROR in hand):
                        s = hand.index(todo[0][0])
                        if b.slot_ready(0, s) and b.play(0, s, todo[0][1], 1500): todo.pop(0)
                    elif todo:
                        for s, c in enumerate(hand):
                            if c in fill and b.slot_ready(0, s) and b.play(0, s, 500, 500): break
                    b.advance(1)
                queens = sorted((u for u in b.units if u.team == 0 and u.name == "ArcherQueen"), key=lambda u: u.id)
                self.assertEqual(len(queens), 2)
                two = enc.ability_buttons(b, 0)
                self.assertEqual({u.name for u in two}, {"ArcherQueen", "KnightHero"})
                self.assertIn(queens[1].id, [u.id for u in two])
                self.assertNotIn(queens[0].id, [u.id for u in two])
                self.assertEqual({u.id for u in b.units if u.team == 0 and len(u.timers) >= 21 and u.timers[19] == 0}, {u.id for u in two})
                self.assertTrue(b.use_ability(0, next(u for u in two if u.name == press)))
                b.advance(b.ABILITY_TICKS + 5)
                hit = {u.id for u in b.units if u.team == 0 and u.buffs}
                self.assertEqual(hit, {next(u.id for u in two if u.name == press)})
            finally:
                b.close()

    def test_press_reaches_a_mirrored_copy(self):
        """A Mirror played right after the champion puts a second one out (one level up): it is the last
        placed, so the button is its own - one press, taken, and the first one is not affected."""
        from rl.engine import EngineBattle, MIRROR
        deck = [MIRROR, "ArcherQueen", "Knight", "ElectroSpirit", "Skeletons", "Log", "Fireball", "Tesla"]
        b = EngineBattle(deck, to_internal(CARDS, ARCHETYPES["Golem Beatdown"]), seed=5, zones=())
        try:
            queens = lambda: sorted((u for u in b.units if u.team == 0 and u.name == "ArcherQueen"), key=lambda u: u.id)
            b.advance(100)
            stage = 0
            for _ in range(1500):
                hand = b.players[0].hand[:4]
                if stage == 0 and "ArcherQueen" in hand and MIRROR in hand:
                    if b.players[0].elixir >= 9.9 and b.play(0, hand.index("ArcherQueen"), 2500, 2500):
                        stage = 1
                elif stage == 0 and b.players[0].elixir >= 9.5:       # (bring both into the hand)
                    s = next((s for s in range(4) if hand[s] not in ("ArcherQueen", MIRROR) and b.slot_ready(0, s)), None)
                    if s is not None:
                        b.play(0, s, 2500, 13500)
                elif stage == 1 and MIRROR in hand and b.slot_ready(0, hand.index(MIRROR)):
                    self.assertEqual(b.mirrored(0), "ArcherQueen")
                    stage = 2 if b.play(0, hand.index(MIRROR), 3500, 2500) else 1
                elif stage == 2 and len(queens()) == 2 and b.ability_units(0):
                    break
                b.advance(5)
            self.assertEqual(len(queens()), 2, (b.tick, b.played[0]))
            first, copy = queens()
            self.assertGreater(copy.level, first.level)                # (the mirrored one: a level up)
            self.assertEqual([u.id for u in b.ability_units(0)], [copy.id])
            self.assertTrue(b.use_ability(0))
            b.advance(1)
            self.assertEqual(b.ability_units(0), [])
            b.advance(b.ABILITY_TICKS + 9)
            first, copy = queens()
            self.assertTrue(copy.buffs)
            self.assertFalse(first.buffs)
            self.assertEqual(len(b.abilities[0]), 1)
        finally:
            b.close()


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class ElixirHold(unittest.TestCase):
    """A play's cost is taken once: held back while the card is on its way, then off the bar. (Until
    2026-12-22 the battle program held it back twice: 4 elixir stayed locked for 3 s after a 4-cost card.)"""

    def _play(self, b, team, tick_limit=400):
        while not any(b.slot_ready(team, s) for s in range(4)) and b.tick < tick_limit:
            b.advance(1)
        s = next(s for s in range(4) if b.slot_ready(team, s))
        cost = b.players[team].cost[s]
        self.assertTrue(b.play(team, s, 6500, 6500 if team == 0 else 25500))
        return s, cost

    def test_cost_is_taken_once(self):
        b = BattleCopies._battle()
        try:
            for team in (0, 1):
                for _ in range(3):
                    _, cost = self._play(b, team, b.tick + 400)
                    b.advance(2)
                    pl = b.players[team]
                    self.assertAlmostEqual(pl.spend, int(pl.elixir) - cost, delta=0)     # on its way
                    b.advance(b.PENDING_TICKS)
                    for _ in range(45):                                                  # landed: the bar, at once
                        pl = b.players[team]
                        self.assertEqual(pl.spend, int(pl.elixir), (team, b.tick))
                        b.advance(1)
        finally:
            b.close()

    def test_hidden_play_costs_nothing_in_a_copy(self):
        from rl.engine import backend_tcp
        if not backend_tcp():
            self.skipTest("battle copies need the TCP engine host")
        b = BattleCopies._battle()
        c = None
        try:
            _, cost = self._play(b, 1)
            b.advance(3)
            c = b.fork(hide=1)
            self.assertEqual(c.dropped, 1)
            c.advance(1)
            self.assertEqual(c.players[1].spend, int(c.players[1].elixir))
            b.advance(1)
            self.assertEqual(b.players[1].spend, int(b.players[1].elixir) - cost)
        finally:
            b.close()
            if c is not None:
                c.close()


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class BattleCopies(unittest.TestCase):
    """Copies of a running battle (EngineBattle.fork, for rl/search.py): they need the TCP engine
    host built with "fork" (tools/parity/host scen.c)."""

    def setUp(self):
        from rl.engine import backend_tcp
        if not backend_tcp():
            self.skipTest("battle copies need the TCP engine host (rl/backend_local.json \"tcp\")")

    @staticmethod
    def _battle():
        from rl.engine import EngineBattle
        b = EngineBattle(HOG.cards, to_internal(CARDS, ARCHETYPES["Golem Beatdown"]), seed=5, zones=())
        b.advance(150)
        return b

    @staticmethod
    def _run(b, steps, start=0):
        """The same plays in every battle: each side's first ready card, alternating spots, every 40 ticks."""
        for k in range(start, start + steps):
            if k % 8 == 0:
                for t in (0, 1):
                    s = next((s for s in range(4) if b.slot_ready(t, s)), None)
                    if s is not None:
                        b.play(t, s, 6500 + 5000 * ((k // 8) % 2), 6500 if t == 0 else 25500)
            b.advance(5)

    def test_copy_is_the_battle(self):
        """A copy (same dice, nothing hidden) plays on exactly as the battle it was made from, and
        that battle plays on as one never copied."""
        ref, a = self._battle(), self._battle()
        try:
            self._run(ref, 120)
            self._run(a, 40)
            c = a.fork()
            self.assertEqual(_copy_state(c), _copy_state(a))
            self._run(a, 80, 40)
            self._run(c, 80, 40)
            self.assertEqual(_copy_state(c), _copy_state(a))
            self.assertEqual(_copy_state(a), _copy_state(ref))
            c.close()
        finally:
            ref.close()
            a.close()

    def test_copies_made_at_once(self):
        """fork_many: copies asked for in one message and connected to together play on exactly as
        copies made one by one with the same dice and hiding (and the battle itself goes on)."""
        a = self._battle()
        try:
            self._run(a, 40)
            specs = [(7, 1), (9, -1), (7, 1), (0, 0)]
            many = a.fork_many(specs)
            ones = [a.fork(seed=s, hide=h) for s, h in specs]
            for c in many + ones + [a]:
                self._run(c, 60, 40)
            for m, o in zip(many, ones):
                self.assertEqual(_copy_state(m), _copy_state(o))
            # (each its own engine: one played on leaves the others where they were)
            self._run(many[0], 20, 100)
            self.assertNotEqual(_copy_state(many[0]), _copy_state(many[2]))
            self.assertEqual(_copy_state(many[2]), _copy_state(ones[2]))
            for c in many + ones:
                c.close()
        finally:
            a.close()

    def test_copy_hides_plays_not_landed(self):
        """hide=team: that team's card sent but not landed is gone from the copy (back in its hand,
        its elixir unspent); the battle itself keeps it."""
        h = self._battle()
        try:
            s = next(s for s in range(4) if h.slot_ready(1, s))
            card = h.players[1].hand[s]
            h.play(1, s, 9500, 25500)
            h.advance(3)
            hid = h.fork(seed=0, hide=1)
            for b in (h, hid):
                b.advance(40)
            mine = lambda b: [u.name for u in b.units if u.team == 1 and not u.tower]
            self.assertEqual(hid.dropped, 1)
            self.assertEqual(mine(h), [card])
            self.assertEqual(mine(hid), [])
            self.assertIn(card, hid.players[1].hand)
            self.assertGreater(hid.players[1].elixir, h.players[1].elixir + 2)
            hid.close()
        finally:
            h.close()

    def test_copy_cards_set(self):
        """recard: a copy's player gets another card and another cycle order (and plays that card);
        the battle it was copied from keeps its own."""
        b = self._battle()
        try:
            self._run(b, 16)
            real = (list(b.decks[1]), list(b.players[1].hand), list(b.players[1].queue))
            c = b.fork()
            hand, queue = list(reversed(real[2])), list(reversed(b.players[1].idx))
            new = next(n for n in ("Knight", "Archer", "Bomber") if n not in real[0])
            c.recard(1, hand, queue, {hand[0]: new})
            self.assertEqual(c.players[1].hand[0], new)
            self.assertEqual(c.players[1].hand[1:], [real[0][i] for i in hand[1:]])
            self.assertEqual(c.players[1].queue, queue)
            self.assertEqual(c.decks[1][hand[0]], new)
            self.assertEqual((list(b.decks[1]), b.players[1].hand, b.players[1].queue), real)
            for _ in range(60):                         # the new card plays in the copy
                c.advance(5)
                if c.slot_ready(1, 0):
                    break
            c.play(1, 0, 9500, 25500)
            c.advance(40)
            self.assertIn(new, [u.name for u in c.units if u.team == 1])
            b.advance(5)
            self.assertEqual(list(b.decks[1]), real[0])
            c.close()
        finally:
            b.close()

    def test_copy_picked_up_elsewhere(self):
        """The search teacher's hand-off (rl/teach.py): a copy made by one side (fork_port) and its
        env sent as bytes (pack_env) is the battle where the other side picks it up (unpack_env +
        attach): same state, same observations, and it plays on as the battle does."""
        import numpy as np
        from rl.env import TwoPlayerEnv
        from rl.teach import pack_env, shared_objects, unpack_env
        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, PUMP))
            for _ in range(12):
                env.step([6, 6])
            port = env.battle.fork_port(seed=0, hide=1)
            blob = pack_env(env)
            self.assertLess(len(blob), 2_000_000)
            got = unpack_env(blob, shared_objects())
            import rl.engine as eng
            host, eng._TCP_HOST = eng._TCP_HOST, None       # (as in a teacher: it never met the host)
            try:
                got.battle.attach(port, hide=1)
                again = got.battle.fork(seed=0, hide=1)     # (and its copies copy again: the search)
                self.assertEqual(_copy_state(again), _copy_state(env.battle))
                again.close()
            finally:
                eng._TCP_HOST = host
            try:
                for _ in range(10):
                    self.assertEqual(_copy_state(got.battle), _copy_state(env.battle))
                    for t in (0, 1):
                        a, b = env._obs(t), got._obs(t)
                        self.assertTrue(all(np.array_equal(a[k], b[k]) for k in a), t)
                        self.assertTrue(np.array_equal(env._mask(t), got._mask(t)))
                    env.step([6, 6])
                    got.step([6, 6])
            finally:
                got.close()
        finally:
            env.close()

    def test_search_leaves_the_battle(self):
        """A tile search (copies played on, scored) leaves the battle it searched as it was; with
        every copy scored the same it keeps the network's tile."""
        from rl.env import TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        class Client:                               # candidates: legal tiles; every move a wait, every value 0
            slots = 2
            legal: list = []
            asks: list = []

            def send(self, parts, slot=0, greedy=False):
                assert slot <= self.slots and len(parts) <= 4 and all(len(p[1]) == 1 for p in parts)
                self.asks.append(parts)

            def recv(self):
                return [([self.legal[p[3][2] + 1] if isinstance(p[3], tuple) else 0], [0.0], [0.0])
                        for p in self.asks.pop(0)]

        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, HOG))
            for _ in range(100):                    # (40-tick waits until team 0 can play a card)
                if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                    break
                env.step([6, 6])
            mask = env._mask(0)
            client = Client()
            client.legal = [a for a in range(PLAY_BASE, len(mask)) if mask[a]]
            slot = (client.legal[0] - PLAY_BASE) // CELLS
            client.legal = [a for a in client.legal if (a - PLAY_BASE) // CELLS == slot][::7][:4]
            act = client.legal[0]
            before, deck1 = _copy_state(env.battle), list(env.battle.decks[1])
            ts = TileSearch(client, "net", SearchConfig(k=3, copies=2, horizon=60, share=1.0),
                            decks=[HOG.cards, PUMP.cards])
            self.assertEqual(ts.choose(env, 0, env._obs(0), mask, act), act)
            self.assertEqual(ts.choose(env, 0, env._obs(0), mask, 3), 3)          # (a wait: never searched)
            self.assertEqual(_copy_state(env.battle), before)
            self.assertEqual(list(env.battle.decks[1]), deck1)                    # (its copies' guesses aren't its)
            self.assertEqual(ts.summary() | {"seconds": 0},
                             {"plays": 1, "searched": 1, "moved": 0, "held": 0, "copies": 8, "real_cards": 0, "failed": 0,
                              "seconds": 0, "stale": 0, "one_move": 0})
        finally:
            env.close()


    def test_search_copies_are_paired(self):
        """Paired copies (the default): copy j of every candidate starts from the same dice and the
        same guess of the opponent's cards, and draws its moves from the same shared draws; "u1"
        gives every copy its own. The row keeps each pair's standard error of the difference (dse)
        only when paired."""
        from collections import Counter
        from rl.env import DRAW_ROWS, TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        class Client:                               # candidates: legal tiles; every move a wait, every value 0
            slots = 2
            legal: list = []
            asks: list = []
            draws: list = []

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)
                self.draws += [p[4][0] for p in parts if p[3] is False]

            def recv(self):
                return [([self.legal[p[3][2] + 1] if isinstance(p[3], tuple) else 0], [0.0], [0.0])
                        for p in self.asks.pop(0)]

        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, HOG))
            for _ in range(100):
                if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                    break
                env.step([6, 6])
            mask = env._mask(0)
            client = Client()
            client.legal = [a for a in range(PLAY_BASE, len(mask)) if mask[a]]
            slot = (client.legal[0] - PLAY_BASE) // CELLS
            client.legal = [a for a in client.legal if (a - PLAY_BASE) // CELLS == slot][::7][:4]
            act = client.legal[0]
            import rl.search as search_mod
            fork, env_copies = env.battle.fork, search_mod.env_copies
            for how, paired in (("", True), ("u1", False)):
                seeds, hands, many = [], [], []

                def watch(b):
                    rc = b.recard

                    def recard(opp, hand, queue, swaps):
                        hands.append((tuple(hand), tuple(queue), tuple(sorted(swaps.items()))))
                        return rc(opp, hand, queue, swaps)
                    b.recard = recard
                    return b

                def spy(seed=None, hide=None):
                    seeds.append(seed)
                    return watch(fork(seed=seed, hide=hide))

                def spy_many(env_, specs, blob=None):   # (paired: all copies made at once, rl.search.env_copies)
                    many.append(len(specs))
                    seeds.extend(s for s, _ in specs)
                    made = env_copies(env_, specs, blob)
                    for e in made:
                        watch(e.battle)
                    return made
                env.battle.fork, search_mod.env_copies = spy, spy_many
                cfg = SearchConfig.parse("k3,c3,h40,p1" + ("," + how if how else ""))
                cfg.keep_rows = True
                ts = TileSearch(client, "net", cfg, decks=[HOG.cards, PUMP.cards])
                try:
                    ts.choose(env, 0, env._obs(0), mask, act)
                finally:
                    del env.battle.fork
                    search_mod.env_copies = env_copies
                n = len(ts.rows[0]["cands"])
                self.assertEqual(len(seeds), 3 * n)
                self.assertEqual(many, [3 * n] if paired else [])
                per = [seeds[i * 3:(i + 1) * 3] for i in range(n)]       # (candidate-major, copy j)
                self.assertEqual(all(p == per[0] for p in per), paired)
                self.assertEqual(len(set(per[0])), 3)                    # (the copies themselves differ)
                if hands:
                    hp = [hands[i * 3:(i + 1) * 3] for i in range(n)]
                    self.assertEqual(all(h == hp[0] for h in hp), paired)
                dse = ts.rows[0]["dse"]
                self.assertEqual(dse is not None, paired)
                # (the copies' moves: with shared draws, each draw asked by every candidate's copy alike)
                self.assertTrue(client.draws)
                if paired:
                    self.assertTrue(all(0 <= d < DRAW_ROWS for d in client.draws))
                    self.assertTrue(all(k % n == 0 for k in Counter(client.draws).values()))
                else:
                    self.assertEqual(set(client.draws), {None})
                client.draws.clear()
                if paired:
                    self.assertEqual([dse[i][i] for i in range(n)], [0.0] * n)
        finally:
            env.close()

    def test_search_steps_without_observations_and_at_once(self):
        """A search's copies step without observations (step observe=False: the same battle and
        rewards, the observations made after the same as step's) and, with threads, all at once:
        the same scores as one at a time, the network's values depending on what it is shown."""
        import numpy as np
        from rl.env import TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        envs = [TwoPlayerEnv(CARDS) for _ in range(2)]
        try:
            for e in envs:
                e.reset(seed=11, decks=(HOG, PUMP))
            for i in range(30):
                acts = [[3, 6][i % 2] if e._acting(t) else 0 for t in (0, 1)]
                a = envs[0].step(acts)
                b = envs[1].step(acts, observe=False)
                self.assertEqual(a[1], b[1])
                self.assertIsNone(b[0])
                self.assertEqual(_copy_state(envs[0].battle), _copy_state(envs[1].battle))
                for t in (0, 1):
                    later = envs[1]._obs(t)
                    for k in a[0][t]:
                        np.testing.assert_array_equal(a[0][t][k], later[k])
                if a[2]:
                    break
        finally:
            for e in envs:
                e.close()

        class Client:                               # moves: the first legal one of a kind; values from the view
            def __init__(self, slots=2):
                self.asks, self.slots = [], slots

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts = []
                    for m in masks:
                        legal = np.flatnonzero(m)
                        if isinstance(how, tuple) and how[0] == "rank":
                            legal = [a for a in legal if a >= PLAY_BASE] or legal
                            acts.append(int(legal[min(int(how[2]) * 5, len(legal) - 1)]))
                        else:
                            acts.append(int(legal[-1]))
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        import multiprocessing as mp
        import threading
        import rl.search as search
        from rl.search_pool import helper_loop
        got = []
        # (and the copies made all at once, EngineBattle.fork_many; the halves taking turns instead of
        # lockstep; the copies shared with helpers (rl/search_pool.py, here threads with their own
        # stand-in clients): the same scores every way)
        for threads, at_once, lockstep, n_help in ((1, False, True, 0), (4, False, True, 0), (4, True, True, 0),
                                                   (4, True, False, 0), (4, True, False, 2)):
            env = TwoPlayerEnv(CARDS)
            search.FORK_AT_ONCE = at_once
            pipes, workers = [], []
            for _ in range(n_help):
                mine, theirs = mp.Pipe()
                w = threading.Thread(target=helper_loop, args=(theirs, Client(slots=8)), daemon=True)
                w.start()
                pipes.append(mine)
                workers.append(w)
            try:
                # (both views flipped left-right: a helper must see the battle's flip, not its own
                # encoder's - 2026-12-15, a packed env left it behind)
                env.battle_flip = lambda: [True, True]
                env.reset(seed=5, decks=(HOG, HOG))
                for _ in range(100):
                    if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                        break
                    env.step([6, 6])
                mask = env._mask(0)
                act = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE
                ts = TileSearch(Client(slots=8), "net", SearchConfig(k=3, copies=2, horizon=60, share=1.0, seed=3,
                                                                     keep_rows=True, threads=threads, lockstep=lockstep),
                                decks=[HOG.cards, PUMP.cards])
                ts.helpers = pipes
                ts.choose(env, 0, env._obs(0), mask, act)
                got.append((ts.rows[-1]["cands"], ts.rows[-1]["scores"], ts.rows[-1]["best"], ts.stats["copies"]))
                self.assertEqual(ts.client.asks, [])                # (every answer read)
            finally:
                env.close()
                search.FORK_AT_ONCE = True
                for c in pipes:
                    c.send(None)
                for w in workers:
                    w.join(30)
        self.assertGreater(len(set(got[0][1])), 1)          # (the copies' scores differ: a real check)
        for g in got[1:]:
            self.assertEqual(got[0], g)

    def test_helpers_report_every_count_of_their_copies(self):
        """A helper sends back every count its share of a search's copies adds to (rl/search_pool.py _COPY_STATS): one left out
        would read too low with helpers (2026-12-27: "one_move" was added to the search and not there)."""
        import inspect
        import re
        from rl.search import TileSearch
        from rl.search_pool import _COPY_STATS
        src = "".join(inspect.getsource(getattr(TileSearch, f)) for f in ("_run_units", "_play_out", "_asks", "_bare_moves", "_step_all"))
        self.assertEqual(set(re.findall(r'self\.stats\["(\w+)"\] \+=', src)), set(_COPY_STATS))

    def test_search_makes_one_move_decisions_itself(self):
        """A copy's decision with one legal move is made without the network, and a copy with only such decisions steps on
        without waiting (user 2026-12-27): the same scores as asking about every one, with fewer decisions asked - in both
        ways of stepping, in live timing's searches, and for a network that never saves up (its save-ups don't count)."""
        import numpy as np
        import rl.search as search
        from rl.env import SAVE_BASE, TwoPlayerEnv
        from rl.infer import PolicyClient
        from rl.search import SearchConfig, TileSearch

        class Client(PolicyClient):                 # (the real one's forced(); answers made here from what is shown)
            def __init__(self, never):
                self.asks, self.slots, self.never_saves, self.one = [], 8, {"net"} if never else set(), 0
                self.rows = 0

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)
                for key, _, masks, how, *_ in parts:
                    if how is not True and not isinstance(how, tuple):      # (not the copies' last values, nor the candidates)
                        self.rows += len(masks)
                        self.one += sum(self.forced(key, m) is not None for m in masks)

            def recv(self):
                out = []
                for key, obs, masks, how, *_ in self.asks.pop(0):
                    acts, vals = [], []
                    for o, m in zip(obs, masks):
                        legal = np.flatnonzero(m)
                        if key in self.never_saves:
                            legal = np.array([x for x in legal if x < SAVE_BASE or x >= PLAY_BASE])
                        see = sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o))
                        if isinstance(how, tuple) and how[0] == "rank":
                            legal = np.array([x for x in legal if x >= PLAY_BASE] or legal)
                            acts.append(int(legal[min(int(how[2]) * 5, len(legal) - 1)]))
                        else:                       # (a move that depends on the view: plays and waits both come up)
                            acts.append(int(legal[int(see * 1000) % len(legal)]))
                        vals.append(see % 1.0)
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        saved = 0
        for never, more, think in ((False, {}, 0), (True, {}, 0), (True, {"lockstep": True}, 0),
                                   (True, {"trim_waits": True, "drop_on_play": True}, 12)):
            got, asked = [], []
            for skip in (False, True):
                env = TwoPlayerEnv(CARDS)
                search.SKIP_ONE_MOVE = skip
                try:
                    env.reset(seed=5, decks=(HOG, PUMP))
                    n = 0
                    ts = TileSearch(Client(never), "net", SearchConfig(k=3, copies=3, horizon=180, share=1.0, seed=3, keep_rows=True,
                                                                       threads=4, **more), decks=[HOG.cards, PUMP.cards])
                    ts.think = think
                    for _ in range(400):
                        if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                            mask = env._mask(0)
                            act = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE
                            best = ts.choose(env, 0, env._obs(0), mask, act)
                            env.step([best, 6])
                            n += 1
                            if n == 3:
                                break
                        else:
                            env.step([6, 6])
                    got.append([(r["cands"], r["scores"], r["best"]) for r in ts.rows] + [ts.stats["copies"], ts.stats["stale"]])
                    asked.append((ts.client.rows, ts.client.one, ts.stats["one_move"]))
                    self.assertEqual(ts.client.asks, [])                # (every answer read)
                finally:
                    env.close()
                    search.SKIP_ONE_MOVE = True
            self.assertEqual(len(got[0]), 5)                            # (three searches made)
            self.assertEqual(got[0], got[1], (never, more))
            (rows0, one0, made0), (rows1, one1, made1) = asked
            self.assertEqual((made0, one1), (0, 0), (never, more))      # (off: none made here; on: none asked)
            self.assertEqual(rows0 - rows1, one0)                       # (exactly those are left out)
            self.assertEqual(made1, one0)
            saved += one0
        self.assertGreater(saved, 50)                                   # (they do come up: a real check)

    def test_bare_search_asks_no_moves(self):
        """The bare search ("b1", user 2026-12-21): after its candidate nobody plays in the copies and
        no move is asked from the network - only the tiles to try and each copy's value at its end -
        while the usual search asks moves all the way. The battle itself is left as it was."""
        import numpy as np
        from rl.env import TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        class Client:
            def __init__(self):
                self.asks, self.slots, self.sent, self.moves = [], 8, 0, 0

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)
                self.sent += 1

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts = []
                    for m in masks:
                        legal = np.flatnonzero(m)
                        if isinstance(how, tuple) and how[0] == "rank":
                            legal = [a for a in legal if a >= PLAY_BASE] or legal
                            acts.append(int(legal[min(int(how[2]) * 5, len(legal) - 1)]))
                        else:
                            self.moves += how is not True       # (True: a value request, no move wanted)
                            acts.append(int(legal[-1]))
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        self.assertTrue(SearchConfig.parse("k3,b1").bare)
        self.assertFalse(SearchConfig.parse("k3").bare)
        seen = {}
        for bare in (False, True):
            env = TwoPlayerEnv(CARDS)
            try:
                env.reset(seed=5, decks=(HOG, HOG))
                for _ in range(100):
                    if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                        break
                    env.step([6, 6])
                mask = env._mask(0)
                act = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE
                before = _copy_state(env.battle)
                ts = TileSearch(Client(), "net", SearchConfig(k=3, copies=2, horizon=120, share=1.0, seed=3,
                                                              keep_rows=True, threads=4, bare=bare),
                                decks=[HOG.cards, PUMP.cards])
                ts.choose(env, 0, env._obs(0), mask, act)
                self.assertEqual(ts.client.asks, [])
                self.assertEqual(_copy_state(env.battle), before)
                self.assertEqual(ts.stats["copies"], 2 * len(ts.rows[-1]["cands"]))
                seen[bare] = (ts.client.moves, ts.client.sent, ts.rows[-1]["scores"])
            finally:
                env.close()
        self.assertEqual(seen[True][0], 0)                  # (bare: not one move asked)
        self.assertGreater(seen[False][0], 0)               # (the usual search does ask them: a real check)
        self.assertLess(seen[True][1], seen[False][1])
        self.assertTrue(all(np.isfinite(seen[True][2])))

    def test_search_from_where_the_battle_will_be(self):
        """A search told how long it thinks (TileSearch.think / lead, "+live:...,a1" in rl/exam.py,
        user 2026-12-15): every copy first plays that long on with its player waiting, then plays its
        candidate and looks ahead its full horizon from there; a candidate no longer legal by then
        is counted stale and the network's own move played. The same with helpers."""
        import multiprocessing as mp
        import threading
        import numpy as np
        import rl.search as search
        from rl.env import WAITS, TwoPlayerEnv
        from rl.exam import search_parts
        from rl.search import SearchConfig, TileSearch, thinking_wait
        from rl.search_pool import helper_loop

        m = np.zeros(len(WAITS) + 4, bool)
        m[:len(WAITS)] = True
        self.assertEqual(WAITS[thinking_wait(m, 5)], 5)
        self.assertEqual(WAITS[thinking_wait(m, 4)], 3)
        self.assertEqual(WAITS[thinking_wait(m, 0)], 1)
        m[:len(WAITS) - 1] = False                  # (nothing to time: only the long wait is offered)
        self.assertEqual(thinking_wait(m, 5), len(WAITS) - 1)
        self.assertEqual(search_parts("a.pt@split0.1+search:k8+live:t5,a1"), ("a.pt@split0.1", {"search": "k8", "live": "t5,a1"}))

        class Client:                               # moves: the last legal one; values from the view
            def __init__(self, slots=8):
                self.asks, self.slots = [], slots

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts = []
                    for mk in masks:
                        legal = np.flatnonzero(mk)
                        if isinstance(how, tuple) and how[0] == "rank":
                            legal = [a for a in legal if a >= PLAY_BASE] or legal
                            acts.append(int(legal[min(int(how[2]) * 5, len(legal) - 1)]))
                        else:
                            acts.append(int(legal[-1]))
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        env_copies = search.env_copies
        got = {}
        for think, n_help in ((0, 0), (10, 0), (10, 2)):
            env = TwoPlayerEnv(CARDS)
            pipes, workers, steps = [], [], []
            for _ in range(n_help):
                mine, theirs = mp.Pipe()
                w = threading.Thread(target=helper_loop, args=(theirs, Client()), daemon=True)
                w.start()
                pipes.append(mine)
                workers.append(w)

            def spy(env_, specs, blob=None):        # (every copy's steps noted: [tick, both moves])
                made = env_copies(env_, specs, blob)
                for e in made:
                    log, step = [], e.step
                    steps.append(log)
                    e.step = lambda acts, observe=True, log=log, step=step, e=e: (log.append((e.battle.tick, list(acts))),
                                                                                  step(acts, observe=observe))[1]
                return made
            try:
                env.reset(seed=5, decks=(HOG, HOG))
                for _ in range(100):
                    if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                        break
                    env.step([6, 6])
                mask = env._mask(0)
                now = env.battle.tick
                act = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE
                ts = TileSearch(Client(), "net", SearchConfig(k=3, copies=2, horizon=60, share=1.0, seed=3,
                                                              keep_rows=True, threads=4),
                                decks=[HOG.cards, PUMP.cards])
                ts.helpers, ts.think = pipes, think
                if not n_help:
                    search.env_copies = spy
                ts.choose(env, 0, env._obs(0), mask, act)
                row = ts.rows[-1]
                got[think, n_help] = (row["cands"], row["scores"], row["best"], ts.stats["copies"], ts.stats["stale"])
                self.assertEqual(ts.client.asks, [])
                if not n_help:
                    self.assertEqual(len(steps), len(row["cands"]) * 2)
                    for log in steps:
                        mine_ = [(tick, a[0]) for tick, a in log]
                        first_play = next((tick, a) for tick, a in mine_ if a >= PLAY_BASE)
                        self.assertIn(first_play[1], row["cands"])              # (its candidate, when ready)
                        if think:
                            self.assertEqual(mine_[0], (now, thinking_wait(mask, think)))   # (waits while thinking)
                            self.assertGreaterEqual(first_play[0], now + think)
                            self.assertTrue(all(a < len(WAITS) for tick, a in mine_ if tick < now + think))
                            self.assertGreaterEqual(log[-1][0], now + think)
                        else:
                            self.assertEqual(first_play[0], now)
                if think and not n_help:
                    # a candidate that isn't legal when the thinking is over: stale, the network's move there
                    bad = int(np.flatnonzero(~mask[PLAY_BASE:])[0]) + PLAY_BASE
                    before = ts.stats["stale"]
                    sc = ts._score(env, 0, [bad, act], None, [think, think])
                    self.assertEqual(ts.stats["stale"] - before, 2)
                    self.assertEqual(len(sc), 2)
                    self.assertEqual(ts.client.asks, [])
            finally:
                search.env_copies = env_copies
                env.close()
                for c in pipes:
                    c.send(None)
                for w in workers:
                    w.join(30)
        self.assertEqual(got[0, 0][4], 0)
        self.assertEqual(got[0, 0][0], got[10, 0][0])       # (the same candidates,
        self.assertNotEqual(got[0, 0][1], got[10, 0][1])    # judged from a later moment)
        self.assertEqual(got[10, 0], got[10, 2])            # (helpers: the same search)

    def test_searched_wait_counts_from_its_search(self):
        """Live timing with "w1" (rl/exam.py, user 2026-12-16): the thinking time is taken off a
        searched wait (trimmed_wait); one that is over already gives a new decision. A search looking
        ahead (TileSearch.think) plays its wait candidates the same way in its copies."""
        import numpy as np
        import rl.search as search
        from rl.env import WAITS, TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch, trimmed_wait

        m = np.zeros(len(WAITS) + 4, bool)
        m[:len(WAITS)] = True
        w = WAITS.index
        self.assertEqual(WAITS[trimmed_wait(m, w(40), 10)], 20)     # (30 ticks left: the longest wait not past them)
        self.assertEqual(WAITS[trimmed_wait(m, w(20), 10)], 10)
        self.assertEqual(WAITS[trimmed_wait(m, w(10), 9)], 1)
        self.assertIsNone(trimmed_wait(m, w(10), 10))               # (over already)
        self.assertIsNone(trimmed_wait(m, w(5), 12))

        class Client:                               # moves: the last legal one; values from the view
            slots = 8

            def __init__(self):
                self.asks = []

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts = [int(np.flatnonzero(mk)[-1]) for mk in masks]
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        env_copies = search.env_copies
        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, HOG))
            for _ in range(100):
                if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                    break
                env.step([6, 6])
            mask, now = env._mask(0), env.battle.tick
            self.assertTrue(mask[:len(WAITS)].all())            # (every wait is offered: a card can be played)
            for trim in (False, True):
                steps = []

                def spy(env_, specs, blob=None):
                    made = env_copies(env_, specs, blob)
                    for e in made:
                        log, step = [], e.step
                        steps.append(log)
                        e.step = lambda acts, observe=True, log=log, step=step, e=e: (log.append((e.battle.tick, acts[0])),
                                                                                      step(acts, observe=observe))[1]
                    return made
                ts = TileSearch(Client(), "net", SearchConfig(copies=1, horizon=40, seed=3, threads=1, trim_waits=trim))
                search.env_copies = spy
                try:
                    ts._score(env, 0, [w(40), w(5)], None, [10, 10])
                finally:
                    search.env_copies = env_copies
                self.assertEqual(ts.client.asks, [])
                long_, short = steps
                self.assertEqual(long_[0], (now, w(10)))            # (the thinking time: a wait of its length)
                self.assertEqual(short[0], (now, w(10)))
                after = lambda log: next(a for tick, a in log if tick >= now + 10)    # noqa: E731
                if trim:
                    self.assertEqual(WAITS[after(long_)], 20)       # (40 less the 10 gone: the longest not past 30)
                    self.assertGreaterEqual(after(short), PLAY_BASE)    # (over already: the network's move, a play here)
                else:
                    self.assertEqual(after(long_), w(40))
                    self.assertEqual(after(short), w(5))
        finally:
            env.close()

    def test_search_skipped_when_the_network_is_sure(self):
        """"q<share>" (rl/search.py SearchConfig.sure, user 2026-12-16): the tile search reads how sure
        the network is of its tile from the ranked tiles it asks for anyway - its tile's share of their
        probability - and at that level or above plays it unsearched (no copies); below, it searches
        and notes how sure it was and whether it changed the move (TileSearch.sure)."""
        import math
        import numpy as np
        from rl.env import TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        class Client:                               # ranked tiles: the top one 0.9 likely, the rest 0.01
            slots = 8

            def __init__(self):
                self.asks = []

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts, lps = [], []
                    for mk in masks:
                        legal = np.flatnonzero(mk)
                        if isinstance(how, tuple) and how[0] == "rank":
                            play = [a for a in legal if a >= PLAY_BASE] or list(legal)
                            acts.append(int(play[min(int(how[2]), len(play) - 1)]))
                            lps.append(math.log(0.9 if how[2] == 0 else 0.01))
                        else:
                            acts.append(int(legal[-1]))
                            lps.append(0.0)
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, lps, vals))
                return out

        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, HOG))
            for _ in range(100):
                if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                    break
                env.step([6, 6])
            mask = env._mask(0)
            top = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE      # (the top-ranked tile: its card, first legal)
            sure = 0.9 / (0.9 + 0.01 * 7)
            for q, searched in ((0.0, 1), (round(sure + 0.01, 3), 1), (round(sure - 0.01, 3), 0)):
                ts = TileSearch(Client(), "net", SearchConfig(k=8, copies=1, horizon=20, share=1.0, seed=3, threads=1, sure=q))
                ts.choose(env, 0, env._obs(0), mask, top)
                self.assertEqual(ts.client.asks, [])
                self.assertEqual(ts.stats["searched"], searched, q)
                self.assertEqual(ts.sure["skip"], 1 - searched)
                self.assertEqual(ts.stats["copies"] > 0, bool(searched))
                if searched:
                    self.assertEqual(ts.sure["n"], 1)
                    self.assertEqual(ts.sure[f"cf{int(sure * 10)}"], 1)     # (noted as 0.9+ sure)
            # (a tile that isn't its top one: not sure at all, always searched)
            other = int(np.flatnonzero(mask[PLAY_BASE:])[1]) + PLAY_BASE
            ts = TileSearch(Client(), "net", SearchConfig(k=8, copies=1, horizon=20, share=1.0, seed=3, threads=1, sure=0.5))
            ts.choose(env, 0, env._obs(0), mask, other)
            self.assertEqual((ts.stats["searched"], ts.sure["skip"], ts.sure["cf0"]), (1, 0, 1))
            self.assertEqual(SearchConfig.parse("q0.8").sure, 0.8)
        finally:
            env.close()

    def test_half_serving_only_on_the_gpu_when_asked(self):
        """The server's moves in half precision: on the GPU by default (2026-12-16), never on the CPU,
        off with ROYALE_SERVE_HALF=0. Training has it on too, checked against full precision (tests/test_run5.py)."""
        import contextlib
        import os
        from unittest import mock
        from rl.infer import PolicyServer
        srv = PolicyServer(lambda: [], lambda: None, device="cpu")
        self.assertFalse(srv.half)
        self.assertIsInstance(srv._amp(), contextlib.nullcontext)
        with mock.patch.dict(os.environ, {"ROYALE_SERVE_HALF": "1"}):
            self.assertFalse(PolicyServer(lambda: [], lambda: None, device="cpu").half)    # (the CPU: never)
        # (only the flag is read: no network goes on the GPU, so the guard against a second GPU server
        # beside running training is not in question here - 2026-12-19 it failed the suite run beside training)
        guard = mock.patch("rl.infer.training_elsewhere", return_value=None)
        guard.start()
        self.addCleanup(guard.stop)
        env = {k: v for k, v in os.environ.items() if k != "ROYALE_SERVE_HALF"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(PolicyServer(lambda: [], lambda: None, device="cuda").half)    # (the GPU: on)
        with mock.patch.dict(os.environ, {"ROYALE_SERVE_HALF": "0"}):
            self.assertFalse(PolicyServer(lambda: [], lambda: None, device="cuda").half)
        from pathlib import Path
        src = (Path(__file__).resolve().parents[1] / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        self.assertNotIn("ROYALE_SERVE_HALF", src)
        self.assertRegex(src, r"PolicyServer\([^\n]*\n[^\n]*check_half=True")          # (training: never unchecked)

    def test_copies_pick_sharper_with_shared_draws(self):
        """"m<T>" / "o<T>": a copy's side picks at split T; a split pick with a shared draw row is the
        same pick every time (paired copies), the kind of move the one a sampled pick takes from that row."""
        import torch
        from rl.env import N_ACTIONS, PLAY_BASE
        from rl.model import draw_table, pick_moves
        from rl.search import SearchConfig, TileSearch
        cfg = SearchConfig.parse("k8,c4,m0.1,o0.2")
        self.assertEqual((cfg.pick_me, cfg.pick_opp), (0.1, 0.2))
        self.assertEqual((SearchConfig.parse("k8").pick_me, SearchConfig.parse("k8").pick_opp), (-1.0, -1.0))
        s = TileSearch(None, "net", cfg)
        s._me = 1
        self.assertEqual((s._how(1), s._how(0)), (("split", 0.1), ("split", 0.2)))
        s.cfg = SearchConfig.parse("k8,m0.1")
        self.assertEqual((s._how(1), s._how(0)), (("split", 0.1), False))
        g = torch.Generator().manual_seed(5)
        lg = torch.randn((64, N_ACTIONS), generator=g) * 3
        mask = torch.rand((64, N_ACTIONS), generator=g) < 0.6
        mask[:, 0] = True
        draw = torch.arange(64) * 3
        a1, _ = pick_moves(lg, mask, ("split", 0.1), draw=draw)
        a2, _ = pick_moves(lg, mask, ("split", 0.1), draw=draw)
        self.assertTrue(torch.equal(a1, a2))                                   # (paired: the same pick)
        sampled, _ = pick_moves(lg, mask, False, draw=draw)
        self.assertTrue(torch.equal(a1 >= PLAY_BASE, sampled >= PLAY_BASE))    # (the kind as sampled)
        self.assertTrue(bool(mask.gather(1, a1[:, None]).all()))                # (always a legal move)
        greedy, _ = pick_moves(lg, mask, ("split", 0.0), draw=draw)             # (T 0: the best play)
        lgm = lg.masked_fill(~mask, -1e9)
        play = greedy >= PLAY_BASE
        self.assertTrue(torch.equal(greedy[play], lgm[play, PLAY_BASE:].argmax(-1) + PLAY_BASE))
        self.assertEqual(draw_table("cpu").shape[1], N_ACTIONS)

    def test_battle_writer_keeps_all_when_asked(self):
        """rl/replay.BattleWriter keep=None (a recorded match, 12-16) keeps every battle; the default keeps KEEP_FILES."""
        import tempfile
        from pathlib import Path
        from rl import replay
        from rl.replay import BattleWriter
        with tempfile.TemporaryDirectory() as d:
            for keep, n in ((None, 5), (2, 2)):
                sub = Path(d) / str(keep)
                w = BattleWriter(sub, tag="x", keep=keep)
                w.frame = lambda env: None
                for _ in range(5):
                    w.start(None, {})
                    w.end_battle(None)
                self.assertEqual(len(list(sub.glob("battle_*.jsonl"))), n)
            self.assertEqual(BattleWriter(Path(d) / "dflt").keep, replay.KEEP_FILES)

    def test_search_test_refuses_more_games_than_pairings(self):
        """tools/search_test.py: more --games than deck pairings stops at once (exit 3, not retried) with the most it
        can play (12-17: --games 338 on 13 decks quietly played 169)."""
        import subprocess
        import tempfile
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, "-I", str(root / "tools" / "search_test.py"), "x.pt", "--games", "5",
                                "--decks", "vs:Hog 2.6 Cycle|Hog EQ/Hog EQ", "--arms", "plain", "--out", d],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 3, r.stderr[-500:])
            self.assertIn("at most 4 games", r.stderr)
            self.assertFalse(list(Path(d).iterdir()))

    def test_real_play_spec(self):
        """rl/play_setup.py (user 2026-12-16): a saved policy's real-play spec - split 0.1, both searches gated,
        mixed batches, live timing with look-ahead, the short-wait skip and the rolling average; one game: its
        searches' real times ("m1") and 2 helpers; many: drawn times; other specs untouched. And it parses."""
        from rl.exam import search_parts
        from rl.play_setup import real_play
        s = real_play("x/snap.pt")
        self.assertTrue(s.startswith("x/snap.pt@split0.1+choice:"))
        path, parts = search_parts(s)
        self.assertEqual(path, "x/snap.pt@split0.1")
        self.assertIn("G1", parts["choice"])
        self.assertIn("G1", parts["search"])
        self.assertEqual((parts["together"], parts["procs"]), ("mix", "2"))
        live = parts["live"].split(",")
        for k in ("a1", "s2", "r1", "m1"):        # (s2: the short-wait skip on the rolling guesses, 12-17)
            self.assertIn(k, live)
        many = search_parts(real_play("x/snap.pt@t1", one_game=False))[1]
        self.assertNotIn("procs", many)
        self.assertNotIn("m1", many["live"].split(","))
        self.assertTrue(real_play("x/snap.pt@t1", one_game=False).startswith("x/snap.pt@t1+"))
        self.assertEqual(real_play("heuristic"), "heuristic")
        self.assertEqual(real_play("x/snap.pt+search:k8"), "x/snap.pt+search:k8")

    def test_think_clock_rolls(self):
        """rl/think_clock.py: the base time until one is seen, then the average of the last 100 (user
        2026-12-16; q=0.85: the time 85% finished within); saved and read back; ms -> ticks rounded up."""
        import os
        import tempfile
        from rl.exam import search_parts
        from rl.think_clock import ThinkClock, think_ticks
        c = ThinkClock({"c": 10, "t": 20, "b": 25})
        self.assertEqual((c.guess("c"), c.guess("t"), c.guess("b")), (10, 20, 25))
        for x in range(1, 201):                 # (only the last 100: 101..200)
            c.add("t", x)
        self.assertEqual(c.guess("t"), 151)                 # (average 150.5, rounded)
        self.assertEqual(c.guess("c"), 10)
        for x in (5, 5, 5, 5, 5, 5, 5, 5, 5, 40):
            c.add("c", x)
        self.assertEqual(c.guess("c"), 9)                   # (8.5, rounded)
        q = ThinkClock({"t": 1}, q=0.85)
        for x in range(1, 201):
            q.add("t", x)
        self.assertEqual(q.guess("t"), 185)                 # (the old aim: 85% of 101..200 within 185)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "clock.json")
            c.path = p
            c.save()
            back = ThinkClock({"c": 1, "t": 1, "b": 1}, path=p)
            self.assertEqual((back.guess("t"), back.guess("c"), back.guess("b")), (151, 9, 1))
        self.assertEqual((think_ticks(1), think_ticks(50), think_ticks(51), think_ticks(620)), (1, 1, 2, 13))
        self.assertEqual(search_parts("a.pt+choice:c4+live:c10,t20,b25,a1,v1,r1")[1]["live"], "c10,t20,b25,a1,v1,r1")

    def test_mixed_batch_only_for_a_wanted_card(self):
        """"+together:mix" (user 2026-12-16): one batch only when the network's own move is a card; a wait
        or the ability button runs the wait-vs-play search alone (and its shorter thinking time decides
        what counts as a short wait)."""
        from rl.env import ABILITY, PLAY_BASE
        from rl.exam import batch_now, search_parts, short_wait
        card, wait = PLAY_BASE + 3, 2
        self.assertEqual([batch_now("mix", card), batch_now("mix", wait), batch_now("mix", ABILITY)], [True, False, False])
        self.assertEqual([batch_now(True, card), batch_now(True, wait)], [True, True])
        self.assertEqual([batch_now(False, card), batch_now(False, wait)], [False, False])
        self.assertEqual(search_parts("a.pt+choice:c4+search:k8+together:mix")[1]["together"], "mix")
        from types import SimpleNamespace
        from rl.exam import together_mode
        self.assertEqual(together_mode(SimpleNamespace(together="mix"), object(), object()), "mix")
        self.assertIs(together_mode(SimpleNamespace(together=True), object(), object()), True)
        self.assertIs(together_mode(SimpleNamespace(together="mix"), None, object()), False)
        self.assertIs(together_mode(SimpleNamespace(), object(), object()), False)
        live = {"c": 8, "t": 16, "b": 12, "s": 1}
        from rl.env import WAITS
        w = WAITS.index(10)                     # (a wait between c and b)
        self.assertFalse(short_wait(live, w, batch_now("mix", w)))  # (searched: c is the time that counts)
        self.assertTrue(short_wait(live, w, batch_now(True, w)))

    def test_batch_charged_for_what_it_ran(self):
        """A batch is charged for the searches it ran (user 2026-12-16): both -> "b", only wait vs play -> "c",
        only tiles -> "t" (the other skipped as sure); its copies look ahead by the batch time only when both ran."""
        from rl.exam import batch_charge
        live = {"c": 13, "t": 16, "b": 17}
        self.assertEqual([batch_charge(live, True, True), batch_charge(live, True, False), batch_charge(live, False, True),
                          batch_charge(live, False, False)], [("b", 17), ("c", 13), ("t", 16), (None, 0)])
        self.assertEqual(batch_charge({"c": 13, "t": 16}, True, True), ("b", 16))      # (no measured batch: the longer)

    def test_search_gate_logs_and_skips(self):
        """rl/search_gate.py (user 2026-12-16): features from the battle, the gate's guessed gain against its
        cut, "L1" / "G1" settings, a search's log entry."""
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        from rl.engine import ARENA_H
        from rl.env import PLAY_BASE
        from rl.search import SearchConfig, TileSearch
        from rl.search_gate import FEATURES, SearchGate, gate_features
        u = lambda team, y: SimpleNamespace(team=team, y=y)
        b = SimpleNamespace(units=[u(0, 1000), u(1, 2000), u(1, ARENA_H - 1000), u(0, ARENA_H - 2000)], tick=2400,
                            crowns=lambda: [1, 0], free_elixir=lambda t: 5.0, tower_fraction=lambda t: 0.75 if t == 0 else 0.5)
        f = gate_features(SimpleNamespace(battle=b), 0, PLAY_BASE + 4, 0.8, 8)
        self.assertEqual(len(f), len(FEATURES))
        d = dict(zip(FEATURES, f))
        self.assertEqual((d["conf"], d["options"], d["elixir"], d["minutes"], d["overtime"]), (0.8, 8.0, 5.0, 2.0, 0.0))
        self.assertEqual((d["crowns_own"], d["crowns_opp"], d["towers_own"], d["towers_opp"]), (1.0, 0.0, 0.75, 0.5))
        self.assertEqual((d["units_own"], d["units_opp"], d["threat"], d["push"], d["is_card"]), (2.0, 2.0, 1.0, 1.0, 1.0))
        n = len(FEATURES)
        gate = {"features": list(FEATURES), "kinds": {k: {"mu": [0.0] * n, "sd": [1.0] * n, "w": [0.1] + [0.0] * (n - 1),
                                                          "b": 0.0, "cut": 0.05} for k in ("tile", "choice")}}
        with tempfile.TemporaryDirectory() as dd:
            p = os.path.join(dd, "gate.json")
            open(p, "w").write(json.dumps(gate))
            g = SearchGate(p)
            self.assertAlmostEqual(g.gain("tile", f), 0.08)
            self.assertFalse(g.skip("tile", f))                          # (0.08 >= 0.05: searched)
            self.assertTrue(g.skip("tile", [0.2] + f[1:]))               # (0.02: skipped)
        cfg = SearchConfig.parse("k8,L1,G1")
        self.assertEqual((cfg.log, cfg.gate), (True, True))
        s = TileSearch(None, "net", SearchConfig.parse("k8,L1"))
        s._feats = f
        s._note_sure(0.8, True, 0.031234567)
        self.assertEqual(s.log, [{"f": [round(x, 4) for x in f], "c": 0.8, "m": 1, "g": 0.03123}])
        s._note_sure(0.8, False, 0.0)                                   # (no features worked out: nothing logged)
        self.assertEqual(len(s.log), 1)

    def test_gate_warns_on_another_network(self):
        """The guard (user 2026-12-16): a gate file names the network it was fit on; a search with a different
        network gets a warning (once), the same network none, a file with no record one, a stand-in key none."""
        import io
        import json
        import os
        import tempfile
        from contextlib import redirect_stderr
        from rl import search_gate
        from rl.search_gate import FEATURES, SearchGate, net_id
        n = len(FEATURES)
        kinds = {k: {"mu": [0.0] * n, "sd": [1.0] * n, "w": [0.0] * n, "b": 0.0, "cut": 0.0} for k in ("tile", "choice")}
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.pt"), os.path.join(d, "b.pt")
            open(a, "wb").write(b"net a")
            open(b, "wb").write(b"net b")
            g = os.path.join(d, "gate.json")
            open(g, "w").write(json.dumps({"features": list(FEATURES), "kinds": kinds, "net": net_id(a)}))
            gate = SearchGate(g)
            search_gate._WARNED.clear()
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertIsNone(gate.check(a))                    # (its own network)
                self.assertIn("a.pt", gate.check(b))                # (another: named both ways)
                gate.check(b)
                self.assertIsNone(gate.check("net"))                # (a stand-in, not a file)
            self.assertEqual(err.getvalue().count("WARNING"), 1)    # (once)
            open(g, "w").write(json.dumps({"features": list(FEATURES), "kinds": kinds}))
            with redirect_stderr(io.StringIO()):
                self.assertIn("doesn't say", SearchGate(g).check(a))

    def test_gate_fit_runs_on_few_games(self):
        """tools/fit_search_gate.py fits and writes a gate even from one logged game (12-16: splitting by game
        left the judged half empty); the gate file loads and guesses."""
        import json
        import os
        import random
        import sys
        import tempfile
        from unittest import mock
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
        import fit_search_gate
        from rl.search_gate import FEATURES, SearchGate
        rng = random.Random(3)
        n = len(FEATURES)
        slog = {k: [{"f": [rng.random() for _ in range(n)], "c": rng.random(), "m": 1, "g": rng.random() * 0.05}
                    for _ in range(60)] for k in ("tile", "choice")}
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "gatelog.jsonl"), os.path.join(d, "gate.json")
            open(src, "w").write(json.dumps({"won": True, "slog": slog}) + "\n")
            with mock.patch.object(sys, "argv", ["fit", src, out, "20"]), mock.patch("builtins.print"):
                fit_search_gate.main()
            g = SearchGate(out)
            self.assertGreaterEqual(g.gain("tile", slog["tile"][0]["f"]), 0.0)

    def test_search_test_other_side_swaps_seats(self):
        """search_test --other-side: every pairing's other game (the seat swapped), none in common."""
        import importlib.util
        spec = importlib.util.spec_from_file_location("search_test_mod", Path(__file__).resolve().parents[1] / "tools" / "search_test.py")
        st = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(st)
        one = st.game_numbers(13, 169)
        other = [n ^ 1 for n in one]
        self.assertEqual(len(one), 169)
        self.assertFalse(set(one) & set(other))
        self.assertEqual(sorted(one + other), list(range(338)))
        self.assertEqual(sorted({n % 2 for n in one}), [0, 1])          # (both seats in each half)

    def test_short_wait_skips_the_search(self):
        """"+live:...,s1": only a network wait shorter than a wait-vs-play search's thinking time skips the searches."""
        from rl.env import ABILITY, PLAY_BASE, WAITS
        from rl.exam import search_parts, short_wait
        live = {"c": 10, "t": 10, "a": 1, "s": 1}
        self.assertTrue(any(w < 10 for w in WAITS) and any(w >= 10 for w in WAITS))
        for i, w in enumerate(WAITS):
            self.assertEqual(short_wait(live, i), w < 10, (i, w))
        self.assertFalse(short_wait(live, ABILITY))
        self.assertFalse(short_wait(live, PLAY_BASE))
        self.assertFalse(short_wait({"c": 10, "t": 10, "a": 1}, 0))          # (off without s1)
        self.assertEqual(search_parts("a.pt+choice:c4+live:c10,a1,s1")[1]["live"], "c10,a1,s1")
        # (one batch with its own measured time "b": the skip compares with that, not with "c")
        batch = {"c": 8, "t": 27, "b": 25, "s": 1}
        i20 = WAITS.index(20)
        self.assertTrue(short_wait(batch, i20, together=True))
        self.assertFalse(short_wait(batch, i20))
        self.assertEqual(short_wait({"c": 8, "t": 27, "s": 1}, i20, together=True), False)   # (no b: c)
        # ("r1", 12-17: the rolling guesses in place of the fixed times - a guess past the wait skips it)
        self.assertFalse(short_wait(live, i20))                                   # (fixed c 10 < wait 20)
        self.assertTrue(short_wait(live, i20, guess={"c": 25, "b": 0}))           # (guessed 25 > 20)
        self.assertFalse(short_wait(batch, i20, together=True, guess={"c": 8, "b": 15}))   # (batch guess 15)
        self.assertTrue(short_wait(batch, i20, together=True, guess={"c": 8, "b": 22}))

    def test_search_copies_drop_the_candidate_when_the_opponent_plays(self):
        """Live timing with "e1" (rl/exam.py, user 2026-12-16): the opponent playing a card while a
        search thinks throws the search away. A search looking ahead plays its copies the same way:
        a copy whose opponent played a card during the thinking time goes on with the network's own
        move, its candidate never played."""
        import numpy as np
        import rl.search as search
        from rl.env import WAITS, TwoPlayerEnv
        from rl.search import SearchConfig, TileSearch

        class Client:                               # moves: the last legal one; values from the view
            slots = 8

            def __init__(self):
                self.asks = []

            def send(self, parts, slot=0, greedy=False):
                self.asks.append(parts)

            def recv(self):
                out = []
                for _, obs, masks, how, *_ in self.asks.pop(0):
                    acts = [int(np.flatnonzero(mk)[-1]) for mk in masks]
                    vals = [float(sum(float(np.asarray(o[k], np.float64).sum()) for k in sorted(o)) % 1.0) for o in obs]
                    out.append((acts, [0.0] * len(acts), vals))
                return out

        env_copies = search.env_copies
        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=5, decks=(HOG, HOG))
            for _ in range(100):
                if env._acting(0) and env._mask(0)[PLAY_BASE:].any():
                    break
                env.step([6, 6])
            mask, now = env._mask(0), env.battle.tick
            cand = int(np.flatnonzero(mask[PLAY_BASE:])[0]) + PLAY_BASE     # (not the stand-in network's own: the last legal)
            lead, seen0, logs = 60, len(env.battle.played[1]), {}
            for drop in (False, True):
                steps = []

                def spy(env_, specs, blob=None):
                    made = env_copies(env_, specs, blob)
                    for e in made:
                        log, step = [], e.step
                        steps.append(log)
                        e.step = lambda acts, observe=True, log=log, step=step, e=e: (
                            log.append((e.battle.tick, acts[0], len(e.battle.played[1]))), step(acts, observe=observe))[1]
                    return made
                ts = TileSearch(Client(), "net", SearchConfig(copies=1, horizon=40, seed=3, threads=1, drop_on_play=drop))
                search.env_copies = spy
                try:
                    ts._score(env, 0, [cand, cand + 1 if mask[cand + 1] else cand], None, [lead, lead])
                finally:
                    search.env_copies = env_copies
                self.assertEqual(ts.client.asks, [])
                logs[drop] = steps[0]
            # (the copies' opponent - the stand-in network - plays a card that lands inside the thinking time)
            landed = next((tick for tick, _, n in logs[False] if n > seen0), None)
            if landed is None or landed >= now + lead:
                self.skipTest("the opponent's card did not land inside the thinking time")
            plays = {d: [(tick, a) for tick, a, _ in logs[d] if a >= PLAY_BASE] for d in logs}
            self.assertEqual(plays[False][0][1], cand)              # (kept: its candidate, when the thinking is over)
            self.assertGreaterEqual(plays[False][0][0], now + lead)
            self.assertTrue(all(a < len(WAITS) for tick, a, _ in logs[False] if tick < now + lead))
            self.assertNotEqual(plays[True][0][1], cand)            # (thrown away: the network's own move,
            self.assertLess(plays[True][0][0], now + lead)          # at once, before the thinking would have ended)
            self.assertGreaterEqual(plays[True][0][0], landed)
        finally:
            env.close()

class Mirror(unittest.TestCase):
    def test_agreement_lesson(self):
        """--agree (train_selfplay.agree_loss): 0 when a decision's mirrored view gives each mirror move the
        same chance; otherwise above 0, and learning from it alone draws the two views together while the
        chance of playing a card stays between the two views' (averaging the chances, not the scores: the
        symmetric network's scores halved the cards played)."""
        import torch
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        train_selfplay.torch = torch
        from rl.env import PLAY_BASE
        from rl.model import mirror_index
        torch.manual_seed(1)
        B = 4
        corner = torch.zeros(B, 4, dtype=torch.bool)
        corner[1, 2] = True                         # (a corner card: its column 0 has no mirror tile)
        idx, ok = mirror_index(corner)
        mask = torch.rand(B, N_ACTIONS) < 0.3
        mask[:, 0] = True                           # (a wait: its own mirror)
        mask = mask | mask.gather(1, idx) & ok      # (legal moves' mirror moves legal too, as in a battle)
        mb = torch.zeros_like(mask).scatter(1, torch.where(ok, idx, 0), mask & ok) | mask & ~ok
        la = torch.randn(B, N_ACTIONS)
        lb = torch.full((B, N_ACTIONS), -5.0).scatter(1, torch.where(ok, idx, 0), torch.where(ok, la, -5.0))
        self.assertLess(float(train_selfplay.agree_loss(la, mask, lb, mb, corner).abs().max()), 1e-4)
        # two views that disagree: one leans left and waits, the other plays more
        la = torch.randn(B, N_ACTIONS, requires_grad=True)
        lb = (torch.randn(B, N_ACTIONS) + 1.0).requires_grad_()
        def plays(l, m):
            return torch.softmax(torch.where(m, l, torch.tensor(float("-inf"))), -1)[:, PLAY_BASE:].sum(-1)
        with torch.no_grad():
            pa0, pb0 = plays(la, mask), plays(lb, mb)
            g0 = train_selfplay.agree_loss(la, mask, lb, mb, corner)
        self.assertTrue(bool((g0 > 0).all()))
        opt = torch.optim.Adam([la, lb], lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            train_selfplay.agree_loss(la, mask, lb, mb, corner).mean().backward()
            opt.step()
        with torch.no_grad():
            g1 = train_selfplay.agree_loss(la, mask, lb, mb, corner)
            pa1 = plays(la, mask)
        self.assertLess(float(g1.max()), 0.05 * float(g0.min()))
        lo, hi = torch.minimum(pa0, pb0), torch.maximum(pa0, pb0)
        self.assertTrue(bool(((pa1 >= lo - 0.02) & (pa1 <= hi + 0.02)).all()), (pa0, pb0, pa1))

    def test_symmetric_network(self):
        """The left-right symmetric network (ClashNet.symmetric, train_selfplay --sym): in real battles
        with corner cards and a Mirror, a side's chance of each legal move is exactly its chance of the
        mirror move with its view flipped, and its win estimate the same - with the attention core and
        the slot scorer on, in half precision too. With sym_on 0 it answers as a network without it;
        a network saved before it loads with sym_on 0, and a symmetric one loaded into a plain network
        makes it read both halves."""
        import random
        import torch
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        from rl.model import ClashNet, mirror_index, masked_dist, to_torch
        from rl.mirror import slot_corner
        a_deck = DeckEntry(["Tesla", "GoblinDrill", "Mirror", "Fireball", "Arrows", "HogRider", "Musketeer", "IceSpirits"],
                           "test", "corner")
        b_deck = DeckEntry(["Mortar", "Miner", "GoblinCage", "Bats", "Fireball", "Arrows", "Musketeer", "Tesla"],
                           "test", "other")
        env = TwoPlayerEnv(CARDS)
        rng = random.Random(5)
        pairs = []
        try:
            for seed in (4, 12):
                env.reset(seed=seed, decks=(a_deck, b_deck))
                for step in range(240):
                    if env.battle is None or getattr(env, "done", False):
                        break
                    if step % 12 == 6:
                        for t in (0, 1):
                            keep = list(env.enc.flip)
                            got = []
                            for f in (False, True):
                                env.enc.flip[t] = f
                                got.append((env._obs(t), env._mask(t)))
                            env.enc.flip[:] = keep
                            pairs.append(got)
                    masks = env.action_masks()
                    acts = []
                    for t in (0, 1):
                        legal = [i for i, ok in enumerate(masks[t]) if ok]
                        acts.append(rng.choice(legal) if legal and rng.random() < 0.3 else 0)
                    _, _, done, _ = env.step(tuple(acts))
                    if done:
                        break
        finally:
            env.close() if hasattr(env, "close") else None
        self.assertGreater(len(pairs), 20)
        flags = (ClashNet.symmetric, ClashNet.use_core, ClashNet.use_slots)
        try:
            ClashNet.symmetric = ClashNet.use_core = ClashNet.use_slots = True
            torch.manual_seed(3)
            net = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
            with torch.no_grad():                   # (weights that play favorites: no symmetry built in)
                for p_ in net.parameters():
                    p_.add_(0.05 * torch.randn_like(p_))
            self.assertEqual(float(net.sym_on), 1.0)
            ob = [to_torch([g[f][0] for g in pairs]) for f in (0, 1)]
            mk = [torch.as_tensor(np.stack([g[f][1] for g in pairs])) for f in (0, 1)]
            with torch.no_grad():
                (la, va), (lb, vb) = net(ob[0], mk[0]), net(ob[1], mk[1])
                pa, pb = masked_dist(la, mk[0]).logits, masked_dist(lb, mk[1]).logits
                cor = slot_corner(ob[0]["hand"], ob[0]["cycle"], net.card_corner, net.mirror_card)
                idx, ok = mirror_index(cor)
                legal = mk[0] & ok
                self.assertTrue(torch.equal(mk[1].gather(1, idx) & ok, legal))   # (the mirror moves are the legal ones)
                diff = (pa - pb.gather(1, idx))[legal].abs().max()
                self.assertLess(float(diff), 1e-4)
                self.assertLess(float((va - vb).abs().max()), 1e-5)
                # (and the plain network isn't: the weights do play favorites)
                plain_a, plain_b = net._one_view(ob[0], mk[0])[0], net._one_view(ob[1], mk[1])[0]
                pda = masked_dist(plain_a, mk[0]).logits - masked_dist(plain_b, mk[1]).logits.gather(1, idx)
                self.assertGreater(float(pda[legal].abs().max()), 1e-2)
                net.sym_on.zero_()                  # (sym_on 0: its own view's answer)
                lz, vz = net(ob[0], mk[0])
                l1, v1 = net._one_view(ob[0], mk[0])
                self.assertLess(float((lz - l1)[mk[0]].abs().max()), 1e-4, "own view's answer")
                self.assertLess(float((vz - v1).abs().max()), 1e-5)
                net.sym_on.fill_(1.0)
                if torch.cuda.is_available() and __import__("os").environ.get("CUDA_VISIBLE_DEVICES", "") != "-1":
                    g = net.cuda()
                    obg = [{k: v.cuda() for k, v in o.items()} for o in ob]
                    with torch.autocast("cuda", dtype=torch.float16):
                        ga, gb_ = g(obg[0], mk[0].cuda()), g(obg[1], mk[1].cuda())
                    qa = masked_dist(ga[0].float(), mk[0].cuda()).probs
                    qb = masked_dist(gb_[0].float(), mk[1].cuda()).probs.gather(1, idx.cuda())
                    self.assertLess(float((qa - qb)[legal.cuda()].abs().max()), 2e-3)
                    net = g.cpu()
            sd = net.state_dict()
            ClashNet.symmetric = False
            old = {k: v for k, v in sd.items() if k != "sym_on"}    # (saved before it)
            n2 = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards))
            n2.load_state_dict(old)
            self.assertEqual((float(n2.sym_on), n2.symmetric), (0.0, False))
            n2.load_state_dict(sd)                  # (a symmetric one into a plain network: reads both halves)
            self.assertEqual((float(n2.sym_on), n2.symmetric), (1.0, True))
            with torch.no_grad():
                d2 = (n2.eval()(ob[0], mk[0])[0] - la)[mk[0]].abs().max()          # (as the symmetric one's answer)
                self.assertLess(float(d2), 1e-4)
        finally:
            ClashNet.symmetric, ClashNet.use_core, ClashNet.use_slots = flags

    def test_kept_reading_direction(self):
        """The kept reading direction (rl.env READ_DIR, --read-dir): in real battles, in every mode, a side's
        view and its flipped view carry opposite directions, the network reads by them, and its moves are
        still exactly mirrored; the direction changes only when the mode allows it, and does change; a
        battle's copy carries it on; "off" leaves it 0 and the network's own rule."""
        import copy
        import random
        import torch
        import rl.env as E
        from rl.mirror import mirror_obs, slot_corner
        from rl.model import ClashNet, mirror_index, masked_dist, to_torch
        rng = random.Random(3)
        # the rule alone: exactly minus itself for the mirrored numbers, unchanged when asked again
        for mode in E.READ_MODES[1:]:
            for _ in range(2000):
                s, tw, ln, em = rng.choice((-1, 0, 1)), rng.choice((0.0, rng.uniform(-4, 4))), rng.randint(-8, 8), rng.random() < 0.3
                n = E.read_next(mode, s, tw, ln, em)
                self.assertEqual(n, -E.read_next(mode, -s, -tw, -ln, em))
                self.assertEqual(n, E.read_next(mode, n, tw, ln, em))
        self.assertEqual([E.read_next("margin", 1, x, 0, False) for x in (-0.4, -0.6)], [1, -1])
        self.assertEqual([E.read_next("margin", 1, 0.0, x, False) for x in (-3, -4)], [1, -1])
        self.assertEqual([E.read_next("empty", 1, -3.0, 0, x) for x in (False, True)], [1, -1])
        self.assertEqual([E.read_next("mix", 1, x, 0, False) for x in (-1.9, -2.1)], [1, -1])
        self.assertEqual(E.read_next("mix", 1, -0.1, 0, True), -1)
        self.assertEqual(E.read_next("never", 1, -9.0, -8, True), 1)
        old, flags = E.READ_DIR, (ClashNet.canonical, ClashNet.use_core, ClashNet.use_slots)
        turns = {}
        try:
            ClashNet.canonical = ClashNet.use_core = ClashNet.use_slots = True
            torch.manual_seed(3)
            net = None
            for mode in E.READ_MODES:
                E.READ_DIR = mode
                env = E.TwoPlayerEnv(CARDS)
                rng, pairs, turns[mode] = random.Random(5), [], 0
                try:
                    env.reset(seed=4, decks=(HOG, HOG))
                    before = list(env.read_dir)
                    for step in range(400):
                        for t in (0, 1):
                            if mode != "off" and before[t] and env.read_dir[t] != before[t]:
                                turns[mode] += 1
                        before = list(env.read_dir)
                        if step % 10 == 0:
                            for t in (0, 1):
                                keep, got = list(env.enc.flip), []
                                for f in (False, True):
                                    env.enc.flip[t] = f
                                    got.append((env._obs(t), env._mask(t)))
                                env.enc.flip[:] = keep
                                self.assertEqual(float(got[0][0]["read"][0]), -float(got[1][0]["read"][0]))
                                if mode == "off":
                                    self.assertEqual(float(got[0][0]["read"][0]), 0.0)
                                tw, ln = E.read_side(got[0][0])
                                pairs.append(got)
                                if net is not None:             # (the same two numbers the network's own rule reads)
                                    a, b = net._canon_steady(to_torch([got[0][0]]))
                                    self.assertAlmostEqual(float(a), tw, places=3)
                                    self.assertEqual(int(b), ln)
                        masks = env.action_masks()
                        acts = [rng.choice([i for i, ok in enumerate(m) if ok]) if m.any() and rng.random() < 0.3 else 0 for m in masks]
                        _, _, done, _ = env.step(tuple(acts))
                        if done:
                            break
                    if mode != "off":
                        self.assertTrue(any(env.read_dir))
                        memo = {id(env.battle): env.battle, id(env.cards): env.cards, id(env.pool): env.pool}
                        twin = copy.deepcopy(env, memo)
                        self.assertEqual(twin.read_dir, env.read_dir)
                        self.assertIsNot(twin.read_dir, env.read_dir)
                finally:
                    if net is None:
                        net = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
                        with torch.no_grad():
                            for p_ in net.parameters():
                                p_.add_(0.05 * torch.randn_like(p_))
                    env.close()
                ob = [to_torch([g[f][0] for g in pairs]) for f in (0, 1)]
                mk = [torch.as_tensor(np.stack([g[f][1] for g in pairs])) for f in (0, 1)]
                r = ob[0]["read"].reshape(-1)
                fa, ta = net._canon_score(ob[0], mirror_obs(ob[0]))
                fb, tb = net._canon_score(ob[1], mirror_obs(ob[1]))
                self.assertTrue(torch.equal(ta, tb))
                self.assertTrue(bool((fa ^ fb)[~ta].all()))
                self.assertTrue(torch.equal(fa[r != 0], r[r != 0] > 0))
                self.assertEqual(bool((r != 0).any()), mode != "off")
                with torch.no_grad():
                    (la, va), (lb, vb) = net(ob[0], mk[0]), net(ob[1], mk[1])
                idx, ok = mirror_index(slot_corner(ob[0]["hand"], ob[0]["cycle"], net.card_corner, net.mirror_card))
                pa, pb = masked_dist(la, mk[0]).probs, masked_dist(lb, mk[1]).probs
                here = mk[0] & ok
                self.assertLess(float((pa - pb.gather(1, idx))[here].abs().max()), 1e-4)
                self.assertLess(float((va - vb).abs().max()), 1e-4)
        finally:
            E.READ_DIR = old
            ClashNet.canonical, ClashNet.use_core, ClashNet.use_slots = flags
        self.assertEqual(turns["never"], 0)
        self.assertGreater(turns["margin"] + turns["mix"] + turns["empty"], 0)

    def test_one_pass_symmetric_network(self):
        """The one-pass symmetric network (ClashNet.canonical, train_selfplay --canon): in real battles with
        corner cards and a Mirror, a side's chance of each legal move is exactly its chance of the mirror
        move with its view flipped, its win estimate the same and its where-guess's lanes swapped - with one
        pass per decision; the opening's empty board (its own mirror image) splits each move's chance evenly
        with its mirror move. canon_on 0 answers as a plain network; a network saved before it loads with
        canon_on 0, and a one-pass symmetric one loaded into a plain network plays that way."""
        import random
        import torch
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        from rl.model import ClashNet, mirror_index, masked_dist, to_torch
        from rl.mirror import mirror_obs, slot_corner
        a_deck = DeckEntry(["Tesla", "GoblinDrill", "Mirror", "Fireball", "Arrows", "HogRider", "Musketeer", "IceSpirits"],
                           "test", "corner")
        b_deck = DeckEntry(["Mortar", "Miner", "GoblinCage", "Bats", "Fireball", "Arrows", "Musketeer", "Tesla"],
                           "test", "other")
        env = TwoPlayerEnv(CARDS)
        rng = random.Random(5)
        pairs = []
        try:
            for seed in (4, 12):
                env.reset(seed=seed, decks=(a_deck, b_deck))
                for step in range(240):
                    if env.battle is None or getattr(env, "done", False):
                        break
                    if step % 12 == 6 or step == 0:
                        for t in (0, 1):
                            keep = list(env.enc.flip)
                            got = []
                            for f in (False, True):
                                env.enc.flip[t] = f
                                got.append((env._obs(t), env._mask(t)))
                            env.enc.flip[:] = keep
                            pairs.append(got)
                    masks = env.action_masks()
                    acts = []
                    for t in (0, 1):
                        legal = [i for i, ok in enumerate(masks[t]) if ok]
                        acts.append(rng.choice(legal) if legal and rng.random() < 0.3 else 0)
                    _, _, done, _ = env.step(tuple(acts))
                    if done:
                        break
        finally:
            env.close() if hasattr(env, "close") else None
        self.assertGreater(len(pairs), 20)
        flags = (ClashNet.canonical, ClashNet.use_core, ClashNet.use_slots, ClashNet.use_where)
        try:
            ClashNet.canonical = ClashNet.use_core = ClashNet.use_slots = ClashNet.use_where = True
            torch.manual_seed(3)
            net = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
            with torch.no_grad():                   # (weights that play favorites: no symmetry built in)
                for p_ in net.parameters():
                    p_.add_(0.05 * torch.randn_like(p_))
            self.assertEqual(float(net.canon_on), 1.0)
            ob = [to_torch([g[f][0] for g in pairs]) for f in (0, 1)]
            mk = [torch.as_tensor(np.stack([g[f][1] for g in pairs])) for f in (0, 1)]
            # (the rule: of a decision and its mirror image exactly one read mirrored; ties alike)
            fa, ta = net._canon_score(ob[0], mirror_obs(ob[0]))
            fb, tb = net._canon_score(ob[1], mirror_obs(ob[1]))
            # (the steady parts - towers' health, the newest plays' lanes - exactly minus themselves
            # for the mirror image, user 2026-12-14)
            for x, y in zip(net._canon_steady(ob[1]), net._canon_steady(mirror_obs(ob[1]))):
                self.assertTrue(torch.equal(x, -y))
            tw_, ln_ = net._canon_steady(ob[1])     # (and they decide some of these: not all zero)
            self.assertTrue(bool(((tw_ != 0) | (ln_ != 0)).any()))
            self.assertTrue(torch.equal(ta, tb))
            self.assertTrue(bool((fa ^ fb)[~ta].all()))  # (exactly one of the two read mirrored; a tie reads alike)
            # (the openings are their own mirror image - since 2026-12-14 a sleeping King shows no target and
            # the Kings sit half in each middle column of the board picture - the rest of a battle isn't)
            self.assertTrue(bool(ta.any()) and bool((~ta).sum() > 10))
            with torch.enable_grad():               # (the guesses are kept only while learning)
                (la, va), wa = net(ob[0], mk[0]), net.last_where.detach()
                (lb, vb), wb = net(ob[1], mk[1]), net.last_where.detach()
            pa, pb = masked_dist(la.detach(), mk[0]).logits, masked_dist(lb.detach(), mk[1]).logits
            cor = slot_corner(ob[0]["hand"], ob[0]["cycle"], net.card_corner, net.mirror_card)
            idx, ok = mirror_index(cor)
            legal = mk[0] & ok
            self.assertTrue(torch.equal(mk[1].gather(1, idx) & ok, legal))
            self.assertLess(float((pa - pb.gather(1, idx))[legal].abs().max()), 1e-4)
            self.assertLess(float((va - vb).detach().abs().max()), 1e-5)
            self.assertLess(float((wa - torch.cat([wb[:, 3:], wb[:, :3]], 1)).abs().max()), 1e-5)
            # (a decision that is its own mirror image - the opening with the King Towers' aim taken out -
            # read either way: each move's chance the same as its mirror move's)
            one = {k: v[:1].clone() for k, v in ob[0].items()}
            mid = (one["units"][..., 0] == 0.5) & (one["units"][..., 9] > 0)
            one["units"][..., 17] = torch.where(mid, 0.0, one["units"][..., 17])
            two = mirror_obs(one)
            self.assertTrue(bool(net._canon_score(one, two)[1].all()) and bool(net._canon_score(two, one)[1].all()))
            with torch.no_grad():
                for o in (one, two):
                    lo = masked_dist(net(o, mk[0][:1])[0], mk[0][:1]).logits
                    self.assertLess(float((lo - lo.gather(1, idx[:1]))[legal[:1]].abs().max()), 1e-4)
                l_one = masked_dist(net(one, mk[0][:1])[0], mk[0][:1]).logits
                l_two = masked_dist(net(two, mk[0][:1])[0], mk[0][:1]).logits
                self.assertLess(float((l_one - l_two)[legal[:1]].abs().max()), 1e-4)
            with torch.no_grad():
                # (and the plain network isn't symmetric: the weights do play favorites)
                plain_a, plain_b = net._one_view(ob[0], mk[0])[0], net._one_view(ob[1], mk[1])[0]
                pda = masked_dist(plain_a, mk[0]).logits - masked_dist(plain_b, mk[1]).logits.gather(1, idx)
                self.assertGreater(float(pda[legal].abs().max()), 1e-2)
                net.canon_on.zero_()                # (canon_on 0: its own view's answer)
                lz, vz = net(ob[0], mk[0])
                l1, v1 = net._one_view(ob[0], mk[0])
                self.assertLess(float((lz - l1)[mk[0]].abs().max()), 1e-4, "own view's answer")
                self.assertLess(float((vz - v1).abs().max()), 1e-5)
                net.canon_on.fill_(1.0)
                if torch.cuda.is_available() and __import__("os").environ.get("CUDA_VISIBLE_DEVICES", "") != "-1":
                    g = net.cuda()
                    obg = [{k: v.cuda() for k, v in o.items()} for o in ob]
                    with torch.autocast("cuda", dtype=torch.float16):
                        ga, gb_ = g(obg[0], mk[0].cuda()), g(obg[1], mk[1].cuda())
                    qa = masked_dist(ga[0].float(), mk[0].cuda()).probs
                    qb = masked_dist(gb_[0].float(), mk[1].cuda()).probs.gather(1, idx.cuda())
                    self.assertLess(float((qa - qb)[legal.cuda()].abs().max()), 2e-3)
                    net = g.cpu()
            sd = net.state_dict()
            ClashNet.canonical = False
            old = {k: v for k, v in sd.items() if k != "canon_on"}    # (saved before it)
            n2 = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards))
            n2.load_state_dict(old)
            self.assertEqual((float(n2.canon_on), n2.canonical), (0.0, False))
            n2.load_state_dict(sd)                  # (a one-pass symmetric one into a plain network)
            self.assertEqual((float(n2.canon_on), n2.canonical), (1.0, True))
            with torch.no_grad():
                d2 = (masked_dist(n2.eval()(ob[0], mk[0])[0], mk[0]).logits - pa)[mk[0]].abs().max()
                self.assertLess(float(d2), 1e-4)
        finally:
            ClashNet.canonical, ClashNet.use_core, ClashNet.use_slots, ClashNet.use_where = flags

    def test_mirror_is_the_flipped_view(self):
        """Mirror training's mirror (rl/mirror.py) of a side's observations, legal moves and moves is
        exactly what that side gets with its view flipped left-right (Encoder.flip), in real battles
        with corner cards (Tesla, Goblin Drill), a Mirror, spells, buildings and shots on the board -
        every input that depends on left-right is covered, or this fails. Both directions (a mirror of
        the flipped view is the plain one), both sides."""
        import random
        import numpy as np
        import torch
        from rl.decks import DeckEntry
        from rl.env import PLAY_BASE, TwoPlayerEnv
        from rl.mirror import corner_table, mirror_act, mirror_mask, mirror_obs, slot_corner
        from rl.engine import MIRROR
        a_deck = DeckEntry(["Tesla", "GoblinDrill", "Mirror", "Fireball", "Arrows", "HogRider", "Musketeer", "IceSpirits"],
                           "test", "corner")
        b_deck = DeckEntry(["Mortar", "Miner", "GoblinCage", "Bats", "Fireball", "Arrows", "Musketeer", "Tesla"],
                           "test", "other")
        env = TwoPlayerEnv(CARDS)
        corner = corner_table(env.enc.vocab, CARDS)
        mid = env.enc.vocab.card_id[MIRROR]
        rng = random.Random(7)
        checked = tiles = corners = same = 0
        try:
            for seed in (3, 11):
                env.reset(seed=seed, decks=(a_deck, b_deck))
                for step in range(260):
                    if env.battle is None or getattr(env, "done", False):
                        break
                    if step % 9 == 4:
                        for t in (0, 1):
                            keep = list(env.enc.flip)
                            got = {}
                            for f in (False, True):
                                env.enc.flip[t] = f
                                got[f] = (env._obs(t), env._mask(t))
                            env.enc.flip[:] = keep
                            for f in (False, True):
                                ob = {k: torch.as_tensor(v[None]) for k, v in got[f][0].items()}
                                want = got[not f][0]
                                mo = mirror_obs(ob)
                                for k, v in want.items():
                                    np.testing.assert_allclose(mo[k][0].numpy(), v, atol=2e-6, err_msg=f"{k} (flip {f})")
                                m = torch.as_tensor(got[f][1][None])
                                cor = slot_corner(ob["hand"], ob["cycle"], corner, mid)
                                mm = mirror_mask(m, cor)
                                self.assertTrue(torch.equal(mm[0], torch.as_tensor(got[not f][1])), f"mask (flip {f})")
                                legal = torch.nonzero(m[0]).flatten()
                                for x in legal[legal >= PLAY_BASE].tolist():
                                    na, ok = mirror_act(torch.tensor([x]), cor)
                                    self.assertTrue(bool(ok[0]))
                                    self.assertTrue(bool(mm[0, na[0]]), "a legal tile's mirror is legal")
                                    # (and it is the same move in the game: the same card on the same
                                    # arena tile - corner cards are moved onto their corner when played)
                                    slot = (x - PLAY_BASE) // ((len(mm[0]) - PLAY_BASE) // 4)
                                    if not bool(cor[0, slot]):
                                        env.enc.flip[t] = f
                                        here = env.enc.decode(t, x)
                                        env.enc.flip[t] = not f
                                        there = env.enc.decode(t, int(na[0]))
                                        env.enc.flip[:] = keep
                                        self.assertEqual(here, there, "a mirrored play is the same play in the game")
                                        same += 1
                                    tiles += 1
                                    corners += bool(cor[0, (x - PLAY_BASE) // (len(mm[0]) - PLAY_BASE) * 0 + (x - PLAY_BASE) // ((len(mm[0]) - PLAY_BASE) // 4)])
                                checked += 1
                    acts = []
                    for t in (0, 1):
                        m = env._mask(t)
                        legal = np.flatnonzero(m)
                        plays = legal[legal >= PLAY_BASE]
                        acts.append(int(rng.choice(plays)) if len(plays) and rng.random() < 0.5 else int(legal[0]))
                    env.step(acts)
        finally:
            env.close()
        self.assertGreater(checked, 40)
        self.assertGreater(tiles, 1000)
        self.assertGreater(corners, 0, "a corner card's tiles were checked")
        self.assertGreater(same, 1000, "mirrored plays checked against the game's own placement")


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class WithBackend(unittest.TestCase):
    def test_exam_resumes(self):
        """An exam cut off part way picks up from its saved battles: only the missing ones are
        played, and the result is the same as the exam played in one go (its battles are fixed);
        a different battle-code fingerprint gives a different file, so a stale one isn't used."""
        import json
        import tempfile
        from unittest import mock
        import rl.exam as ex
        from rl.decks import DeckStage
        spec = "archetypes:Hog 2.6 Cycle|Golem Beatdown"
        whole = ex.exam("heuristic", "heuristic", spec, 4, 2, balanced=True)
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "exam_partial" / "snap_x.jsonl"
            part.parent.mkdir()
            first = ex._run_games("heuristic", "heuristic", spec, [0, 2], 2, balanced=True)
            # (a battle names its whole deck, also the cards never played: 2026-12-27 a deck's kind was told from the played ones only)
            decks = {d.label: set(d.cards) for d in DeckStage.parse(spec, CARDS).decks}
            self.assertEqual([set(r["cards"]) for r in first], [decks[r["deck"]] for r in first])
            part.write_text("".join(json.dumps(r | {"elapsed": 30.0}) + "\n" for r in first) + '{"game": 1, "cut', encoding="utf-8")
            played, clock = [], {"started": 1000.0}
            real = ex._run_games
            with mock.patch.object(ex, "_run_games", lambda *a, **k: played.extend(a[3]) or real(*a, **k)):
                again = ex.exam("heuristic", "heuristic", spec, 4, 2, balanced=True, partial=part, clock=clock)
            self.assertEqual(sorted(played), [1, 3])                       # only the missing battles
            self.assertEqual(clock["started"], 970.0)                      # the earlier part's time counts
            self.assertEqual(again.pop("resumed"), 2)
            self.assertEqual(again, whole)
            self.assertEqual(len(part.read_text(encoding="utf-8").splitlines()), 5)   # (the 2 new ones appended)
        k1 = ex.partial_key("runs/x/snap_000100.pt", "heuristic", spec, 4, True)
        with mock.patch.object(ex, "code_print", lambda files=ex.CODE_FILES: "changed"):
            self.assertNotEqual(k1, ex.partial_key("runs/x/snap_000100.pt", "heuristic", spec, 4, True))
        # (the yardstick's key also covers RoyaleFish's code)
        self.assertNotEqual(k1, ex.partial_key("runs/x/snap_000100.pt", "heuristic", spec, 4, True, ex.YARD_FILES))
        # only a change to the code counts: not a comment, a docstring, the layout or a shown name
        src = b'"""Doc."""\nX = 1\nLIST_NAMES = {"a": "b"}\ndef f(y):\n    """Its doc."""\n    return y + X\n'
        same = (b'"""Other doc."""\n# a comment\nX = 1\nLIST_NAMES = {"a": "c"}\n\n\ndef f(y):\n'
                b'    return (y +\n            X)   # sum\n')
        self.assertEqual(ex._code_of("decks.py", src), ex._code_of("decks.py", same))
        self.assertNotEqual(ex._code_of("decks.py", src), ex._code_of("decks.py", src.replace(b"X = 1", b"X = 2")))
        self.assertNotEqual(ex._code_of("env.py", src), ex._code_of("env.py", same))     # (LIST_NAMES counts there)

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

    def test_opp_real_for_the_win_prediction_only(self):
        """obs "opp_real" is the other side's real cards as its own "hand" + "cycle" show them, all
        battle long; the network's win prediction reads it (once its layer has learned anything),
        its move chances never do; a network saved before it predicts exactly as it did."""
        import random
        import torch
        from rl.env import TwoPlayerEnv
        from rl.model import ClashNet, to_torch
        env = TwoPlayerEnv(seed=3)
        obs, _ = env.reset(seed=3)
        rng = random.Random(0)
        for _ in range(150):
            for t in (0, 1):
                np.testing.assert_array_equal(obs[t]["opp_real"],
                                              np.concatenate([obs[1 - t]["hand"], obs[1 - t]["cycle"]]))
                self.assertAlmostEqual(float(obs[t]["opp_elixir"][0]), env.battle.players[1 - t].elixir / 10, places=5)
            m = env.action_masks()
            obs, _, done, _ = env.step([int(rng.choice(np.flatnonzero(m[t]))) if rng.random() < 0.3 else 0
                                        for t in (0, 1)])
            if done:
                break
        self.assertTrue(any(obs[0]["opp_real"][5:]))                 # (its cycle filled in by its plays)
        m = env.action_masks()
        env.close()
        torch.manual_seed(0)
        try:
            ClashNet.use_opp_real = True
            net = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
        finally:
            ClashNet.use_opp_real = False
        self.assertIsNone(ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).opp_real)   # (only when asked)
        x, mk = to_torch([obs[0], obs[1]]), torch.as_tensor(np.stack(m))
        blank = dict(x, opp_real=torch.zeros_like(x["opp_real"]))
        with torch.no_grad():
            (l1, v1), (l0, v0) = net(x, mk), net(blank, mk)
            self.assertTrue(torch.equal(v1, v0))                        # (its last layer starts at zero)
            v_plain = v0
            torch.nn.init.normal_(net.opp_real.out.weight)
            (l1, v1), (l0, v0) = net(x, mk), net(blank, mk)
        self.assertTrue(torch.equal(l1, l0))
        self.assertFalse(torch.equal(v1, v0))
        # a network saved before it, built with it: a fresh one that adds nothing; one saved with it,
        # built without (an exam's, a tool's): left out, the same moves
        old = {k: v for k, v in net.state_dict().items() if not k.startswith("opp_real.")}
        try:
            ClashNet.use_opp_real = True
            fresh = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
        finally:
            ClashNet.use_opp_real = False
        fresh.load_state_dict(old)
        self.assertEqual(fresh.added_layers, ["opp_real"])
        with torch.no_grad():
            self.assertTrue(torch.equal(fresh(x, mk)[1], fresh(blank, mk)[1]))
        plain = ClashNet(len(env.enc.vocab.units), len(env.enc.vocab.cards)).eval()
        plain.load_state_dict(net.state_dict())
        self.assertIsNone(plain.opp_real)
        with torch.no_grad():
            pl, pv = plain(x, mk)
        self.assertTrue(torch.equal(pl, l1) and torch.equal(pv, v_plain))

    def test_wait_action(self):
        """A wait decides again after exactly its ticks when nothing happens first, and is cut
        short when something does (here: tick 90, when plays are first taken)."""
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=4)
        obs, info = env.reset(seed=4)
        b = env.battle
        t0 = b.tick
        obs, _, _, info = env.step([WAIT, WAIT])
        self.assertEqual(b.tick, t0 + 10)
        self.assertTrue(info[0]["acting"] and info[1]["acting"])
        t0 = b.tick
        obs, _, _, info = env.step([wait_action(3), wait_action(3)])
        self.assertEqual(b.tick, t0 + 3)
        t0 = b.tick
        self.assertLess(t0 + 40, b.FIRST_PLAY_TICK)
        obs, _, _, info = env.step([wait_action(40), wait_action(40)])
        self.assertEqual(b.tick, t0 + 40)
        while b.tick + 40 <= b.FIRST_PLAY_TICK:
            obs, _, _, info = env.step([wait_action(20), wait_action(20)])
        obs, _, _, info = env.step([wait_action(40), wait_action(40)])
        self.assertEqual(b.tick, b.FIRST_PLAY_TICK)            # cut short by the first play tick
        env.close()

    def test_wait_ends_on_enemy_play(self):
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=6)
        obs, info = env.reset(seed=6)
        b = env.battle
        long = wait_action(40)
        self.assertFalse(env.action_masks()[1][PLAY_BASE:].any())     # no plays before the battle takes them
        while b.tick < b.FIRST_PLAY_TICK:
            obs, _, _, info = env.step([long, long])
        slot = next(s for s in range(4) if env.cards.kind(b.players[1].hand[s]) != "spell" and b.slot_ready(1, s))
        seen = lambda: {u.id for u in b.units if u.team == 1 and not u.tower}
        obs, _, _, info = env.step([long, play_action(slot, 9, 8)])   # player 1 plays on its own half, now
        t_play = b.tick
        while not seen():
            self.assertLess(b.tick, t_play + 60)
            obs, _, _, info = env.step([long, long])
        self.assertLess(b.tick, t_play + 40)                   # before player 0's 40-tick wait was up
        self.assertTrue(info[0]["acting"])                     # woken on the tick it appeared
        env.close()

    def test_save_up(self):
        """A player saving up (the bank: 9 elixir) isn't woken when its cards become affordable
        on the way, only at 9 free to spend (nothing else happens: the other side only waits)."""
        import random
        from rl.decks import DeckStage
        from rl.env import BANK, TwoPlayerEnv, save_action
        stage = DeckStage.parse("mirror:Hog 2.6 Cycle", CARDS)
        for seed in range(30):
            env = TwoPlayerEnv(seed=seed)
            obs, info = env.reset(seed=seed, decks=stage.sample(random.Random(seed)))
            b = env.battle
            while b.tick < b.FIRST_PLAY_TICK + 5 or not info[1]["acting"]:
                obs, _, _, info = env.step([WAIT, WAIT])
            spell = [s for s in range(4) if b.players[1].hand[s] == "Fireball" and b.slot_ready(1, s)]
            if not spell:
                env.close()
                continue
            # drain elixir with a Fireball on the enemy's princess tower (no unit of its own to die)
            obs, _, _, info = env.step([WAIT, play_action(spell[0], 3, 25)])
            while not info[1]["acting"] or len(b.played[1]) == 0:
                obs, _, _, info = env.step([wait_action(40), WAIT if info[1]["acting"] else 0])
            # and more with the Log or the Cannon (2026-12-23: 4 were left after the Fireball and no card
            # costs more, so the test skipped itself on every seed)
            more = [s for s in range(4) if b.players[1].hand[s] in ("Log", "Cannon") and b.slot_ready(1, s)]
            if more:
                n = len(b.played[1])
                obs, _, _, info = env.step([wait_action(40), play_action(more[0], 9, 8)])
                while not info[1]["acting"] or len(b.played[1]) == n:
                    obs, _, _, info = env.step([wait_action(40), WAIT if info[1]["acting"] else 0])
            free0 = b.free_elixir(1)
            between = [c for c in b.players[1].cost[:4] if free0 < c < BANK]
            obs, _, _, info = env.step([wait_action(40), save_action()])
            while not info[1]["acting"]:
                obs, _, _, info = env.step([wait_action(40), 0])
            self.assertGreaterEqual(b.free_elixir(1), BANK)          # woken at 9, not before
            env.close()
            if between:                                             # a card became affordable on the way
                return
        self.fail("no seed with a Fireball in hand and a card costing between the drained elixir and 9")

    def test_ability_save_up(self):
        """Saving up for an ability's elixir in a real battle: with the Little Prince down, his
        button ready and under his 3 elixir free, the save-up is offered and the press is not; taken,
        it ends when 3 is free to spend - and then the press is offered, the save-up no longer."""
        import random
        from rl.decks import DeckStage
        from rl.env import SAVE_ABILITY, TwoPlayerEnv, save_action
        stage = DeckStage.parse("mirror:X-Bow Little Prince", CARDS)
        still = ("Xbow", "Tesla", "Rocket", "Log")        # (spent to get short of elixir: none of them walks off and dies)
        for seed in range(40):
            env = TwoPlayerEnv(seed=seed)
            obs, info = env.reset(seed=seed, decks=stage.sample(random.Random(seed)))
            b, placed, ready = env.battle, False, False
            for _ in range(900):
                if b.over:
                    break
                move = wait_action(1)
                if info[1]["acting"]:
                    m = env.action_masks()[1]
                    # (no play on its way or just landed: what is free to spend is the bar itself)
                    settled = not b.pending[1] and not b.holds[1]
                    if m[SAVE_ABILITY] and settled:
                        ready = True
                        break
                    hand = b.players[1].hand[:4]
                    want = ["LittlePrince"] if not placed else list(still) if settled and b.free_elixir(1) >= 3 else []
                    for s in (hand.index(c) for c in want if c in hand):
                        tiles = np.flatnonzero(m[PLAY_BASE + s * CELLS:PLAY_BASE + (s + 1) * CELLS])
                        if len(tiles):                       # at the back: nothing reaches it meanwhile
                            move, placed = PLAY_BASE + s * CELLS + int(tiles[(tiles // W).argmin()]), True
                            break
                obs, _, _, info = env.step([wait_action(1), move])
            if not ready:
                env.close()
                continue
            cost = Encoder.ability_save_cost(b, 1)
            self.assertEqual(cost, 3)
            free0 = b.free_elixir(1)
            self.assertLess(free0, cost)
            self.assertFalse(m[ABILITY])
            obs, _, _, info = env.step([wait_action(40), save_action("ability")])
            self.assertEqual(env.save_to[1], cost)
            while not info[1]["acting"]:
                obs, _, _, info = env.step([wait_action(40), 0])
            m = env.action_masks()[1]
            env.close()
            self.assertEqual(b.free_elixir(1), cost, (seed, free0))  # woken when his elixir is there, not later
            self.assertTrue(m[ABILITY])
            self.assertFalse(m[SAVE_ABILITY])
            return
        self.fail("no seed in 40 where the save-up for the Little Prince's ability was offered (he is down, ready, under 3 elixir free)")

    def test_big_card_damage(self):
        """Tower damage by a side's own 6+ elixir units (Golem, Golemites) is credited to it; a deck
        without big cards gets none; with the reward off nothing is counted."""
        import random
        from rl.agents import HeuristicAgent
        from rl.decks import DeckStage
        from rl.env import RewardConfig, TwoPlayerEnv
        decks = DeckStage.parse("vs:Golem Beatdown/Hog 2.6 Cycle", CARDS).sample(random.Random(1), 0)
        for weight in (1.0, 0.0):
            env = TwoPlayerEnv(CARDS, reward=RewardConfig(big_damage=weight), seed=3)
            obs, info = env.reset(seed=1, decks=decks)
            bots = (HeuristicAgent(seed=1), HeuristicAgent(seed=9))
            total, done = [0.0, 0.0], False
            while not done:
                m = env.action_masks()
                obs, _, done, info = env.step(tuple(ag(obs[t], m[t], info[t]) if info[t]["acting"] else 0
                                                    for t, ag in enumerate(bots)))
                total = [total[i] + env.last_big[i] for i in (0, 1)]
            env.close()
            self.assertEqual(env.big_units[1], set())                     # Hog 2.6: nothing costs 6+
            self.assertEqual(total[1], 0.0)
            if weight:
                self.assertIn("Golemite", env.big_units[0])
                self.assertGreater(total[0], 0.0)                         # its Golems hit towers
                self.assertLessEqual(total[0], 1.0)
            else:
                self.assertEqual(total[0], 0.0)

    def test_save_ignores_far_plays(self):
        """While saving up, the opponent playing a card on its own half (a Log rolling there) does
        not wake the player; reaching its 9 elixir does."""
        import random
        from rl.decks import DeckStage
        from rl.env import BANK, TwoPlayerEnv, save_action
        stage = DeckStage.parse("mirror:Hog 2.6 Cycle", CARDS)
        for seed in range(40):
            env = TwoPlayerEnv(seed=seed)
            obs, info = env.reset(seed=seed, decks=stage.sample(random.Random(seed)))
            b = env.battle
            while b.tick < b.FIRST_PLAY_TICK + 5 or not (info[0]["acting"] and info[1]["acting"]):
                obs, _, _, info = env.step([WAIT if info[0]["acting"] else 0, WAIT if info[1]["acting"] else 0])
            log = [s for s in range(4) if b.players[0].hand[s] == "Log" and b.slot_ready(0, s)]
            if not log or b.free_elixir(1) >= BANK:
                env.close()
                continue
            # team 1 starts saving; team 0 throws its Log at its own back line on the same tick
            obs, _, _, info = env.step([play_action(log[0], 9, 2), save_action()])
            while not info[1]["acting"]:
                obs, _, _, info = env.step([wait_action(40) if info[0]["acting"] else 0, 0])
            self.assertTrue(len(b.played[0]) > 0)                    # the Log went out meanwhile
            self.assertGreaterEqual(b.free_elixir(1), BANK)          # and didn't wake it
            env.close()
            return
        self.skipTest("no seed with a Log ready for team 0")

    def test_wait_then_play(self):
        """A play on a later tick is a wait and then a play: it goes out on exactly that tick, and
        from then on its slot and elixir are taken (by the game's own elixir figure)."""
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=7)
        obs, info = env.reset(seed=7)
        b = env.battle
        while b.tick < b.FIRST_PLAY_TICK + 5 or not info[1]["acting"]:
            obs, _, _, info = env.step([WAIT, WAIT])
        slot = next(s for s in range(4) if env.cards.kind(b.players[1].hand[s]) == "troop" and b.slot_ready(1, s))
        card, cost = b.players[1].hand[slot], b.players[1].cost[slot]
        t0 = b.tick
        obs, _, _, info = env.step([WAIT, wait_action(5)])
        while b.tick < t0 + 5:                          # woken early: wait out the rest
            self.assertTrue(info[1]["acting"])
            rest = t0 + 5 - b.tick
            obs, _, _, info = env.step([WAIT, wait_action(max(w for w in WAITS if w <= rest))])
        self.assertEqual(b.tick, t0 + 5)
        free = b.free_elixir(1)
        obs, _, _, info = env.step([WAIT, play_action(slot, 9, 8)])
        sent = [p for p in b.plays if p[1] == 1][0]
        self.assertEqual((sent[0], sent[2].replace("+", " ")), (t0 + 5, card))    # sent on that tick
        self.assertFalse(b.slot_ready(1, slot))                       # the slot is taken
        self.assertLessEqual(b.free_elixir(1), free - cost)           # and so is its elixir
        while len(b.played[1]) == 0:
            self.assertLess(b.tick, t0 + 45)
            obs, _, _, info = env.step([WAIT, WAIT])
        self.assertEqual(b.refused, [])
        env.close()

    def test_matchup_targets(self):
        """Stage 2's pass marks: a mirror needs the given mark, a favoured pairing more and its
        reverse less (the same skill edge on both), each deck its pairings' average, overall the
        pairings weighted as the fixed exam draws them; none for a mirror stage. Deck shares can be
        measured from each deck's own mark."""
        import math
        from examples.train_selfplay import deck_weights, matchup_targets
        from rl.cards import CardTable
        from rl.decks import MATCHUP_ODDS
        spec = "archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0"
        marks, per_deck, overall = matchup_targets(spec, 0.85, 200, CardTable())
        self.assertAlmostEqual(marks[("Golem Beatdown", "Golem Beatdown")], 0.85)
        hog_golem, golem_hog = marks[("Hog 2.6 Cycle", "Golem Beatdown")], marks[("Golem Beatdown", "Hog 2.6 Cycle")]
        self.assertGreater(hog_golem, 0.85)
        self.assertLess(golem_hog, 0.85)
        logit = lambda p: math.log(p / (1 - p))
        # the same edge: in log-odds, each pairing's mark minus its equal-skill odds is the mirror's
        for k, m in marks.items():
            self.assertAlmostEqual(logit(m) - logit(MATCHUP_ODDS.get(k, 0.5)), logit(0.85), places=9)
        self.assertAlmostEqual(per_deck["Golem Beatdown"], sum(marks[("Golem Beatdown", y)] for y in
                               ("Hog 2.6 Cycle", "Classic Log Bait", "Golem Beatdown", "X-Bow 3.0")) / 4)
        self.assertTrue(min(per_deck.values()) < overall < max(per_deck.values()))
        self.assertIsNone(matchup_targets("mirror:Hog 2.6 Cycle|Golem Beatdown", 0.85, 200, CardTable()))
        # the bot playing a deck well (an even mirror) lowers the marks against that deck, halfway; a deck it
        # plays badly (a 98% mirror) never raises them
        from examples.train_selfplay import bot_edges
        edges = bot_edges({"Golem Beatdown": (50, 100), "Hog 2.6 Cycle": (98, 100)}, 0.85, 0.5)
        lowered, _, overall2 = matchup_targets(spec, 0.85, 200, CardTable(), bot_edge=edges)
        self.assertAlmostEqual(lowered[("Golem Beatdown", "Golem Beatdown")], 0.70, places=2)    # halfway in log-odds
        self.assertAlmostEqual(lowered[("Hog 2.6 Cycle", "Hog 2.6 Cycle")], marks[("Hog 2.6 Cycle", "Hog 2.6 Cycle")])
        self.assertLess(lowered[("Hog 2.6 Cycle", "Golem Beatdown")], marks[("Hog 2.6 Cycle", "Golem Beatdown")])
        self.assertLess(overall2, overall)
        # with a prior (the assumed 85% worth 10 battles): few mirror battles move the edge little, many
        # about as without it; never above the assumed edge
        logit = lambda p: math.log(p / (1 - p))
        few = bot_edges({"Golem Beatdown": (1, 4)}, 0.85, 0.5, 10)["Golem Beatdown"]
        many = bot_edges({"Golem Beatdown": (50, 100)}, 0.85, 0.5, 10)["Golem Beatdown"]
        self.assertAlmostEqual(few, logit(0.85) + 0.5 * (logit((1 + 8.5) / 14) - logit(0.85)), places=9)
        self.assertTrue(edges["Golem Beatdown"] < many < few < logit(0.85))
        self.assertEqual(bot_edges({"Hog 2.6 Cycle": (0, 0)}, 0.85, 0.5, 10)["Hog 2.6 Cycle"], logit(0.85))
        self.assertEqual(bot_edges({"Hog 2.6 Cycle": (20, 20)}, 0.85, 0.5, 10)["Hog 2.6 Cycle"], logit(0.85))
        self.assertIsNone(matchup_targets(spec, 0, 200, CardTable()))
        w = deck_weights([{d: per_deck[d] for d in per_deck} | {"Hog 2.6 Cycle": 0.4}], list(per_deck), per_deck, 0.1, 1.0)
        self.assertEqual(max(w, key=w.get), "Hog 2.6 Cycle")
        self.assertEqual(sorted(w.values())[:3], [0.1, 0.1, 0.1])     # the others are at their own marks

    def test_server_sees_inputs_as_kept(self):
        """The move server is asked with the observation rounded exactly as the learning step
        stores it (float32 -> float16), whole numbers untouched, and the battle's own arrays
        unchanged."""
        from examples.train_selfplay import _as_kept
        x = np.array([0.1, 1 / 3, 11.775, 1e-5], np.float32)
        ids = np.array([3, 7], np.int64)
        ob = {"a": x, "ids": ids}
        k = _as_kept(ob)
        self.assertEqual(k["a"].dtype, np.float32)
        self.assertTrue(np.array_equal(k["a"], x.astype(np.float16).astype(np.float32)))
        self.assertTrue(np.array_equal(k["a"].astype(np.float16), x.astype(np.float16)))    # as stored
        self.assertIs(k["ids"], ids)
        self.assertEqual(float(ob["a"][1]), float(np.float32(1 / 3)))                       # original kept

    def test_stage3_setup(self):
        """Stage 3's pieces: a balanced exam gives every pairing the same games (6 a side of 192),
        while the plain exam's draws stay as before; a .pt opponent is "frozen" and its moves come
        from its network; the stage 2 winner is found in runs/snapshots/index.jsonl."""
        import json
        import random
        import tempfile
        import examples.train_selfplay as ts
        from examples.train_selfplay import exam_draws, opp_kind, opp_text, stage_winner
        from rl.decks import DeckStage
        from rl.exam import BASE_SEED, draw_decks
        D = ["Hog 2.6 Cycle", "Classic Log Bait", "Golem Beatdown", "X-Bow 3.0"]
        spec = "archetypes:" + "|".join(D)
        even = exam_draws(spec, 192, CardTable(), balanced=True)
        self.assertEqual(len(even), 16)
        self.assertEqual(set(even.values()), {12})
        stage = DeckStage.parse(spec, CardTable())
        for g in range(40):                     # the side is the examined player's
            d = draw_decks(stage, g, g % 2, balanced=True)
            k = (g // 2) % 16
            self.assertEqual((d[g % 2].label, d[1 - g % 2].label), (D[k // 4], D[k % 4]))
            plain = draw_decks(stage, g, g % 2)
            old = stage.sample(random.Random(BASE_SEED + g), g % 2)
            self.assertEqual([x.label for x in plain], [x.label for x in old])
        self.assertEqual((opp_kind("runs/snapshots/x.pt"), opp_kind("random@0.2"), opp_kind("heuristic")),
                         ("frozen", "random", "heuristic"))
        self.assertEqual(opp_text("runs/snapshots/run3_stage2_passed_snap007050.pt"),
                         "the frozen run3_stage2_passed_snap007050")
        # "vs:A|B/C|D" balanced: every pairing of the examined player's decks with the opponent's, once a side
        vs = DeckStage.parse("vs:" + "|".join(D[:3]) + "/" + "|".join(D[1:]), CardTable())
        seen = {}
        for g in range(36):
            d = draw_decks(vs, g, g % 2, balanced=True)
            k = (d[g % 2].label, d[1 - g % 2].label, g % 2)
            seen[k] = seen.get(k, 0) + 1
        self.assertEqual((len(seen), set(seen.values())), (18, {2}))
        self.assertTrue(all(x in D[:3] and y in D[1:] for x, y, _ in seen))
        ts._W["rng"] = random.Random(1)
        self.assertEqual(ts._pick_opponent([], {"a/b.pt": 1.0}), ("frozen", "a/b.pt"))
        # "royalefish" in the mix: a whole battle against it where its player is set up (--royalefish), else itself
        ts._W.pop("rf", None)
        self.assertEqual(ts._pick_opponent([], {"royalefish": 1.0}), ("self", None))
        ts._W["rf"] = {}
        try:
            self.assertEqual(ts._pick_opponent([], {"royalefish": 1.0}), ("royalefish", None))
        finally:
            ts._W.pop("rf")
        self.assertTrue((ts._ONE_HOT["frozen"] == ts._ONE_HOT["snapshot"]).all())
        with tempfile.TemporaryDirectory() as tmp:
            snaps = Path(tmp) / "snapshots"
            snaps.mkdir()
            (snaps / "run3_stage2_passed_snap007050.pt").write_bytes(b"")
            (snaps / "index.jsonl").write_text(
                json.dumps({"file": "run3_stage1_passed_snap000850.pt", "run": "run3", "passed": "1"}) + "\n" +
                json.dumps({"file": "run3_stage2_passed_snap007050.pt", "run": "run3", "passed": "2"}) + "\n",
                encoding="utf-8")
            self.assertEqual(stage_winner(Path(tmp) / "run3", "2").name, "run3_stage2_passed_snap007050.pt")
            with self.assertRaises(SystemExit):
                stage_winner(Path(tmp) / "run3", "1")          # (listed, but the file isn't there)

    def test_stage6_setup(self):
        """Stage 6: 'with-6' adds self-play on the 20 decks against the frozen stage 5 winner after
        stage 5 (the shorter sets unchanged); the bot check leaves out pairings without battles but
        waits for every deck; its exam is balanced at 800 games (2 a pairing)."""
        from examples.train_selfplay import bot_check, exam_draws, expand_stages
        from rl.decks import ARCHETYPES
        five, six = expand_stages("with-5"), expand_stages("with-6")
        twenty = "|".join(ARCHETYPES)
        self.assertEqual(six, five + f",6=winner@5:0.7;archetypes:{twenty}")
        self.assertEqual([x.split("=")[0] for x in expand_stages("with-3").split(",")], ["0.5", "1", "1.5", "2", "3"])
        self.assertTrue(five.endswith(f",5=heuristic:0.9;archetypes:{twenty}"))
        self.assertEqual(expand_stages("1=heuristic:0.95"), "1=heuristic:0.95")
        even = exam_draws(f"archetypes:{twenty}", 800, CardTable(), balanced=True)
        self.assertEqual((len(even), set(even.values())), (400, {2}))
        D = ["A", "B"]
        self.assertEqual(bot_check([{"A vs A": [1, 1]}], D), (None, 1))          # (B has no battle yet)
        score, n = bot_check([{"A vs A": [1, 2], "B vs A": [1, 1]}, {"A vs A": [1, 2], "B vs B": [0, 3]}], D)
        self.assertEqual(n, 8)
        self.assertAlmostEqual(score, (0.5 + 1.0 + 0.0) / 3)                     # (A vs B: none, left out)
        self.assertEqual(bot_check([], D), (None, 0))

    def test_stage7_setup(self):
        """Stage 7: 'with-7' adds self-play on the 27 deck families against the frozen stage 6 winner,
        which plays the 20 archetypes' main lists; its exam is balanced at 1080 games (each family
        against each archetype once a side), every list of a family taking its turn; a deck has a
        mark against the 20 archetypes only, and its own mark is their average."""
        from examples.train_selfplay import exam_draws, expand_stages, matchup_targets
        from rl.decks import ARCHETYPES, FAMILIES, LISTS, DeckStage
        from rl.exam import draw_decks, is_frozen
        six, seven = expand_stages("with-6"), expand_stages("with-7")
        spec = "families:" + "|".join(FAMILIES)
        self.assertEqual(seven, six + ",7=winner@6:0.7;" + spec)
        self.assertTrue(is_frozen("runs/snapshots/run3_stage6_passed_snap021500.pt"))
        self.assertFalse(is_frozen("heuristic") or is_frozen("royalefish:models/B.pt"))
        even = exam_draws(spec, 1080, CardTable(), balanced=True, frozen=True)
        self.assertEqual((len(even), set(even.values())), (27 * 20, {2}))
        self.assertEqual({y for _, y in even}, set(ARCHETYPES))
        stage = DeckStage.parse(spec, CardTable())
        lists, sides = {}, set()
        for g in range(1080):
            d = draw_decks(stage, g, g % 2, balanced=True, frozen=True)
            mine, other = d[g % 2], d[1 - g % 2]
            self.assertEqual(other.name, other.label)                     # (the frozen AI: main lists)
            lists[mine.name] = lists.get(mine.name, 0) + 1
            sides.add((mine.label, other.label, g % 2))
        self.assertEqual(len(sides), 1080)
        self.assertEqual(set(lists), set(LISTS))
        self.assertGreaterEqual(min(lists.values()), 4)
        # (an opponent that plays any list - the bot, RoyaleFish: every family against every family)
        both = exam_draws(spec, 2 * 27 * 27, CardTable(), balanced=True)
        self.assertEqual((len(both), set(both.values())), (27 * 27, {2}))
        marks, per_deck, overall = matchup_targets(spec, 0.7, 1080, CardTable(), None, even)
        self.assertEqual(set(marks), set(even))
        self.assertEqual(set(per_deck), set(FAMILIES))
        self.assertAlmostEqual(marks[("Bush Bait", "Golem Beatdown")], 0.7)       # (no odds listed: an even pairing)
        self.assertAlmostEqual(per_deck["Golem Beatdown"], sum(marks[("Golem Beatdown", y)] for y in ARCHETYPES) / 20)
        self.assertAlmostEqual(overall, sum(marks.values()) / len(marks))

    def test_stage8_setup(self):
        """Stage 8: 'with-8' adds the families again against the frozen stage 7 winner. It trained on
        the families, so it is not "frozen" to the 20 main lists (with or without a pick after its
        name): the exam is 1458 games, every family against every family once a side, and both the
        examined AI and its opponent play every list in turn - the 19 with a champion too. In a
        training battle a stage 7 snapshot plays any list; one from before the families a main
        list. The view flip comes from CRFLIP."""
        import os
        import random
        import subprocess
        from examples.train_selfplay import STAGE_SETS, exam_draws, expand_stages
        from rl.decks import ARCHETYPES, CHAMPIONS, FAMILIES, LISTS, DeckStage
        from rl.exam import draw_decks, is_frozen
        self.assertEqual(STAGE_SETS[-1], "with-8")
        spec = "families:" + "|".join(FAMILIES)
        self.assertEqual(expand_stages("with-8"), expand_stages("with-7") + ",8=winner@7:0.7;" + spec)
        snap = "runs/snapshots/run3_stage7_passed_snap025450.pt"
        self.assertFalse(is_frozen(snap) or is_frozen(snap + "@split0.1") or is_frozen(snap + "@t0.3"))
        self.assertTrue(is_frozen("runs/snapshots/run3_stage6_passed_snap021500.pt@split0.1"))
        self.assertFalse(is_frozen("heuristic") or is_frozen("royalefish:models/B.pt"))
        cards = CardTable()
        even = exam_draws(spec, 1458, cards, balanced=True, frozen=is_frozen(snap))
        self.assertEqual((len(even), set(even.values())), (27 * 27, {2}))
        stage = DeckStage.parse(spec, cards)
        champion = {n for n in LISTS if set(LISTS[n]) & set(CHAMPIONS)}
        self.assertEqual(len(champion), 19)
        # the game's special slots (user 2026-12-14): 3 per deck, 2 evolutions + 1 hero/champion or
        # 2 heroes/champions + 1 evolution - so never more than 2 champions in a list (evolution and
        # hero marks, once lists get them, must fit one of the two splits too)
        for n, cs in LISTS.items():
            self.assertLessEqual(len(set(cs) & set(CHAMPIONS)), 2, n)
        mine, theirs, sides = {}, {}, set()
        for g in range(1458):
            d = draw_decks(stage, g, g % 2, balanced=True, frozen=is_frozen(snap))
            a, b = d[g % 2], d[1 - g % 2]
            mine[a.name] = mine.get(a.name, 0) + 1
            theirs[b.name] = theirs.get(b.name, 0) + 1
            sides.add((a.label, b.label, g % 2))
        self.assertEqual(len(sides), 1458)
        self.assertEqual((set(mine), set(theirs)), (set(LISTS), set(LISTS)))
        # (a family's 54 games over its lists: 6-10 each with 5-7 lists, Hog 2.6's 2 lists 26-28)
        self.assertGreaterEqual(min(mine.values()), 54 // max(len(ls) for ls in FAMILIES.values()) - 1)
        self.assertGreaterEqual(min(theirs.values()), 54 // max(len(ls) for ls in FAMILIES.values()) - 1)
        # training battles: what the stage's saved opponents are given (sample's `frozen`)
        rng, new, old = random.Random(8), set(), set()
        for i in range(6000):
            new.add(stage.sample(rng, i % 2, frozen=False)[1 - i % 2].name)
            old.add(stage.sample(rng, i % 2, frozen=True)[1 - i % 2].name)
        self.assertEqual((new, old), (set(LISTS), set(ARCHETYPES)))
        for mode in ("off", "random"):
            out = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, '.'); import rl.env; print(rl.env.FLIP)"],
                                 capture_output=True, text=True, cwd=str(ROOT), env={**os.environ, "CRFLIP": mode})
            self.assertEqual(out.stdout.strip().splitlines()[-1], mode, out.stderr[-300:])

    def test_snap_shares(self):
        """--snapshot-focus: a past snapshot the AI loses to more is drawn more; each keeps at least
        --snapshot-min of its even share; a snapshot with no battles counts as an even match (the
        prior); the shares add to 1; and the worker draws the snapshot by them."""
        import random
        from examples import train_selfplay as ts
        names = ["snap_a.pt", "snap_b.pt", "snap_c.pt", "snap_new.pt"]
        stats = {"snap_a.pt": (20, 100), "snap_b.pt": (50, 100), "snap_c.pt": (80, 100)}
        sh = ts.snap_shares(stats, names, 2.0, 10.0, 0.5)
        self.assertAlmostEqual(sum(sh.values()), 1.0, places=3)
        self.assertGreater(sh["snap_a.pt"], sh["snap_b.pt"])
        self.assertGreater(sh["snap_b.pt"], sh["snap_c.pt"])
        self.assertAlmostEqual(sh["snap_new.pt"], sh["snap_b.pt"], places=4)   # (no battles: as an even match)
        self.assertGreaterEqual(min(sh.values()), 0.5 / 4 - 1e-4)
        even = ts.snap_shares({}, names, 2.0, 10.0, 0.5)
        self.assertTrue(all(abs(v - 0.25) < 1e-3 for v in even.values()))
        self.assertIsNone(ts.snap_shares({}, [], 2.0, 10.0, 0.5))
        old = dict(ts._W)
        try:
            ts._W.update(rng=random.Random(3), snap_weights={"p/a.pt": 0.9, "p/b.pt": 0.1})
            got = [ts._pick_opponent(["p/c.pt"], {"snapshot": 1.0}) for _ in range(2000)]
            self.assertTrue(all(k == "snapshot" for k, _ in got))
            a = sum(1 for _, x in got if x == "p/a.pt") / len(got)
            self.assertGreater(a, 0.85)
            self.assertFalse(any(x == "p/c.pt" for _, x in got))
            ts._W["snap_weights"] = None                          # (off: the league evenly, as before)
            self.assertEqual({x for _, x in (ts._pick_opponent(["p/c.pt"], {"snapshot": 1.0}) for _ in range(20))}, {"p/c.pt"})
        finally:
            ts._W.clear()
            ts._W.update(old)

    def test_list_shares(self):
        """--list-focus: inside a family, a list that loses more is drawn more as the AI's deck; each
        keeps at least --list-min of its even share; the family's shares add to 1; a family with a
        list under its battles, or with one list, is left out; even results stay even. The training
        draw follows the weights, the exam's draw does not."""
        import random
        from examples.train_selfplay import list_shares
        from rl.decks import FAMILIES, DeckStage
        from rl.exam import draw_decks
        fams = {"F": ["a", "b", "c"], "G": ["x", "y"], "H": ["solo"]}
        stats = {"a": (10, 100), "b": (60, 100), "c": (75, 100), "x": (5, 10), "y": (5, 40), "solo": (1, 50)}
        s = list_shares(stats, fams, 2.0, 30.0, 0.5, 15)
        self.assertEqual(set(s), {"a", "b", "c"})                     # (G: x has 10 battles; H: one list)
        self.assertAlmostEqual(sum(s.values()), 1.0, places=3)
        self.assertGreater(s["a"], s["b"])
        self.assertGreater(s["b"], s["c"])
        self.assertGreaterEqual(min(s.values()), 0.5 / 3 - 1e-4)
        even = list_shares({"a": (50, 100), "b": (50, 100), "c": (50, 100)}, fams, 2.0, 30.0, 0.5, 15)
        self.assertTrue(all(abs(v - 1 / 3) < 1e-3 for v in even.values()))
        self.assertIsNone(list_shares({}, fams, 2.0, 30.0, 0.5, 15))
        # the training draw: the AI's own list by the weights, the opponent's still even
        f = "Royal Hogs Recruits"
        names = list(FAMILIES[f])
        spec = "families:" + "|".join(FAMILIES)
        stage = DeckStage.parse(spec, CardTable())
        stage.weights = [1.0 if d.label == f else 0.0 for d in stage.decks]
        stage.list_weights = {names[0]: 0.8, **{n: 0.2 / (len(names) - 1) for n in names[1:]}}
        rng, mine = random.Random(5), {}
        for _ in range(2000):
            d = stage.sample(rng)[0]
            mine[d.name] = mine.get(d.name, 0) + 1
        self.assertGreater(mine[names[0]] / 2000, 0.7)
        # (the exam's draw does not use them)
        plain = DeckStage.parse(spec, CardTable())
        for g in range(60):
            self.assertEqual([d.name for d in draw_decks(stage, g, g % 2, balanced=True, frozen=True)],
                             [d.name for d in draw_decks(plain, g, g % 2, balanced=True, frozen=True)])

    def test_self_odds(self):
        """Matchup odds from the AI against itself: both directions of a pairing count, a mirror is
        even, few battles stay near the guides' odds, many follow the battles; the marks built on
        them shift with them."""
        from examples.train_selfplay import matchup_targets, self_odds
        from rl.cards import CardTable
        from rl.decks import MATCHUP_ODDS
        D = ["Hog 2.6 Cycle", "Classic Log Bait", "Golem Beatdown", "X-Bow 3.0"]
        none = self_odds({}, D, 20)
        self.assertEqual(none[("Hog 2.6 Cycle", "Golem Beatdown")], MATCHUP_ODDS[("Hog 2.6 Cycle", "Golem Beatdown")])
        self.assertEqual(none[("Golem Beatdown", "Golem Beatdown")], 0.5)
        lots = self_odds({"Hog 2.6 Cycle vs Golem Beatdown": [0, 150], "Golem Beatdown vs Hog 2.6 Cycle": [50, 50]}, D, 20)
        hg, gh = lots[("Hog 2.6 Cycle", "Golem Beatdown")], lots[("Golem Beatdown", "Hog 2.6 Cycle")]
        self.assertLess(hg, 0.1)
        self.assertAlmostEqual(hg + gh, 1.0, places=6)                 # the same battles seen from both sides
        spec = "archetypes:" + "|".join(D)
        before = matchup_targets(spec, 0.85, 200, CardTable())
        after = matchup_targets(spec, 0.85, 200, CardTable(), lots)
        self.assertLess(after[0][("Hog 2.6 Cycle", "Golem Beatdown")], before[0][("Hog 2.6 Cycle", "Golem Beatdown")] - 0.3)
        self.assertAlmostEqual(after[0][("Hog 2.6 Cycle", "Hog 2.6 Cycle")], 0.85)

    def test_pair_shares(self):
        """Pairing shares: with teach, a pairing it almost never wins draws less than one it wins
        sometimes at the same gap; every pairing between the min and max; the shares add to 1;
        none when every pairing is at its mark."""
        from examples.train_selfplay import pair_shares
        pairs = {"hopeless": (1, 100, 0.9), "sometimes": (40, 100, 0.9), "fine": (90, 100, 0.85),
                 **{f"p{i}": (80, 100, 0.85) for i in range(5)}}
        s = pair_shares(pairs, 0.04, 0.5, 1.0, True)
        self.assertGreater(s["sometimes"], 2 * s["hopeless"])
        self.assertAlmostEqual(sum(s.values()), 1.0, places=3)
        self.assertEqual(s["fine"], 0.04)
        plain = pair_shares(pairs, 0.04, 0.5, 1.0, False)
        self.assertGreater(plain["hopeless"], plain["sometimes"])           # by the gap alone: the other way
        capped = pair_shares(pairs, 0.04, 0.15, 1.0, True)
        self.assertTrue(all(0.04 - 1e-9 <= v <= 0.15 + 1e-9 for v in capped.values()))
        self.assertAlmostEqual(sum(capped.values()), 1.0, places=3)
        self.assertIsNone(pair_shares({"a": (9, 10, 0.8), "b": (10, 10, 0.8)}, 0.04, 0.15, 1.0, True))
        # floored by the mark: a pairing far below a high mark draws more than before, and more than
        # one it wins as rarely whose mark is low (a bad matchup)
        pairs["bad"] = (1, 100, 0.3)
        before, floored = pair_shares(pairs, 0.04, 0.5, 2.0, True), pair_shares(pairs, 0.04, 0.5, 2.0, True, 1 / 3)
        self.assertGreater(floored["hopeless"], 2 * before["hopeless"])
        self.assertGreater(floored["hopeless"], 2 * floored["bad"])
        self.assertAlmostEqual(sum(floored.values()), 1.0, places=3)

    def test_deck_weights_go_to_the_learning_side(self):
        """In a stage where each side draws its own deck, the training weights pick the learning
        side's deck (either team); without weights the draw is as it always was (exam games keep
        their decks)."""
        import random
        from rl.cards import CardTable
        from rl.decks import DeckStage
        spec = "archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0"
        st = DeckStage.parse(spec, CardTable())
        plain = [tuple(d.label for d in st.sample(random.Random(s), s % 2)) for s in range(40)]
        st.weights = [0.0, 0.0, 1.0, 0.0]                  # only Golem for the learning side
        for side in (0, 1):
            for s in range(40):
                decks = st.sample(random.Random(s), side)
                self.assertEqual(decks[side].label, "Golem Beatdown")
        st.weights = None
        self.assertEqual(plain, [tuple(d.label for d in st.sample(random.Random(s), s % 2)) for s in range(40)])
        self.assertTrue(any(a != b for a, b in plain))   # (each side its own deck)
        # pairing weights: the pairing drawn is (learning side's deck, the other's), either team
        by = {d.label: d for d in st.decks}
        st.pair_weights = [(by["Hog 2.6 Cycle"], by["Golem Beatdown"], 1.0), (by["X-Bow 3.0"], by["Hog 2.6 Cycle"], 0.0)]
        for side in (0, 1):
            for s in range(20):
                decks = st.sample(random.Random(s), side)
                self.assertEqual((decks[side].label, decks[1 - side].label), ("Hog 2.6 Cycle", "Golem Beatdown"))
        st.pair_weights = None

    def test_end_summary(self):
        """How a battle ended, and the elixir run over at a full bar: none before the bar is full,
        then exactly the refill past 10 for a player who never plays; a whole battle between bots
        ends one of the four ways with the winner ahead on crowns (or a tiebreak), and its sums
        go to the deck's log only for battles against the bot."""
        from examples.train_selfplay import add_end
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv, refill
        env = TwoPlayerEnv(seed=3)
        obs, info = env.reset(seed=3)
        b = env.battle
        t0, start = env._elx0
        while b.tick < 150:
            obs, _, _, info = env.step([WAIT, WAIT])
        self.assertEqual(env.end_summary(0)["leak"], [0.0, 0.0])
        while b.tick < 700:
            obs, _, _, info = env.step([WAIT, WAIT])
        over = start[0] + refill(t0, b.tick) - 10
        self.assertGreater(over, 5)
        self.assertAlmostEqual(env.end_summary(0)["leak"][0], over, delta=0.02)
        obs, info = env.reset(seed=12)
        b, bots, done = env.battle, (HeuristicAgent(seed=12), HeuristicAgent(seed=13)), False
        while not done:
            m = env.action_masks()
            obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)])
        w, end = b.winner(), env.end_summary(0)
        self.assertIn(end["how"], ("king", "regulation", "overtime", "tiebreak"))
        self.assertEqual(end["crowns"], list(b.crowns()))
        self.assertEqual(env.end_summary(1)["crowns"], list(b.crowns())[::-1])
        if end["how"] != "tiebreak":
            self.assertGreater(b.crowns()[w], b.crowns()[1 - w])
        self.assertEqual(end["how"] == "king", 3 in b.crowns())
        self.assertLess(max(end["leak"]), 3)            # the bot plays whenever it can
        e = {"end": end, "opp": "heuristic", "won": w == 0, "draw": False, "ticks": b.tick}
        to = {}
        add_end(to, e)
        add_end(to, dict(e, opp="self"))             # (every whole battle counts, against itself too)
        add_end(to, dict(e, end=None))               # (one with no ending recorded: left out)
        res = to["ends"]["won" if w == 0 else "lost"]
        self.assertEqual((res["n"], res[end["how"]], res["crowns"]), (2, 2, 2 * end["crowns"][0]))
        # each tower that fell, once, under its owner: as many as the crowns the other side took
        for t in (0, 1):
            self.assertEqual(env.end_summary(t)["falls"]["n"], b.crowns()[1 - t])
        self.assertEqual(res["fall_n"], 2 * end["falls"]["n"])
        # defensive buildings: each play counted once, some with an enemy on its half
        for t in (0, 1):
            for card, (n, threat) in env.building_summary(t).items():
                self.assertIn(card, env.BUILDING_CARDS)
                self.assertTrue(0 <= threat <= n <= sum(1 for _, c, _ in b.played[t] if c == card) + 1)
        import torch
        import examples.train_selfplay as ts
        ts.torch = torch                                                    # (main() imports it)
        self.assertEqual(int(ts.place_tiles("pull", "cpu").sum()), 24)    # the pulling spot: 6 x 4 tiles
        # plays counted (all, and with no enemy on its half) and the elixir held, for both sides
        own, calm, opp, calm_opp = end["plays"]
        self.assertTrue(0 < calm < own <= len(b.played[0]) + 1 and 0 < calm_opp < opp <= len(b.played[1]) + 1)
        self.assertTrue(all(0 < h < 10 for h in end["held"]))
        self.assertEqual((res["plays"], res["calm"]), (2 * own, 2 * calm))
        # a player that saves up whenever it may: its towers fall while it is saving
        import numpy as np
        from rl.env import PLAY_BASE, SAVE_BANK, SAVE_BASE
        obs, info = env.reset(seed=5)
        b, bot, done = env.battle, HeuristicAgent(seed=5), False
        while not done:
            m = env.action_masks()
            a1 = WAIT
            if info[1]["acting"]:
                saves = [i for i in range(SAVE_BASE, SAVE_BANK + 1) if m[1][i]]
                plays = np.flatnonzero(m[1][PLAY_BASE:])
                a1 = saves[0] if saves else PLAY_BASE + int(plays[len(plays) // 2]) if len(plays) else WAIT
            obs, _, done, info = env.step([bot(obs[0], m[0], info[0]) if info[0]["acting"] else WAIT, a1])
        f = env.end_summary(1)["falls"]
        self.assertEqual(f["n"], b.crowns()[0])
        self.assertGreater(f["n"], 0)
        self.assertGreater(f["saving"], 0)
        self.assertEqual(f["low"], sum(x["free"] <= 2 for x in env.tower_falls[1]))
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
            obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT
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
            obs, _, done, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)])
        self.assertEqual(unknown_at_start, 3)                   # nothing played yet: all three unknown
        self.assertGreater(checked, 50)
        env.close()

    def test_play_history_follows_the_battle(self):
        """Every card the battle saw played is in the history, in order, with the tile it was sent
        to; each player's observation lists what it has seen so far."""
        from rl.agents import HeuristicAgent
        from rl.env import MAX_PLAYS, TwoPlayerEnv
        env = TwoPlayerEnv(seed=6)
        obs, info = env.reset(seed=6)
        b, bots, sent = env.battle, (HeuristicAgent(seed=1), HeuristicAgent(seed=2)), [[], []]
        while not b.over and b.tick < 2400:
            m = env.action_masks()
            acts = [bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)]
            for t in (0, 1):
                if info[t]["acting"] and acts[t] >= PLAY_BASE:
                    slot, x, y = env.enc.decode(t, acts[t])
                    sent[t].append((b.players[t].hand[slot], x, y))
            obs, _, done, info = env.step(acts)
            for t in (0, 1):
                landed = [e for e in env.history.log if e[0] == t and e[5] is not None]
                self.assertEqual([e[8] for e in landed], [c for _, c, _ in b.played[t]])
                seen = env.history.seen_by(t, b.tick)
                self.assertEqual(int(obs[t]["plays"][:, 0].sum()), min(MAX_PLAYS, len(seen)))
                self.assertEqual(int((obs[t]["play_ids"] > 0).sum()), min(MAX_PLAYS, len(seen)))
                ages = [r[4] for r in seen]
                self.assertEqual(ages, sorted(ages))                    # newest first
        self.assertEqual(b.refused, [])
        for t in (0, 1):
            landed = [(e[8], e[2], e[3]) for e in env.history.log if e[0] == t and e[5] is not None]
            self.assertEqual(landed, sent[t][:len(landed)])
        self.assertGreater(len(b.played[0]) + len(b.played[1]), 10)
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
                obs, _, _, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)])
            self.assertGreater(sum(len(p) for p in b.played), 20)
            self.assertEqual(b.refused, [])
            env.close()

    def test_drop_zones(self):
        """The game's own drop check (what the mask offers) against what a player sees."""
        from rl.engine import EngineBattle
        enc = Encoder(CARDS)
        b = None
        try:
            z = {}
            for card in ("HogRider", "Cannon", "Tesla", "Log"):   # a deck of one card: it is in hand
                b = EngineBattle([card] * 8, [card] * 8, seed=3, zones=enc.corner_cards(), reuse=b)
                b.advance(100)
                z[card] = (b.zones[0][0], b.zones[1][0])
            for team in (0, 1):                                   # each in its own view: the same
                hog, cannon, tesla, log = (z[c][team] for c in ("HogRider", "Cannon", "Tesla", "Log"))
                self.assertEqual(np.flatnonzero(hog[14]).tolist(), list(range(1, 17)))   # up to the front row
                self.assertFalse(hog[15:].any())                                         # no bridge, no river
                self.assertEqual(np.flatnonzero(hog[0]).tolist(), list(range(6, 12)))    # behind the king
                self.assertFalse(hog[1:5, 7:11].any() or hog[5:8, 2:5].any() or hog[5:8, 13:16].any())  # towers
                # a 3x3 building's whole footprint must fit
                self.assertTrue(cannon[3, 1:6].all() and cannon[9, 1:17].all() and cannon[13, 2:16].all())
                self.assertFalse(cannon[1].any() or cannon[4].any() or cannon[14].any() or cannon[:, 0].any())
                self.assertTrue(tesla[14, 2:17].all() and tesla[4, 1:7].all() and not tesla[15:].any())
                self.assertTrue(log[:15].all() and not log[15:].any())                   # the Log: own half
            # nothing goes on a building already on the board
            for seed in range(3, 40):
                b = EngineBattle(["Cannon"] * 4 + ["HogRider"] * 4, ["Knight"] * 8, seed=seed,
                                 zones=enc.corner_cards(), reuse=b)
                b.advance(100)
                if {"Cannon", "HogRider"} <= set(b.players[0].hand):
                    break
            b._send(["elixir 1"])
            b.advance(1)
            self.assertTrue(b.play(0, b.players[0].hand.index("Cannon"), 9500, 10500))
            b.advance(40)
            hog = b.zones[0][b.players[0].hand.index("HogRider")]
            self.assertFalse(hog[9:12, 8:11].any())
            self.assertTrue(hog[12, 8:11].all() and hog[8, 8:11].all())
        finally:
            if b is not None:
                b.close()

    def test_effects_from_the_backend(self):
        """The backend's own word on each unit: a king asleep, a Dark Prince's shield, a troop
        frozen by a Freeze, and the Freeze's area running down."""
        from rl.engine import EngineBattle
        from rl.env import FX, Effects
        enc, fx, I = Encoder(CARDS), Effects.shared(), FX.index
        deck = ["DarkPrince"] * 4 + ["Freeze"] * 4
        b = None
        try:
            for seed in range(3, 40):
                b = EngineBattle(deck, deck, seed=seed, zones=enc.corner_cards(), reuse=b)
                b.advance(100)
                if {"DarkPrince", "Freeze"} <= set(b.players[0].hand):
                    break
            king_ids = {b.towers[0].id, b.towers[3].id}
            now = [u for u in b.units if u.tower]                             # (the towers as just read)
            self.assertEqual(len(now), 6)
            self.assertTrue(all(u.tags & fx.tag("INACTIVE") for u in now if u.id in king_ids))    # both asleep
            self.assertFalse(any(u.tags & fx.tag("INACTIVE") for u in now if u.id not in king_ids))
            b._send(["elixir 1"])
            b.advance(1)
            self.assertTrue(b.play(0, b.players[0].hand.index("DarkPrince"), 9500, 12500))
            b.advance(40)
            dp = next(u for u in b.units if u.name == "DarkPrince")
            self.assertTrue(dp.shield > 0 and dp.shield_max >= dp.shield and dp.tags & fx.tag("HAS_SHIELD"))
            self.assertTrue(dp.state != 4 and dp.id not in b.deploy_from)      # (deployed by now)
            o = enc.observe(b, 1)                                              # as its opponent sees it
            row = int(np.flatnonzero(o["unit_ids"] == enc.vocab.unit("DarkPrince"))[0])
            self.assertGreater(float(o["unit_fx"][row, I("shield")]), 0.0)
            self.assertEqual(float(o["unit_fx"][row, I("shield_share")]), 1.0)
            self.assertTrue(int(o["unit_bits"][row, 0]) & fx.tag("HAS_SHIELD"))
            self.assertEqual(float(o["unit_fx"][row, I("stopped")]), 0.0)
            for _ in range(60):                                                # (until the Freeze is in hand)
                if "Freeze" in b.players[1].hand and b.slot_ready(1, b.players[1].hand.index("Freeze")):
                    break
                b.advance(5)
            dp = next(u for u in b.units if u.name == "DarkPrince")
            self.assertTrue(b.play(1, b.players[1].hand.index("Freeze"), dp.x, dp.y))
            seen = []
            for _ in range(30):
                b.advance(4)
                o = enc.observe(b, 1)
                hit = np.flatnonzero(o["unit_ids"] == enc.vocab.unit("DarkPrince"))
                if len(hit) and o["unit_fx"][hit[0], I("stopped")] == 1.0:
                    seen.append((float(o["unit_fx"][hit[0], I("stop_left")]),
                                 max(float(r[I("area_left")]) for r in o["unit_fx"])))
            self.assertGreater(len(seen), 3)                                   # frozen for a while
            self.assertTrue(0.0 < seen[0][0] <= 1.0)
            self.assertTrue(0.0 < seen[0][1] <= 1.0)                           # the Freeze's area, running down
            self.assertLess(seen[-1][1], seen[0][1])
        finally:
            if b is not None:
                b.close()

    def test_clocks_from_the_backend(self):
        """The backend's clocks: a Tombstone's countdown to its next Skeleton (3.5 s apart), an
        Inferno Tower ramping up on a Golem (its second stage after 2 s on it, full after 4 s),
        and a deploy running down."""
        from rl.engine import EngineBattle
        from rl.env import FX
        enc, I = Encoder(CARDS), FX.index
        b = EngineBattle(["Tombstone"] * 4 + ["InfernoTower"] * 4, ["Golem"] * 8, seed=3, level=11,
                         zones=enc.corner_cards())
        try:
            b.advance(100)

            def play(team, card, x, y):
                for _ in range(60):
                    b._send(["elixir 1"])
                    b.advance(2)
                    hand = b.players[team].hand
                    if card in hand and b.slot_ready(team, hand.index(card)):
                        return b.play(team, hand.index(card), x, y)
                return False

            def seen(name, team=1):
                o = enc.observe(b, team)
                hit = np.flatnonzero(o["unit_ids"] == enc.vocab.unit(name))
                return o["unit_fx"][hit[0]] if len(hit) else None

            self.assertTrue(play(0, "Tombstone", 4500, 9500))
            clock, deploy = [], []
            for _ in range(110):
                b.advance(1)
                ts = next((u for u in b.units if u.name == "Tombstone"), None)
                if ts is None:
                    continue
                row = seen("Tombstone")
                self.assertEqual(float(row[I("spawner")]), 1.0)
                self.assertAlmostEqual(float(row[I("spawn_clock")]), ts.spawn / 10000.0, places=6)
                clock.append(ts.spawn)
                if ts.state == 4:
                    deploy.append(float(row[I("deploy_left")]))
            self.assertTrue(all(0 <= c <= 3500 for c in clock))
            self.assertIn(3500, clock)                                         # (wound up again after a spawn)
            self.assertTrue(any(a - c == 50 for a, c in zip(clock, clock[1:])))   # 50 ms a tick
            self.assertTrue(len(deploy) > 5 and deploy[0] > deploy[-1] > 0.0)  # its deploy, running down
            self.assertTrue(all(u.spawn == -1 for u in b.units if u.tower))    # (a tower makes nothing)

            self.assertTrue(play(0, "InfernoTower", 9500, 11500))
            self.assertTrue(play(1, "Golem", 9500, 17500))
            ramp = []
            for _ in range(200):
                b.advance(1)
                it = next((u for u in b.units if u.name == "InfernoTower"), None)
                gl = next((u for u in b.units if u.name == "Golem"), None)
                if it is None or gl is None or it.target != gl.id or it.state != 2:
                    continue
                ramp.append((it.clock, float(seen("InfernoTower")[I("ramp")])))
            self.assertGreater(len(ramp), 60)
            for clk, r in ramp:
                self.assertAlmostEqual(r, min(1.0, clk / 4000.0), places=6)
            self.assertTrue(any(r == 0.5 for _, r in ramp) and any(r == 1.0 for _, r in ramp))
        finally:
            b.close()

    def test_timers_from_the_backend(self):
        """The battle program's R line: both kings wait to switch on from the start (the princess
        towers don't), as each player sees it."""
        from rl.engine import EngineBattle
        from rl.env import UNIT_STATE
        enc, I = Encoder(CARDS), UNIT_STATE.index
        b = EngineBattle(["Knight"] * 8, ["Golem"] * 8, seed=3, level=11, zones=enc.corner_cards())
        try:
            b.advance(20)
            kings = [u for u in b.units if u.name == "KingTower"]
            self.assertEqual(len(kings), 2)
            for k in kings:
                self.assertEqual(len(k.timers), 21)
                self.assertEqual(k.timers[12:], (-1,) * 9)     # (no card state, no ability)
                self.assertEqual(k.timers[8], 1)
            self.assertFalse(any(u.timers for u in b.units if u.name == "PrincessTower"))
            for team in (0, 1):
                o = enc.observe(b, team)
                rows = np.flatnonzero(o["unit_ids"] == enc.vocab.unit("KingTower"))
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(float(o["unit_state"][r, I("waiting")]) == 1.0 for r in rows))
        finally:
            b.close()

    def test_card_state_from_the_backend(self):
        """A Rune Giant's buff cooldown (the R line's card part) counts down from its 3 s and starts
        over, and the Little Prince's attack count (a named variable, V line) climbs as he
        shoots - both reach unit_state."""
        from rl.engine import EngineBattle
        from rl.env import UNIT_STATE, _java_hash
        enc, I = Encoder(CARDS), UNIT_STATE.index
        deck = ["GiantBuffer"] * 3 + ["Knight"] * 2 + ["LittlePrince"] * 3       # (any hand of 4 has two kinds)
        b = EngineBattle(deck, ["Golem"] * 8, seed=3, level=11, zones=enc.corner_cards())
        try:
            b.advance(100)

            def play(team, card, x, y):
                for _ in range(60):
                    b._send(["elixir 1"])
                    b.advance(2)
                    hand = b.players[team].hand
                    if card in hand and b.slot_ready(team, hand.index(card)):
                        return b.play(team, hand.index(card), x, y)
                    other = next((i for i, c in enumerate(hand) if c != card and b.slot_ready(team, i)), None)
                    if other is not None:                                  # cycle the hand towards it
                        b.play(team, other, 14500 if hand[other] == "Knight" else 3500, 4000)
                return False

            self.assertTrue(play(0, "GiantBuffer", 9500, 4500))
            b.advance(30)
            self.assertTrue(play(0, "Knight", 8500, 5500))
            self.assertTrue(play(0, "LittlePrince", 3500, 6000))
            cds, counts, seen_cd, seen_count = [], [], 0.0, 0.0
            lp = _java_hash("LP_AttackCount")
            for _ in range(700):
                b.advance(1)
                rg = next((u for u in b.units if u.name == "GiantBuffer"), None)
                if rg is not None and rg.timers and rg.timers[13] > 0:
                    cds.append(rg.timers[12:14])
                pr = next((u for u in b.units if u.name == "LittlePrince"), None)
                if pr is not None:
                    counts += [v for h, v in pr.variables if h == lp]
                if b.tick % 25 == 0:
                    o = enc.observe(b, 0)
                    seen_cd = max(seen_cd, float(o["unit_state"][:, I("cd_share")].max()))
                    seen_count = max(seen_count, float(o["unit_state"][:, I("var_count")].max()))
            self.assertTrue(cds and all(full == 3000 for _, full in cds))
            self.assertTrue(any(left == 3000 for left, _ in cds) and any(left < 1000 for left, _ in cds))
            self.assertGreater(max(counts), 0)
            self.assertGreater(seen_cd, 0.0)
            self.assertGreater(seen_count, 0.0)
        finally:
            b.close()

    def test_ability_button_from_the_backend(self):
        """A champion's ability button, pressed through the game's own ability command: offered
        (mask, ability_ready) once the Little Prince is down and his 3 elixir is free, then the
        press lands about 1 s later (his one charge used up), and from the press on it is no
        longer offered (on its way, then no charges). The elixir is taken."""
        from rl.engine import EngineBattle
        from rl.env import UNIT_STATE
        enc, I = Encoder(CARDS), UNIT_STATE.index
        deck = ["LittlePrince"] * 3 + ["Knight"] * 5
        b = EngineBattle(deck, ["Golem"] * 8, seed=3, level=11, zones=enc.corner_cards())
        try:
            b.advance(100)
            for _ in range(60):
                b._send(["elixir 1"])
                b.advance(2)
                hand = b.players[0].hand
                if "LittlePrince" in hand and b.slot_ready(0, hand.index("LittlePrince")):
                    break
                k = next((i for i, c in enumerate(hand) if c == "Knight" and b.slot_ready(0, i)), None)
                if k is not None:
                    b.play(0, k, 14500, 4000)
            self.assertTrue(b.play(0, b.players[0].hand.index("LittlePrince"), 3500, 6000))
            self.assertFalse(enc.action_mask(b, 0)[ABILITY])
            for _ in range(80):
                b.advance(1)
                if b.ability_units(0):
                    break
            lp = b.ability_units(0)
            self.assertEqual([u.name for u in lp], ["LittlePrince"])
            self.assertEqual(lp[0].timers[20], 3)                       # his ability costs 3 elixir
            o = enc.observe(b, 0)
            row = int(np.flatnonzero(o["unit_ids"] == enc.vocab.unit("LittlePrince"))[0])
            self.assertEqual(float(o["unit_state"][row, I("ability_ready")]), 1.0)
            self.assertTrue(enc.action_mask(b, 0)[ABILITY])
            self.assertFalse(enc.action_mask(b, 1)[ABILITY])
            # the replay: the press listed under the champion's card, its cost counted off the
            # bar a player can spend from at once; the game's own elixir drops ~1 s later (here it
            # stays full: "elixir 1" above keeps it topped up)
            from types import SimpleNamespace
            from rl.replay import PlayLog, frame_of
            log, view = PlayLog(), SimpleNamespace(battle=b)
            log.update(b)
            e0, t0 = b.players[0].elixir, b.tick
            self.assertTrue(b.use_ability(0))
            b.advance(1)
            fr = frame_of(view, log.update(b))
            self.assertEqual(fr["plays"][-1], [t0, 0, "LittlePrince", 3, 1])
            self.assertLess(fr["players"][0]["bar"], e0 - 2.5)
            self.assertGreaterEqual(fr["players"][0]["elixir"], e0)      # (not taken yet)
            self.assertFalse(enc.action_mask(b, 0)[ABILITY])            # on its way
            charges = []
            for _ in range(40):
                b.advance(1)
                u = next(u for u in b.units if u.name == "LittlePrince")
                charges.append(u.timers[11])
                self.assertFalse(enc.action_mask(b, 0)[ABILITY])
            self.assertEqual(charges[0], 1)
            self.assertEqual(charges[-1], 0)                            # landed: the charge is used
            fr = frame_of(view, log.update(b))
            self.assertAlmostEqual(fr["players"][0]["bar"], fr["players"][0]["elixir"], places=6)
            self.assertEqual(sum(len(p) == 5 for p in fr["plays"]), 1)  # listed once
            self.assertFalse(b.use_ability(0))
        finally:
            b.close()

    def test_enchantment_and_shots_from_the_backend(self):
        """A Rune Giant enchants the Knights beside it (it needs its target filter in the game
        data: tools/parity/host/add_rune_giant_filter.sh), their attack counter runs 0, 1, 2 and
        round again; and a tower's arrow shows on its target before it lands."""
        from rl.engine import EngineBattle
        from rl.env import FX, Effects
        enc, fx, I = Encoder(CARDS), Effects.shared(), FX.index
        b = EngineBattle(["GiantBuffer"] * 4 + ["Knight"] * 4, ["Golem"] * 8, seed=3, level=11,
                         zones=enc.corner_cards())
        try:
            b.advance(100)

            def play(team, card, x, y):
                for _ in range(60):
                    b._send(["elixir 1"])
                    b.advance(2)
                    hand = b.players[team].hand
                    if card in hand and b.slot_ready(team, hand.index(card)):
                        return b.play(team, hand.index(card), x, y)
                return False

            self.assertTrue(play(0, "GiantBuffer", 9500, 4500))
            b.advance(30)
            self.assertTrue(play(0, "Knight", 8500, 5500))
            counts, third, shots = [], [], []
            for _ in range(560):
                b.advance(1)
                kn = next((u for u in b.units if u.name == "Knight"), None)
                if kn is None:
                    continue
                o = enc.observe(b, 1)                                          # as its opponent sees it
                row = o["unit_fx"][int(np.flatnonzero(o["unit_ids"] == enc.vocab.unit("Knight"))[0])]
                if kn.enchant >= 0:
                    self.assertEqual(kn.enchant_n, 3)
                    self.assertAlmostEqual(float(row[I("third_hit")]), (kn.enchant + 1) / 3, places=6)
                    if not counts or counts[-1] != kn.enchant:
                        counts.append(kn.enchant)
                        third.append(bool(kn.tags & fx.tag("GIANTBUFFER_ENCHANTMENT")))
                else:
                    self.assertEqual(float(row[I("third_hit")]), 0.0)
                if kn.incoming > 0 and kn.incoming_ms > 0:
                    shots.append((kn.incoming, kn.incoming_ms, float(row[I("shot_dmg")]), float(row[I("shot_time")])))
            self.assertEqual(counts[:5], [0, 1, 2, 0, 1])              # enchanted, then one step an attack
            self.assertTrue(all(third[1:]))
            self.assertGreater(len(shots), 10)                         # the princess tower's arrows
            dmg, ms, share, secs = shots[0]
            self.assertTrue(0 < dmg < 400 and 0 < ms <= 1000)
            self.assertTrue(0.0 < share < 0.5 and abs(secs - ms / 1000.0) < 1e-6)
        finally:
            b.close()

    def test_drop_zones_pocket(self):
        """An enemy princess tower down opens that side: a bridge tile and four rows."""
        from rl.engine import EngineBattle
        enc = Encoder(CARDS)
        deck = ["Rocket"] * 5 + ["HogRider", "Cannon", "Tesla"]        # only Rockets are played
        b = EngineBattle(deck, deck, seed=3, zones=enc.corner_cards())
        try:
            b._send(["elixir 1"])
            b.advance(100)
            tw = b.towers[4]                                       # the enemy's left princess tower
            for _ in range(600):
                if tw.hp <= 0 or b.over:
                    break
                s = b.players[0].hand.index("Rocket") if "Rocket" in b.players[0].hand else -1
                if s >= 0 and b.slot_ready(0, s):
                    b.play(0, s, tw.x, tw.y)
                b.advance(3)
            self.assertEqual(tw.hp, 0)
            self.assertTrue(all(t.hp > 0 for t in b.towers if t is not tw))
            z = {c: b.zones[0][s] for s, c in enumerate(b.players[0].hand)}
            hog, cannon = z["HogRider"], z["Cannon"]
            self.assertTrue(hog[15:17, 3].all() and hog[18:21, :9].all() and hog[17, 1:9].all())
            self.assertFalse(hog[21:].any() or hog[15:, 9:].any())    # four rows, that side only
            self.assertTrue(cannon[18:20, 2:8].all() and not cannon[20:].any() and not cannon[15:, 9:].any())
        finally:
            b.close()

    def test_levels_from_the_backend(self):
        """Every unit's level comes from the battle: all at the standard level (11, index 10), a
        Mirrored card one level up."""
        from rl.engine import EngineBattle
        from rl.env import UNIT_STATE
        enc, us = Encoder(CARDS), {n: i for i, n in enumerate(UNIT_STATE)}
        deck = ["Skeletons"] * 4 + ["Mirror"] * 4
        b = EngineBattle(deck, ["Knight"] * 8, seed=3, zones=enc.corner_cards())
        try:
            b._send(["elixir 1"])
            self.assertEqual(b.base_level, [10, 10])
            self.assertEqual({tw.level for tw in b.towers}, {10})
            b.advance(b.FIRST_PLAY_TICK + 5)
            b.play(0, b.players[0].hand.index("Skeletons"), 9000, 10000)
            b.advance(140)
            self.assertEqual({u.level for u in b.units if u.name == "Skeleton"}, {10})
            b.play(0, b.players[0].hand.index("Mirror"), 4000, 10000)
            b.advance(140)
            up = [u for u in b.units if u.name == "Skeleton" and u.level == 11]
            self.assertTrue(up)
            o = enc.observe(b, 0)
            self.assertAlmostEqual(float(o["unit_state"][:, us["level_up"]].max()), 1 / 3, places=6)
            self.assertFalse(o["unit_state"][:, us["level_gain"]].any())    # (it came out at 11)
            # (the cards: all at one level, but a Mirror shows the level it would play at, one up -
            # user 2026-12-09)
            mirror = enc.vocab.card_id["Mirror"]
            ids = np.concatenate([o["hand"], o["cycle"], o["opp"]])
            self.assertTrue((ids == mirror).any())
            for k, cid in enumerate(ids):
                self.assertTrue(np.allclose(o["card_level"][k], [1 / 3, 0.0] if cid == mirror else [0.0, 0.0]), k)
        finally:
            b.close()
        # levels per card: the deck line, the hand, a play the opponent sees, and the units
        deck0 = ["Knight", "Musketeer", "Pekka", "MegaKnight", "Skeletons", "Archer", "Cannon", "Fireball"]
        lv0 = [13, 11, 11, 12, 9, 11, 11, 11]
        b = EngineBattle(deck0, ["Knight"] * 8, seed=3, zones=enc.corner_cards(),
                         levels=([enc.card_index(c, l) for c, l in zip(deck0, lv0)], None))
        try:
            b._send(["elixir 1"])
            self.assertEqual([enc.unified_level(c, i) + 1 for c, i in zip(deck0, b.deck_lvls[0])], lv0)
            self.assertEqual({enc.unified_level("Knight", i) for i in b.deck_lvls[1]}, {10})
            pl = b.players[0]
            self.assertEqual([enc.unified_level(c, i) + 1 for c, i in zip(pl.hand, pl.levels)],
                             [lv0[deck0.index(c)] for c in pl.hand])
            b.advance(b.FIRST_PLAY_TICK + 5)
            card = next(c for c in pl.hand if c in ("Knight", "Skeletons", "Archer", "Musketeer"))
            b.play(0, pl.hand.index(card), 9000, 10000)
            b.advance(140)
            unit = {"Knight": "Knight", "Skeletons": "Skeleton", "Archer": "Archer", "Musketeer": "Musketeer"}[card]
            self.assertEqual({u.level + 1 for u in b.units if u.name == unit}, {lv0[deck0.index(card)]})
            self.assertEqual(enc.unified_level(card, b.played_lvls[0][-1]) + 1, lv0[deck0.index(card)])
            seen = enc.observe(b, 1)                                     # the opponent knows it now
            own, opp, mean = enc.known_levels(b, 1)
            self.assertEqual(opp, {card: lv0[deck0.index(card)] - 1})
            self.assertAlmostEqual(mean, (10 + lv0[deck0.index(card)] - 1) / 2, places=6)     # (each card once)
            mine = enc.observe(b, 0)
            self.assertTrue(mine["card_level"].any())                    # (its own deck's mixed levels)
            self.assertEqual(seen["card_level"].shape, mine["card_level"].shape)
        finally:
            b.close()
        # through the env: a deck's levels
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(CARDS)
        try:
            env.reset(seed=3, decks=(DeckEntry(deck0, "test", levels=lv0), HOG))
            got = dict(zip(env.battle.decks[0], env.battle.deck_lvls[0]))
            self.assertEqual({c: enc.unified_level(c, i) + 1 for c, i in got.items()}, dict(zip(deck0, lv0)))
        finally:
            env.close()

    def test_tower_troops_from_the_backend(self):
        """A deck's tower troop stands on its princess towers, with its own name, hitpoints and
        input; the next battle in the same process is back to Tower Princesses; a battle with the
        Tower Princess named plays out exactly as one with nothing named."""
        from rl.decks import TOWER_TROOPS, DeckEntry, tower_row
        from rl.engine import EngineBattle
        from rl.env import TwoPlayerEnv, Vocab
        enc, vocab = Encoder(CARDS), Vocab(CARDS)
        deck = ["Knight"] * 4 + ["Archer"] * 4

        def trace(b):
            out = []
            for _ in range(12):
                for t in (0, 1):
                    if b.slot_ready(t, 0):
                        b.play(t, 0, 9000, 12000 if t == 0 else 20000)
                b.advance(60)
                out.append([(u.name, u.team, u.x, u.y, u.hp) for u in b.units])
            return out

        b = EngineBattle(deck, deck, seed=5, zones=enc.corner_cards())
        try:
            self.assertEqual([tw.name for tw in b.towers], ["KingTower", "PrincessTower", "PrincessTower"] * 2)
            plain_hp = b.towers[1].max_hp
            plain = trace(b)
            hp = {}
            for name, (row, unit) in TOWER_TROOPS.items():
                b = EngineBattle(deck, deck, seed=5, zones=enc.corner_cards(), reuse=b,
                                 towers=(tower_row(name), tower_row("Dagger Duchess")))
                self.assertEqual([tw.name for tw in b.towers[1:3]], [unit, unit])
                self.assertEqual(b.towers[4].name, "DaggerDuchess")
                hp[name] = b.towers[1].max_hp
                ob = enc.observe(b, 0)
                self.assertEqual(ob["tower_kind"].tolist(), [0 if name == "Tower Princess" else vocab.unit(unit),
                                                            vocab.unit("DaggerDuchess")])
                self.assertIn(vocab.unit(unit), ob["unit_ids"].tolist())      # and it stands on the board
                b.advance(40)
            self.assertEqual(hp["Tower Princess"], plain_hp)
            self.assertEqual(len(set(hp.values())), len(hp))                 # each its own hitpoints
            # named in this process before: the Tower Princess is named now, and nothing changes
            b = EngineBattle(deck, deck, seed=5, zones=enc.corner_cards(), reuse=b)
            self.assertEqual([tw.name for tw in b.towers], ["KingTower", "PrincessTower", "PrincessTower"] * 2)
            self.assertEqual(trace(b), plain)
        finally:
            b.close()
        # through the env: each deck's own
        env = TwoPlayerEnv(CARDS)
        try:
            d0 = DeckEntry(deck, "test", tower="Cannoneer")
            d1 = DeckEntry(deck, "test", tower="Royal Chef")
            obs, _ = env.reset(seed=3, decks=(d0, d1))
            self.assertEqual([tw.name for tw in env.battle.towers],
                             ["KingTower", "Cannoneer", "Cannoneer", "ChefTowerKing", "ChefTower", "ChefTower"])
            env.reset(seed=3, decks=(HOG, HOG))
            self.assertEqual(env.battle.towers[1].name, "PrincessTower")
        finally:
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

    def test_view_flip(self):
        """Each side's left-right view flip (rl.env FLIP, user 2026-12-10): the flips come from the
        battle's seed, all four pairs happen; a flipped view is the other one mirrored - the board,
        the units' x and their left-right motion, the legal tiles - the rest unchanged, and a move
        lands on the mirrored arena tile; the play log keeps the arena's columns, so a battle played
        with both sides flipped plays again the same with no flips."""
        import numpy as np
        from rl.agents import HeuristicAgent
        from rl.env import CELLS, PLAY_BASE, W, TwoPlayerEnv, play_action
        env = TwoPlayerEnv(seed=5)
        env.flip_mode = "random"
        try:
            pairs = set()
            for s in range(40):
                env.reset(seed=s)
                pairs.add(tuple(env.enc.flip))
            self.assertEqual(len(pairs), 4)
            seed = next(x for x in range(1, 200) if env.reset(seed=x) and env.enc.flip == [True, True])
            # (no hero / evo forms: a hero's ability press is not in the play log, so such a battle can't be
            # replayed - env.play_log_whole; the lists carry forms from 2026-12-18)
            import dataclasses
            decks = tuple(dataclasses.replace(d, forms={}) for d in env.decks)
            obs, info = env.reset(seed=seed, decks=decks)
            self.assertEqual(env.enc.flip, [True, True])
            bots = (HeuristicAgent(seed=1), HeuristicAgent(seed=2))
            checked = 0
            for n in range(1, 400):
                if env.battle.over or env.battle.tick > 2400:
                    break
                if n % 20 == 0:
                    for t in (0, 1):
                        o1, m1 = env._obs(t), env._mask(t)
                        env.enc.flip[t] = False
                        o2, m2 = env._obs(t), env._mask(t)
                        env.enc.flip[t] = True
                        np.testing.assert_allclose(o1["grid"], o2["grid"][:, :, ::-1])
                        live = o1["units"][:, 9] > 0
                        np.testing.assert_allclose(o1["units"][live, 0], 1 - o2["units"][live, 0], atol=1e-6)
                        for k in (17, 20):
                            np.testing.assert_allclose(o1["units"][live, k], -o2["units"][live, k], atol=1e-6)
                        rest = [k for k in range(o1["units"].shape[1]) if k not in (0, 17, 20)]
                        np.testing.assert_allclose(o1["units"][:, rest], o2["units"][:, rest])
                        corner = [env.cards.anchor(c) == "corner" for c in env.battle.players[t].hand[:4]]
                        for sl in range(4):          # (a corner card: see the end)
                            if not corner[sl]:
                                self.assertTrue((m1[PLAY_BASE:].reshape(4, -1, W)[sl] == m2[PLAY_BASE:].reshape(4, -1, W)[sl][:, ::-1]).all())
                        for a in np.flatnonzero(m1[PLAY_BASE:])[:20]:
                            slot, cell = divmod(int(a), CELLS)
                            row, col = divmod(cell, W)
                            d1 = env.enc.decode(t, PLAY_BASE + int(a))
                            env.enc.flip[t] = False
                            self.assertEqual(d1, env.enc.decode(t, play_action(slot, W - 1 - col, row)))
                            env.enc.flip[t] = True
                        checked += 1
                m = env.action_masks()
                obs, _, _, info = env.step([bots[t](obs[t], m[t], info[t]) for t in (0, 1)])
            self.assertGreater(checked, 10)
            plays, tick = list(env.play_log), env.battle.tick
            crowns, units = env.battle.crowns(), sorted((u.name, u.x, u.y, u.hp) for u in env.battle.units)
            self.assertGreater(len(plays), 10)
            self.assertTrue(env.play_log_whole)       # (no ability pressed: else it can't be replayed)
            env.flip_mode = "off"
            env.reset(seed=seed, decks=decks, start={"plays": plays, "until": tick})
            self.assertEqual(env.enc.flip, [False, False])
            self.assertTrue(env.start_matched)
            self.assertEqual(env.battle.crowns(), crowns)
            self.assertEqual(sorted((u.name, u.x, u.y, u.hp) for u in env.battle.units), units)
            env.flip_mode = "turn"
            env.reset(seed=seed)
            self.assertEqual(env.enc.flip, [False, True])
            # a corner card (2x2 building on the tile's lower-left corner in the player's own view, as
            # before for blue and red): on an empty board the same tiles in either view, and a play
            # lands on the mirror spot
            from rl.decks import DeckEntry, LISTS, to_internal
            from rl.env import ARENA_W
            n = next(n for n in sorted(LISTS) if "Tesla" in to_internal(env.cards, LISTS[n]))
            d = DeckEntry(to_internal(env.cards, LISTS[n]), "list", n)
            for team in (0, 1):
                sd = next(x for x in range(1, 300) if env.reset(seed=x, decks=(d, d)) and "Tesla" in env.battle.players[team].hand[:4])
                got = {}
                for fl in (False, True):
                    env.reset(seed=sd, decks=(d, d))
                    env.enc.flip = [fl, fl]
                    while env.battle.tick < env.battle.FIRST_PLAY_TICK:
                        env.step([0, 0])
                    sl = env.battle.players[team].hand.index("Tesla")
                    m = env._mask(team)[PLAY_BASE:].reshape(4, -1, W)[sl].copy()
                    acts = [0, 0]
                    acts[team] = play_action(sl, 11, 7)
                    self.assertTrue(m[7, 11])
                    env.step(acts)
                    for _ in range(80):
                        u = [u for u in env.battle.units if u.name == "Tesla"]
                        if u:
                            break
                        env.step([0, 0])
                    got[fl] = (m, u[0].x, u[0].y)
                self.assertTrue((got[False][0] == got[True][0]).all())
                self.assertEqual(ARENA_W - got[False][1], got[True][1])
                self.assertEqual(got[False][2], got[True][2])
        finally:
            env.close()

    def test_timed_by_the_game_not_our_looks(self):
        """What an observation says must not depend on how long ago the player last looked (2026-12-24: effect areas,
        deploying troops, shots and new troops were timed or tracked from our first look), and an opponent's ability
        comes off its counted elixir. (Every list, every input: watch/look_check.py, watch/see_check.py.)"""
        from rl.engine import EngineBattle
        from rl.env import FX, Encoder, OpponentView
        enc = Encoder(CARDS)
        b = EngineBattle(HOG.cards, HOG.cards, seed=3, zones=())
        try:
            b.advance(100)
            slot = next(s for s, c in enumerate(b.players[0].hand[:4]) if 0 < b.players[0].cost[s] <= b.free_elixir(0) and CARDS.kind(c) != "spell")
            self.assertTrue(b.play(0, slot, 9000, 9000))
            b.advance(34)                                                 # (it landed during this one run)
            new = [u for u in b.units if u.state == 4 and u.team == 0 and not u.tower]
            self.assertTrue(new)
            for u in new:
                self.assertIn(u.id, b.time_left)
                self.assertLess(b.time_left[u.id][0], 1000)               # (its own countdown, already under way)
            o = enc.observe(b, 0)
            left = o["unit_fx"][:, FX.index("deploy_left")]
            want = min(1.0, b.time_left[new[0].id][0] / enc.fx.deploy.get(new[0].name, 1000))
            self.assertAlmostEqual(float(left.max()), want, places=5)
            view = OpponentView(1, b)
            view.elixir = 6.0
            b.players[0].elixir = 4.02                                    # (a 2-elixir ability: 6 + a bit of refill - 2)
            view.update(b, 0.0, 1, 6.0)
            self.assertAlmostEqual(view.elixir, 4.0, delta=0.1)
            b.players[0].elixir = 10.0                                    # (a full bar: refill that doesn't fit isn't a spend)
            view.elixir = 10.0
            view.update(b, 0.0, 40, 10.0)
            self.assertEqual(view.elixir, 10.0)
        finally:
            b.close()

    def test_short_runs_same_battle(self):
        """The recorded battle (train_selfplay --watch) runs the engine at most 4 ticks at a time
        and writes a frame after each piece (env.max_run, env.on_run): the battle plays out the
        same as in long runs, decision by decision (what each player is shown too), and the frames
        are never more than 4 ticks apart, each tick once. (Needs the engine's "# woke" and
        "nozones", tools/parity/host scen.c 2026-12-05: 160 random battles matched.)"""
        import json
        import tempfile
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        from rl.replay import BattleWriter
        runs, ticks = [], []
        for short in (False, True):
            env = TwoPlayerEnv(seed=5)
            with tempfile.TemporaryDirectory() as d:
                w = BattleWriter(Path(d))
                try:
                    if short:
                        env.max_run, env.on_run = 4, (lambda: w.frame(env))
                    obs, info = env.reset(seed=7)
                    w.start(env, {})
                    bots = (HeuristicAgent(seed=1), HeuristicAgent(seed=2))
                    trace = []
                    for _ in range(3000):
                        m = env.action_masks()
                        acts = [bots[t](obs[t], m[t], info[t]) for t in (0, 1)]
                        obs, rew, done, info = env.step(acts)
                        w.frame(env)
                        # (what each player is shown: its inputs and its mask, as well as the battle)
                        trace.append((env.battle.tick, acts, list(rew), [p.elixir for p in env.battle.players],
                                      sorted((u.id, u.name, u.x, u.y, u.hp) for u in env.battle.units),
                                      [{k: np.asarray(v).tobytes() for k, v in o.items()} for o in obs],
                                      [np.asarray(x).tobytes() for x in env.action_masks()]))
                        if done:
                            break
                    w.end_battle(env)
                    runs.append(trace)
                    frames = [json.loads(l) for l in next(Path(d).glob("battle_*.jsonl")).read_text().splitlines()[1:-1]]
                    ticks.append([f["tick"] for f in frames])
                finally:
                    env.close()
        self.assertTrue(runs[0][-1][0] > 2000)                    # a long battle, both ways
        self.assertEqual(runs[0], runs[1])
        long_t, short_t = ticks
        self.assertGreater(max(b - a for a, b in zip(long_t, long_t[1:])), 4)
        self.assertLessEqual(max(b - a for a, b in zip(short_t, short_t[1:])), 4)
        self.assertEqual(len(short_t), len(set(short_t)))
        self.assertTrue(set(long_t) <= set(short_t))             # the decision frames among them

    def test_teacher_rebuilds_a_moment_before_a_fall(self):
        """--teach-tile-fall: a teacher rebuilds one of its card plays' moment from the battle's seed,
        decks and plays before it (rl/teach.py rebuild_moment): the same tick, the same moves to pick
        from and what it saw, on a copy with the opponent's unlanded plays hidden. A moment the
        replay can't reach is skipped. fall_pick keeps to the 15 s before the fall, not its last 1 s."""
        import random
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        from rl.teach import FALL_BEFORE, FALL_LAND, fall_pick, pack_env, rebuild_moment, shared_objects, unpack_env
        env, env2 = TwoPlayerEnv(seed=2), None
        try:
            obs, info = env.reset(seed=21, decks=(HOG, HOG))
            b = env.battle
            bots, mine = (HeuristicAgent(seed=3), HeuristicAgent(seed=4)), []
            while b.tick < 1400 and not b.over:
                m = env.action_masks()
                acts = [bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)]
                if info[0]["acting"] and acts[0] >= PLAY_BASE:
                    mine.append((b.tick, obs[0], m[0], int(acts[0]), list(env.read_dir)))
                obs, _, _, info = env.step(acts)
            self.assertGreater(len(mine), 3)
            tick, ob, mask, act, way = mine[len(mine) // 2]
            replay = {"seed": 21, "decks": (HOG, HOG), "plays": [p for p in env.play_log if p[0] < tick], "until": tick,
                      "read_dir": way}
            shared = shared_objects()
            env2 = unpack_env(pack_env(env), shared)
            self.assertIsNone(rebuild_moment(env2, 0, replay, mask))
            self.assertEqual(env2.battle.tick, tick)
            self.assertIsNotNone(env2.battle.proc)                       # (the copy, attached)
            again = env2._obs(0)
            for k in ob:
                self.assertTrue(np.array_equal(np.asarray(again[k]), np.asarray(ob[k])), k)
            env2.close()
            # a moment the replay can't reach (a play it can't make): skipped
            env2 = unpack_env(pack_env(env), shared)
            bad = dict(replay, plays=[(p[0], p[1], "Golem", p[3], p[4]) for p in replay["plays"]])
            self.assertEqual(rebuild_moment(env2, 0, bad, mask), "replay differs")
        finally:
            env.close()
            if env2 is not None:
                env2.close()
        recent = [(t, None, None, PLAY_BASE) for t in (100, 500, 700, 960, 990)]
        rng = random.Random(0)
        got = {fall_pick(recent, 1000, rng)[0] for _ in range(50)}
        self.assertEqual((FALL_BEFORE, FALL_LAND, got), (300, 20, {700, 960}))   # (15 s before, not the last 1 s)
        self.assertIsNone(fall_pick(recent, 80, rng))

    def test_recorded_opening_played_again(self):
        """A battle's plays (tick, team, card, tile) sent again on their ticks from the same seed
        and decks give the same battle, tick for tick (TwoPlayerEnv.replay; train_selfplay
        --real-starts begins battles this way): units, towers and elixir at the take-over are the
        live battle's at that tick, both players decide there, and the play history is filled in.
        A play that can't be made ends the replay where it is."""
        import tempfile
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        from rl.replay import load_starts
        env = TwoPlayerEnv(seed=2)
        try:
            obs, info = env.reset(seed=21, decks=(HOG, HOG))
            b = env.battle
            bots, plays, marks = (HeuristicAgent(seed=3), HeuristicAgent(seed=4)), [], []
            state = lambda: (b.tick, [tw.hp for tw in b.towers], sorted((u.name, u.x, u.y, u.hp) for u in b.units),   # noqa: E731
                             [round(p.elixir, 3) for p in b.players], [list(p.hand) for p in b.players])
            while b.tick < 1500 and not b.over:
                m = env.action_masks()
                acts = [bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)]
                for t in (0, 1):
                    if info[t]["acting"] and acts[t] >= PLAY_BASE:
                        slot, cell = divmod(int(acts[t]) - PLAY_BASE, CELLS)
                        plays.append((b.tick, t, b.players[t].hand[slot], cell % W, cell // W))
                obs, _, _, info = env.step(acts)
                marks.append(state())
            self.assertGreater(len(plays), 8)
            # the battle keeps its own plays in this form (--loss-start-share begins from them again)
            self.assertEqual(env.play_log, plays)
            self.assertTrue(env.play_log_whole)
            seen = len(env.history.log)
            for want in (marks[len(marks) // 3], marks[-1]):
                obs, info = env.reset(seed=21, decks=(HOG, HOG), start={"plays": plays, "until": want[0]})
                b = env.battle
                self.assertTrue(env.start_matched)
                self.assertEqual(env.started_at, want[0])
                self.assertEqual(state(), want)
                self.assertTrue(info[0]["acting"] and info[1]["acting"])
            self.assertEqual(len(env.history.log), seen)                 # (the plays, as both saw them)
            # a card that isn't in the hand then: the replay stops there and the players take over
            bad = [plays[0], (plays[1][0], plays[1][1], "Golem", plays[1][3], plays[1][4])] + plays[2:]
            env.reset(seed=21, decks=(HOG, HOG), start={"plays": bad, "until": 1500})
            self.assertFalse(env.start_matched)
            self.assertEqual(env.started_at, plays[1][0])
            env.reset(seed=21, decks=(HOG, HOG))                         # (and a battle from the start says so)
            self.assertEqual(env.started_at, 0)
            with tempfile.TemporaryDirectory() as tmp:                   # the records' file
                import json
                from dataclasses import asdict
                f = Path(tmp) / "starts.jsonl"
                f.write_text(json.dumps({"seed": 21, "decks": [asdict(HOG), asdict(PUMP)], "plays": plays, "ticks": 1500}) + chr(10),
                             encoding="utf-8")
                got = load_starts(f)
                self.assertEqual(list(got), [("hog", "pump")])
                self.assertEqual(got[("hog", "pump")][0]["decks"][1], PUMP)
                self.assertEqual(got[("hog", "pump")][0]["plays"], plays)
        finally:
            env.close()

    def test_recorded_ability_pressed_again(self):
        """A record's ability presses (tick, team, "*", button, 0) are made again too (starts from human games): the same battle at
        the take-over, the press among them, and a press that can't be made ends the replay there."""
        from rl.agents import HeuristicAgent
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        queen = DeckEntry(["ArcherQueen", "Knight", "Archer", "Fireball", "Zap", "Cannon", "Skeletons", "Musketeer"], "archetype", "queen")
        env = TwoPlayerEnv(seed=2)
        state = lambda b: (b.tick, [tw.hp for tw in b.towers], sorted((u.name, u.x, u.y, u.hp) for u in b.units),   # noqa: E731
                           [round(p.elixir, 3) for p in b.players], [len(x) for x in b.abilities])
        try:
            obs, info = env.reset(seed=22, decks=(queen, queen))
            b, bots, plays = env.battle, (HeuristicAgent(seed=3), HeuristicAgent(seed=4)), []
            while b.tick < 4000 and not b.over and (sum(p[2] == "*" for p in plays) < 2 or b.tick < plays[-1][0] + 60):
                m, acts = env.action_masks(), [WAIT, WAIT]
                for t in (0, 1):
                    if not info[t]["acting"]:
                        continue
                    if m[t][ABILITY]:
                        acts[t] = ABILITY
                        plays.append((b.tick, t, "*", 0, 0))
                        continue
                    acts[t] = bots[t](obs[t], m[t], info[t])
                    if acts[t] >= PLAY_BASE:
                        slot, cell = divmod(int(acts[t]) - PLAY_BASE, CELLS)
                        plays.append((b.tick, t, b.players[t].hand[slot], env.enc.view_col(t, cell % W), cell // W))
                obs, _, _, info = env.step(acts)
            self.assertGreaterEqual(sum(p[2] == "*" for p in plays), 2)
            want = state(b)
            env.reset(seed=22, decks=(queen, queen), start={"plays": plays, "until": want[0]})
            self.assertTrue(env.start_matched)
            self.assertEqual(state(env.battle), want)
            env.reset(seed=22, decks=(queen, queen), start={"plays": [(200, 0, "*", 0, 0)] + plays, "until": want[0]})
            self.assertFalse(env.start_matched)
            self.assertEqual(env.started_at, 200)
        finally:
            env.close()

    def test_loss_restart_before_the_first_tower(self):
        """--loss-start-share: a whole battle kept as the worker keeps a loss (its seed, decks and
        env.play_log) begins again shortly before the loser's first tower fell: every play made,
        the take-over tick in the window, that tower still up, and from there the battle runs on."""
        sys.path.insert(0, str(ROOT / "examples"))
        import train_selfplay
        from rl.agents import HeuristicAgent
        from rl.env import TwoPlayerEnv
        env = TwoPlayerEnv(seed=5)
        try:
            for seed in (31, 32, 33, 34):
                obs, info = env.reset(seed=seed, decks=(HOG, PUMP))
                b = env.battle
                bots, fell = (HeuristicAgent(seed=seed), HeuristicAgent(seed=seed + 1)), [None, None]
                while not b.over and b.tick < 6000:
                    m = env.action_masks()
                    obs, _, _, info = env.step([bots[t](obs[t], m[t], info[t]) if info[t]["acting"] else WAIT for t in (0, 1)])
                    for t in (0, 1):                     # (fell[t]: when team t's first tower went down)
                        if fell[t] is None and b.crowns()[1 - t]:
                            fell[t] = b.tick
                loser = next((t for t in (0, 1) if fell[t] is not None and fell[t] > 600), None)
                if loser is not None:
                    break
            self.assertIsNotNone(loser)
            rec = {"seed": seed, "decks": (HOG, PUMP), "side": loser, "plays": list(env.play_log), "ticks": b.tick,
                   "fell": fell[loser]}
            lo, hi = train_selfplay.loss_start_window(rec, (200, 400))
            obs, info = env.reset(seed=rec["seed"], decks=rec["decks"], start={"plays": rec["plays"], "until": hi - 1})
            self.assertTrue(env.start_matched)
            self.assertTrue(lo <= env.started_at < hi)
            self.assertEqual(env.battle.crowns()[1 - loser], 0)              # (its tower still stands)
            self.assertFalse(env.battle.over)
            env.step([WAIT, WAIT])                                           # (and it goes on from there)
            self.assertGreater(env.battle.tick, env.started_at)
            # the worker's own start (_new_episode): a battle against that frozen AI begins from the
            # kept loss, the learner on the losing side; against another opponent, from the start
            import collections
            import random

            class Stage:
                def sample(self, rng, side, frozen=False):
                    return (PUMP, HOG)
            W = train_selfplay._W
            old = dict(W)
            try:
                W.clear()
                W.update(rng=random.Random(1), stage=Stage(), version=0,
                         loss={"share": 1.0, "back": (200, 400), "pool": collections.deque([dict(rec, opp="f.pt")])})
                s = {"env": env}
                train_selfplay._new_episode(s, [], {"f.pt": 1.0})
                self.assertTrue(s["loss_start"])
                self.assertEqual((s["opp_kind"], s["opp"], s["side"]), ("frozen", "f.pt", loser))
                self.assertEqual(env.decks, (HOG, PUMP))
                self.assertTrue(lo <= env.started_at < hi)
                self.assertEqual(s["ep_seed"], rec["seed"])
                train_selfplay._new_episode(s, [], {"self": 1.0})
                self.assertFalse(s["loss_start"])
                self.assertEqual((s["opp_kind"], env.started_at, env.decks), ("self", 0, (PUMP, HOG)))
                self.assertIsNone(s["rf_side"])
                # from a RoyaleFish record (--real-starts, against itself): RoyaleFish's side and how
                # it did in the record kept for the finished battle's numbers (rf_side_won/rec)
                W["real"] = ({(HOG.label, PUMP.label): [dict(rec, rf_side=1 - loser, rf_result=1.0)]}, 1.0)
                Stage.sample = lambda self, rng, side, frozen=False: (HOG, PUMP)
                train_selfplay._new_episode(s, [], {"self": 1.0})
                self.assertGreater(env.started_at, 0)
                self.assertFalse(s["loss_start"])
                self.assertEqual((s["rf_side"], s["rf_rec"]), (1 - loser, 1.0))
                self.assertEqual(s["opp_kind"], "self")
                # --real-start-rf: RoyaleFish plays on with its side (here a stand-in for its server
                # that always waits), the learner on the side the AI had, from shortly before that
                # side's first tower fell
                class Waits:
                    def send(self, req):
                        self.req = req

                    def recv(self):
                        return (0, 0)
                tables = {"vocab": ["<pad>", "<king>", "<princess>", "<unknown>"], "units": [], "kind": {}, "makers": {}}
                W["rf"] = {"conn": Waits(), "tables": tables, "stun": [], "back": (200, 400)}
                fell2 = [None, None]
                fell2[loser] = rec["fell"]
                W["real"] = ({(HOG.label, PUMP.label): [dict(rec, rf_side=1 - loser, rf_result=1.0, fell=fell2)]}, 1.0)
                train_selfplay._new_episode(s, [], {"self": 1.0})
                self.assertEqual((s["opp_kind"], s["side"], s["rf_play"]), ("royalefish", loser, True))
                self.assertTrue(lo <= env.started_at < hi)
                self.assertEqual(env.battle.crowns()[1 - loser], 0)
                rf_team = 1 - loser
                m = env.action_masks()[rf_team]
                a = s["opp"](s["obs"][rf_team], m, s["info"][rf_team])
                self.assertIsInstance(a, int)
                # its next battle from the start (another opponent): RoyaleFish off again
                del W["real"]
                train_selfplay._new_episode(s, [], {"self": 1.0})
                self.assertEqual((s["opp_kind"], s["rf_play"], env.started_at), ("self", False, 0))
                # a whole battle it lost to RoyaleFish begins again the same way (the loser's side,
                # shortly before its first tower fell, RoyaleFish playing on); none kept: a whole battle
                Stage.decks = [HOG, PUMP]
                import rl.royalefish as rfm
                plays, rfm.rf_plays = rfm.rf_plays, lambda label: True     # (these two stand-in decks count as its own)
                self.addCleanup(setattr, rfm, "rf_plays", plays)
                W["loss"]["rf_pool"] = collections.deque()
                train_selfplay._new_episode(s, [], {"royalefish": 1.0})
                self.assertEqual((s["opp_kind"], s["rf_play"], s["loss_start"], env.started_at), ("royalefish", True, False, 0))
                W["loss"]["rf_pool"].append(dict(rec, opp="royalefish"))
                train_selfplay._new_episode(s, [], {"royalefish": 1.0})
                self.assertEqual((s["opp_kind"], s["rf_play"], s["loss_start"], s["side"]), ("royalefish", True, True, loser))
                self.assertEqual((env.decks, s["ep_seed"]), ((HOG, PUMP), rec["seed"]))
                self.assertTrue(lo <= env.started_at < hi)
                train_selfplay._new_episode(s, [], {"f.pt": 1.0})          # (the frozen AI's losses: its own pool)
                self.assertEqual((s["opp_kind"], s["rf_play"], s["loss_start"]), ("frozen", False, True))
            finally:
                W.clear()
                W.update(old)
            # replayed in short runs ("chunk"), when each side's first tower fell is known to within
            # one: the loser's tower stands a run before that tick, and is down at it
            env.reset(seed=rec["seed"], decks=rec["decks"], start={"plays": rec["plays"], "until": rec["ticks"], "chunk": 10})
            f = env.replay_fell[loser]
            self.assertIsNotNone(f)
            env.reset(seed=rec["seed"], decks=rec["decks"], start={"plays": rec["plays"], "until": f - 10})
            self.assertEqual(env.battle.crowns()[1 - loser], 0)
            env.reset(seed=rec["seed"], decks=rec["decks"], start={"plays": rec["plays"], "until": f})
            self.assertGreater(env.battle.crowns()[1 - loser], 0)
        finally:
            env.close()

    def test_yardstick_takes_the_newest_snapshot_due(self):
        """rl.exam.yardstick (training's --rf-exam-every): one match a call, of the newest snapshot saved
        at a multiple of `every` updates since `first` that rf_exam.jsonl doesn't have; its result goes
        there, not to the stage's exam.jsonl."""
        import json
        import tempfile
        import threading

        import rl.exam as ex
        calls = []
        real = ex.exam

        def fake(player, opponent, decks, games, workers, **kw):
            calls.append((Path(player).name, opponent, decks, games, kw["balanced"]))
            kw["progress"](1)                           # (as the real one: after each battle)
            return {"player": player, "opponent": opponent, "decks": decks, "games": games, "score": 0.05}
        ex.exam = fake
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                for n in (21500, 21550, 21600, 21750, 21800):
                    (run / f"snap_{n:06d}.pt").write_bytes(b"")
                stop = threading.Event()
                go = lambda: ex.yardstick(run, [], stop, "royalefish:m.pt", "vs:A/B", 338, 2, 250, first=21550)  # noqa: E731
                self.assertTrue(go())                   # 21750: the newest one saved at a multiple of 250
                self.assertFalse(go())                  # (21500 is from before `first`)
                (run / "snap_022000.pt").write_bytes(b"")
                self.assertTrue(go())
                rows = [json.loads(ln) for ln in (run / "rf_exam.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([Path(r["player"]).name for r in rows], ["snap_021750.pt", "snap_022000.pt"])
                self.assertEqual(calls[0], ("snap_021750.pt", "royalefish:m.pt", "vs:A/B", 338, True))
                self.assertFalse((run / "exam.jsonl").exists())
                self.assertTrue(json.loads((run / "exam_now.json").read_text(encoding="utf-8"))["waiting"])
                (run / "snap_022250.pt").write_bytes(b"")
                stop.set()
                self.assertFalse(go())                  # (training is stopping: none started)
                # a match is played a few battles a call (the stage's exams go first in between): exam's
                # `limit` plays that many of the missing games and says None while more are left
                stop.clear()
                calls.clear()
                left = [3]

                def some(player, opponent, decks, games, workers, **kw):
                    calls.append(kw["limit"])
                    left[0] -= 1
                    return None if left[0] else {"player": player, "opponent": opponent, "games": games, "score": 0.1}
                ex.exam = some
                self.assertEqual([go(), go()], [True, True])
                self.assertEqual(len((run / "rf_exam.jsonl").read_text(encoding="utf-8").splitlines()), 2)
                self.assertTrue(go())                   # (the last part: now it is recorded)
                self.assertEqual(len((run / "rf_exam.jsonl").read_text(encoding="utf-8").splitlines()), 3)
                self.assertEqual(calls, [40, 40, 40])
                # a match already begun is finished before a newer snapshot's starts, and its battles are kept
                # (run5's extra exam: the next one due threw a half-done one away, 2026-12-26)
                who = []

                def begun(player, opponent, decks, games, workers, **kw):
                    who.append(Path(player).name)
                    f = kw["partial"]
                    f.parent.mkdir(exist_ok=True)
                    with f.open("a", encoding="utf-8") as h:
                        h.write("{}\n")
                    n = len(f.read_text(encoding="utf-8").splitlines())
                    return None if n < 3 else {"player": player, "opponent": opponent, "games": games, "score": 0.1}
                ex.exam = begun
                (run / "snap_022500.pt").write_bytes(b"")
                self.assertTrue(go())
                (run / "snap_022750.pt").write_bytes(b"")
                self.assertEqual([go() for _ in range(5)], [True] * 5)
                self.assertEqual(who, ["snap_022500.pt"] * 3 + ["snap_022750.pt"] * 3)
                self.assertFalse(go())
        finally:
            ex.exam = real

    def test_exam_against_royalefish(self):
        """An exam's opponent "royalefish:<model>" (the yardstick; skipped without its download): its
        own RoyaleFish server answers the exam workers, and the battles end with RoyaleFish playing."""
        import os

        from rl.exam import exam
        rf_dir = Path(os.environ.get("ROYALEFISH_DIR") or ROOT.parent / "RoyaleFish")
        model = rf_dir / "models" / "B-general-12m-424k.pt"
        if not model.exists():
            self.skipTest("no RoyaleFish download")
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:      # (in two parts: `limit`, then the rest from the partial file)
            part = Path(tmp) / "p.jsonl"
            args = ("heuristic", "royalefish:" + str(model), "vs:Hog 2.6 Cycle|X-Bow 3.0/Hog 2.6 Cycle")
            self.assertIsNone(exam(*args, games=2, workers=2, balanced=True, partial=part, limit=1))
            self.assertEqual(len(part.read_text(encoding="utf-8").splitlines()), 1)
            res = exam(*args, games=2, workers=2, balanced=True, partial=part, limit=1)
        self.assertEqual((res["games"], res["resumed"]), (2, 1))
        self.assertEqual(sorted(res["by_matchup"]), ["Hog 2.6 Cycle vs Hog 2.6 Cycle"])
        self.assertEqual(res["wins"] + res["losses"] + res["draws"], 2)

    def test_royalefish_server_rounds(self):
        """RFServer's rounds (skipped without the RoyaleFish download): legal moves - a forced row never
        waits, a card only from a playable slot, a tile only from that card's tiles, tile 0 otherwise -
        on the CPU, and on the GPU (when the tests can see one) from its checked half-precision copy:
        the audits' odds stay within HALF_TOL, and a failed audit turns half precision off for good,
        its answers still legal."""
        import os

        import numpy as np
        import torch

        from rl.royalefish import RFServer
        rf_dir = Path(os.environ.get("ROYALEFISH_DIR") or ROOT.parent / "RoyaleFish")
        model = rf_dir / "models" / "B-general-12m-424k.pt"
        if not model.exists():
            self.skipTest("no RoyaleFish download")
        rng = np.random.default_rng(5)

        def batch(n):
            E = np.zeros((n, 12, 20), np.float32)
            N = rng.integers(1, 13, n)
            E[..., 0], E[..., 1], E[..., 3:] = rng.integers(1, 100, (n, 12)), rng.integers(1, 238, (n, 12)), rng.random((n, 12, 17))
            G = rng.random((n, 25)).astype(np.float32)
            H = np.stack([rng.integers(1, 100, (n, 8)), np.zeros((n, 8), np.int64), rng.integers(1, 10, (n, 8)) * 100], -1)
            M = rng.random((n, 6, 7)).astype(np.float32)
            M[..., 0], M[..., 1], M[..., 6] = rng.integers(1, 100, (n, 6)), 0, 1
            A = rng.random((n, 4)) < 0.6
            A[:, 0] = True
            C = rng.random((n, 4, 576)) < 0.3
            X = rng.random(n) < 0.3
            return E, N, G, H, M, np.zeros(n, np.int64), A, C, X

        def legal(b, moves, cells):
            A, C, X = b[6], b[7], b[8]
            for k, (c, cell) in enumerate(zip(moves, cells)):
                self.assertTrue(0 <= c <= 4)
                if X[k]:
                    self.assertNotEqual(c, 0)
                if c:
                    self.assertTrue(A[k, c - 1] and C[k, c - 1, cell])
                else:
                    self.assertEqual(cell, 0)

        torch.manual_seed(0)
        cpu = RFServer(lambda: [], str(model), "cpu", half=True)
        self.assertFalse(cpu.half)                      # (half precision only on the GPU)
        with torch.inference_mode():
            for n in (1, 5):
                b = batch(n)
                legal(b, *cpu._round(*b))
        if not torch.cuda.is_available():
            return
        gpu = RFServer(lambda: [], str(model), "cuda", half=True)
        gpu.AUDIT_EVERY = 1
        with torch.inference_mode(), torch.cuda.stream(gpu.stream):
            for n in (1, 4, 16):
                b = batch(n)
                legal(b, *gpu._round(*b))
            self.assertTrue(gpu.half and len(gpu.audits) == 3, (gpu.half_off, gpu.audits))
            self.assertLess(max(gpu.audits), gpu.HALF_TOL)
            gpu.HALF_TOL = -1.0                         # (an audit that fails: full precision from here on)
            b = batch(6)
            legal(b, *gpu._round(*b))
            self.assertFalse(gpu.half)
            self.assertIn("audit", gpu.half_off)
            legal(b, *gpu._round(*b))
            self.assertEqual(len(gpu.audits), 4)

    def test_royalefish_plays_on_in_a_replayed_battle(self):
        """--real-start-rf with the real RoyaleFish (skipped without its download, ../RoyaleFish):
        its server answers a worker's RoyaleFish player over a pipe, and a battle begun part way
        through a recorded one plays on to its end with RoyaleFish deciding its side."""
        import json
        import multiprocessing as mp
        import os

        from rl.royalefish import Inputs, RFServer, RoyaleFishAgent, build_tables, rf_dir_of, stun_buffs
        rf_dir = Path(os.environ.get("ROYALEFISH_DIR") or ROOT.parent / "RoyaleFish")
        model = rf_dir / "models" / "B-general-12m-424k.pt"
        starts = rf_dir / "real_starts_all.jsonl"
        if not model.exists() or not starts.exists():
            self.skipTest("no RoyaleFish download")
        from rl.decks import DeckEntry
        from rl.env import TwoPlayerEnv
        rec = json.loads(starts.read_text(encoding="utf-8").splitlines()[0])
        decks = tuple(DeckEntry(**d) for d in rec["decks"])
        parent, child = mp.Pipe()
        server = RFServer(lambda: [parent], str(model), "cpu")
        server.start()
        env = TwoPlayerEnv(seed=3)
        try:
            rf = RoyaleFishAgent(child, Inputs(build_tables(rf_dir_of(model)), stun_buffs()))
            # (its server draws its moves from torch's own random numbers, which the tests before
            # this one have moved on: against a side that only waits it chooses a play about once
            # in 40 asks, so a whole battle of ~240 without one can come up - it did, after the GPU
            # tests, every time in that order. Seeded here, each part plays the same battle always)
            import torch
            torch.manual_seed(0)
            obs, info = env.reset(seed=rec["seed"], decks=decks,
                                  start={"plays": [tuple(p) for p in rec["plays"]], "until": 1200})
            self.assertTrue(env.start_matched)
            rf.reset(env.history)
            me, op = 1 - rec["rf_side"], rec["rf_side"]
            plays0 = len(env.battle.played[op])
            done, steps = False, 0
            while not done and steps < 20000:
                m = env.action_masks()
                acts = [WAIT, WAIT]
                if info[op]["acting"]:
                    acts[op] = rf(obs[op], m[op], info[op])
                obs, _, done, info = env.step(acts)
                steps += 1
            self.assertTrue(done)
            self.assertGreater(rf.stats["asked"], 0)
            self.assertGreater(len(env.battle.played[op]), plays0)        # (it played on after the take-over)
            self.assertEqual(rf.stats["off_tile"], 0)
            # with the whole handicap (--real-start-rf's rf_handicap 1) it waits out every play it chooses
            torch.manual_seed(0)
            obs, info = env.reset(seed=rec["seed"], decks=decks,
                                  start={"plays": [tuple(p) for p in rec["plays"]], "until": 1200})
            rf.reset(env.history, handicap=1.0)
            t0 = env.battle.tick
            for _ in range(3000):               # (until it has chosen a play: how soon is its own draw)
                m = env.action_masks()
                acts = [WAIT, WAIT]
                if info[op]["acting"]:
                    acts[op] = rf(obs[op], m[op], info[op])
                obs, _, done, info = env.step(acts)
                if done or rf.stats["held_back"]:
                    break
            self.assertGreater(rf.stats["held_back"], 0, (rf.stats, env.battle.tick - t0, done))
            # (each one holds it back 6 s x the handicap: no more than one per rf.hold ticks)
            self.assertEqual(rf.hold, 120)
            self.assertLessEqual(rf.stats["held_back"], (env.battle.tick - t0) // rf.hold + 1)
            self.assertEqual(rf.stats["plays"], 0)          # (a play the replay sent may still land after it)
        finally:
            server.stop()
            env.close()

    def test_engine_host_connection_same_as_a_process(self):
        """With "tcp" in rl/backend_local.json, battles play on a connection to the engine host:
        the same battles (two in a row, the second after a reset) as a battle process started for
        them, and a connection closed mid-battle reads as a crash."""
        import rl.engine as E
        from rl.cards import CardTable
        from rl.engine import EngineBattle
        from rl.env import Encoder
        if not E.backend_tcp():
            self.skipTest("no engine host configured (rl/backend_local.json \"tcp\")")
        zones = Encoder(CardTable()).corner_cards()
        decks = (HOG.cards, to_internal(CARDS, ARCHETYPES["Golem Beatdown"]))

        def play(cmd):
            seen, prev = [], None
            for seed in (3, 4):
                b = EngineBattle(*decks, seed=seed, reuse=prev, cmd=cmd, zones=zones)
                b._send(["elixir 1"])
                b.advance(100)
                self.assertFalse(b.over)
                self.assertEqual(sum(u.tower for u in b.units), 6)
                for step in range(60):
                    for t in (0, 1):
                        for s in range(4):
                            if b.slot_ready(t, s):
                                b.play(t, s, 3500 if step % 2 else 14500, 9000 if t == 0 else 23000)
                                break
                    b.advance(6)
                    seen.append((b.tick, sorted((u.name, u.x, u.y, u.hp) for u in b.units)))
                self.assertFalse(b.crashed)
                self.assertGreater(len({u.name for u in b.units if not u.tower}), 3)   # (plays went in)
                prev = b
            return seen, prev

        by_host, b = play(None)
        self.assertIsInstance(b.proc, E._SockProc)
        b.proc.kill()
        b.advance(6)
        self.assertTrue(b.over and b.crashed)
        b.close()
        by_process, b = play(E.backend_cmd())
        b.close()
        self.assertEqual(by_host, by_process)



class WinSplit(unittest.TestCase):
    def test_parts_add_up_to_the_win_push(self):
        """train_selfplay.win_split_parts: the waits / which card / which tile pieces' gradients add up
        to the win part's own (ppo_pg's mean), clipped rows included; play_rows and play_adv count right."""
        sys.path.insert(0, str(ROOT / "examples"))
        import torch
        import train_selfplay as t
        from rl.env import CELLS, N_ACTIONS, PLAY_BASE
        t.torch = torch
        g = torch.Generator().manual_seed(3)
        n = 40
        x = torch.randn(n, 6, generator=g)
        W = torch.randn(6, N_ACTIONS, generator=g).mul_(0.3).requires_grad_()
        act = torch.cat([torch.randint(0, PLAY_BASE, (n // 2,), generator=g),
                         PLAY_BASE + torch.randint(0, 4 * CELLS, (n - n // 2,), generator=g)])
        ad = torch.randn(n, generator=g)
        probs = torch.softmax(x @ W, -1)
        logp = torch.log(probs.gather(1, act[:, None])[:, 0])
        old = (logp + 0.3 * torch.randn(n, generator=g)).detach()      # (some rows past the clip)
        (gw,) = torch.autograd.grad(t.ppo_pg(logp, old, ad, 0.2).mean(), W, retain_graph=True)
        parts, info = t.win_split_parts(logp, old, ad, act, probs, 0.2, n)
        gs = sum(torch.autograd.grad(v, W, retain_graph=True)[0] for v in parts.values())
        self.assertTrue(torch.allclose(gs, gw, atol=1e-6), float((gs - gw).abs().max()))
        self.assertEqual(sorted(parts), ["card", "tile", "waits"])
        self.assertAlmostEqual(info["play_rows"], 0.5, places=3)
        play = act >= PLAY_BASE
        self.assertAlmostEqual(info["play_adv"], float(ad.abs()[play].sum() / ad.abs().sum()), places=3)


class SearchNoiseCheck(unittest.TestCase):
    """rl/search.py's noise check (z, user 2026-12-15), the battle copies stubbed: a random tile, or
    another kind of move, replaces the network's pick only when clearly better (more than z standard
    errors of the difference); z 0 keeps the old way (the best mean wins)."""

    def _tile(self, z, gap, dse):
        import numpy as np
        from rl.env import N_ACTIONS, PLAY_BASE
        from rl.search import SearchConfig, TileSearch
        mask = np.zeros(N_ACTIONS, bool)
        mask[PLAY_BASE:PLAY_BASE + 20] = True
        pick, top2, rnd = PLAY_BASE + 0, PLAY_BASE + 1, PLAY_BASE + 9

        class Stub(TileSearch):
            def _ask(self, obs_list, mask_list, hows, draws=None):
                return [pick, top2][:len(hows)], [0.0] * len(hows)

            def _outside(self, env, team, mask, slot, cands):
                return [(rnd, "random")]

            def _score(self, env, team, cands):
                sc = {pick: 0.10, top2: 0.12, rnd: 0.12 + gap}
                self.last_se = [0.05] * len(cands)
                self.last_dse = [[0.0 if i == k else dse for k in range(len(cands))] for i in range(len(cands))]
                return [sc[a] for a in cands]
        ts = Stub(None, "x", SearchConfig.parse(f"k2,p1,z{z}"))
        return ts.choose(None, 0, None, mask, pick), (pick, top2, rnd), ts.stats

    def test_random_tile_needs_to_be_clearly_better(self):
        a, (pick, top2, rnd), st = self._tile(1, 0.03, 0.1)       # 0.15 vs 0.10: 0.5 SE better only
        self.assertEqual(a, top2)                                   # (the best of the network's own top tiles)
        self.assertEqual(st["held"], 1)
        a, _, st = self._tile(1, 0.3, 0.1)                          # 0.42 vs 0.10: 3.2 SE better
        self.assertEqual(a, rnd)
        self.assertEqual(st["held"], 0)
        a, _, _ = self._tile(0, 0.03, 0.1)                          # z 0: the old way, best mean
        self.assertEqual(a, rnd)

    def test_other_kind_of_move_needs_to_be_clearly_better(self):
        import numpy as np
        from rl.env import N_ACTIONS, PLAY_BASE
        from rl.search import ChoiceSearch, SearchConfig
        mask = np.zeros(N_ACTIONS, bool)
        mask[0] = True                                  # a wait
        mask[PLAY_BASE:PLAY_BASE + 5] = True            # card 0's tiles
        wait, play = 0, PLAY_BASE + 2

        def run(z, gap, dse):
            class Stub(ChoiceSearch):
                def _ask(self, obs_list, mask_list, hows, draws=None):
                    return [lo for (_, lo, hi) in hows], [0.0] * len(hows)

                def _score(self, env, team, cands):
                    self.last_se = [0.05] * len(cands)
                    self.last_dse = [[0.0 if i == k else dse for k in range(len(cands))] for i in range(len(cands))]
                    return [0.0 if a == wait else gap for a in cands]
            cs = Stub(None, "x", SearchConfig.parse(f"c4,z{z}"))
            return cs.choose(None, 0, None, mask, wait), cs.stats
        a, st = run(1, 0.05, 0.1)
        self.assertEqual((a, st["held"]), (wait, 1))    # playing looked 0.5 SE better: still waits
        a, st = run(1, 0.25, 0.1)
        self.assertEqual((a, st["held"]), (PLAY_BASE, 0))   # 2.5 SE better: plays (the card's top tile)
        a, _ = run(0, 0.05, 0.1)
        self.assertEqual(a, PLAY_BASE)

    def test_exam_spec_parts(self):
        from rl.exam import policy_spec, search_parts
        self.assertEqual(search_parts("s.pt@split0.1+choice:c4,h300,z1+search:k8,r2,z1"),
                         ("s.pt@split0.1", {"choice": "c4,h300,z1", "search": "k8,r2,z1"}))
        self.assertEqual(policy_spec("s.pt+search:k8")[0], "s.pt")
        with self.assertRaises(ValueError):
            search_parts("s.pt+serch:k8")



class SearchAhead(unittest.TestCase):
    """rl/ahead.py: when the next card becomes affordable, foreseen from the bar, the refill and the
    player's own Elixir Collectors (user 2026-12-15)."""

    @staticmethod
    def _battle(tick=100, elixir=3.0, spend=None, cost=(4, 5, 2, 3), units=()):
        from types import SimpleNamespace as NS
        pl = NS(elixir=elixir, spend=spend if spend is not None else int(elixir), cost=list(cost))
        return NS(tick=tick, players=[pl, NS(elixir=5.0, spend=5, cost=[1, 1, 1, 1])], units=list(units))

    def test_refill_only(self):
        from rl.ahead import afford_tick
        b = self._battle()
        self.assertEqual(afford_tick(b, 0, 3), 100)            # (affordable now)
        self.assertEqual(afford_tick(b, 0, 4), 157)            # (1 elixir at single rate: 56.2 ticks)

    def test_collector_drop_comes_first(self):
        from types import SimpleNamespace as NS
        from rl.ahead import afford_tick
        b = self._battle(units=[NS(team=0, name="ElixirCollector", spawn=1000)])
        self.assertEqual(afford_tick(b, 0, 4), 120)            # (its drop in 1000 ms = 20 ticks)
        b = self._battle(units=[NS(team=1, name="ElixirCollector", spawn=1000)])
        self.assertEqual(afford_tick(b, 0, 4), 157)            # (the opponent's Collector feeds the opponent)

    def test_plays_on_their_way_hold_elixir(self):
        from rl.ahead import free_now, next_moment
        b = self._battle(elixir=5.0, spend=3)
        self.assertAlmostEqual(free_now(b, 0), 3.0)
        self.assertEqual(next_moment(b, 0), 157)               # (the 4-cost card, the soonest not yet playable)

    def test_spec_takes_ahead(self):
        from rl.exam import search_parts
        self.assertEqual(search_parts("a.pt@split0.1+choice:c4+search:k8+ahead:L55")[1],
                         {"choice": "c4", "search": "k8", "ahead": "L55"})

    def test_audit_second_look(self):
        """+audit: a flagged mistake is looked at again on just the two moves (12-15: picking the
        best of many noisy candidates flagged 30% of a won game's decisions)."""
        from rl.exam import _verdict, search_parts
        self.assertEqual(search_parts("a.pt@split0.1+choice:c4+search:k8+audit:c8")[1]["audit"], "c8")

        class S:
            class cfg:
                copies = 4
            def __init__(self, z):
                self.rows = [{"cands": [7, 9], "scores": [0.1, 0.5], "dse": [[0, 0.4 / z], [0.4 / z, 0]]}]
                self.calls = []
                self.last_dse = [[0, 0.1], [0.1, 0]]
            def _score(self, env, team, cands):
                self.calls.append((list(cands), self.cfg.copies))
                return [0.2, 0.1]
        s = S(3.0)
        v = _verdict(s, 7, None, 0, 8)
        self.assertEqual(s.calls, [([9, 7], 8)])        # (best first, the network's second, 8 copies)
        self.assertEqual(S.cfg.copies, 4)                # (put back)
        self.assertEqual(v[:3], [9, 0.4, 3.0])
        self.assertEqual(v[3:], [0.1, 1.0])              # (didn't hold up: 1 standard error)
        s = S(1.0)
        self.assertEqual(len(_verdict(s, 7, None, 0, 8)), 3)   # (not flagged: no second look)
        self.assertEqual(s.calls, [])


class SearchTogether(unittest.TestCase):
    """rl/search.choose_together: both searches' candidates in one batch of copies (user 2026-12-15),
    picked by the same rules as running them in turn."""

    def _fakes(self, scores):
        import random
        import numpy as np
        from rl.env import N_ACTIONS, PLAY_BASE, CELLS
        from rl.search import SearchConfig
        mask = np.zeros(N_ACTIONS, bool)
        mask[2] = True                                  # (a wait)
        mask[PLAY_BASE + 5] = mask[PLAY_BASE + 6] = mask[PLAY_BASE + 7] = True       # card 0: 3 tiles
        mask[PLAY_BASE + CELLS + 5] = True              # card 1: 1 tile
        test = self

        class F:
            def __init__(self, cfg):
                self.cfg = SearchConfig.parse(cfg)
                self.rng = random.Random(1)
                self.stats = {"plays": 0, "searched": 0, "moved": 0, "held": 0, "seconds": 0.0}
                self.batches, self.extra = [], []
                self.last_se = None

            def _ask(self, obs, masks, hows, draws=None):
                out = []
                for h in hows:
                    if h[0] == "top":                   # (the network's own move of each kind)
                        out.append({0: 2}.get(h[1], h[1] + 5))
                    else:                               # (card 0's ranked tiles)
                        out.append(PLAY_BASE + 5 + min(h[2], 2))
                return out, None

            def _outside(self, env, team, mask, slot, cands):
                return []

            def _score(self, env, team, cands, horizons=None):
                self.batches.append((list(cands), horizons))
                sc = [scores.get(a, 0.0) for a in cands]
                self.last_dse = [[0.01] * len(cands) for _ in cands]
                return sc

            def choose(self, env, team, obs, mask, a):
                self.extra.append(a)
                return a
        return mask, F("c4,h300,z1"), F("k3,c4,h180,z1")

    def test_batch_looks_ahead_by_its_own_time(self):
        """One batch with look-ahead (rl/exam.py "+together:" + "a1"): the copies start where the battle will be
        when the batch is done - its own measured time ("bN": search.batch_think) when given, else the longer of
        the two searches; a pick of another card adds its own tile search's time (12-16: aimed short before)."""
        from rl.env import PLAY_BASE, CELLS
        from rl.search import choose_together
        net, other = PLAY_BASE + 5, PLAY_BASE + CELLS + 5
        for batch, lead in ((25, 25), (0, 20)):
            mask, ch, se = self._fakes({net: 0.9})
            ch.think, se.think, se.batch_think = 10, 20, batch
            seen = []

            def score(env, team, cands, horizons=None, leads=None, se=se):
                seen.append(list(leads))
                se.last_dse = [[0.01] * len(cands) for _ in cands]
                return [0.9 if a == net else 0.0 for a in cands]
            se._score = score
            choose_together(ch, se, None, 0, None, mask, net)
            ccands = [2, net, other]                 # (the move-choice candidates come first: see test_one_batch_same_card)
            self.assertEqual(seen[0][:3], [lead + (20 if a == other else 0) for a in ccands])
            self.assertTrue(all(x == lead for x in seen[0][3:]))
        mask, ch, se = self._fakes({2: 0.9})            # (a wait: no tile search in the batch - no batch time)
        ch.think, se.think, se.batch_think = 10, 20, 25
        seen = []

        def score2(env, team, cands, horizons=None, leads=None, se=se):
            seen.append(list(leads))
            se.last_dse = [[0.01] * len(cands) for _ in cands]
            return [0.9 if a == 2 else 0.0 for a in cands]
        se._score = score2
        choose_together(ch, se, None, 0, None, mask, 2)
        self.assertEqual(se.batch_parts, (True, False))
        self.assertEqual(seen[0], [10, 10 + 20, 10 + 20])   # (wait vs play's own time; either card adds its tile search)

    def test_one_batch_same_card(self):
        from rl.env import PLAY_BASE, CELLS
        from rl.search import choose_together
        net = PLAY_BASE + 5
        mask, ch, se = self._fakes({PLAY_BASE + 7: 0.9, net: 0.5, 2: 0.1, PLAY_BASE + CELLS + 5: 0.2})
        a = choose_together(ch, se, None, 0, None, mask, net)
        self.assertEqual(len(se.batches), 1)            # (one batch for both)
        cands, hz = se.batches[0]
        self.assertEqual(cands, [2, net, PLAY_BASE + CELLS + 5, net, PLAY_BASE + 6, PLAY_BASE + 7])
        self.assertEqual(hz, [300, 300, 300, 180, 180, 180])
        self.assertEqual(a, PLAY_BASE + 7)              # (kept its card, then its best tile)
        self.assertEqual(se.extra, [])

    def test_other_card_gets_its_own_tile_search(self):
        from rl.env import PLAY_BASE, CELLS
        from rl.search import choose_together
        net, other = PLAY_BASE + 5, PLAY_BASE + CELLS + 5
        mask, ch, se = self._fakes({other: 0.9, net: 0.2, PLAY_BASE + 7: 0.95})
        a = choose_together(ch, se, None, 0, None, mask, net)
        self.assertEqual(a, other)
        self.assertEqual(se.extra, [other])             # (its tiles weren't in the batch)
        self.assertEqual(se.stats["extra"], 1)

    def test_wait_needs_no_tiles(self):
        from rl.env import PLAY_BASE
        from rl.search import choose_together
        net = PLAY_BASE + 5
        mask, ch, se = self._fakes({2: 0.9, net: 0.1})
        self.assertEqual(choose_together(ch, se, None, 0, None, mask, net), 2)
        self.assertEqual(se.extra, [])


if __name__ == "__main__":
    unittest.main()
