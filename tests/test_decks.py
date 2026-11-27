"""Deck pools and the API crawler (offline: the API is faked)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import fetch_decks  # noqa: E402
from rl.decks import ARCHETYPES, DeckError, DeckPool, random_deck, to_internal, validate  # noqa: E402
from rl.cards import CardTable  # noqa: E402

DATA = CardTable()
HOG = ["Hog Rider", "Musketeer", "Ice Golem", "Ice Spirit", "Skeletons", "Cannon", "Fireball", "The Log"]
BAIT = ["Goblin Barrel", "Princess", "Goblin Gang", "Knight", "Inferno Tower", "Rocket", "The Log", "Ice Spirit"]


def battle(me_cards, me_trophies, opp_cards, opp_trophies, opp_tag="#OPP", kind="PvP", crowns=(1, 0)):
    side = lambda cards, tr, tag, cr: {"tag": tag, "name": "x", "startingTrophies": tr, "crowns": cr,
                                       "cards": [{"name": c} for c in cards]}
    return {"type": kind, "team": [side(me_cards, me_trophies, "#ME", crowns[0])],
            "opponent": [side(opp_cards, opp_trophies, opp_tag, crowns[1])]}


class FakeApi:
    def __init__(self):
        self.calls = []

    def get(self, path, **params):
        self.calls.append(path)
        if path.startswith("/clans/"):
            return {"items": [{"tag": "#LOW", "trophies": 1000}, {"tag": "#MID", "trophies": 5000}]}
        if path == "/clans":
            return {"items": [{"tag": "#CLAN"}]}
        if path.endswith("/battlelog"):
            if "LOW" in path:
                return [battle(HOG, 1000, BAIT, 1100, "#OPPLOW")]
            if "MID" in path:
                return [battle(BAIT, 5000, HOG, 5050, "#OPPMID"), battle(HOG, 5000, BAIT, 5000, kind="2v2")]
            return []
        if "rankings" in path or "pathoflegend" in path:
            return {"items": [{"tag": "#TOP"}]}
        return None


class Decks(unittest.TestCase):
    def test_all_archetypes_are_legal(self):
        for label, names in ARCHETYPES.items():
            with self.subTest(deck=label):
                validate(DATA, to_internal(DATA, names))

    def test_display_names_map_to_internal(self):
        self.assertEqual(to_internal(DATA, ["The Log", "Ice Golem", "Void", "Bandit"]),
                         ["Log", "IceGolemite", "DarkMagic", "Assassin"])
        with self.assertRaises(DeckError):
            to_internal(DATA, ["Not A Card"])

    def test_random_decks_are_legal(self):
        r = random.Random(1)
        for _ in range(50):
            validate(DATA, random_deck(DATA, r))

    def test_pool_mixes_sources(self):
        pool = DeckPool.default(DATA, mix={"archetype": 1, "random": 1}, decks_dir=Path(tempfile.mkdtemp()))
        r = random.Random(0)
        sources = {pool.sample(r).source for _ in range(200)}
        self.assertEqual(sources, {"archetype", "random"})


class Crawler(unittest.TestCase):
    def test_battle_parsing_skips_2v2_and_reports_both_sides(self):
        sides = list(fetch_decks.decks_from_battle(battle(HOG, 1000, BAIT, 1100)))
        self.assertEqual(len(sides), 2)
        self.assertTrue(sides[0][3])          # first side won 1-0
        self.assertEqual(list(fetch_decks.decks_from_battle(battle(HOG, 1, BAIT, 1, kind="2v2"))), [])

    def test_regular_crawl_buckets_by_trophies_and_saves_no_tags(self):
        api = FakeApi()
        col, per = fetch_decks.crawl_regular(api, per_bucket=5, seeds=[], max_requests=20, log=lambda *_: None)
        self.assertGreater(per[fetch_decks.bucket_of(1000)], 0)     # low trophies covered
        self.assertGreater(per[fetch_decks.bucket_of(5000)], 0)     # mid trophies covered
        out = Path(tempfile.mkdtemp()) / "regular.json"
        col.dump(out, {"source": "test"})
        text = out.read_text(encoding="utf-8")
        self.assertNotIn("#", text)                                  # no player tags written
        pool = DeckPool(DATA)
        pool.load(out, "regular")
        self.assertTrue(pool.entries["regular"])                     # loads back into a pool


if __name__ == "__main__":
    unittest.main()
