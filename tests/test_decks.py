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


    def test_deck_families(self):
        """The deck families (rl.decks.FAMILIES): every list is a legal deck (two champions at most), no
        two lists are the same, each of the 20 archetypes is the main (first) list of the family
        with its name, and between them the lists hold every card in the game - the 8 champions
        too (stage 8), none of them in a family's main list, each in one to four lists. A saved AI is
        known to have trained on the families by its file's name (knows_families)."""
        from rl.decks import CHAMPIONS, FAMILIES, FAMILY_OF, LISTS, knows_families
        self.assertEqual(len(FAMILIES), 27)
        self.assertEqual(sum(len(ls) for ls in FAMILIES.values()), len(LISTS))      # (no list name twice)
        display = {c["display_name"]: c for c in DATA.cards.values()}
        for label, names in ARCHETYPES.items():
            self.assertEqual(next(iter(FAMILIES[label].items())), (label, names))
        seen = {}
        for family, lists in FAMILIES.items():
            self.assertGreaterEqual(len(lists), 2, family)
            for label, names in lists.items():
                self.assertEqual(FAMILY_OF[label], family)
                validate(DATA, to_internal(DATA, names))
                self.assertTrue(all(n in display for n in names), label)             # (written in display names)
                self.assertLessEqual(len([n for n in names if display[n]["Rarity"] == "Champion"]), 1, label)
                self.assertNotIn(frozenset(names), seen, label)
                seen[frozenset(names)] = label
            main = next(iter(lists.values()))
            self.assertFalse([n for n in main if display[n]["Rarity"] == "Champion"], family)
        self.assertEqual(set(display) - {n for names in LISTS.values() for n in names}, set())
        self.assertEqual(set(CHAMPIONS), {n for n, c in display.items() if c["Rarity"] == "Champion"})
        held = [n for n, names in LISTS.items() if set(names) & set(CHAMPIONS)]
        self.assertEqual(len(held), 19)
        for champion in CHAMPIONS:
            self.assertIn(sum(1 for n in held if champion in LISTS[n]), (1, 2, 3, 4), champion)
        for name, knows in (("runs/snapshots/run3_stage7_passed_snap025450.pt", True), ("snap_021550.pt", True),
                            ("runs/snapshots/run3_stage6_passed_snap021500.pt", False), ("snap_021500.pt", False),
                            ("C:\\runs\\run3\\snap_025650.pt", True), ("heuristic", False),
                            ("runs/snapshots/run2_failed_final_update1269.pt", False), ("runs/run3/snap_000100.pt", False),
                            ("runs/snapshots/stage4_best_snap_011550.pt", False), ("runs/run5/snap_000100.pt", True),
                            ("C:\\runs\\run5\\snap_021000.pt", True), ("runs/snapshots/run5_stage1_passed_snap000200.pt", True),
                            ("runs/snapshots/run5_start_human_taught.pt", True), ("experiments/run5_teach/half_buttons.pt", True)):
            self.assertIs(knows_families(name), knows, name)

    def test_family_stage_draws(self):
        """A "families" deck stage: a deck is labelled with its family and named after its list; each
        side draws a family, then one of its lists; an opponent from before these lists (frozen)
        gets the main list of one of the 20 archetypes; with pairing shares for those 20 only, an
        opponent that plays any list still meets the other families."""
        from rl.decks import FAMILIES, LISTS, DeckStage
        st = DeckStage.parse("families", DATA)
        self.assertEqual((len(st.decks), len(st.mains), sum(len(ls) for ls in st.lists.values())), (27, 20, len(LISTS)))
        self.assertEqual([(d.label, d.name) for d in st.decks], [(f, f) for f in FAMILIES])
        for f, ls in st.lists.items():
            self.assertEqual([(d.label, d.name) for d in ls], [(f, n) for n in FAMILIES[f]])
        rng, seen, faced = random.Random(3), set(), set()
        for i in range(6000):
            side = i % 2
            d = st.sample(rng, side)
            for x in d:
                self.assertIn(x.name, FAMILIES[x.label])
                seen.add(x.name)
            f = st.sample(rng, side, frozen=True)
            self.assertIn(f[1 - side].label, ARCHETYPES)
            self.assertEqual(f[1 - side].name, f[1 - side].label)          # (its main list)
            faced.add(f[1 - side].label)
            seen.add(f[side].name)
        self.assertEqual(seen, set(LISTS))                                 # every list comes up
        self.assertEqual(faced, set(ARCHETYPES))
        # pairing shares (training): the learner's deck from the drawn pairing; a frozen opponent
        # given a family it never played gets one of that deck's pairings it did play
        by = {d.label: d for d in st.decks}
        st.pair_weights = [(by["Bush Bait"], by["Giant Graveyard"], 1.0), (by["Bush Bait"], by["Golem Beatdown"], 0.0),
                           (by["Bush Bait"], by["LavaLoon"], 0.5)]
        for i in range(200):
            d = st.sample(rng, 1, frozen=True)
            self.assertEqual((d[1].label, d[0].name), ("Bush Bait", "LavaLoon"))
            self.assertIn(st.sample(rng, 0)[1].label, ("Giant Graveyard", "LavaLoon"))
        # shares for the 20 archetypes only (the stage's frozen AI plays those): the 7 other families
        # at their even share against an opponent that plays any list
        st.pair_weights = [(x, y, 1.0) for x in st.decks for y in st.mains]
        new = [st.sample(rng, 0)[1].label not in ARCHETYPES for _ in range(4000)]
        self.assertAlmostEqual(sum(new) / len(new), 7 / 27, delta=0.03)
        self.assertFalse(any(st.sample(rng, 0, frozen=True)[1].label not in ARCHETYPES for _ in range(500)))
        two = DeckStage.parse("families:Bush Bait|Hog 2.6 Cycle", DATA)
        self.assertEqual(([d.label for d in two.decks], [d.label for d in two.mains]), (["Bush Bait", "Hog 2.6 Cycle"], ["Hog 2.6 Cycle"]))
        with self.assertRaises(DeckError):
            DeckStage.parse("families:Hog 2.6 Cycle|Bush Hyperbait", DATA)       # (a list's name, not a family's)

    def test_display_names_map_to_internal(self):
        self.assertEqual(to_internal(DATA, ["The Log", "Ice Golem", "Void", "Bandit"]),
                         ["Log", "IceGolemite", "DarkMagic", "Assassin"])
        with self.assertRaises(DeckError):
            to_internal(DATA, ["Not A Card"])

    def test_two_champions_allowed_three_not(self):
        """The game's 3 special slots (2 evolutions + 1 hero/champion, or 2 heroes/champions + 1 evolution)
        allow two champions in a deck, never three (2026-12-18: the check still said one, the old rule)."""
        two = to_internal(DATA, ["Archer Queen", "Golden Knight", "Hog Rider", "The Log", "Fireball",
                                 "Ice Spirit", "Skeletons", "Cannon"])
        self.assertEqual(validate(DATA, two), two)
        three = two[:7] + to_internal(DATA, ["Monk"])
        with self.assertRaises(DeckError):
            validate(DATA, three)
        r = random.Random(3)
        self.assertTrue(any(sum(DATA.card(c)["Rarity"] == "Champion" for c in random_deck(DATA, r)) == 2
                            for _ in range(2000)))        # (random decks can hold two as well)

    def test_official_list_forms(self):
        """The lists' special forms (rl.decks.LIST_FORMS, user 2026-12-18: every list fills its 3 special
        slots with real picks, tower troop on top): each names a real list, its marks are legal (the 3
        special slots, evolutions with an evolved form, cards of the list), each fills at least 2 slots,
        the tower troop is known, and the game's own Classic Deck evolutions are inside the picks (two
        lists, where the ladder's most played version drops the Classic's evolution, excepted)."""
        import csv
        from rl.decks import LIST_FORMS, LISTS, special_slots_ok, tower_row
        for label, f in LIST_FORMS.items():
            deck = to_internal(DATA, LISTS[label])
            evo, hero = to_internal(DATA, f.get("evo", [])), to_internal(DATA, f.get("hero", []))
            self.assertTrue(special_slots_ok(DATA, deck, evo, hero), label)
            champs = sum(DATA.card(c).get("Rarity") == "Champion" for c in deck)
            self.assertGreaterEqual(len(evo) + len(hero) + champs, 2, label)
            tower_row(f.get("tower", ""))
        self.assertGreater(len(LIST_FORMS), 100)
        path = ROOT / "decoded" / "csv_logic" / "predefined_decks.csv"
        if not path.exists():
            return
        rows = list(csv.reader(open(path, encoding="utf-8")))
        ix = {k: i for i, k in enumerate(rows[0])}
        game, cur = {}, None
        for r in rows[2:]:
            if r and r[0]:
                cur = r[0]; game[cur] = []
            if r and cur and r[ix["Spells"]]:
                game[cur].append((r[ix["Spells"]], r[ix["CardForm"]]))
        want = {}
        for d in game.values():
            if len(d) == 8 and any(f for _, f in d):
                for label, names in LISTS.items():
                    if set(to_internal(DATA, names)) == {c for c, _ in d}:
                        want[label] = {c for c, f in d if f == "EvoForm"}
        self.assertEqual(len(want), 9)
        for label, evo in want.items():
            if label in ("Hog 2.6 Cycle", "Royal Hogs EQ"):
                continue
            self.assertLessEqual(evo, set(to_internal(DATA, LIST_FORMS[label]["evo"])), label)

    def test_special_slots(self):
        from rl.decks import special_slots_ok
        deck = to_internal(DATA, ["Archer Queen", "Golden Knight", "Hog Rider", "The Log", "Fireball",
                                  "Ice Spirit", "Skeletons", "Cannon"])
        ice, sk, can = to_internal(DATA, ["Ice Spirit", "Skeletons", "Cannon"])
        self.assertTrue(special_slots_ok(DATA, deck, [ice], []))          # 2 champions + 1 evo
        self.assertFalse(special_slots_ok(DATA, deck, [ice, sk], []))     # 2 champions + 2 evos
        plain = to_internal(DATA, ["Knight", "Hog Rider", "The Log", "Fireball", "Ice Spirit", "Skeletons",
                                   "Cannon", "Musketeer"])
        self.assertTrue(special_slots_ok(DATA, plain, [ice, sk], ["Knight"]))
        self.assertFalse(special_slots_ok(DATA, plain, [ice, sk, can], []))     # 3 evos
        self.assertFalse(special_slots_ok(DATA, plain, [ice, ice], []))         # (a card twice)

    def test_mirror_evo_cycle_is_two(self):
        """Mirror's evolution comes every 3rd Mirror (2 plays between), as the real engine plays it
        (2026-12-18, watch/mirror_evo_check2.py: copies of a plain Knight came out evolved on Mirror
        3 and 6). The game's table says 1 (spells_evolved DarkElixirCost) - rl/cards.json keeps 2."""
        self.assertEqual(DATA.evo_cycles("Mirror"), 2)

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
