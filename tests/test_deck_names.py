"""The names and types real players' decks get from their cards (rl/deck_names.py)."""
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from rl import deck_names as N  # noqa: E402
from rl.cards import CardTable  # noqa: E402


class DeckNames(unittest.TestCase):
    def test_rules_name_real_cards(self):
        """Every card the rules and lists mention exists (a mistyped one would quietly never match)."""
        real = set(CardTable().playable_cards())
        said = N.BAIT | N.BRIDGE | N.SPLASH | N.PLAIN | set(N.LOUD) | {c for _, need, *_ in N.RULES for c in need}
        self.assertEqual(said - real, set())

    def test_every_human_deck(self):
        """Every deck gets a name, and a battle never shows another deck's name while its cards are still coming."""
        shown, own, _, _, h = N._data()
        find, rng, soon = N.HumanDecks().find, random.Random(0), 0
        for _, at, marks, *_ in h["decks"]:
            cards = [h["cards"][i] for i in at]
            forms = {c: m for c, m in zip(cards, marks) if m != "-"}
            name = N.name_deck(cards)
            self.assertTrue(name and name == name.strip(), cards)
            rng.shuffle(cards)
            early = find(cards[:5] + ["-"], forms)
            self.assertIn(early, (None, name))
            soon += early == name
            self.assertEqual(find(cards, forms), name)
        self.assertGreater(soon / len(h["decks"]), 0.5)          # (most are known from the first cards shown)

    def test_our_lists_keep_their_names(self):
        _, own, *_ = N._data()
        for cards, name in own.items():
            self.assertEqual(N.name_deck(cards), name)

    def test_types_are_what_people_play(self):
        """The types shown (tools/deck_types.py) come from the human decks: every kind of deck is in one type, every type is played (at
        least 0.8% of their games), and few decks fit none (2026-12-27: "Rune Giant" was left from our own decks, 3 of 5,740 decks)."""
        import deck_types as T
        rules = {name for name, *_ in N.RULES} | {"Hog Cycle", "Other"}
        self.assertEqual(sorted(r for rs in T.TYPES.values() for r in rs), sorted(rules))         # (each once, none unknown)
        self.assertLessEqual(set(T.SAME), set(T.TYPES))
        games = dict.fromkeys(T.TYPES, 0)
        for n, at, *_ in (h := N._data()[4])["decks"]:
            games[T.TYPE_OF[N.deck_rule([h["cards"][i] for i in at])]] += n
        other, total = games.pop("Other"), sum(games.values())
        self.assertEqual({t: round(n / total, 4) for t, n in games.items() if n / total < 0.008}, {})
        self.assertLess(other / total, 0.02)

    def test_count_rules(self):
        """Counted over human decks only: a win 1, a draw a half."""
        e = lambda deck, cards, won, draw=False: {"deck": deck, "cards": {c: 0 for c in cards}, "won": won, "draw": draw}  # noqa: E731
        a, b = ["Golem", "DarkWitch"], ["HogRider", "Earthquake"]
        got = N.count_rules([e("Human decks", a, True), e("Human decks", a, False), e("Human decks", a, False, True),
                             e("Human decks", b, True), e("Hog EQ", b, True), {"deck": "", "won": False, "draw": False}])
        self.assertEqual(got, {"Golem": [1.5, 3], "Hog EQ": [1.0, 1]})

    def test_exam_types(self):
        """An exam counted by kind is put together into types; next to an older one only the types with the same decks are compared."""
        import deck_types as T
        old = {"by_kind": {"Hog Control": [5.0, 10], "Miner": [5.0, 10]}}
        new = {"by_rule": {"Hog EQ": [1.0, 2], "Hog": [3.0, 4], "Hog Exenado": [0.0, 2], "Miner": [3.0, 3], "Miner WB": [1.0, 2]}}
        self.assertEqual(T.by_type(new), {"Hog EQ": [1.0, 2], "Hog Control": [3.0, 6], "Miner": [4.0, 5]})
        self.assertEqual(T.by_type(old), old["by_kind"])
        self.assertEqual([T.change(new, old, t) for t in ("Hog EQ", "Hog Control")], [None, None])
        self.assertAlmostEqual(T.change(new, old, "Miner"), 30)
        self.assertAlmostEqual(T.change(new, new, "Hog Control"), 0)

    def test_the_recorder_names_a_battle(self):
        import viewer
        _, _, _, _, h = N._data()
        _, at, marks, *_ = h["decks"][2]
        cards = [h["cards"][i] for i in at]
        rec = viewer.Recorder()
        rec.start(0, {"decks": ["Human decks", "Hog EQ"], "forms": [{c: m for c, m in zip(cards, marks) if m != "-"}, {}]})
        for hand in (cards[:4], cards[4:]):
            rec.add(0, {"players": [{"hand": hand, "next": "-"}, {"hand": cards[:4], "next": None}]})
        self.assertEqual(rec.index()["games"][0]["shown"], [N.name_deck(cards), None])


if __name__ == "__main__":
    unittest.main()
