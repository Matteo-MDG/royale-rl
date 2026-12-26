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

    def test_types_follow_our_families(self):
        """The rule for human decks, tried on our own lists, whose family is known: every rule has a type, and
        every list lands in its own family."""
        from rl import decks as D
        self.assertEqual({name for name, *_ in N.RULES} | {""}, set(N.KINDS))
        ct, shown, off = CardTable(), lambda f: D.FAMILY_NAMES.get(f, f), {}
        self.assertEqual({shown(f) for f in D.FAMILIES} - set(N.KINDS.values()) - {"Hog Cycle"}, set())
        for fam, lists in D.FAMILIES.items():
            for name, cards in lists.items():
                kind = N.deck_kind(D.validate(ct, D.to_internal(ct, cards)))
                if kind != shown(fam):
                    off[name] = kind
        self.assertEqual(off, {})

    def test_every_human_deck_has_a_type(self):
        h = N._data()[4]
        kinds = [N.deck_kind([h["cards"][i] for i in at]) for _, at, *_ in h["decks"]]
        self.assertLess(kinds.count("Other") / len(kinds), 0.05)

    def test_count_kinds(self):
        """Counted over human decks only: a win 1, a draw a half."""
        e = lambda deck, cards, won, draw=False: {"deck": deck, "cards": {c: 0 for c in cards}, "won": won, "draw": draw}  # noqa: E731
        a, b = ["Golem", "DarkWitch"], ["HogRider", "Earthquake"]
        got = N.count_kinds([e("Human decks", a, True), e("Human decks", a, False), e("Human decks", a, False, True),
                             e("Human decks", b, True), e("Hog EQ", b, True), {"deck": "", "won": False, "draw": False}])
        self.assertEqual(got, {"Golem Beatdown": [1.5, 3], "Hog Control": [1.0, 1]})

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
