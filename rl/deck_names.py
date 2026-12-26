"""A deck's name from its 8 cards, for the viewer's battles between real players' decks (user 2026-12-25), the way
DeckShop names decks: a known archetype by its cards ("Hog EQ", "Splashyard"), then the card that sets this one
apart ("Hog EQ Mighty Miner"); with no known archetype, its two main cards. A deck that is one of our own lists gets
that list's shown name. Only shown and counted in the log, never used by training.
    name_deck({"HogRider", ...}) -> "Hog EQ Mighty Miner"
    deck_kind(cards) -> the same deck's broad type, by our deck families' shown names where one fits: "Hog Control"
    HumanDecks().find(cards seen so far, forms) -> the name once the battle's cards allow only one, else None"""
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAIT = {"GoblinGang", "Princess", "BlowdartGoblin", "SkeletonBalloon", "Rascals", "SkeletonArmy", "MinionHorde", "GoblinBarrel",
        "SuspiciousBush", "Goblins"}
BRIDGE = {"BattleRam", "Assassin", "Ghost", "RamRider", "BossBandit", "GoldenKnight", "EliteArcher", "DarkPrince", "Prince"}
SPLASH = {"BabyDragon", "IceWizard", "Bowler", "Valkyrie", "Tornado", "Witch", "AxeMan", "SkeletonDragons", "BombTower"}
# (tried in this order: the first whose cards are all there. [name, the cards it needs, how many of a group on top])
RULES = [
    ("Double Golem", {"Golem", "ElixirGolem"}), ("Golem", {"Golem"}), ("Elixir Golem", {"ElixirGolem"}),
    ("LavaLoon", {"LavaHound", "Balloon"}), ("Lava Miner", {"LavaHound", "Miner"}), ("Lava Hound", {"LavaHound"}),
    ("Giant Three Musketeers", {"Giant", "ThreeMusketeers"}), ("Three Musketeers", {"ThreeMusketeers"}),
    ("Electro Giant", {"ElectroGiant"}),
    ("Queen Bow", {"Xbow", "ArcherQueen"}), ("Ice Bow", {"Xbow", "IceWizard"}), ("X-Bow", {"Xbow"}),
    ("Giant Graveyard", {"Giant", "Graveyard"}), ("Giant Skeleton Graveyard", {"GiantSkeleton", "Graveyard"}),
    ("Splashyard", {"Graveyard"}, (SPLASH, 2)), ("Graveyard Control", {"Graveyard"}),
    ("Goblin Giant Sparky", {"GoblinGiant", "ZapMachine"}), ("Goblin Giant", {"GoblinGiant"}),
    ("Giant Sparky", {"Giant", "ZapMachine"}), ("Giant Double Prince", {"Giant", "Prince", "DarkPrince"}), ("Giant", {"Giant"}),
    ("Royal Giant Fisherman", {"RoyalGiant", "Fisherman"}), ("Royal Giant", {"RoyalGiant"}),
    ("Royal Hogs Recruits", {"RoyalHogs", "RoyalRecruits"}), ("Royal Hogs EQ", {"RoyalHogs", "Earthquake"}),
    ("Royal Hogs", {"RoyalHogs"}), ("Royal Recruits", {"RoyalRecruits"}),
    ("Lumberloon Freeze", {"RageBarbarian", "Balloon", "Freeze"}), ("Lumberloon", {"RageBarbarian", "Balloon"}),
    ("Giant Skeleton Balloon", {"GiantSkeleton", "Balloon"}), ("Miner Balloon", {"Miner", "Balloon"}),
    ("Hog Mortar", {"HogRider", "Mortar"}), ("Mortar Bait", {"Mortar"}, (BAIT, 2)), ("Mortar", {"Mortar"}),
    ("Hog 2.6 Cycle", {"HogRider", "Musketeer", "IceGolemite", "Cannon"}), ("Hog EQ", {"HogRider", "Earthquake"}),
    ("Hog Exenado", {"HogRider", "AxeMan", "Tornado"}), ("Hog", {"HogRider"}),
    ("Minion Giant", {"MinionGiant"}),
    ("Balloon", {"Balloon"}),
    ("Goblin Drill", {"GoblinDrill"}),
    ("PEKKA Ram Rider", {"Pekka", "RamRider"}), ("PEKKA Bridge Spam", {"Pekka"}, (BRIDGE, 2)),
    ("Mega Knight Ram Rider", {"MegaKnight", "RamRider"}), ("Ram Rider", {"RamRider"}),
    ("Giant Skeleton Battle Ram", {"GiantSkeleton", "BattleRam"}),
    ("Prince Bait", {"GoblinBarrel", "Prince"}), ("Log Bait", {"GoblinBarrel", "Log"}, (BAIT, 2)), ("Goblin Barrel Bait", {"GoblinBarrel"}, (BAIT, 2)),
    ("Bush Bait", {"SuspiciousBush"}, (BAIT, 2)),
    ("Bridge Spam", {"BattleRam"}, (BRIDGE, 2)), ("Battle Ram", {"BattleRam"}),
    ("Mega Knight Miner", {"MegaKnight", "Miner"}), ("Mega Knight Wall Breakers", {"MegaKnight", "Wallbreakers"}),
    ("Miner WB", {"Miner", "Wallbreakers"}), ("Miner Poison", {"Miner", "Poison"}), ("Miner", {"Miner"}),
    ("Bait", set(), (BAIT, 3)), ("Rune Giant", {"GiantBuffer"}), ("Mega Knight", {"MegaKnight"}), ("Wall Breakers", {"Wallbreakers"}),
    ("PEKKA", {"Pekka"}), ("Sparky", {"ZapMachine"}), ("Giant Skeleton", {"GiantSkeleton"}), ("Elite Barbarians", {"AngryBarbarians"}),
]
# the cards that never set a deck apart: cheap cycle cards and small spells nearly every deck holds
PLAIN = {"Log", "Zap", "Snowball", "Arrows", "BarbLog", "Skeletons", "IceSpirits", "ElectroSpirit", "FireSpirits", "Heal", "Goblins",
         "SpearGoblins", "Bats", "RoyalDelivery", "Mirror"}
# the cards players name a deck by before any other
LOUD = ["MegaKnight", "Pekka", "ZapMachine", "GiantSkeleton", "GiantBuffer", "MergeMaiden", "ThreeMusketeers", "RageBarbarian"]
SHORT = {"P.E.K.K.A": "PEKKA", "Mini P.E.K.K.A": "Mini PEKKA", "P.E.K.K.A.": "PEKKA", "Mini P.E.K.K.A.": "Mini PEKKA"}


# each rule's deck type (user 2026-12-25: human decks counted by types like our deck families; a few extra are fine)
KINDS = {
    "Golem": "Golem Beatdown", "Double Golem": "Elixir Golem", "Elixir Golem": "Elixir Golem",
    "LavaLoon": "Lava Hound", "Lava Miner": "Lava Hound", "Lava Hound": "Lava Hound",
    "Giant Three Musketeers": "Three Musketeers", "Three Musketeers": "Three Musketeers", "Electro Giant": "Electro Giant",
    "Queen Bow": "X-Bow", "Ice Bow": "X-Bow", "X-Bow": "X-Bow", "Giant Graveyard": "Giant Graveyard",
    "Giant Skeleton Graveyard": "Giant Skeleton", "Giant Skeleton Balloon": "Giant Skeleton",
    "Giant Skeleton Battle Ram": "Giant Skeleton", "Giant Skeleton": "Giant Skeleton",
    "Splashyard": "Graveyard Control", "Graveyard Control": "Graveyard Control",
    "Goblin Giant Sparky": "Goblin Giant", "Goblin Giant": "Goblin Giant", "Giant Sparky": "Giant Sparky",
    "Giant Double Prince": "Giant Beatdown", "Giant": "Giant Beatdown",
    "Royal Giant Fisherman": "Royal Giant", "Royal Giant": "Royal Giant",
    "Royal Hogs Recruits": "Royal Hogs", "Royal Hogs EQ": "Royal Hogs", "Royal Hogs": "Royal Hogs", "Royal Recruits": "Royal Recruits",
    "Lumberloon Freeze": "Balloon", "Lumberloon": "Balloon", "Miner Balloon": "Balloon", "Balloon": "Balloon",
    "Hog Mortar": "Hog Control", "Hog 2.6 Cycle": "Hog Cycle", "Hog EQ": "Hog Control", "Hog Exenado": "Hog Control",
    "Hog": "Hog Control",                       # (up to 3.0 elixir on average: "Hog Cycle", see deck_kind)
    "Mortar Bait": "Mortar Bait", "Mortar": "Mortar Bait", "Minion Giant": "Minion Giant", "Goblin Drill": "Goblin Drill",
    "PEKKA Ram Rider": "Ram Rider", "Mega Knight Ram Rider": "Ram Rider", "Ram Rider": "Ram Rider",
    "PEKKA Bridge Spam": "Bridge Spam", "Bridge Spam": "Bridge Spam", "Battle Ram": "Bridge Spam",
    "Prince Bait": "Log Bait", "Log Bait": "Log Bait", "Goblin Barrel Bait": "Log Bait", "Bush Bait": "Hyperbait", "Bait": "Hyperbait",
    "Mega Knight Miner": "Mega Knight", "Mega Knight Wall Breakers": "Mega Knight", "Mega Knight": "Mega Knight",
    "Miner WB": "Miner", "Miner Poison": "Miner", "Miner": "Miner", "Wall Breakers": "Miner", "Rune Giant": "Rune Giant",
    "PEKKA": "Other", "Sparky": "Other", "Elite Barbarians": "Other", "": "Other",
}


@lru_cache(maxsize=1)
def _data():
    import sys
    sys.path.insert(0, str(ROOT))
    from rl import decks as D
    from rl.cards import CardTable
    from rl.replay import display_names
    ct = CardTable()
    shown = {k: SHORT.get(v, v) for k, v in display_names(ct).items()}
    own = {}
    for fam in D.FAMILIES.values():
        for ls, cards in fam.items():
            own.setdefault(frozenset(D.validate(ct, D.to_internal(ct, cards))), D.LIST_NAMES.get(ls, ls))
    h = json.loads((ROOT / "rl" / "human_decks.json").read_text(encoding="utf-8"))
    use = {c: 1 for c in ct.playable_cards()}
    for n, at, *_ in h["decks"]:
        for i in at:
            use[h["cards"][i]] = use.get(h["cards"][i], 1) + n
    return shown, own, use, set(D.to_internal(ct, list(D.CHAMPIONS))), h


def archetype(cards) -> tuple:
    """(the archetype's name, the cards it is named by), or ("", set())."""
    cards = set(cards)
    for name, need, *more in RULES:
        if need <= cards and (not more or len(cards & more[0][0]) >= more[0][1]):
            return name, set(need)
    return "", set()


@lru_cache(maxsize=1)
def _table():
    from rl.cards import CardTable
    return CardTable()


def deck_kind(cards) -> str:
    """A deck's broad type, named as our deck families are shown (FAMILY_NAMES) where one fits, else "Other"."""
    name, _ = archetype(cards)
    if name == "Hog" and sum(_table().cost(c) for c in cards) <= 3.0 * len(cards):
        return "Hog Cycle"
    return KINDS[name]


def count_kinds(battles) -> dict:
    """{type: [score (a draw counts half), battles]} of the battles its own side played with a real players' deck;
    battles: the finished battles a training update logs ("cards" holds every card of the deck, played or not)."""
    from rl.decks import HUMAN_LABEL
    out = {}
    for e in battles:
        if e.get("deck") == HUMAN_LABEL and e.get("cards"):
            t = out.setdefault(deck_kind(list(e["cards"])), [0.0, 0])
            t[0] += e["won"] + 0.5 * e["draw"]
            t[1] += 1
    return out


def name_deck(cards) -> str:
    shown, own, use, champs, _ = _data()
    cards = frozenset(cards)
    if cards in own:
        return own[cards]
    name, core = archetype(cards)
    rest = sorted(cards - core - PLAIN, key=lambda c: (c not in champs, LOUD.index(c) if c in LOUD else len(LOUD), use.get(c, 1), c))
    rest = [c for c in rest if shown.get(c, c) not in name] or sorted(cards - core)
    return " ".join([name] * bool(name) + [shown.get(c, c) for c in rest[:1 if name else 2]])


class HumanDecks:
    """Which deck of rl/human_decks.json a battle's side holds, from the cards seen so far and its evolutions and
    heroes (a recorded battle says only "Human decks")."""

    def __init__(self):
        self.by_forms = {}
        h = _data()[4]
        for _, at, marks, *_ in h["decks"]:
            cards = [h["cards"][i] for i in at]
            self.by_forms.setdefault(frozenset((c, m) for c, m in zip(cards, marks) if m != "-"), set()).add(frozenset(cards))

    def find(self, seen, forms):
        seen = frozenset(c for c in seen if c and c != "-")      # ("-": an empty place in the hand)
        if len(seen) == 8:
            return name_deck(seen)
        names = {name_deck(d) for d in self.by_forms.get(frozenset((forms or {}).items()), ()) if seen <= d}
        return names.pop() if len(names) == 1 else None
