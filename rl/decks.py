"""Deck sources for training and evaluation.

Three pools, mixed by weight:
  * "archetype" - well-known community decks (ARCHETYPES below, written in display names)
  * "ladder"    - decks scraped from top-ladder battle logs   (tools/fetch_decks.py)
  * "regular"   - decks scraped from ordinary matches across all trophy ranges (same tool)
plus "random"   - random legal decks, for coverage of rare card combinations.

Names: the official API and the game UI use display names ("The Log", "Ice Golem");
the battle backend uses internal names ("Log", "IceGolemite"). to_internal() converts.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

DECKS_DIR = Path(__file__).resolve().parent.parent / "data" / "decks"

# Well-known archetypes (community staples; exact lists vary by season - edit freely). Checked
# 2026-11-30 against played lists (RoyaleTracker / DeckShop deck pages, the Clash Royale wiki), with
# evolutions and heroes as their base cards: WB Miner Poison (was Miner Poison Control with Inferno
# Tower / Valkyrie), Royal Giant Fisherman (Royal Ghost, was Mother Witch), Goblin Giant Sparky,
# Lumberloon Freeze, Electro Giant, Royal Hogs Recruits, Elixir Golem and Hog EQ moved to the
# versions played most; the rest are their classic lists.
ARCHETYPES = {
    "Hog 2.6 Cycle": ["Hog Rider", "Musketeer", "Ice Golem", "Ice Spirit", "Skeletons", "Cannon", "Fireball", "The Log"],
    "Classic Log Bait": ["Goblin Barrel", "Princess", "Goblin Gang", "Knight", "Inferno Tower", "Rocket", "The Log", "Ice Spirit"],
    "Golem Beatdown": ["Golem", "Night Witch", "Baby Dragon", "Mega Minion", "Lumberjack", "Tornado", "Lightning", "Barbarian Barrel"],
    "X-Bow 3.0": ["X-Bow", "Tesla", "Archers", "Knight", "Ice Spirit", "Skeletons", "Fireball", "The Log"],
    "LavaLoon": ["Lava Hound", "Balloon", "Mega Minion", "Minions", "Guards", "Tombstone", "Arrows", "Fireball"],
    "WB Miner Poison": ["Miner", "Wall Breakers", "Poison", "Bomb Tower", "Bomber", "Bats", "Electro Spirit", "The Log"],
    "PEKKA Bridge Spam": ["P.E.K.K.A", "Battle Ram", "Bandit", "Royal Ghost", "Electro Wizard", "Magic Archer", "Poison", "Zap"],
    "Royal Giant Fisherman": ["Royal Giant", "Fisherman", "Hunter", "Royal Ghost", "Electro Spirit", "Skeletons", "Fireball", "The Log"],
    "Splashyard": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Tornado", "Valkyrie", "Tombstone", "Barbarian Barrel"],
    "Mortar Bait": ["Mortar", "Miner", "Goblin Gang", "Skeleton Barrel", "Spear Goblins", "Bats", "Arrows", "The Log"],
    "Giant Double Prince": ["Giant", "Prince", "Dark Prince", "Electro Wizard", "Mega Minion", "Ice Spirit", "Zap", "Fireball"],
    "Mega Knight Miner": ["Mega Knight", "Miner", "Wall Breakers", "Bats", "Firecracker", "Spear Goblins", "Zap", "Fireball"],
    "Giant Sparky": ["Giant", "Sparky", "Mini P.E.K.K.A", "Electro Wizard", "Mega Minion", "Goblin Gang", "Zap", "Rocket"],
    "Three Musketeers": ["Three Musketeers", "Battle Ram", "Elixir Collector", "Ice Golem", "Bandit", "Royal Ghost", "Zap", "Fireball"],
    "Goblin Giant Sparky": ["Goblin Giant", "Sparky", "Dark Prince", "Mini P.E.K.K.A", "Electro Wizard", "Knight", "Bats", "Rage"],
    "Lumberloon Freeze": ["Balloon", "Lumberjack", "Freeze", "Bowler", "Baby Dragon", "Tornado", "Inferno Dragon", "Barbarian Barrel"],
    "Electro Giant": ["Electro Giant", "Bowler", "Baby Dragon", "Guards", "Goblin Hut", "Lightning", "Tornado", "Barbarian Barrel"],
    "Royal Hogs Recruits": ["Royal Hogs", "Royal Recruits", "Flying Machine", "Zappies", "Goblin Cage", "Electro Spirit", "Arrows", "Barbarian Barrel"],
    "Elixir Golem": ["Elixir Golem", "Battle Healer", "Night Witch", "Electro Dragon", "Barbarians", "Arrows", "Heal Spirit", "Rage"],
    "Hog EQ": ["Hog Rider", "Earthquake", "Valkyrie", "Firecracker", "Skeletons", "Ice Spirit", "The Log", "Tesla"],
}

# How often the first deck beats the second between players of equal skill, from community matchup
# guides (2026-11-29: TrophyCoach on countering Hog cycle and X-Bow, GuildOrder's archetype chart,
# StatsRoyale's X-Bow guide; opinions, not measured win rates). A pair not listed (and a mirror) is
# even. Used for stage pass marks that allow for the matchup (train_selfplay --matchup-mirror).
_ODDS = {("Hog 2.6 Cycle", "Golem Beatdown"): 0.62,       # Hog's cycle outpaces the slow Golem
         ("Golem Beatdown", "X-Bow 3.0"): 0.60,           # "probably the hardest matchup" for X-Bow
         ("Classic Log Bait", "Golem Beatdown"): 0.58,    # Inferno Tower; one chart says Golem can stall
         ("Classic Log Bait", "Hog 2.6 Cycle"): 0.55,     # Log Bait wins on one chart, "complicated" on another
         ("X-Bow 3.0", "Hog 2.6 Cycle"): 0.55,            # Hog struggles to break the X-Bow's defence
         ("X-Bow 3.0", "Classic Log Bait"): 0.50}         # no source: taken as even
MATCHUP_ODDS = {**_ODDS, **{(b, a): round(1 - p, 2) for (a, b), p in _ODDS.items()}}


class DeckError(ValueError):
    pass


def name_maps(data) -> tuple[dict, dict]:
    """display name -> internal name, and the reverse, for playable cards."""
    to_int, to_disp = {}, {}
    for n, c in data.cards.items():
        if c["in_use"] and c["kind"] in ("troop", "building", "spell") and c.get("display_name"):
            to_int[c["display_name"].lower()] = n
            to_disp[n] = c["display_name"]
    return to_int, to_disp


def to_internal(data, names: list[str]) -> list[str]:
    to_int, _ = name_maps(data)
    out = []
    for nm in names:
        if nm in data.cards:
            out.append(nm)
        elif nm.lower() in to_int:
            out.append(to_int[nm.lower()])
        else:
            raise DeckError(f"unknown card {nm!r}")
    return out


def validate(data, deck: list[str]) -> list[str]:
    if len(deck) != 8:
        raise DeckError(f"deck needs 8 cards, got {len(deck)}")
    if len(set(deck)) != 8:
        raise DeckError("duplicate cards in deck")
    champions = sum(1 for c in deck if data.card(c).get("Rarity") == "Champion")
    if champions > 1:
        raise DeckError("at most one champion per deck")
    return deck


def random_deck(data, rng: random.Random) -> list[str]:
    """A random legal deck: 8 distinct in-use cards, at most one champion."""
    pool = data.playable_cards()
    while True:
        deck = rng.sample(pool, 8)
        try:
            return validate(data, deck)
        except DeckError:
            continue


@dataclass
class DeckEntry:
    cards: list[str]                 # internal names
    source: str                      # archetype | ladder | regular | random
    label: str = ""
    trophies: int | None = None
    weight: float = 1.0


@dataclass
class DeckPool:
    """Weighted mix of deck sources. sample(rng) -> DeckEntry."""
    data: object
    entries: dict[str, list[DeckEntry]] = field(default_factory=dict)
    mix: dict[str, float] = field(default_factory=lambda: {"archetype": 0.3, "regular": 0.4,
                                                          "ladder": 0.2, "random": 0.1})

    @classmethod
    def default(cls, data, mix: dict | None = None, decks_dir: Path = DECKS_DIR) -> "DeckPool":
        pool = cls(data)
        if mix:
            pool.mix = dict(mix)
        pool.add_archetypes()
        for src in ("ladder", "regular"):
            f = decks_dir / f"{src}.json"
            if f.exists():
                pool.load(f, src)
        return pool

    def add(self, entry: DeckEntry):
        self.entries.setdefault(entry.source, []).append(entry)

    def add_archetypes(self):
        for label, names in ARCHETYPES.items():
            self.add(DeckEntry(validate(self.data, to_internal(self.data, names)), "archetype", label))

    def load(self, path: Path, source: str):
        """Load a file written by tools/fetch_decks.py ({"decks": [{"cards": [...], "count": n, ...}]})."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for d in raw.get("decks", []):
            try:
                cards = validate(self.data, to_internal(self.data, d["cards"]))
            except (DeckError, KeyError):
                continue           # card missing from this game version, etc.
            self.add(DeckEntry(cards, source, d.get("label", ""), d.get("trophies"), float(d.get("count", 1))))

    def sample(self, rng: random.Random) -> DeckEntry:
        sources = [s for s, w in self.mix.items() if w > 0 and (s == "random" or self.entries.get(s))]
        if not sources:
            raise DeckError("no deck sources available")
        src = rng.choices(sources, weights=[self.mix[s] for s in sources])[0]
        if src == "random":
            return DeckEntry(random_deck(self.data, rng), "random")
        es = self.entries[src]
        return rng.choices(es, weights=[e.weight for e in es])[0]

    def summary(self) -> dict:
        return {s: len(v) for s, v in self.entries.items()} | {"mix": self.mix}


@dataclass
class DeckStage:
    """Which decks a curriculum stage plays: DeckStage.parse(spec, data).sample(rng) -> (deck0, deck1)
    as DeckEntry pairs, or None to let the env draw from its DeckPool.

      "pool"                       the full DeckPool mix (archetypes, fetched decks, random)
      "mirror:Hog 2.6 Cycle"       both sides play the same deck ("|" separates several: one is
                                   drawn per battle, the same for both sides)
      "archetypes:A|B|C"           each side draws its own deck from these archetypes
      "archetypes"                 each side draws from all ARCHETYPES
      "vs:A|B/C|D"                 the learning side draws from A|B, its opponent from C|D
                                   (sample(rng, side): `side` is the learning side's team)
    """
    spec: str
    decks: list[DeckEntry] = field(default_factory=list)
    mirror: bool = False
    theirs: list[DeckEntry] = field(default_factory=list)      # "vs": the opponent's decks
    weights: list[float] | None = None     # how often each of `decks` is drawn (None: all alike)
    # training only, "archetypes": how often each pairing is drawn, [(learning side's deck, the
    # other's, weight)]; when set it replaces `weights`
    pair_weights: list | None = None

    @classmethod
    def parse(cls, spec: str, data) -> "DeckStage":
        kind, _, rest = spec.partition(":")
        if kind == "pool":
            return cls(spec)
        if kind not in ("mirror", "archetypes", "vs"):
            raise DeckError(f"unknown deck stage {spec!r} (pool | mirror:NAMES | archetypes[:NAMES] | vs:NAMES/NAMES)")

        def entries(part):
            labels = [s.strip() for s in part.split("|") if s.strip()] or list(ARCHETYPES)
            missing = [lb for lb in labels if lb not in ARCHETYPES]
            if missing:
                raise DeckError(f"unknown archetypes {missing}; known: {sorted(ARCHETYPES)}")
            return [DeckEntry(validate(data, to_internal(data, ARCHETYPES[lb])), "archetype", lb) for lb in labels]

        if kind == "vs":
            mine, slash, theirs = rest.partition("/")
            if not slash:
                raise DeckError(f"deck stage {spec!r}: vs:MINE/THEIRS")
            return cls(spec, entries(mine), theirs=entries(theirs))
        return cls(spec, entries(rest), mirror=kind == "mirror")

    def sample(self, rng: random.Random, side: int = 0):
        """(deck0, deck1); `side`: the learning side's team (only "vs" tells the sides apart)."""
        if not self.decks:
            return None
        if self.pair_weights and not self.mirror and not self.theirs:
            mine, other, _ = rng.choices(self.pair_weights, weights=[w for _, _, w in self.pair_weights])[0]
            return (mine, other) if side == 0 else (other, mine)
        d0 = rng.choices(self.decks, weights=self.weights)[0] if self.weights else rng.choice(self.decks)
        if self.theirs:
            d1 = rng.choice(self.theirs)
            return (d0, d1) if side == 0 else (d1, d0)
        if self.mirror:
            return (d0, d0)
        d1 = rng.choice(self.decks)
        # with weights (training's --deck-focus: how often the learning side plays each deck) the
        # weighted draw is the learning side's; without, the order stays as it always was (the
        # exam's fixed games keep their decks)
        return (d1, d0) if self.weights and side == 1 else (d0, d1)
