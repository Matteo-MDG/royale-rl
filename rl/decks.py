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

# Well-known archetypes (community staples, written in display names). Checked 2026-11-30: where the game
# featured the archetype as one of its official Classic Decks (the Clash Royale wiki's Category:Classic
# Decks), that list - Hog 2.6, Log Bait (Spell Bait v2), Golem Beatdown (v3), LavaLoon (v2), PEKKA Bridge
# Spam (PEKKA MA Bridge Spam), Royal Giant Fisherman (Royal Giant Fisher), Splashyard (Splash Yard), Mortar
# Bait (Mortar Swarms), Giant Double Prince, Mega Knight Miner (Mega Goblins, with DeckShop's "Mega Knight
# Miner Zap bait" Zap for Giant Snowball), Giant Sparky (Spark the Fire),
# Three Musketeers, Goblin Giant Sparky (Spark the Goblin v2), Electro Giant (Electro Giant Drill), Royal
# Hogs Recruits (Pigs on Parade v2), Hog EQ (Hog-Quake!). X-Bow 3.0 is the community list its name means
# (the game's Ice Bow is another deck). With no classic version, played lists with evolutions and heroes as
# their base cards: WB Miner Poison (DeckShop's Knight version, no champion), Lumberloon Freeze and Elixir
# Golem (the versions played most on RoyaleTracker).
# Checked again 2026-12-02 against what was played before evolutions existed (mid-2023), so no card is
# one that only worked as its evolution or hero: RoyaleAPI's most-played decks by card (archive.org
# copies, Sep 2022 - Mar 2023) and its December 2022 meta report. Eight lists matched no played
# version and took the most-played one without a champion: Hog EQ (Hog Valk FC 2.8 Cycle, 23.7K
# battles a week), Miner WB (WB Miner MA Valk, 17.8K; was WB Miner Poison), Elixir Golem
# (EGolem EBarbs Double Dragon Rage, 19.6K; the 27.3K one has Mirror), Royal Giant Fisherman (RG FishBoy
# Ghost 3.3 Cycle, 11.6K), Splashyard (GY IWiz BBD with Knight, a top ladder player's), Giant Sparky
# (Giant Sparky Horde Bats, 4.5K), Giant Double Prince (Giant Double Prince EWiz MegaM, 4.6K), Mortar
# Bait (Mortar SkeleBarrel Bait, 4.6K). The other 12 match a played list.
ARCHETYPES = {
    "Hog 2.6 Cycle": ["Hog Rider", "Musketeer", "Ice Golem", "Ice Spirit", "Skeletons", "Cannon", "Fireball", "The Log"],
    "Classic Log Bait": ["Goblin Barrel", "Princess", "Goblin Gang", "Knight", "Inferno Tower", "Rocket", "The Log", "Ice Spirit"],
    "Golem Beatdown": ["Golem", "Night Witch", "Baby Dragon", "Mega Minion", "Lumberjack", "Tornado", "Lightning", "Zap"],
    "X-Bow 3.0": ["X-Bow", "Tesla", "Archers", "Knight", "Ice Spirit", "Skeletons", "Fireball", "The Log"],
    "LavaLoon": ["Lava Hound", "Balloon", "Mega Minion", "Minions", "Barbarians", "Tombstone", "Zap", "Fireball"],
    "Miner WB": ["Wall Breakers", "Miner", "Magic Archer", "Valkyrie", "Spear Goblins", "Bomb Tower", "Tornado", "The Log"],
    "PEKKA Bridge Spam": ["P.E.K.K.A", "Battle Ram", "Bandit", "Royal Ghost", "Electro Wizard", "Magic Archer", "Poison", "Zap"],
    "Royal Giant Fisherman": ["Royal Giant", "Fisherman", "Hunter", "Royal Ghost", "Electro Spirit", "Skeletons", "Lightning", "The Log"],
    "Splashyard": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Knight", "Tornado", "Barbarian Barrel", "Tombstone"],
    "Mortar Bait": ["Mortar", "Skeleton Barrel", "Goblin Gang", "Spear Goblins", "Knight", "Musketeer", "Fireball", "The Log"],
    "Giant Double Prince": ["Giant", "Prince", "Dark Prince", "Electro Wizard", "Mega Minion", "Miner", "Fireball", "Zap"],
    "Mega Knight Miner": ["Mega Knight", "Miner", "Inferno Dragon", "Goblin Gang", "Spear Goblins", "Skeleton Barrel", "Bats", "Zap"],
    "Giant Sparky": ["Giant", "Sparky", "Mini P.E.K.K.A", "Minion Horde", "Bats", "Skeleton Army", "Arrows", "Zap"],
    "Three Musketeers": ["Three Musketeers", "Elixir Collector", "Battle Ram", "Ice Golem", "Miner", "Minion Horde", "Goblin Gang", "The Log"],
    "Goblin Giant Sparky": ["Goblin Giant", "Sparky", "Dark Prince", "Electro Wizard", "Mega Minion", "Goblin Cage", "Giant Snowball", "Lightning"],
    "Lumberloon Freeze": ["Balloon", "Lumberjack", "Freeze", "Bowler", "Baby Dragon", "Tornado", "Inferno Dragon", "Barbarian Barrel"],
    "Electro Giant": ["Electro Giant", "Goblin Drill", "Dark Prince", "Bomber", "Mother Witch", "Inferno Dragon", "Lightning", "Tornado"],
    "Royal Hogs Recruits": ["Royal Hogs", "Royal Recruits", "Flying Machine", "Zappies", "Goblin Cage", "Mother Witch", "Barbarian Barrel", "Fireball"],
    "Elixir Golem": ["Elixir Golem", "Battle Healer", "Electro Dragon", "Elite Barbarians", "Inferno Dragon", "Rage", "Arrows", "Zap"],
    "Hog EQ": ["Hog Rider", "Earthquake", "Valkyrie", "Firecracker", "Skeletons", "Ice Spirit", "Tesla", "The Log"],
}

# Earlier lists, so an exam can play a snapshot on the lists it trained with (era_spec): each
# change as (the first update that trained on the new lists, {label: the list before it, by the
# label it had then}, {old label: new label} renamed at it). Only stage 4's decks: the other
# archetypes changed too on 30 November, but no stage had used them yet.
DECK_CHANGES = [
    (8732, {"Miner Poison Control": ["Miner", "Poison", "Valkyrie", "Inferno Tower", "Bats", "Skeletons", "Ice Spirit", "The Log"],
            "Royal Giant Fisherman": ["Royal Giant", "Fisherman", "Hunter", "Electro Spirit", "Mother Witch", "Skeletons", "Fireball", "The Log"]},
     {"Miner Poison Control": "WB Miner Poison"}),
    (8808, {"WB Miner Poison": ["Miner", "Wall Breakers", "Poison", "Bomb Tower", "Bomber", "Bats", "Electro Spirit", "The Log"],
            "Royal Giant Fisherman": ["Royal Giant", "Fisherman", "Hunter", "Royal Ghost", "Electro Spirit", "Skeletons", "Fireball", "The Log"],
            "Golem Beatdown": ["Golem", "Night Witch", "Baby Dragon", "Mega Minion", "Lumberjack", "Tornado", "Lightning", "Barbarian Barrel"],
            "LavaLoon": ["Lava Hound", "Balloon", "Mega Minion", "Minions", "Guards", "Tombstone", "Arrows", "Fireball"]},
     {}),
    # stage 5: the lists played before evolutions (see ARCHETYPES)
    (12081, {"WB Miner Poison": ["Miner", "Wall Breakers", "Knight", "Bats", "Spear Goblins", "Bomb Tower", "Poison", "Royal Delivery"],
            "Royal Giant Fisherman": ["Royal Giant", "Fisherman", "Hunter", "Heal Spirit", "Skeleton Dragons", "Skeletons", "Fireball", "The Log"],
            "Splashyard": ["Graveyard", "Poison", "Baby Dragon", "Bowler", "Tornado", "Knight", "Electro Wizard", "Skeletons"],
            "Mortar Bait": ["Mortar", "Miner", "Goblin Gang", "Spear Goblins", "Rascals", "Minion Horde", "Fireball", "The Log"],
            "Giant Double Prince": ["Giant", "Prince", "Dark Prince", "Bats", "Spear Goblins", "Goblin Gang", "Zap", "Poison"],
            "Giant Sparky": ["Giant", "Sparky", "Wizard", "Bats", "Spear Goblins", "Skeleton Army", "Zap", "Poison"],
            "Elixir Golem": ["Elixir Golem", "Battle Healer", "Night Witch", "Electro Dragon", "Barbarians", "Arrows", "Heal Spirit", "Rage"],
            "Hog EQ": ["Hog Rider", "Earthquake", "Valkyrie", "Archers", "Skeletons", "Inferno Tower", "Barbarian Barrel", "Giant Snowball"]},
     {"WB Miner Poison": "Miner WB"}),
]


def deck_era(update: int) -> int:
    """The deck lists in use at `update`, named by the update they took effect (0: the first)."""
    return max([0] + [u for u, _, _ in DECK_CHANGES if u <= update])


def lists_at(era: int) -> dict:
    """{label: cards} as they were in deck era `era` (deck_era)."""
    out = dict(ARCHETYPES)
    for u, before, renames in sorted(DECK_CHANGES, key=lambda c: -c[0]):
        if era < u:
            for new in renames.values():
                out.pop(new, None)
            out.update(before)
    return out


def era_spec(spec: str, update: int) -> str:
    """A deck spec (mirror / archetypes / vs) as it was at `update`: labels renamed since then
    given their old names, tagged with its deck era ("archetypes@8732:..."; DeckStage.parse plays
    that era's lists). An exam's spec, recorded in exam.jsonl: a snapshot is examined on the lists
    it was trained with. Other specs come back unchanged."""
    kind, colon, rest = spec.partition(":")
    kind = kind.split("@")[0]
    if kind not in ("mirror", "archetypes", "vs"):
        return spec
    sides = [[x.strip() for x in side.split("|") if x.strip()] for side in rest.split("/")] if rest else []
    for u, _, renames in sorted(DECK_CHANGES, key=lambda c: -c[0]):   # (newest first: a label renamed
        if update < u:                                                # twice goes back one step at a time)
            back = {new: old for old, new in renames.items()}
            sides = [[back.get(x, x) for x in side] for side in sides]
    names = "/".join("|".join(side) for side in sides)
    return f"{kind}@{deck_era(update)}:{names}"


def now_spec(spec: str) -> str:
    """A deck spec tagged with the lists in use now (era_spec at the latest era)."""
    return era_spec(spec, 1 << 40)


def plain_spec(spec: str) -> str:
    """A deck spec without its era tag ("archetypes@8732:A|B" -> "archetypes:A|B")."""
    kind, colon, rest = spec.partition(":")
    return kind.split("@")[0] + colon + rest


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


# Tower troops (the card on a player's two princess towers), by display name: the battle program's
# row for it, and the name its princess towers carry in a battle (their unit id is from that name).
# The Royal Chef's King Tower has a name of its own too (ChefTowerKing)
TOWER_TROOPS = {"Tower Princess": ("King_PrincessTowers", "PrincessTower"),
                "Cannoneer": ("King_CannonTowers", "Cannoneer"),
                "Dagger Duchess": ("King_KnifeTowers", "DaggerDuchess"),
                "Royal Chef": ("King_ChefTowers", "ChefTower")}
DEFAULT_TOWER = "Tower Princess"
# each archetype's tower troop (display name). One not listed plays the Tower Princess: all of
# them today
ARCHETYPE_TOWERS: dict[str, str] = {}


def tower_row(name: str | None) -> str | None:
    """The battle program's row for a tower troop's display name; None for the Tower Princess
    (the program's own default) or no name."""
    if not name or name == DEFAULT_TOWER:
        return None
    if name not in TOWER_TROOPS:
        raise DeckError(f"unknown tower troop {name!r}; known: {sorted(TOWER_TROOPS)}")
    return TOWER_TROOPS[name][0]


@dataclass
class DeckEntry:
    cards: list[str]                 # internal names
    source: str                      # archetype | ladder | regular | random
    label: str = ""
    trophies: int | None = None
    weight: float = 1.0
    tower: str = ""                  # its tower troop (a TOWER_TROOPS name); "" = the Tower Princess
    levels: list[int] | None = None  # each card's in-game level (11 = tournament standard); None = all 11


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
            self.add(DeckEntry(validate(self.data, to_internal(self.data, names)), "archetype", label,
                               tower=ARCHETYPE_TOWERS.get(label, "")))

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
        kind, _, era = kind.partition("@")         # (an exam's era tag: that era's lists, see era_spec)
        known = lists_at(int(era)) if era else ARCHETYPES
        if kind == "pool":
            return cls(spec)
        if kind not in ("mirror", "archetypes", "vs"):
            raise DeckError(f"unknown deck stage {spec!r} (pool | mirror:NAMES | archetypes[:NAMES] | vs:NAMES/NAMES)")

        def entries(part):
            labels = [s.strip() for s in part.split("|") if s.strip()] or list(ARCHETYPES)
            missing = [lb for lb in labels if lb not in known]
            if missing:
                raise DeckError(f"unknown archetypes {missing}; known: {sorted(known)}")
            return [DeckEntry(validate(data, to_internal(data, known[lb])), "archetype", lb,
                              tower=ARCHETYPE_TOWERS.get(lb, "")) for lb in labels]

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
