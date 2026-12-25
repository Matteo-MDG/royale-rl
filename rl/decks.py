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

# Deck families (stage 7's decks): lists that share a win condition and a game plan, under the name of
# the family's main list. The 20 archetypes are the main lists of their own families (ARCHETYPES above
# holds their cards); here are each family's other lists, and seven new families for cards and decks
# that had no home (Ram Rider, Giant Skeleton, Rune Giant, Suspicious Bush, Minion Giant, Goblin
# Drill, Giant Graveyard), whose first list is the main one. Between them the lists hold every card
# in the game: every base card since stage 7, the 8 champions since stage 8 (2026-12-12). A list
# with a champion is the game's own Classic deck for that family, or a deck played widely enough to
# be known by itself (battles from DeckShop, 2026-12-12; user that day: it need not be a Classic,
# only well known; the Classic "Monk E-Drag" went in beside Elixir Golem Goblin Curse). Every list
# is a deck that exists
# outside this project (user 2026-12-07: real, well
# known decks built around their cards, never a known list with a new card dropped in). Collected
# 2026-12-07:
#   * [official]     a named deck in the game's own files (decoded/csv_logic/predefined_decks.csv:
#                    Classic Decks, challenge and tournament decks), as it stands there
#   * [played N]     a list played on the ladder now, with its battles in the last 7 days (DeckShop's
#                    card pages, 2026-12-07) or where it is listed; its evolutions and heroes as their
#                    base cards, no champion in it. For the newer cards these are the most played
#                    decks holding them
#   * [classic]      an older well known list that is in none of the above
# The number in front is how many cards differ from the family's main list.
FAMILY_LISTS = {
    "Hog 2.6 Cycle": {
        "Hog 2.8 Cycle": ["Hog Rider", "Musketeer", "Knight", "Fire Spirit", "Skeletons", "Cannon", "Fireball", "The Log"],   # 2 [played 319: DeckShop's 2.8 Hog Cycle]
    },
    "Hog EQ": {
        "Hog EQ Royal Delivery": ["Hog Rider", "Earthquake", "Knight", "Firecracker", "Skeletons", "Cannon", "Royal Delivery", "The Log"],   # 3 [played 3.8K]
        "Hog EQ Valkyrie Delivery": ["Hog Rider", "Earthquake", "Valkyrie", "Firecracker", "Skeletons", "Royal Delivery", "Tesla", "The Log"],   # 1 [played 1.7K]
        "Hog-Quake": ["Hog Rider", "Earthquake", "Valkyrie", "Archers", "Skeletons", "Inferno Tower", "Barbarian Barrel", "Giant Snowball"],   # 4 [official]
        "Hog Exenado": ["Hog Rider", "Executioner", "Tornado", "Valkyrie", "Goblins", "Ice Spirit", "Rocket", "The Log"],   # 4 [official]
        "Hog Mortar Mighty Miner": ["Hog Rider", "Earthquake", "Mighty Miner", "Mortar", "Musketeer", "Goblins", "Ice Spirit", "The Log"],   # 4 [official: the game's Classic Champion deck "MM Hog"]
        "Hog EQ Mighty Miner": ["Hog Rider", "Earthquake", "Mighty Miner", "Firecracker", "Skeletons", "Electro Spirit", "Cannon", "Barbarian Barrel"],   # 4 [played 203.5K: the most played champion deck]
    },
    "Classic Log Bait": {
        "Log Bait Valkyrie": ["Goblin Barrel", "Princess", "Goblin Gang", "Valkyrie", "Inferno Tower", "Rocket", "The Log", "Ice Spirit"],   # 1 [official]
        "Log Bait Dart Goblin": ["Goblin Barrel", "Princess", "Dart Goblin", "Knight", "Inferno Tower", "Rocket", "The Log", "Skeletons"],   # 2 [official]
        "Prince Bait": ["Goblin Barrel", "Princess", "Goblin Gang", "Prince", "Dart Goblin", "Rascals", "Rocket", "The Log"],   # 3 [official]
        "Mirror Bait": ["Goblin Barrel", "Goblin Gang", "Bowler", "Flying Machine", "Furnace", "Mirror", "Rocket", "The Log"],   # 4 [official]
    },
    "Golem Beatdown": {
        "Golem Pump": ["Golem", "Night Witch", "Baby Dragon", "Mega Minion", "Lumberjack", "Tornado", "Lightning", "Elixir Collector"],   # 1 [official]
        "Golem Guards Poison": ["Golem", "Night Witch", "Lumberjack", "Mega Minion", "Guards", "Elixir Collector", "Poison", "Zap"],   # 3 [official]
        "Golem Phoenix": ["Golem", "Night Witch", "Phoenix", "Elite Barbarians", "Mini P.E.K.K.A", "Bomber", "Zap", "Arrows"],   # 5 [played 161.2K]
        "Golem Little Prince": ["Golem", "Little Prince", "Battle Healer", "Electro Dragon", "Barbarians", "Tornado", "Zap", "Elixir Collector"],   # 5 [official: the game's Classic Deck "Golem"]
        "Golem Miner Goblin Curse": ["Golem", "Miner", "Night Witch", "Inferno Dragon", "Skeleton Army", "Skeleton King", "Goblin Curse", "Zap"],   # 5 [played 146K; trained to 25683 with Lumberjack for the Skeleton King]
    },
    "X-Bow 3.0": {
        "Ice Bow": ["X-Bow", "Tesla", "Archers", "Ice Golem", "Ice Spirit", "Skeletons", "Fireball", "The Log"],   # 1 [official]
        "X-Bow Mega Minion": ["X-Bow", "Tesla", "Archers", "Ice Golem", "Ice Spirit", "Mega Minion", "Fireball", "The Log"],   # 2 [official]
        "X-Bow Little Prince": ["X-Bow", "Tesla", "Little Prince", "Knight", "Electro Spirit", "Skeletons", "Rocket", "The Log"],   # 3 [official: Classic Deck "XBow"; played 1.7K]
        "X-Bow Archer Queen": ["X-Bow", "Tesla", "Archer Queen", "Knight", "Electro Spirit", "Skeletons", "Fireball", "The Log"],   # 2 [played 28.5K]
    },
    "LavaLoon": {
        "LavaLoon Void": ["Lava Hound", "Balloon", "Mega Minion", "Skeleton Dragons", "Barbarians", "Tombstone", "Void", "Giant Snowball"],   # 3 [official]
        "LavaLoon Spirit Empress": ["Lava Hound", "Balloon", "Spirit Empress", "Skeleton Dragons", "Valkyrie", "Tombstone", "Fireball", "Zap"],   # 3 [played 2.5K]
        "Lava Spirit Empress": ["Lava Hound", "Spirit Empress", "Skeleton Dragons", "Dark Prince", "Goblin Cage", "Fireball", "Zap", "Barbarian Barrel"],   # 5 [played 14K]
        "Lava Miner Skeleton King": ["Lava Hound", "Skeleton King", "Miner", "Phoenix", "Flying Machine", "Skeleton Dragons", "Tombstone", "Arrows"],   # 6 [official: the game's Classic Champion deck "SK LH"]
        "Lava Miner Goblin Curse": ["Lava Hound", "Miner", "Phoenix", "Flying Machine", "Barbarians", "Tombstone", "Goblin Curse", "Zap"],   # 4 [played 22.2K]
        "Lava Clone": ["Lava Hound", "Baby Dragon", "Flying Machine", "Lumberjack", "Bats", "Skeleton Army", "Clone", "Zap"],   # 6 [official]
    },
    "Miner WB": {
        "Miner WB Cycle": ["Wall Breakers", "Miner", "Dart Goblin", "Ice Golem", "Bats", "Skeletons", "Ice Spirit", "The Log"],   # 5 [official]
        "Miner Poison Control": ["Miner", "Poison", "Valkyrie", "Inferno Tower", "Bats", "Skeletons", "Ice Spirit", "The Log"],   # 5 [classic: the Miner Poison cycle list this project trained on to update 8732]
        "Miner Poison Magic Archer": ["Miner", "Poison", "Magic Archer", "Valkyrie", "Electro Wizard", "Tesla", "Zap", "The Log"],   # 4 [official]
    },
    "PEKKA Bridge Spam": {
        "PEKKA Bridge Spam Dark Prince": ["P.E.K.K.A", "Battle Ram", "Bandit", "Dark Prince", "Electro Wizard", "Minions", "Poison", "Zap"],   # 2 [official]
        "Bridge Spam Cannon Cart": ["Battle Ram", "Bandit", "Royal Ghost", "Electro Wizard", "Magic Archer", "Cannon Cart", "Heal Spirit", "Barbarian Barrel"],   # 3 [official]
        "Bridge Spam Archer Queen": ["Battle Ram", "Archer Queen", "Elite Barbarians", "Magic Archer", "Royal Ghost", "Bandit", "Heal Spirit", "Rage"],   # 4 [official: the game's Classic Champion deck "AQ Ebarbs"]
        "PEKKA Bridge Spam Wizard": ["P.E.K.K.A", "Battle Ram", "Bandit", "Royal Ghost", "Electro Wizard", "Wizard", "Fireball", "Zap"],   # 2 [played 1.3K: DeckShop's hero Wizard decks, 2026-12-18 - added so the hero Wizard has a list (user: every evo / hero / tower troop at least once)]
    },
    "Royal Giant Fisherman": {
        "Royal Giant Fisher Hunter": ["Royal Giant", "Fisherman", "Hunter", "Heal Spirit", "Skeleton Dragons", "Skeletons", "Fireball", "The Log"],   # 3 [official]
        "Royal Giant Furnace": ["Royal Giant", "Electro Wizard", "Baby Dragon", "Mega Minion", "Furnace", "Guards", "Lightning", "Barbarian Barrel"],   # 6 [official]
        "Royal Giant Huts": ["Royal Giant", "Barbarian Hut", "Goblin Hut", "Archers", "Goblins", "Minions", "Poison", "Arrows"],   # 7 [official]
        "Royal Giant Monk": ["Royal Giant", "Fisherman", "Hunter", "Monk", "Royal Ghost", "Electro Spirit", "Fireball", "The Log"],   # 2 [official: Classic Deck "RoyalGiant"]
    },
    "Splashyard": {
        "Splashyard Bomb Tower": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Knight", "Tornado", "Barbarian Barrel", "Bomb Tower"],   # 1 [official]
        "Graveyard Control Goblin Cage": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Knight", "Skeletons", "Barbarian Barrel", "Goblin Cage"],   # 2 [played 40.6K]
        "Splashyard Cannon Cart": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Cannon Cart", "Tornado", "Barbarian Barrel", "Goblin Cage"],   # 2 [official]
        "Bowler Graveyard": ["Graveyard", "Poison", "Baby Dragon", "Ice Wizard", "Bowler", "Tornado", "Ice Golem", "Guards"],   # 3 [official]
        "Skeleton King Graveyard": ["Graveyard", "Skeleton King", "Phoenix", "Ice Wizard", "Tornado", "Earthquake", "Barbarian Barrel", "Tombstone"],   # 3 [official: the game's Classic Champion deck "SK GY"]
    },
    "Mortar Bait": {
        "Mortar Miner Rascals": ["Mortar", "Miner", "Rascals", "Minion Horde", "Goblin Gang", "Spear Goblins", "Fireball", "The Log"],   # 3 [official]
        "Mortar Bait Berserker": ["Mortar", "Skeleton Barrel", "Berserker", "Cannon Cart", "Rascals", "Minions", "Fireball", "Barbarian Barrel"],   # 5 [played 53.2K]
        "Mortar Bait Demolisher": ["Mortar", "Skeleton Barrel", "Goblin Demolisher", "Ice Wizard", "Rascals", "Goblin Gang", "Fireball", "Barbarian Barrel"],   # 4 [played 6.1K]
        "Mortar Bait Ronin": ["Mortar", "Skeleton Barrel", "Ronin", "Goblins", "Rascals", "Minions", "Fireball", "Barbarian Barrel"],   # 5 [played 2.9K]
        "Mortar Goblinstein": ["Mortar", "Goblinstein", "Cannon Cart", "Mother Witch", "Minion Horde", "Skeletons", "Fireball", "Barbarian Barrel"],   # 6 [played 19K]
    },
    "Giant Double Prince": {
        "Giant Prince Electro Dragon": ["Giant", "Prince", "Electro Dragon", "Mega Minion", "Miner", "Fireball", "Zap", "The Log"],   # 2 [official]
        "Giant Double Prince Magic Archer": ["Giant", "Prince", "Dark Prince", "Magic Archer", "Archers", "Goblins", "Fireball", "Zap"],   # 3 [official]
        "Giant Witch": ["Giant", "Witch", "Musketeer", "Mega Minion", "Miner", "Fireball", "Zap", "The Log"],   # 3 [official]
    },
    "Mega Knight Miner": {
        "Mega Knight Miner Snowball": ["Mega Knight", "Miner", "Inferno Dragon", "Goblin Gang", "Spear Goblins", "Skeleton Barrel", "Bats", "Giant Snowball"],   # 1 [official]
        "Mega Knight Goblin Hut": ["Mega Knight", "Miner", "Inferno Dragon", "Royal Ghost", "Zappies", "Skeleton Barrel", "Goblin Hut", "Zap"],   # 3 [official]
    },
    "Giant Sparky": {
        "Giant Sparky Goblin Barrel": ["Giant", "Sparky", "Goblin Barrel", "Ice Wizard", "Minion Horde", "Minions", "Skeleton Army", "Zap"],   # 3 [official]
    },
    "Three Musketeers": {
        "Three Musketeers Lumberjack": ["Three Musketeers", "Elixir Collector", "Lumberjack", "Ice Golem", "Miner", "Minion Horde", "Goblin Gang", "Zap"],   # 2 [official]
        "Three Musketeers Bandit": ["Three Musketeers", "Elixir Collector", "Bandit", "Valkyrie", "Miner", "Minion Horde", "Goblin Gang", "Barbarian Barrel"],   # 3 [official]
        "Giant Three Musketeers": ["Three Musketeers", "Elixir Collector", "Battle Ram", "Giant", "Bats", "Minion Horde", "Goblin Gang", "Zap"],   # 3 [official]
        "Three Musketeers Golden Knight": ["Three Musketeers", "Elixir Collector", "Golden Knight", "Elite Barbarians", "Royal Ghost", "Bandit", "Heal Spirit", "Barbarian Barrel"],   # 6 [official: the game's Classic Champion deck "GK 3M"]
        "Three Musketeers Monk": ["Three Musketeers", "Elixir Collector", "Monk", "Elite Barbarians", "Knight", "Archers", "Heal Spirit", "Rage"],   # 6 [played 36.2K]
    },
    "Goblin Giant Sparky": {
        "Goblin Giant Sparky Rage": ["Goblin Giant", "Sparky", "Wizard", "Electro Wizard", "Mini P.E.K.K.A", "Minions", "Rage", "Arrows"],   # 5 [official]
        "Goblin Giant PEKKA Machine": ["Goblin Giant", "Goblin Machine", "P.E.K.K.A", "Electro Wizard", "Bomber", "Rage", "Goblin Curse", "Arrows"],   # 6 [played 1.2K]
        "Goblin Giant Demolisher": ["Goblin Giant", "Goblin Demolisher", "Dart Goblin", "Knight", "Goblins", "Goblin Cage", "Arrows", "The Log"],   # 6 [official]
    },
    "Lumberloon Freeze": {
        "Lumberloon Freeze Electro Dragon": ["Balloon", "Lumberjack", "Freeze", "Bowler", "Electro Dragon", "Tornado", "Inferno Dragon", "Barbarian Barrel"],   # 1 [played: RoyaleTracker's list at 9,000+ trophies]
        "PEKKA Lumberloon Freeze": ["Balloon", "Lumberjack", "Freeze", "P.E.K.K.A", "Electro Dragon", "Tornado", "Ice Wizard", "Barbarian Barrel"],   # 3 [played 629]
        "Lumberloon Freeze Phoenix": ["Balloon", "Lumberjack", "Freeze", "Baby Dragon", "Phoenix", "Guards", "Goblin Cage", "Barbarian Barrel"],   # 3 [played 3.4K]
        "Lumberloon Cycle": ["Balloon", "Lumberjack", "Musketeer", "Ice Golem", "Bats", "Ice Spirit", "Giant Snowball", "Barbarian Barrel"],   # 5 [official]
        "Miner Balloon": ["Balloon", "Miner", "Inferno Dragon", "Princess", "Ice Golem", "Guards", "Tornado", "Zap"],   # 5 [official]
    },
    "Electro Giant": {
        "Electro Giant Phoenix": ["Electro Giant", "Phoenix", "Bowler", "Bomber", "Knight", "Cannon", "Lightning", "Tornado"],   # 4 [official]
        "Electro Giant Bowler": ["Electro Giant", "Bowler", "Baby Dragon", "Goblin Demolisher", "Goblin Hut", "Lightning", "Tornado", "Barbarian Barrel"],   # 5 [played 4.3K]
        "Electro Giant Golden Knight": ["Electro Giant", "Golden Knight", "Phoenix", "Bomber", "Cannon", "Lightning", "Tornado", "Barbarian Barrel"],   # 4 [official: Classic Champion deck "GK Nado"]
    },
    "Royal Hogs Recruits": {
        "Royal Hogs Recruits Berserker": ["Royal Hogs", "Royal Recruits", "Flying Machine", "Zappies", "Goblin Cage", "Berserker", "Barbarian Barrel", "Arrows"],   # 2 [played 1.1K]
        "Royal Hogs Recruits Golden Knight": ["Royal Hogs", "Royal Recruits", "Golden Knight", "Flying Machine", "Zappies", "Goblin Cage", "Arrows", "Barbarian Barrel"],   # 2 [played 27.5K]
        "Royal Hogs EQ": ["Royal Hogs", "Earthquake", "Archer Queen", "Royal Delivery", "Cannon", "Skeletons", "Ice Spirit", "The Log"],   # 7 [official: the game's Classic Deck "RHogs AQ"; trained to 25683 with Musketeer for the Archer Queen and Goblins for Skeletons]
    },
    "Elixir Golem": {
        "Elixir Golem Night Witch": ["Elixir Golem", "Battle Healer", "Electro Dragon", "Elite Barbarians", "Inferno Dragon", "Night Witch", "Rage", "Arrows"],   # 1 [played: the Clash Royale wiki's Elixir Golem Ebarbs Rage]
        "Elixir Golem Monk": ["Elixir Golem", "Monk", "Battle Healer", "Electro Dragon", "Elite Barbarians", "Night Witch", "Rage", "Arrows"],   # 2 [official: the game's Classic Champion deck "Monk E-Drag"]
        "Elixir Golem Goblin Curse": ["Elixir Golem", "Skeleton King", "Night Witch", "Witch", "Skeleton Army", "Goblin Curse", "Lightning", "Arrows"],   # 6 [played 98.3K on 2026-12-07; 94.5K on 2026-12-12; trained to 25683 with Battle Healer for the Skeleton King]
        "Double Golem": ["Elixir Golem", "Golem", "Witch", "Mini P.E.K.K.A", "Inferno Dragon", "Goblin Curse", "Arrows", "Zap"],   # 4 [played 20.9K]
    },
    # new families: the first list is the family's main list
    "Ram Rider Rush": {
        "Ram Rider Rush": ["Ram Rider", "Bandit", "Lumberjack", "Musketeer", "Ice Golem", "Minions", "Giant Snowball", "Barbarian Barrel"],   # [official]
        "PEKKA Ram Rider": ["Ram Rider", "P.E.K.K.A", "Bandit", "Electro Wizard", "Firecracker", "Minions", "Poison", "Arrows"],   # 5 [official]
        "Ram Rider Boss Bandit": ["Ram Rider", "Boss Bandit", "Executioner", "Ronin", "Royal Ghost", "Giant Snowball", "Lightning", "Barbarian Barrel"],   # 5 [played 7.8K]
    },
    "Giant Skeleton Battle Ram": {
        "Giant Skeleton Battle Ram": ["Giant Skeleton", "Battle Ram", "Bandit", "Lumberjack", "Electro Wizard", "Mother Witch", "Furnace", "Heal Spirit"],   # [played 49.1K]
        "Giant Skeleton Ronin": ["Giant Skeleton", "Battle Ram", "Ronin", "Lumberjack", "Electro Wizard", "Royal Ghost", "Furnace", "Arrows"],   # 3 [played 1.4K]
        "Giant Skeleton Balloon": ["Giant Skeleton", "Balloon", "Miner", "Fisherman", "Hunter", "Bats", "Skeletons", "Giant Snowball"],   # 7 [official]
        "Giant Skeleton Graveyard": ["Giant Skeleton", "Graveyard", "Ice Wizard", "Dark Prince", "Mega Minion", "Goblin Hut", "Tornado", "Poison"],   # 7 [official]
    },
    "Rune Giant Berserker": {
        "Rune Giant Berserker": ["Rune Giant", "Berserker", "Dart Goblin", "Musketeer", "Baby Dragon", "Bats", "Fireball", "The Log"],   # [official]
        "Rune Giant Lumberjack": ["Rune Giant", "Berserker", "Dart Goblin", "Lumberjack", "Baby Dragon", "Bats", "Fireball", "The Log"],   # 1 [official]
        "Rune Giant Elite Barbarians": ["Rune Giant", "Elite Barbarians", "Goblin Demolisher", "Inferno Dragon", "Skeleton Dragons", "Tombstone", "Freeze", "Arrows"],   # 7 [played 2.4K]
    },
    "Bush Bait": {
        "Bush Bait": ["Suspicious Bush", "Skeleton Barrel", "Rascals", "Dart Goblin", "Royal Ghost", "Goblins", "Rocket", "The Log"],   # [played 49.9K]
        "Bush Bait Freeze": ["Suspicious Bush", "Skeleton Barrel", "Rascals", "Dart Goblin", "Royal Ghost", "Goblins", "Freeze", "The Log"],   # 1 [played 16K]
        "Bush Hyperbait": ["Suspicious Bush", "Skeleton Barrel", "Rascals", "Dart Goblin", "Wall Breakers", "Goblin Gang", "Mini P.E.K.K.A", "The Log"],   # 3 [played 21.9K]
        "Hyperbait Vines": ["Skeleton Barrel", "Rascals", "Dart Goblin", "Wall Breakers", "Goblin Gang", "Royal Ghost", "Vines", "The Log"],   # 3 [played 2K]
    },
    "Minion Giant Control": {
        "Minion Giant Control": ["Minion Giant", "Ice Wizard", "Knight", "Bats", "Skeletons", "Cannon", "Lightning", "Barbarian Barrel"],   # [played 250.8K]
        "Minion Giant Fireball": ["Minion Giant", "Ice Wizard", "Knight", "Bats", "Skeletons", "Cannon", "Fireball", "Barbarian Barrel"],   # 1 [played 93.4K]
        "Minion Giant Poison": ["Minion Giant", "Ice Wizard", "Knight", "Baby Dragon", "Skeletons", "Goblin Cage", "Poison", "Barbarian Barrel"],   # 3 [played 10.4K]
    },
    "Goblin Drill Cycle": {
        "Goblin Drill Cycle": ["Goblin Drill", "Knight", "Goblin Demolisher", "Skeletons", "Fire Spirit", "Tesla", "Poison", "The Log"],   # [played 12.2K]
        "Goblin Drill Cannon": ["Goblin Drill", "Knight", "Goblin Demolisher", "Skeletons", "Fire Spirit", "Cannon", "Poison", "The Log"],   # 1 [played 1.1K]
        "Goblin Drill Mirror": ["Goblin Drill", "Knight", "Bowler", "Furnace", "Goblin Hut", "Mirror", "Barbarian Barrel", "Giant Snowball"],   # 6 [played 18.3K]
    },
    "Giant Graveyard": {
        "Giant Graveyard": ["Giant", "Graveyard", "Witch", "Bowler", "Mini P.E.K.K.A", "Minions", "Giant Snowball", "Arrows"],   # [played 743: the Clash Royale wiki's Giant Graveyard]
        "Giant Graveyard Zappies": ["Giant", "Graveyard", "Witch", "Bowler", "Zappies", "Minions", "Giant Snowball", "Arrows"],   # 1 [played 1.7K: RoyaleTracker's most played]
        "Giant Graveyard Guards": ["Giant", "Graveyard", "Witch", "Bowler", "Zappies", "Guards", "Giant Snowball", "Arrows"],   # 2 [played 895]
    },
}
# The first update of run3 that trained on the families (stage 7): a saved AI from before it knows
# the 20 archetypes' main lists only; one from then on plays every list as it is now, the champion
# lists it never trained on too (user 2026-12-12: the stage 7 AIs play the current decks).
FAMILIES_FROM = 21530


def knows_families(who) -> bool:
    """Whether a saved AI knows the deck families, by its file's name (snap_025450.pt,
    run3_stage7_passed_snap025450.pt: saved after update 25449): from FAMILIES_FROM on. That number is
    run3's: a later run's AIs (runs/run5/..., run5_...) and a file with no update number (one taught on
    human games) know them all. (2026-12-25: these were taken for old ones, so an AI-against-AI match
    gave one side 20 of the 27 decks.) No saved AI ("heuristic"): False."""
    import re
    path = str(who).replace("\\", "/")
    name = path.rsplit("/", 1)[-1]
    if not name.endswith(".pt"):
        return False
    run = re.search(r"(?:^|/)run(\d+)", path[:-len(name)] if not re.match(r"run\d", name) else name)
    if run and int(run.group(1)) > 3:
        return True
    m = re.search(r"(?:snap_?|update_?)0*(\d+)", name)
    return not m or int(m.group(1)) - 1 >= FAMILIES_FROM


# family -> {list name: cards}, the main list first
FAMILIES = {f: ({f: ARCHETYPES[f], **ls} if f in ARCHETYPES else dict(ls)) for f, ls in FAMILY_LISTS.items()}
# every list by its name, and the family each belongs to
LISTS = {n: d for ls in FAMILIES.values() for n, d in ls.items()}
FAMILY_OF = {n: f for f, ls in FAMILIES.items() for n in ls}
CHAMPIONS = ("Archer Queen", "Boss Bandit", "Goblinstein", "Golden Knight", "Little Prince", "Mighty Miner", "Monk", "Skeleton King")


# A family's name as shown (the viewer, reports): a broader one where its lists go beyond the main
# list's own style (user 2026-12-07: "Hog EQ" also holds Hog Exenado, "LavaLoon" Lava Clone without a
# Balloon). Only what is shown: the logs, exams and pass marks keep the family's own key, so a run's
# history stays one line. A family not named here is shown as itself.
FAMILY_NAMES = {
    "Hog 2.6 Cycle": "Hog Cycle",
    "Hog EQ": "Hog Control",
    "Classic Log Bait": "Log Bait",
    "X-Bow 3.0": "X-Bow",
    "LavaLoon": "Lava Hound",
    "Miner WB": "Miner",
    "PEKKA Bridge Spam": "Bridge Spam",
    "Royal Giant Fisherman": "Royal Giant",
    "Splashyard": "Graveyard Control",
    "Giant Double Prince": "Giant Beatdown",
    "Mega Knight Miner": "Mega Knight",
    "Goblin Giant Sparky": "Goblin Giant",
    "Lumberloon Freeze": "Balloon",
    "Royal Hogs Recruits": "Royal Hogs",
    "Ram Rider Rush": "Ram Rider",
    "Giant Skeleton Battle Ram": "Giant Skeleton",
    "Rune Giant Berserker": "Rune Giant",
    "Bush Bait": "Hyperbait",
    "Minion Giant Control": "Minion Giant",
    "Goblin Drill Cycle": "Goblin Drill",
}

# A list's name as shown (the viewer: battles, replays, a family's lists), where its own name doesn't tell
# it apart from the family's other lists (user 2026-12-07: "Hog EQ" and "Hog-Quake" sounded the same):
# each named by the cards that set it apart. Only what is shown: the logs keep the list's own key. A
# list not named here is shown as itself.
LIST_NAMES = {
    "Hog EQ": "Hog EQ Classic",
    "Hog EQ Royal Delivery": "Hog EQ Knight Cannon",
    "Hog-Quake": "Hog EQ Inferno Tower",
    "LavaLoon": "LavaLoon Classic",
    "Lava Spirit Empress": "Lava Dark Prince",
    "Miner WB": "Miner WB Magic Archer",
    "PEKKA Bridge Spam": "PEKKA Bridge Spam Royal Ghost",
    "Royal Giant Fisherman": "Royal Giant Fisherman Lightning",
    "Royal Giant Fisher Hunter": "Royal Giant Fisherman Fireball",
    "Splashyard": "Splashyard Tombstone",
    "Mortar Bait": "Mortar Bait Musketeer",
    "Giant Double Prince": "Giant Double Prince Electro Wizard",
    "Mega Knight Miner": "Mega Knight Miner Zap",
    "Giant Sparky": "Giant Sparky Mini PEKKA",
    "Three Musketeers": "Three Musketeers Battle Ram",
    "Goblin Giant Sparky": "Goblin Giant Sparky Cage",
    "Lumberloon Freeze": "Lumberloon Freeze Baby Dragon",
    "Electro Giant": "Electro Giant Mother Witch",
    "Electro Giant Bowler": "Electro Giant Demolisher",
    "Royal Hogs Recruits": "Royal Hogs Recruits Fireball",
    "Elixir Golem": "Elixir Golem Zap",
    "Giant Skeleton Battle Ram": "Giant Skeleton Bandit",
    "Rune Giant Berserker": "Rune Giant Musketeer",
    "Bush Bait": "Bush Bait Rocket",
    "Minion Giant Control": "Minion Giant Lightning",
    "Goblin Drill Cycle": "Goblin Drill Tesla",
    "Giant Graveyard": "Giant Graveyard Mini PEKKA",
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


def changes_in(run: str) -> list:
    """DECK_CHANGES for a run by its name: their update numbers are run3's, so a later run (run5) has none."""
    import re
    m = re.match(r"run(\d+)", str(run))
    return [] if m and int(m.group(1)) > 3 else DECK_CHANGES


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
        return spec                                # ("families" too: its lists are from after every change)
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
    # the game's 3 special slots (user 2026-12-14): 2 evolutions + 1 hero/champion, or 2 heroes/champions
    # + 1 evolution - so up to 2 champions. (Until 2026-12-18 this said one, the game's old rule.)
    champions = sum(1 for c in deck if data.card(c).get("Rarity") == "Champion")
    if champions > 2:
        raise DeckError("at most two champions per deck")
    return deck


def random_deck(data, rng: random.Random) -> list[str]:
    """A random legal deck: 8 distinct in-use cards, at most two champions."""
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

# The special forms each list plays: {list: {"evo": [cards in an evo slot], "hero": [cards in a hero slot],
# "tower": tower troop}}, display names. User 2026-12-18: every list fills its 3 special slots (2 evos + 1
# hero/champion or 1 evo + 2 heroes/champions) with the real picks, tower troop on top. Each list's most
# played version among every legal fill of its slots (DeckShop usage pages, last 7 days, 2026-12-18; the
# comment is its appearances; experiments/forms_1218: picks.json, picks_table.md), tower troop the most
# played for that version (the Tower Princess unless named). User 2026-12-18: every evolution, hero and
# tower troop at least once (as with base cards): the few that no top version holds go where a real
# version has them (comments), the Royal Chef on the 3 lists where it is a close 2nd; the 10 lists no one
# plays now with any forms get each card in the form the other lists give it most. The game's own Classic
# decks (predefined_decks.csv) carry one evolution each; 7 of their 9 are inside these picks. Must obey the 3 special slots (special_slots_ok, checked when a deck is built).
LIST_FORMS: dict[str, dict] = {
    "Hog 2.6 Cycle": {"evo": ["Skeletons", "Cannon"], "hero": ["Musketeer"]},   # 946.7K
    "Classic Log Bait": {"evo": ["Goblin Barrel", "Ice Spirit"], "hero": ["Knight"]},   # 127.2K, its 2nd most played (top: evo Princess, 860.4K): the evo Ice Spirit's list
    "Golem Beatdown": {"evo": ["Baby Dragon", "Lumberjack"], "hero": ["Mega Minion"]},   # 1.3K
    "X-Bow 3.0": {"evo": ["Tesla", "Archers"], "hero": ["Knight"]},   # 243.8K
    "LavaLoon": {"evo": ["Barbarians"], "hero": ["Balloon", "Mega Minion"]},   # 759
    "Miner WB": {"evo": ["Wall Breakers", "Valkyrie"], "hero": ["Magic Archer"]},   # 25.0K
    "PEKKA Bridge Spam": {"evo": ["Battle Ram", "Royal Ghost"], "hero": ["Electro Wizard"]},   # 41.8K
    "Royal Giant Fisherman": {"evo": ["Royal Giant", "Hunter"]},   # 11.0K
    "Splashyard": {"evo": ["Baby Dragon"], "hero": ["Ice Wizard", "Tombstone"]},   # 146.2K
    "Mortar Bait": {"evo": ["Mortar", "Skeleton Barrel"], "hero": ["Knight"]},   # 10.9K
    "Giant Double Prince": {"evo": ["Zap"], "hero": ["Giant", "Mega Minion"]},   # 924
    "Mega Knight Miner": {"evo": ["Mega Knight", "Skeleton Barrel"]},   # 22.7K
    "Giant Sparky": {"evo": ["Minion Horde", "Zap"], "hero": ["Giant"]},   # 12.1K
    "Three Musketeers": {"evo": ["Battle Ram", "Minion Horde"], "hero": ["Ice Golem"]},   # 179
    "Goblin Giant Sparky": {"evo": ["Goblin Giant", "Goblin Cage"], "hero": ["Mega Minion"]},   # 509
    "Lumberloon Freeze": {"evo": ["Baby Dragon", "Inferno Dragon"], "hero": ["Balloon"]},   # 39.6K
    "Electro Giant": {"evo": ["Electro Giant", "Inferno Dragon"], "hero": ["Dark Prince"]},   # 55
    "Royal Hogs Recruits": {"evo": ["Royal Recruits", "Goblin Cage"], "hero": ["Barbarian Barrel"]},   # 7.2K
    "Elixir Golem": {"evo": ["Electro Dragon", "Inferno Dragon"]},   # 12.3K
    "Hog EQ": {"evo": ["Firecracker", "Tesla"], "hero": ["Valkyrie"]},   # 136.8K
    "Hog 2.8 Cycle": {"evo": ["Musketeer", "Cannon"], "hero": ["Knight"]},   # 1.1K
    "Hog EQ Royal Delivery": {"evo": ["Firecracker", "Cannon"], "hero": ["Knight"]},   # 7.5K
    "Hog EQ Valkyrie Delivery": {"evo": ["Firecracker", "Tesla"], "hero": ["Valkyrie"]},   # 13.3K
    "Hog-Quake": {"evo": ["Valkyrie", "Archers"], "hero": ["Barbarian Barrel"]},   # 101
    "Hog Exenado": {"evo": ["Executioner", "Valkyrie"], "hero": ["Goblins"]},   # 140.1K
    "Hog Mortar Mighty Miner": {"evo": ["Mortar", "Musketeer"]},   # 1.3K
    "Hog EQ Mighty Miner": {"evo": ["Firecracker", "Cannon"]},   # 220.8K
    "Log Bait Valkyrie": {"evo": ["Goblin Barrel", "Princess"], "hero": ["Valkyrie"]},   # 142.8K
    "Log Bait Dart Goblin": {"evo": ["Goblin Barrel", "Dart Goblin"], "hero": ["Knight"]},   # 844
    "Prince Bait": {"evo": ["Goblin Barrel", "Dart Goblin"]},   # 12.0K
    "Mirror Bait": {"evo": ["Goblin Barrel", "Furnace"], "hero": ["Bowler"]},   # 44
    "Golem Pump": {"evo": ["Baby Dragon", "Lumberjack"], "hero": ["Mega Minion"]},   # 234
    "Golem Guards Poison": {"evo": ["Lumberjack", "Zap"], "hero": ["Mega Minion"]},   # 143
    "Golem Phoenix": {"evo": ["Elite Barbarians", "Zap"], "hero": ["Mini P.E.K.K.A"], "tower": "Royal Chef"},   # 101.9K; Royal Chef a close 2nd (85.5K)
    "Golem Little Prince": {"evo": ["Electro Dragon", "Barbarians"], "tower": "Dagger Duchess"},   # 460; towers (user 2026-12-18): each tower troop on the 3 lists where its share is highest, battle counts aside - Dagger Duchess 26.3% (170 of 647)
    "Golem Miner Goblin Curse": {"evo": ["Inferno Dragon", "Skeleton Army"]},   # 183.8K
    "Ice Bow": {"evo": ["Tesla", "Archers"], "hero": ["Ice Golem"]},   # 8.7K
    "X-Bow Mega Minion": {"evo": ["Tesla", "Archers"], "hero": ["Mega Minion"]},   # 7
    "X-Bow Little Prince": {"evo": ["Tesla", "Knight"]},   # 1.5K
    "X-Bow Archer Queen": {"evo": ["Tesla", "Knight"]},   # 22.0K
    "LavaLoon Void": {"evo": ["Barbarians"], "hero": ["Balloon", "Mega Minion"]},   # 15
    "LavaLoon Spirit Empress": {"evo": ["Valkyrie", "Zap"], "hero": ["Balloon"]},   # 2.5K
    "Lava Spirit Empress": {"evo": ["Goblin Cage", "Zap"], "hero": ["Dark Prince"]},   # 10.2K
    "Lava Miner Skeleton King": {"evo": [], "hero": ["Tombstone"]},   # 156
    "Lava Miner Goblin Curse": {"evo": ["Barbarians", "Zap"], "hero": ["Tombstone"]},   # 23.7K
    "Lava Clone": {"evo": ["Baby Dragon", "Lumberjack"]},   # 139
    "Miner WB Cycle": {"evo": ["Wall Breakers", "Dart Goblin"], "hero": ["Ice Golem"], "tower": "Cannoneer"},   # 237; Cannoneer 4.0% (10 of 248)
    "PEKKA Bridge Spam Dark Prince": {"evo": ["P.E.K.K.A", "Battle Ram"], "hero": ["Electro Wizard"]},   # 5.0K
    "Bridge Spam Cannon Cart": {"evo": ["Battle Ram", "Royal Ghost"], "hero": ["Electro Wizard"], "tower": "Cannoneer"},   # 80; Cannoneer 8.0% (7 of 87), its highest share
    "Bridge Spam Archer Queen": {"evo": ["Battle Ram", "Elite Barbarians"]},   # 244
    "Royal Giant Fisher Hunter": {"evo": ["Royal Giant", "Hunter"]},   # 236
    "Royal Giant Furnace": {"evo": ["Royal Giant", "Furnace"], "hero": ["Electro Wizard"]},   # 264
    "Royal Giant Monk": {"evo": ["Royal Giant", "Hunter"]},   # 895
    "Splashyard Bomb Tower": {"evo": ["Baby Dragon", "Knight"], "hero": ["Ice Wizard"]},   # 3.4K
    "Graveyard Control Goblin Cage": {"evo": ["Knight", "Goblin Cage"], "hero": ["Ice Wizard"]},   # 39.5K
    "Splashyard Cannon Cart": {"evo": ["Baby Dragon", "Goblin Cage"], "hero": ["Ice Wizard"]},   # 103
    "Mortar Miner Rascals": {"evo": ["Mortar", "Minion Horde"], "tower": "Cannoneer"},   # 193; Cannoneer 4.5% (9 of 202)
    "Mortar Bait Berserker": {"evo": ["Mortar", "Skeleton Barrel"], "hero": ["Berserker"]},   # 58.4K
    "Mortar Bait Demolisher": {"evo": ["Mortar", "Skeleton Barrel"], "hero": ["Ice Wizard"]},   # 5.6K
    "Mortar Bait Ronin": {"evo": ["Mortar", "Skeleton Barrel"], "hero": ["Goblins"]},   # 5.1K
    "Mortar Goblinstein": {"evo": ["Mortar", "Minion Horde"]},   # 17.3K
    "Giant Prince Electro Dragon": {"evo": ["Giant", "Electro Dragon"], "hero": ["Mega Minion"]},   # 181
    "Giant Double Prince Magic Archer": {"evo": ["Archers"], "hero": ["Giant", "Dark Prince"]},   # 8
    "Mega Knight Miner Snowball": {"evo": ["Mega Knight", "Skeleton Barrel"]},   # 2.6K
    "Mega Knight Goblin Hut": {"evo": ["Inferno Dragon", "Skeleton Barrel"]},   # 15
    "Giant Sparky Goblin Barrel": {"evo": ["Goblin Barrel", "Minion Horde"], "hero": ["Ice Wizard"]},   # 56
    "Three Musketeers Lumberjack": {"evo": ["Lumberjack", "Minion Horde"], "hero": ["Ice Golem"]},   # 70
    "Three Musketeers Bandit": {"evo": ["Valkyrie", "Minion Horde"], "hero": ["Barbarian Barrel"]},   # 22
    "Giant Three Musketeers": {"evo": ["Battle Ram", "Minion Horde"], "hero": ["Giant"]},   # 1.6K
    "Three Musketeers Golden Knight": {"evo": ["Elite Barbarians", "Royal Ghost"]},   # 625
    "Three Musketeers Monk": {"evo": ["Elite Barbarians", "Knight"]},   # 42.2K
    "Goblin Giant Sparky Rage": {"evo": ["Goblin Giant", "Wizard"], "hero": ["Mini P.E.K.K.A"]},   # 63
    "Goblin Giant PEKKA Machine": {"evo": ["Goblin Giant", "P.E.K.K.A"], "hero": ["Electro Wizard"], "tower": "Royal Chef"},   # 3.9K; Royal Chef a close 2nd (2.2K)
    "Goblin Giant Demolisher": {"evo": ["Goblin Giant", "Goblin Cage"], "hero": ["Knight"], "tower": "Dagger Duchess"},   # 165; Dagger Duchess 24.3% (53 of 218)
    "Lumberloon Freeze Electro Dragon": {"evo": ["Lumberjack", "Electro Dragon"], "hero": ["Balloon"]},   # 36.4K
    "PEKKA Lumberloon Freeze": {"evo": ["P.E.K.K.A", "Electro Dragon"], "hero": ["Balloon"]},   # 9.6K
    "Lumberloon Freeze Phoenix": {"evo": ["Lumberjack", "Baby Dragon"], "hero": ["Balloon"]},   # 4.4K
    "Lumberloon Cycle": {"evo": ["Lumberjack", "Musketeer"], "hero": ["Balloon"]},   # 7.4K
    "Electro Giant Phoenix": {"evo": ["Bomber"], "hero": ["Bowler", "Knight"]},   # 151
    "Electro Giant Bowler": {"evo": ["Electro Giant", "Baby Dragon"], "hero": ["Bowler"]},   # 6.6K
    "Electro Giant Golden Knight": {"evo": ["Electro Giant", "Bomber"]},   # 4.1K
    "Royal Hogs Recruits Berserker": {"evo": ["Royal Hogs", "Royal Recruits"], "hero": ["Berserker"]},   # 1.1K
    "Royal Hogs Recruits Golden Knight": {"evo": ["Royal Recruits", "Goblin Cage"]},   # 78.3K
    "Royal Hogs EQ": {"evo": ["Royal Hogs", "Cannon"]},   # 632.6K
    "Elixir Golem Night Witch": {"evo": ["Electro Dragon", "Elite Barbarians"]},   # 87
    "Elixir Golem Monk": {"evo": ["Electro Dragon", "Elite Barbarians"]},   # 290
    "Elixir Golem Goblin Curse": {"evo": ["Witch", "Skeleton Army"]},   # 110.9K
    "Double Golem": {"evo": ["Witch", "Inferno Dragon"], "hero": ["Mini P.E.K.K.A"], "tower": "Royal Chef"},   # 11.4K; Royal Chef a close 2nd (7.5K)
    "Ram Rider Rush": {"evo": ["Lumberjack", "Giant Snowball"], "hero": ["Musketeer"]},   # 27
    "PEKKA Ram Rider": {"evo": ["P.E.K.K.A", "Firecracker"], "hero": ["Electro Wizard"], "tower": "Dagger Duchess"},   # 1
    "Ram Rider Boss Bandit": {"evo": ["Executioner", "Giant Snowball"]},   # 8.8K
    "Giant Skeleton Battle Ram": {"evo": ["Battle Ram", "Lumberjack"], "hero": ["Electro Wizard"]},   # 17.4K
    "Giant Skeleton Ronin": {"evo": ["Battle Ram", "Lumberjack"], "hero": ["Electro Wizard"]},   # 974
    "Giant Skeleton Balloon": {"evo": ["Hunter", "Bats"], "hero": ["Balloon"]},   # 270
    "Rune Giant Elite Barbarians": {"evo": ["Elite Barbarians", "Inferno Dragon"], "hero": ["Tombstone"]},   # 3.3K
    "Bush Bait": {"evo": ["Skeleton Barrel", "Royal Ghost"], "hero": ["Goblins"]},   # 67.6K
    "Bush Bait Freeze": {"evo": ["Skeleton Barrel", "Dart Goblin"], "hero": ["Goblins"]},   # 18.9K
    "Bush Hyperbait": {"evo": ["Skeleton Barrel", "Wall Breakers"], "hero": ["Mini P.E.K.K.A"]},   # 19.7K
    "Hyperbait Vines": {"evo": ["Skeleton Barrel", "Wall Breakers"]},   # 3.3K
    "Minion Giant Control": {"evo": ["Bats", "Cannon"], "hero": ["Ice Wizard"]},   # 159.9K
    "Minion Giant Fireball": {"evo": ["Bats", "Cannon"], "hero": ["Ice Wizard"]},   # 81.5K
    "Minion Giant Poison": {"evo": ["Knight", "Goblin Cage"], "hero": ["Ice Wizard"]},   # 3.6K
    "Goblin Drill Cycle": {"evo": ["Goblin Drill", "Tesla"], "hero": ["Knight"]},   # 13.5K
    "Goblin Drill Cannon": {"evo": ["Goblin Drill", "Cannon"], "hero": ["Knight"]},   # 849
    "Goblin Drill Mirror": {"evo": ["Goblin Drill", "Mirror"], "hero": ["Bowler"]},   # 6.1K
    "Giant Graveyard": {"evo": ["Witch", "Giant Snowball"], "hero": ["Bowler"]},   # 54.5K
    "Giant Graveyard Zappies": {"evo": ["Witch", "Giant Snowball"], "hero": ["Bowler"]},   # 19.7K
    "Giant Graveyard Guards": {"evo": ["Witch", "Giant Snowball"], "hero": ["Bowler"]},   # 184.5K
    "PEKKA Bridge Spam Wizard": {"evo": ["Battle Ram", "Royal Ghost"], "hero": ["Wizard"]},   # 1.3K (the hero Wizard's list)
    "Miner Poison Control": {"evo": ["Bats", "Ice Spirit"], "hero": ["Valkyrie"]},   # no version played now: each card in the form the other lists give it most
    "Miner Poison Magic Archer": {"evo": ["Tesla", "Zap"], "hero": ["Electro Wizard"]},   # no version played now: each card in the form the other lists give it most
    "Royal Giant Huts": {"evo": ["Royal Giant", "Archers"], "hero": ["Goblins"]},   # no version played now: each card in the form the other lists give it most
    "Bowler Graveyard": {"evo": ["Baby Dragon"], "hero": ["Ice Wizard", "Bowler"]},   # no version played now: each card in the form the other lists give it most
    "Skeleton King Graveyard": {"evo": [], "hero": ["Ice Wizard"]},   # no version played now: each card in the form the other lists give it most
    "Giant Witch": {"evo": ["Witch", "Zap"], "hero": ["Mega Minion"]},   # no version played now: each card in the form the other lists give it most
    "Miner Balloon": {"evo": ["Inferno Dragon", "Zap"], "hero": ["Balloon"]},   # no version played now: each card in the form the other lists give it most
    "Giant Skeleton Graveyard": {"evo": [], "hero": ["Ice Wizard", "Mega Minion"]},   # no version played now: each card in the form the other lists give it most
    "Rune Giant Lumberjack": {"evo": ["Lumberjack", "Baby Dragon"], "hero": ["Berserker"]},   # no version played now: each card in the form the other lists give it most
    "Rune Giant Berserker": {"evo": ["Dart Goblin", "Baby Dragon"], "hero": ["Berserker"]},   # no version played now: each card in the form the other lists give it most
}


def special_slots_ok(data, deck: list[str], evo: list[str], hero: list[str]) -> bool:
    """The game's 3 special slots (user 2026-12-14; loadout.toml: an evo slot, a hero slot and a flex
    slot): 2 evolutions + 1 hero/champion, or 2 heroes/champions + 1 evolution. Champions take the
    hero side. Each marked card is in the deck, once, and has that form."""
    champs = [c for c in deck if data.card(c).get("Rarity") == "Champion"]
    if len(set(evo) | set(hero)) != len(evo) + len(hero) or not set(evo + hero) <= set(deck):
        return False
    if any(data.evo_cycles(c) <= 0 for c in evo) or set(hero) & set(champs):
        return False
    e, h = len(evo), len(hero) + len(champs)
    return (e <= 2 and h <= 1) or (e <= 1 and h <= 2)


def list_forms(data, name: str, cards: list[str]) -> tuple[dict, str]:
    """A list's special forms as a battle takes them: ({internal card: "e" | "h"}, tower troop
    display name or ""), from LIST_FORMS; ({}, "") for a list with none. cards: the list's
    internal names (its marks must be on them and obey the 3 special slots)."""
    f = LIST_FORMS.get(name)
    if not f:
        return {}, ""
    evo = to_internal(data, f.get("evo", []))
    hero = to_internal(data, f.get("hero", []))
    if not special_slots_ok(data, cards, evo, hero):
        raise DeckError(f"{name}: forms {f} break the 3 special slots or name cards not in the list")
    tower = f.get("tower", "")
    if tower:
        tower_row(tower)                        # (an unknown name: DeckError)
    return {**{c: "e" for c in evo}, **{c: "h" for c in hero}}, tower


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
    name: str = ""                   # the list's own name where the label is its family's (DeckStage "families")
    forms: dict = field(default_factory=dict)   # its special slots: {internal card: "e" | "h"} (LIST_FORMS)


def _entry(data, label: str, names: list[str], list_name: str, name: str = "") -> DeckEntry:
    """A named list's DeckEntry: its cards checked, its special forms and tower troop (LIST_FORMS;
    a list without its own tower troop plays its family's, ARCHETYPE_TOWERS)."""
    cards = validate(data, to_internal(data, names))
    forms, tower = list_forms(data, list_name, cards)
    return DeckEntry(cards, "archetype", label, tower=tower or ARCHETYPE_TOWERS.get(label, ""), name=name, forms=forms)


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
            self.add(_entry(self.data, label, names, label))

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


HUMAN_LABEL = "Human decks"             # (what results are kept by: one line for all of them)
HUMAN_CAP = 300                         # a deck is drawn as often as it was played, counted up to this many times


def held_back(cards) -> bool:
    """Is this human deck (internal names) kept out of training, for the exam on decks it never trained on? One in 20, by
    the cards alone, so the same ones whatever the list holds; never one of our own lists' decks (LISTS)."""
    import hashlib
    return int(hashlib.sha1("|".join(sorted(cards)).encode()).hexdigest(), 16) % 20 == 0


def human_decks(data, which: str = "all") -> list:
    """The decks of rl/human_decks.json (tools/human_decks.py) as DeckEntry's, .weight how often each is drawn. which:
    "train", "held" (held_back, and not one of our own lists) or "all"."""
    if which not in ("train", "held", "all"):
        raise DeckError(f"human:{which}: train, held or all")
    d = json.loads((Path(__file__).with_name("human_decks.json")).read_text(encoding="utf-8"))
    ours = {frozenset(to_internal(data, cards)) for cards in LISTS.values()}
    out = []
    for n, at, marks, tower in d["decks"]:
        cards = [d["cards"][i] for i in at]
        if which != "all" and (held_back(cards) and frozenset(cards) not in ours) != (which == "held"):
            continue
        out.append(DeckEntry(validate(data, cards), "human", HUMAN_LABEL, weight=float(min(n, HUMAN_CAP)), tower=d["towers"][tower],
                             forms={c: m for c, m in zip(cards, marks) if m != "-"}))
    return out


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
      "families:A|B|C"             each side draws a deck family (FAMILIES), then one of its lists:
      "families"                   all of them. A deck's label is its family's name (what results,
                                   pass marks and shares are kept by), its .name the list's own.
                                   An opponent from before these lists (sample(frozen=True): a
                                   saved AI older than stage 7, see knows_families) is given
                                   the main list of one of the 20 archetypes, the decks it knows
      "human:train"                each side draws a deck people play (human_decks), as often as they do;
      "human:held"                 those kept out of training; "human:all"
    """
    spec: str
    decks: list[DeckEntry] = field(default_factory=list)
    mirror: bool = False
    theirs: list[DeckEntry] = field(default_factory=list)      # "vs": the opponent's decks
    weights: list[float] | None = None     # how often each of `decks` is drawn (None: all alike)
    # training only, "archetypes": how often each pairing is drawn, [(learning side's deck, the
    # other's, weight)]; when set it replaces `weights`
    pair_weights: list | None = None
    # "families": {family: its lists, the main one first} (each labelled with the family, .name the
    # list's own), and `decks` = their main lists; mains: those of the 20 archetypes
    lists: dict = field(default_factory=dict)
    mains: list[DeckEntry] = field(default_factory=list)
    # training only, "families": {list name: how often it is drawn inside its family for the learning
    # side's deck} (train_selfplay --list-focus); None or a family left out: its lists alike
    list_weights: dict | None = None
    _rest: tuple = (None, [])        # (the families the pairing shares leave out as an opponent's: see sample)
    # "human": the draw's weights added up; training only, "families": (a "human" stage, the share of the battles whose
    # decks both come from it instead: train_selfplay --human-share)
    drawn: list | None = None
    human: tuple | None = None

    @classmethod
    def parse(cls, spec: str, data) -> "DeckStage":
        kind, _, rest = spec.partition(":")
        kind, _, era = kind.partition("@")         # (an exam's era tag: that era's lists, see era_spec)
        known = lists_at(int(era)) if era else LISTS       # (any family list by its name; none named: the 20 archetypes)
        if kind == "pool":
            return cls(spec)
        if kind == "human":
            from itertools import accumulate
            decks = human_decks(data, rest.strip() or "all")
            return cls(spec, decks, drawn=list(accumulate(d.weight for d in decks)))
        if kind == "families":
            labels = [x.strip() for x in rest.split("|") if x.strip()] or list(FAMILIES)
            missing = [lb for lb in labels if lb not in FAMILIES]
            if missing:
                raise DeckError(f"unknown deck families {missing}; known: {sorted(FAMILIES)}")
            lists = {f: [_entry(data, f, cards, n, name=n) for n, cards in FAMILIES[f].items()] for f in labels}
            decks = [lists[f][0] for f in labels]
            return cls(spec, decks, lists=lists, mains=[d for d in decks if d.label in ARCHETYPES])
        if kind not in ("mirror", "archetypes", "vs"):
            raise DeckError(f"unknown deck stage {spec!r} "
                            "(pool | mirror:NAMES | archetypes[:NAMES] | vs:NAMES/NAMES | families[:NAMES] | human:train|held|all)")

        def entries(part):
            labels = [s.strip() for s in part.split("|") if s.strip()] or list(ARCHETYPES)
            missing = [lb for lb in labels if lb not in known]
            if missing:
                raise DeckError(f"unknown archetypes {missing}; known: {sorted(known)}")
            return [_entry(data, lb, known[lb], lb) for lb in labels]

        if kind == "vs":
            mine, slash, theirs = rest.partition("/")
            if not slash:
                raise DeckError(f"deck stage {spec!r}: vs:MINE/THEIRS")
            return cls(spec, entries(mine), theirs=entries(theirs))
        return cls(spec, entries(rest), mirror=kind == "mirror")

    def sample(self, rng: random.Random, side: int = 0, frozen: bool = False):
        """(deck0, deck1); `side`: the learning side's team (only "vs" and "families" tell the sides
        apart). frozen ("families"): the opponent is from before these lists (see the top)."""
        if not self.decks:
            return None
        if self.drawn:
            return tuple(rng.choices(self.decks, cum_weights=self.drawn, k=2))
        if self.human and not frozen and rng.random() < self.human[1]:
            return self.human[0].sample(rng)
        if self.lists:
            if self.pair_weights:
                mine, other, _ = rng.choices(self.pair_weights, weights=[w for _, _, w in self.pair_weights])[0]
            else:
                mine = rng.choices(self.decks, weights=self.weights)[0] if self.weights else rng.choice(self.decks)
                other = rng.choice(self.decks)
            if not frozen and self.pair_weights:
                # (pairing shares for the decks the stage's frozen AI plays, the 20 archetypes: an
                # opponent that plays any list gets each other family at its even share)
                key = id(self.pair_weights)
                if self._rest[0] != key:
                    known = {d.label for d in self.mains}
                    only = all(o.label in known for _, o, _ in self.pair_weights)
                    self._rest = (key, [d for d in self.decks if d.label not in known] if only else [])
                rest = self._rest[1]
                if rest and rng.random() < len(rest) / len(self.decks):
                    other = rng.choice(rest)
            if frozen and self.mains:
                known = {d.label: d for d in self.mains}
                if other.label not in known:
                    # (a family it never played: one of the learner's deck's pairings that it did,
                    # as often as those are drawn)
                    left = [(o, w) for m, o, w in self.pair_weights or []
                            if m.label == mine.label and o.label in known and w > 0]
                    other = (rng.choices([o for o, _ in left], weights=[w for _, w in left])[0] if left
                             else rng.choice(self.mains))
                other = known[other.label]
            else:
                other = rng.choice(self.lists[other.label])
            ls, lw = self.lists[mine.label], self.list_weights
            if lw and all(d.name in lw for d in ls):
                mine = rng.choices(ls, weights=[lw[d.name] for d in ls])[0]
            else:
                mine = rng.choice(ls)
            return (mine, other) if side == 0 else (other, mine)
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
