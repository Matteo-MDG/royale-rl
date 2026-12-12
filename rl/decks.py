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
    """Whether a saved AI trained on the deck families, by its file's name (snap_025450.pt,
    run3_stage7_passed_snap025450.pt: saved after update 25449): from FAMILIES_FROM on."""
    import re
    m = re.search(r"snap_?0*(\d+)", str(who).replace("\\", "/").rsplit("/", 1)[-1])
    return bool(m) and int(m.group(1)) - 1 >= FAMILIES_FROM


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
    name: str = ""                   # the list's own name where the label is its family's (DeckStage "families")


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
      "families:A|B|C"             each side draws a deck family (FAMILIES), then one of its lists:
      "families"                   all of them. A deck's label is its family's name (what results,
                                   pass marks and shares are kept by), its .name the list's own.
                                   An opponent from before these lists (sample(frozen=True): a
                                   saved AI older than stage 7, see knows_families) is given
                                   the main list of one of the 20 archetypes, the decks it knows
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

    @classmethod
    def parse(cls, spec: str, data) -> "DeckStage":
        kind, _, rest = spec.partition(":")
        kind, _, era = kind.partition("@")         # (an exam's era tag: that era's lists, see era_spec)
        known = lists_at(int(era)) if era else LISTS       # (any family list by its name; none named: the 20 archetypes)
        if kind == "pool":
            return cls(spec)
        if kind == "families":
            labels = [x.strip() for x in rest.split("|") if x.strip()] or list(FAMILIES)
            missing = [lb for lb in labels if lb not in FAMILIES]
            if missing:
                raise DeckError(f"unknown deck families {missing}; known: {sorted(FAMILIES)}")
            lists = {f: [DeckEntry(validate(data, to_internal(data, cards)), "archetype", f,
                                   tower=ARCHETYPE_TOWERS.get(f, ""), name=n) for n, cards in FAMILIES[f].items()]
                     for f in labels}
            decks = [lists[f][0] for f in labels]
            return cls(spec, decks, lists=lists, mains=[d for d in decks if d.label in ARCHETYPES])
        if kind not in ("mirror", "archetypes", "vs"):
            raise DeckError(f"unknown deck stage {spec!r} "
                            "(pool | mirror:NAMES | archetypes[:NAMES] | vs:NAMES/NAMES | families[:NAMES])")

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

    def sample(self, rng: random.Random, side: int = 0, frozen: bool = False):
        """(deck0, deck1); `side`: the learning side's team (only "vs" and "families" tell the sides
        apart). frozen ("families"): the opponent is from before these lists (see the top)."""
        if not self.decks:
            return None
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
