"""How the viewer and the exam report group real players' decks into types (user 2026-12-27: the types people really play, no longer our
own deck families). The log and the exam count each battle under its deck's kind (rl/deck_names.py RULES, e.g. "Hog EQ"); only here are the
kinds put together, so a new grouping covers the past too and needs no training restart.
A type is at least about 1% of the games people played with rl/human_decks.json, and one whose kinds are different decks of about 1% each
is split (Hog EQ from the other Hog decks). tests/test_deck_names.py checks both ends."""
TYPES = {
    "Golem Beatdown": ["Golem"], "Elixir Golem": ["Elixir Golem", "Double Golem"],
    "LavaLoon": ["LavaLoon"], "Lava Hound": ["Lava Hound", "Lava Miner"],
    "Three Musketeers": ["Three Musketeers", "Giant Three Musketeers"], "Electro Giant": ["Electro Giant"],
    "X-Bow": ["X-Bow", "Ice Bow", "Queen Bow"], "Giant Graveyard": ["Giant Graveyard"],
    "Giant Skeleton Battle Ram": ["Giant Skeleton Battle Ram"],
    "Giant Skeleton": ["Giant Skeleton", "Giant Skeleton Graveyard", "Giant Skeleton Balloon"],
    "Graveyard Control": ["Graveyard Control", "Splashyard"], "Goblin Giant": ["Goblin Giant", "Goblin Giant Sparky"],
    "Giant Sparky": ["Giant Sparky"], "Giant Beatdown": ["Giant", "Giant Double Prince"],
    "Royal Giant": ["Royal Giant", "Royal Giant Fisherman"],
    "Royal Hogs": ["Royal Hogs"], "Royal Hogs EQ": ["Royal Hogs EQ"], "Royal Hogs Recruits": ["Royal Hogs Recruits"],
    "Royal Recruits": ["Royal Recruits"], "Miner Balloon": ["Miner Balloon"], "Balloon": ["Balloon", "Lumberloon", "Lumberloon Freeze"],
    "Hog Cycle": ["Hog 2.6 Cycle", "Hog Cycle"], "Hog EQ": ["Hog EQ"], "Hog Control": ["Hog", "Hog Exenado", "Hog Mortar"],
    "Mortar Bait": ["Mortar Bait", "Mortar"], "Minion Giant": ["Minion Giant"], "Goblin Drill": ["Goblin Drill"],
    "Ram Rider": ["Ram Rider", "PEKKA Ram Rider", "Mega Knight Ram Rider"],
    "PEKKA Bridge Spam": ["PEKKA Bridge Spam"], "Bridge Spam": ["Bridge Spam", "Battle Ram"],
    "Log Bait": ["Log Bait", "Goblin Barrel Bait", "Prince Bait"], "Hyperbait": ["Bush Bait", "Bait"],
    "Mega Knight": ["Mega Knight", "Mega Knight Miner", "Mega Knight Wall Breakers"],
    "Miner": ["Miner", "Miner WB", "Miner Poison", "Wall Breakers"],
    "Other": ["Other", "Rune Giant", "PEKKA", "Sparky", "Elite Barbarians"],
}
TYPE_OF = {rule: t for t, rules in TYPES.items() for rule in rules}
# the types that hold just the decks they held in the counts of before ("human_kinds", "by_kind"): their graphs go on from those
# (Other: plus the three Rune Giant decks, which never came up)
SAME = sorted(set(TYPES) - {"LavaLoon", "Lava Hound", "Giant Skeleton Battle Ram", "Giant Skeleton", "Royal Hogs", "Royal Hogs EQ",
                            "Royal Hogs Recruits", "Miner Balloon", "Balloon", "Hog EQ", "Hog Control", "PEKKA Bridge Spam", "Bridge Spam"})


def by_type(exam: dict) -> dict:
    """{type: [score, games]} of an exam.jsonl row, or {} (an older row: the types it was counted by)."""
    if "by_rule" not in exam:
        return exam.get("by_kind", {})
    out = {}
    for rule, (score, n) in exam["by_rule"].items():
        t = out.setdefault(TYPE_OF.get(rule, "Other"), [0.0, 0])
        t[0] += score
        t[1] += n
    return out


def change(new: dict, old: dict, t: str):
    """Points a type's score moved from exam `old` to `new`, or None where they don't count the same decks under it."""
    a, b = by_type(new).get(t), by_type(old).get(t)
    if not a or not b or (("by_rule" in new) != ("by_rule" in old) and t not in SAME):
        return None
    return 100 * (a[0] / a[1] - b[0] / b[1])
