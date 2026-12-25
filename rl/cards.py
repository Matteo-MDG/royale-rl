"""The playable cards (rl/cards.json: name -> display name, elixir, kind, rarity)."""
from __future__ import annotations

import json
from pathlib import Path

CARDS_FILE = Path(__file__).resolve().parent / "cards.json"


class CardTable:
    """Card names as the battle backend uses them. .cards[name] has in_use, kind, display_name,
    Rarity and ManaCost, the fields the deck code reads."""

    def __init__(self, path: Path = CARDS_FILE):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.cards = {n: {"in_use": True, "kind": c["kind"], "display_name": c["display_name"],
                          "Rarity": c.get("rarity"), "ManaCost": c.get("elixir"),
                          "placement": c.get("placement", c["kind"]),
                          "anchor": c.get("anchor", "centre"),
                          "transit": bool(c.get("transit")),
                          "evo_cycles": int(c.get("evo_cycles") or 0)} for n, c in raw.items()}

    def card(self, name: str) -> dict:
        return self.cards[name]

    def playable_cards(self) -> list[str]:
        return sorted(self.cards)

    def evo_cycles(self, name: str) -> int:
        """Plays of the card between two evolved ones (the game's count: 1 or 2), 0 for a card
        without an evolution. With its evolution on, the card comes out evolved on every
        (cycles + 1)th play."""
        c = self.cards.get(name)
        return c["evo_cycles"] if c else 0

    def kind(self, name: str) -> str:
        c = self.cards.get(name)
        return c["kind"] if c else "troop"

    def placement(self, name: str) -> str:
        """Where the card may be played: "troop" / "building" (own side, bridges for troops,
        pockets), "spell" (anywhere), "anywhere" (a troop or building that can go on the enemy
        side, like Miner)."""
        c = self.cards.get(name)
        return c["placement"] if c else "troop"

    def anchor(self, name: str) -> str:
        """"corner" for cards the backend places on a tile corner (Tesla, Goblin Drill): played at a
        tile's centre they land on its lower-left corner for the bottom player but its upper-left
        for the top one (each in its own view), so they are played at the corner itself; "centre"
        for the rest."""
        c = self.cards.get(name)
        return c["anchor"] if c else "centre"

    def transit(self, name: str) -> bool:
        """Cards that travel before they arrive: spells flying from the king tower (Arrows,
        Fireball, Goblin Barrel, Rocket, Snowball) and units underground (Miner, Goblin Drill).
        The other side learns of them when they arrive (measured on the backend)."""
        c = self.cards.get(name)
        return bool(c and c["transit"])

    def cost(self, name: str) -> int:
        c = self.cards.get(name)
        return int(c["ManaCost"] or 0) if c else 0


STATS_FILE = Path(__file__).resolve().parent / "card_stats.json"
# the effects that make a spell one aimed at enemy units (rl/card_stats.json card columns)
_HITS = ("a_dmg", "a_hit_stop", "a_hit_slow", "a_hit_dot", "a_hit_pull", "a_push", "a_hit_curse")
_REACH: dict | None = None


def spell_reach(name: str) -> dict | None:
    """What spell `name` does to enemy units, from the game's card data (rl/card_stats.json), so it
    holds for every spell, new ones too: {"shape": "circle" | "roll", "radius": tiles (a rolling
    spell's half width), "length": tiles a rolling spell rolls, "ground", "air": the units it can
    hit (ground ones include buildings; The Log, Barbarian Barrel, Earthquake: ground only),
    "only_troop", "only_bld"}. None for a card that isn't a spell aimed at enemy units: one that
    brings troops (Goblin Barrel, Graveyard) or acts on its own side (Rage, Clone, Mirror)."""
    global _REACH
    if _REACH is None:
        _REACH = {}
        try:
            raw = json.loads(STATS_FILE.read_text(encoding="utf-8")).get("cards", {})
        except (OSError, ValueError):
            raw = {}
        for n, c in raw.items():
            if not isinstance(c, dict) or not c.get("spell") or c.get("own_troops") or not any(c.get(k) for k in _HITS):
                continue
            # (a bottle thrown for its own troops, its small damage aside, is no spell aimed at the enemy: Rage)
            if not (c.get("a_is_area") or c.get("a_is_shot")) and c.get("a_hit_haste"):
                continue
            # (no target kind given: both, for an area or shot aimed at the enemy; none for the rest)
            both = not (c.get("a_gnd") or c.get("a_air"))
            if both and not (c.get("a_is_area") or c.get("a_is_shot")):
                continue
            roll = float(c.get("a_roll") or 0.0) * 10
            radius = float((c.get("a_splash") if roll else c.get("radius") or c.get("a_splash")) or 0.0) * 10
            _REACH[n] = {"shape": "roll" if roll else "circle", "radius": radius, "length": roll,
                         "ground": both or bool(c.get("a_gnd")), "air": both or bool(c.get("a_air")),
                         "only_troop": bool(c.get("a_only_troop")), "only_bld": bool(c.get("a_only_bld"))}
    return _REACH.get(name) or _REACH.get(name.split("_")[0])


def can_hit(reach: dict, u) -> bool:
    """Whether a spell with `reach` (spell_reach) can hit unit `u` (not a tower: those are counted
    on their own). A unit whose kind isn't known (no air / building fields) counts."""
    if getattr(u, "tower", False):
        return False
    air, bld = getattr(u, "air", None), getattr(u, "building", None)
    if air is not None and not (reach["air"] if air else reach["ground"]):
        return False
    if bld is not None and ((reach["only_troop"] and bld) or (reach["only_bld"] and not bld)):
        return False
    return True


def in_reach(reach: dict, team: int, x: float, y: float, ux: float, uy: float, pad: float, tile: float = 1000.0) -> bool:
    """Whether the point (ux, uy) is in the area of `team`'s spell with `reach` landing at (x, y),
    within `pad` tiles of its edge (arena units, `tile` a tile). A rolling spell rolls toward the
    enemy: +y for team 0."""
    dx, dy = (ux - x) / tile, (uy - y) / tile
    if reach["shape"] == "circle":
        return dx * dx + dy * dy <= (reach["radius"] + pad) ** 2
    along = dy * (1 if team == 0 else -1)
    return abs(dx) <= reach["radius"] + pad and -pad <= along <= reach["length"] + pad
