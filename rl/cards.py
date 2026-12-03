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
