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
                          "placement": c.get("placement", c["kind"])} for n, c in raw.items()}

    def card(self, name: str) -> dict:
        return self.cards[name]

    def playable_cards(self) -> list[str]:
        return sorted(self.cards)

    def kind(self, name: str) -> str:
        c = self.cards.get(name)
        return c["kind"] if c else "troop"

    def placement(self, name: str) -> str:
        """Where the card may be played: "troop" / "building" (own side, bridges for troops,
        pockets), "spell" (anywhere), "anywhere" (a troop or building that can go on the enemy
        side, like Miner)."""
        c = self.cards.get(name)
        return c["placement"] if c else "troop"

    def cost(self, name: str) -> int:
        c = self.cards.get(name)
        return int(c["ManaCost"] or 0) if c else 0
