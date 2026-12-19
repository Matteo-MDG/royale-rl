"""Fills tools/effect_radius.json (the viewer's sizes, durations and buff speeds) from the game's own card
files, for every card kind: base cards, evolutions, champions, heroes (characters/hero_form) and tower
troops. Only adds what is missing - an entry already there is kept as it is. Also writes "marker": the
game's helper areas that have no size, no damage and no buff (a spawn trigger such as Suspicious Bush's,
Goblinstein's leftover): the viewer draws them as a small marker, not as a sized area.
(2026-12-18: 24 evo / champion / hero effects were missing and drawn at a default size or without
their ring.) Run from the repository root: python -I tools/fill_effects.py  (--check: list only)"""
from __future__ import annotations

import glob
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tools" / "effect_radius.json"


HELPER = re.compile(r"Dummy|^dead_|Death_AEO$")     # (the helper areas' names: spawn triggers, leftover markers)


def game_effects() -> tuple[dict, dict, dict, set, dict]:
    """radius (tiles), life (ms), buff speed (%), helper areas and box areas ([half width, half height]
    in tiles), from decoded/csv_logic's toml files. An area's size: the largest of its Radius, its
    MaxRadius (a ring that grows: evo Tesla's stun, 1 -> 6000) and its Shape's (heroes' areas: a circle,
    or evo Baby Dragon's wind, a rectangle)."""
    radius, life, speed, helpers, box = {}, {}, {}, set(), {}
    docs = []
    for f in sorted(glob.glob(str(ROOT / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            docs.append(tomllib.loads(Path(f).read_text(encoding="utf-8")))
        except tomllib.TOMLDecodeError:
            continue
    shapes = {k: v for d in docs for k, v in (d.get("SHAPE") or {}).items()}
    for d in docs:
        for name, v in (d.get("AEO") or {}).items():
            r = max(float(v.get("Radius") or 0), float(v.get("MaxRadius") or 0))
            sh = shapes.get(str(v.get("Shape") or ""), {})
            if sh.get("ClassType") == "Rectangle":
                box.setdefault(name, [round(float(sh["Width"]) / 2000, 3), round(float(sh["Height"]) / 2000, 3)])
            r = max(r, float(sh.get("Radius") or 0))
            if r > 1:
                radius.setdefault(name, round(r / 1000, 3))
            if float(v.get("LifeDuration") or 0) > 0:
                life.setdefault(name, int(float(v["LifeDuration"])))
            if (r <= 1 and not sh and not v.get("Buff") and not v.get("Damage") and not v.get("OnHitAction")
                    and HELPER.search(name)):
                helpers.add(name)
        for name, v in (d.get("PROJECTILE") or {}).items():
            r = float(v.get("Radius") or 0)
            if r > 1:
                radius.setdefault(name, round(r / 1000, 3))
        for name, v in (d.get("BUFF") or {}).items():
            if v.get("SpeedMultiplier") is not None:
                speed.setdefault(name, int(float(v["SpeedMultiplier"])))
    return radius, life, speed, helpers, box


def fill(fx: dict) -> list:
    """Adds the missing entries to fx in place (a radius of 0 counts as missing: the viewer drew it at
    its default size); returns what it added."""
    radius, life, speed, helpers, box = game_effects()
    added = []
    for key, src in (("radius", radius), ("life", life), ("buff_speed", speed), ("box", box)):
        table = fx.setdefault(key, {})
        for name, v in sorted(src.items()):
            if name not in table or (key == "radius" and not table[name]):
                table[name] = v
                added.append((key, name, v))
    mark = set(fx.get("marker", []))
    for name in sorted(helpers - mark - set(fx["radius"])):
        mark.add(name)
        added.append(("marker", name, True))
    fx["marker"] = sorted(mark)
    return added


if __name__ == "__main__":
    fx = json.loads(OUT.read_text(encoding="utf-8"))
    added = fill(fx)
    for a in added:
        print(*a)
    print(len(added), "added")
    if "--check" not in sys.argv and added:
        fx["about"] = fx["about"].split(" Filled by tools/fill_effects.py")[0] + (
            " Filled by tools/fill_effects.py from every card file (evolutions, champions, heroes, tower troops"
            " too); 'marker': helper areas with no size, damage or buff, drawn as a small marker.")
        OUT.write_text(json.dumps(fx, indent=1, sort_keys=False), encoding="utf-8")
