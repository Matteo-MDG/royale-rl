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
UNITS = ROOT / "tools" / "unit_size.json"
FOREVER = 100000                                    # (a life this long is the game's "no timer of its own")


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
    # areas written as an extension of another (an [EXT.Name] with Base = "AEO.Other": evo Zap, the
    # evo Giant's and evo Elite Barbarians' rages...): their own LifeDuration, else the nearest one up
    # their chain. (2026-12-20: 6 such areas lasted 0.4-5.5 s on the board with no time for the AI
    # or the viewer; each matched the time measured in recorded battles.)
    aeo = {k: v for d in docs for k, v in (d.get("AEO") or {}).items()}
    ext = {k: v for d in docs for k, v in (d.get("EXT") or {}).items() if isinstance(v, dict)}
    for name in ext:
        seen, cur, found, is_area = set(), name, None, False
        while cur and cur not in seen:
            seen.add(cur)
            v = ext.get(cur) if cur in ext else aeo.get(cur)
            if v is None:
                break
            if found is None and float(v.get("LifeDuration") or 0) > 0:
                found = int(float(v["LifeDuration"]))
            if cur in aeo and cur not in ext:
                is_area = True
                break
            kind, _, base = str(v.get("Base") or "").partition(".")
            if kind != "AEO":
                break
            cur = base
        if is_area and found and name not in aeo:
            life.setdefault(name, found)
    return radius, life, speed, helpers, box


def linked_lives() -> dict:
    """Areas that live as long as the troop that made them (LinkToInstigatorLife, with the game's
    "for ever" as their own life): area -> (that troop, its LifeTime in ms). Found through the troop's
    starting actions that spawn the area. (2026-12-20: the hero Ice Wizard's freeze was drawn with a
    ring that never emptied; it lasts as long as its ice cube, at most 5 s, less if the cube breaks.)"""
    out = {}
    for f in sorted(glob.glob(str(ROOT / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        acts = d.get("ACTION") or {}
        for area, v in (d.get("AEO") or {}).items():
            if not v.get("LinkToInstigatorLife") or float(v.get("LifeDuration") or 0) < FOREVER:
                continue
            spawns = {n for n, x in acts.items() if isinstance(x, dict) and x.get("SpawnData") == area}
            for troop, c in (d.get("CHARACTER") or {}).items():
                start = c.get("OnStartingAction") or {}
                if c.get("LifeTime") and spawns & set(start.get("SubActions") or []):
                    out[area] = (troop, int(float(c["LifeTime"])))
    return out


def fill_units(size: dict, links: dict | None = None) -> list:
    """Adds the troops whose life an area follows (linked_lives) to size["life"] (ms), so the viewer
    can show their time left; returns what it added."""
    table = size.setdefault("life", {})
    added = []
    for troop, ms in sorted(set((links if links is not None else linked_lives()).values())):
        if table.get(troop) != ms:
            table[troop] = ms
            added.append(("unit life", troop, ms))
    for key, src in zip(("radius", "tiles", "deploy"), game_units()):
        table = size.setdefault(key, {})
        for name, v in sorted(src.items()):
            if name not in table:
                table[name] = v
                added.append(("unit " + key, name, v))
    return added


def game_units() -> tuple[dict, dict, dict]:
    """Every unit's collision radius (tiles), every building's square footprint (tiles a side) and every
    unit's deploy time (ms), evolved and hero ones too (a value they don't state is their base unit's). A building: marked as one and with
    hitpoints (a death bomb or a rage bottle has none, and stays round). Its side: 0.5 -> 2, 0.6 and 1 -> 3,
    1.4 -> 4. (2026-12-31: the reworked Goblin Hut and every evolved or hero building were drawn as troops.)"""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_card_stats import Data
    data, radius, tiles, deploy = Data(ROOT), {}, {}, {}
    for table in ("characters", "buildings"):
        for name in data.t[table]:
            r = data.row(table, name)
            rad = float(r.get("CollisionRadius") or 0)
            if float(r.get("DeployTime") or 0) > 0:
                deploy.setdefault(name, int(float(r["DeployTime"])))
            if rad > 0:
                radius.setdefault(name, round(rad / 1000, 3))
                if r.get("IsBuilding") and float(r.get("Hitpoints") or 0) > 0:
                    tiles.setdefault(name, -int(-rad // 500) + 1)
    return radius, tiles, deploy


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
    for area, (troop, ms) in sorted(linked_lives().items()):
        if fx["life"].get(area) != ms:               # (its own "for ever" -> its troop's life)
            fx["life"][area] = ms
            added.append(("life", area, ms))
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
    size = json.loads(UNITS.read_text(encoding="utf-8"))
    more = fill_units(size)
    for a in more:
        print(*a)
    if "--check" not in sys.argv and more:
        if "'life'" not in size["about"]:
            size["about"] += (" 'life': the time a troop lives (ms), for the ones an area's life follows"
                              " (the hero Ice Wizard's ice cube): the viewer shows it as a clock.")
        UNITS.write_text(json.dumps(size, indent=1) + "\n", encoding="utf-8")
