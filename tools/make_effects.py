"""Writes rl/effects.json: what the AI is told about the effects on a unit (rl/env.py, the
observation's "unit_fx" / "unit_bits"), from the game's own data.

  tags       the game's unit tags in bit order (game_tags.csv: a unit's tag word has bit i set
             for row i - checked on the battle backend: a sleeping king has INACTIVE, a Dark
             Prince HAS_SHIELD, a charging Prince CHARGING)
  buffs      every buff (character_buffs and the BUFF sections of the cards' own files) by what
             it does to the unit carrying it, from its columns:
               speed / hit     SpeedMultiplier / HitSpeedMultiplier (-100 stopped, -30 slowed by
                               30%, 130 = 30% faster)
               dot / heal      1: DamagePerSecond / HealPerSecond
               invisible       1: Invisible
               dmg             DamageMultiplier (300 = triple damage, -100 = none)
               armor           DamageReduction (60 = takes 60% less, -100 = takes double)
               curse / spawn   1: DeathSpawn for the other side / for its own side (or SpawnObject)
               pull            1: AttractPercentage (Tornado)
               clone / charm   1: Clone / SwitchTeam
               grow            1: Scale, HitpointMultiplier or LevelIncrease
             A buff with none of these is listed empty: the AI is still told the unit has it.
  area_life  how long each area effect lasts, ms (tools/effect_radius.json "life")
  ramp       units whose damage ramps up the longer they stay on one target (Inferno Tower,
             Inferno Dragon, Mighty Miner): the attack-clock times (ms) at which each next stage
             starts, from VariableDamageTime1 / 2 (checked on the backend: an Inferno Tower hits
             a Golem for 57 until its clock reads 2000, 210 until 4000, then 1122)
  deploy     each unit's deploy time, ms (tools/unit_size.json "deploy")

Sources (local game data, not in the repository): decoded/csv_logic/**/*.toml (the cards' own
files) and archive/simulator/database/all_tables.json (the character_buffs table, whose toml has a
duplicate key and does not parse). Run from the repository root: python -I tools/make_effects.py"""
from __future__ import annotations

import csv
import glob
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def all_buffs() -> dict:
    buffs = dict(json.loads((ROOT / "archive/simulator/database/all_tables.json").read_text(encoding="utf-8"))["character_buffs"])
    for f in glob.glob(str(ROOT / "decoded/csv_logic/**/*.toml"), recursive=True):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        for k, v in (d.get("BUFF") or {}).items():
            buffs[k] = v                                  # (the game's files as decoded now win)
    return buffs


def resolved(name: str, buffs: dict, seen=()) -> dict:
    """A buff's columns with its parent's (ExtendsFrom "BUFF.Name") underneath."""
    row = dict(buffs.get(name) or {})
    parent = str(row.get("ExtendsFrom") or "").replace("BUFF.", "")
    if parent and parent in buffs and parent not in seen:
        row = {**resolved(parent, buffs, seen + (name,)), **row}
    return row


def ramps() -> dict:
    out = {}
    for f in glob.glob(str(ROOT / "decoded/csv_logic/**/*.toml"), recursive=True):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        for sec in d.values():
            if not isinstance(sec, dict):
                continue
            for name, row in sec.items():
                if isinstance(row, dict) and row.get("VariableDamageTime1"):
                    t1, t2 = row["VariableDamageTime1"], row.get("VariableDamageTime2") or 0
                    out[row.get("Name") or name] = [t1, t1 + t2] if t2 else [t1]
    return dict(sorted(out.items()))


# buffs whose damage the game deals from elsewhere (the area that gives them), so their own columns say
# nothing: marked as hurting all the same (2026-12-20: units in the evo Blowdart Goblin's poison read as
# "some other effect")
HURTS = {"BlowdartPoisonBuff": {"dot": 1}}
# hero abilities that speed up attacks from the ability itself, not from the buff that marks them: measured in
# the game (2026-12-30, watch/own_stage.py: their attack clocks run at 1.3 and 3.6 times the time)
FASTER = {"BowlerHero_ability_buff": {"hit": 130}, "ElectroWizardHero_Ability_Buff": {"hit": 360}}
# areas the game takes away by an event (the ice thaws, the rocket lands), not by a clock: no time left is told
NO_CLOCK = ("IceWizardHero_FreezeAeo", "goblin_machine_rocket_target_signal")


def what_it_does(row: dict) -> dict:
    out = {}
    num = lambda k: row.get(k) if isinstance(row.get(k), (int, float)) and not isinstance(row.get(k), bool) else 0   # noqa: E731
    if num("SpeedMultiplier"):
        out["speed"] = num("SpeedMultiplier")
    if num("HitSpeedMultiplier"):
        out["hit"] = num("HitSpeedMultiplier")
    if num("DamagePerSecond") > 0:
        out["dot"] = 1
    if num("HealPerSecond") > 0:
        out["heal"] = 1
    if row.get("Invisible"):
        out["invisible"] = 1
    if num("DamageMultiplier"):
        out["dmg"] = num("DamageMultiplier")
    if num("DamageReduction"):
        out["armor"] = num("DamageReduction")
    if row.get("DeathSpawn"):
        out["curse" if row.get("DeathSpawnIsEnemy") else "spawn"] = 1
    if row.get("SpawnObject"):
        out["spawn"] = 1
    if num("AttractPercentage"):
        out["pull"] = 1
    if row.get("Clone"):
        out["clone"] = 1
    if row.get("SwitchTeam"):
        out["charm"] = 1
    if num("Scale") > 100 or num("HitpointMultiplier") or num("LevelIncrease"):
        out["grow"] = 1
    return out


def main():
    with open(ROOT / "decoded/csv_logic/game_tags.csv", encoding="utf-8", newline="") as f:
        tags = [r[0] for r in list(csv.reader(f))[2:] if r]
    assert len(tags) <= 63, "the tag word is read as 63 bits"
    buffs = all_buffs()
    doc = {"about": "What the AI is told about the effects on a unit, from the game's data: written by "
                    "tools/make_effects.py (see its notes for each field).",
           "tags": tags,
           "buffs": {n: {**what_it_does(resolved(n, buffs)), **HURTS.get(n, {}), **FASTER.get(n, {})} for n in sorted(buffs)},
           "area_life": json.loads((ROOT / "tools/effect_radius.json").read_text(encoding="utf-8"))["life"] | {n: 999999 for n in NO_CLOCK},
           "ramp": ramps(),
           "deploy": json.loads((ROOT / "tools/unit_size.json").read_text(encoding="utf-8"))["deploy"]}
    out = ROOT / "rl" / "effects.json"
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    empty = [n for n, v in doc["buffs"].items() if not v]
    print(f"{out}: {len(tags)} tags, {len(doc['buffs'])} buffs ({len(empty)} with nothing modelled), "
          f"{len(doc['area_life'])} areas, ramps {doc['ramp']}, {len(doc['deploy'])} deploy times")
    print("nothing modelled:", ", ".join(empty))


if __name__ == "__main__":
    main()
