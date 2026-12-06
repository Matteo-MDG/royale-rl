"""Writes rl/card_stats.json: what the AI is told about each card and each unit from the game's own
data (rl/model.py CardStat / UnitStat): the numbers behind them, the same columns for every one.

  cols   the columns of one "thing" - a troop, a building, a spell in flight or a spell area (COLS):
           body      hp, shield, speed, flying, building, lifetime, mass, size, deploy time
           attack    damage a hit, time between hits, damage a second, time to the first hit, range,
                     minimum range, sight, melee, what it can hit (ground / air / only buildings /
                     only troops), splash radius, shot speed, homing, shots at once, targets at once,
                     chain length, pushback, how much less it does to crown towers, how much more
                     to buildings, how far a rolling shot rolls
           hit_*     what a hit does to its targets (from the buff it gives): stopped, slowed,
                     damage over time, healing, pulled, sped up, cursed, cloned, how long
           special   charge (damage, speed), river jump, dash (damage, range, radius), damage that
                     ramps up (its top, the time to it), kamikaze, hook range, reflected damage,
                     digging, the buff it gets while not attacking (after how long: invisible, heal),
                     hiding while idle, elixir it makes, elixir its death gives, its ability
           spawn_*   what it brings out while alive (how many, how often, their hp and damage)
           start_*   what happens when it lands (damage, radius, stop, heal, pushback)
           death_*   what its death leaves (how many of what, damage, radius, slow, rage)
           area      a spell area's life and time between hits
  units  each unit, spell in flight and spell area by the name the battle gives it (the names of
         rl/unit_ids.json): its columns that aren't 0
  card_cols / cards
         each card (base, evolved and hero forms): its own numbers (cost, how many it brings,
         where it may go, its radius ...), then the columns of what it makes as "a_*" and of a
         second kind it makes as "b_*" (Goblin Gang's Spear Goblins, Rascals' girls)

Hitpoints and damage are at the battles' level (LEVEL x the data's level-1 numbers: a Knight's
690 is 1766 in a battle) and in thousands, like the hp the AI sees on the board; distances in
tens of tiles, times in the unit given at each column (SCALES).

Sources (local game data, not in the repository): archive/simulator/database/all_tables.json.
Run from the repository root: python -I tools/make_card_stats.py [--data <a checkout with the data>]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVEL = 2.56                    # level 11 of a common: every unit's data is at "common level 1"
# (measured in battles: a King Tower's 2400 is 4824, a Princess Tower's 1400 is 3052)
TOWER_LEVEL = {"KingTower": 2.01, "PrincessTower": 2.18}

# what a hit / an area / a death does to those it reaches (effects()): each a number 0..~1
FX = ("dmg", "radius", "tower_cut", "bld_bonus", "stop", "slow", "dot", "heal", "pull", "haste", "curse", "clone",
      "invis", "time", "push", "spawn_n", "spawn_hp", "spawn_dps")
COLS = (
    # body
    "hp", "shield", "speed", "fly", "bld", "life", "mass", "size", "deploy", "no_push", "is_shot", "is_area",
    # attack
    "dmg", "hit_every", "dps", "first_hit", "range", "min_range", "sight", "melee", "gnd", "air", "only_bld",
    "only_troop", "splash", "around_self", "shot_speed", "homing", "shots", "targets", "chain", "push",
    "tower_cut", "bld_bonus", "roll",
    # what a hit does to its targets
    "hit_stop", "hit_slow", "hit_dot", "hit_heal", "hit_pull", "hit_haste", "hit_curse", "hit_clone", "hit_time",
    # special
    "charge", "charge_dmg", "charge_speed", "jump", "dash_dmg", "dash_min", "dash_max", "dash_radius",
    "ramp_dmg", "ramp_time", "kamikaze", "hook_range", "hook_min", "reflect_dmg", "reflect_radius", "digs",
    "idle_after", "idle_invis", "idle_heal", "hides", "elixir_ps", "elixir_death", "elixir_death_opp",
    "ability", "ability_cost",
    # what it brings out while alive
    "spawn_n", "spawn_every", "spawn_first", "spawn_hp", "spawn_dps", "spawn_fly",
    # when it lands
    "start_dmg", "start_radius", "start_stop", "start_heal", "start_push",
    # what its death leaves
    "death_n", "death_hp", "death_dps", "death_dmg", "death_radius", "death_slow", "death_stop", "death_haste",
    "death_push",
    # a spell area
    "area_life", "area_every",
    # its splash / landing / death damage reaches flying units (2026-12-05: a Balloon's death bomb,
    # Wall Breakers' blast, a Bomb Tower's death bomb do, while their own attack hits the ground only)
    "splash_air",
)
CARD_OWN = ("cost", "n", "n2", "troop", "building", "spell", "enemy_side", "radius", "spread", "waves", "shots",
            "stagger", "mirror", "champion", "own_troops", "evo", "hero")
CARD_COLS = CARD_OWN + tuple("a_" + c for c in COLS) + tuple("b_" + c for c in COLS)


class Data:
    def __init__(self, root: Path):
        self.t = json.loads((root / "archive/simulator/database/all_tables.json").read_text(encoding="utf-8"))
        self._row = {}

    def row(self, table: str, name) -> dict:
        """A row with its parent's columns underneath (ExtendsFrom "CHARACTER.Name"); {} if none."""
        if isinstance(name, dict):
            return name
        if not isinstance(name, str):
            return {}
        name = name.split(".")[-1]
        key = (table, name)
        if key not in self._row:
            self._row[key] = {}                              # (a row extending itself: stop)
            r = self.t.get(table, {}).get(name)
            if r is None and table == "characters":
                r = self.t["buildings"].get(name)
            if r is not None:
                parent = r.get("ExtendsFrom")
                if isinstance(parent, str) and parent.split(".")[-1] != name:
                    r = {**self.row(table, parent), **r}
                self._row[key] = r
        return self._row[key]

    def has(self, table: str, name) -> bool:
        return isinstance(name, str) and name.split(".")[-1] in self.t.get(table, {})


def num(v, key="BaseDamage") -> float:
    if isinstance(v, dict):
        v = v.get(key, 0)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def up(out: dict, key: str, v: float) -> None:
    if v and v > out.get(key, 0.0):
        out[key] = float(v)


def merge(out: dict, other: dict, sum_keys=("spawn_n",)) -> dict:
    for k, v in other.items():
        if k in sum_keys:
            out[k] = out.get(k, 0.0) + v
        else:
            up(out, k, v)
    return out


def buff_fx(d: Data, name, time_ms=0) -> dict:
    """What a buff does to the unit carrying it."""
    b = d.row("character_buffs", name)
    out = {}
    if not b:
        return out
    sp, hs = num(b.get("SpeedMultiplier")), num(b.get("HitSpeedMultiplier"))
    if sp <= -100 or hs <= -100:
        out["stop"] = 1.0
    elif sp < 0 or hs < 0:
        out["slow"] = max(-sp, -hs) / 100.0
    if sp > 100 or hs > 100:
        out["haste"] = (max(sp, hs) - 100.0) / 100.0
    up(out, "dot", num(b.get("DamagePerSecond")) * LEVEL / 1000.0)
    up(out, "heal", num(b.get("HealPerSecond")) * LEVEL / 1000.0)
    up(out, "pull", 1.0 if b.get("AttractPercentage") else 0.0)
    up(out, "invis", 1.0 if b.get("Invisible") else 0.0)
    up(out, "clone", 1.0 if b.get("Clone") else 0.0)
    up(out, "curse", 1.0 if b.get("DeathSpawn") and b.get("DeathSpawnIsEnemy") else 0.0)
    up(out, "tower_cut", -num(b.get("CrownTowerDamagePercent")) / 100.0)
    up(out, "bld_bonus", num(b.get("BuildingDamagePercent")) / 500.0)
    if out:
        up(out, "time", num(time_ms) / 10000.0)
    return out


def child_fx(d: Data, name, count=1.0) -> dict:
    """A unit something brings out, as spawn numbers."""
    c = d.row("characters", name)
    if not c:
        return {}
    v = unit_cols(d, c, depth=3)
    return {"spawn_n": count / 10.0, "spawn_hp": v.get("hp", 0.0), "spawn_dps": v.get("dps", 0.0)}


ACTION_LINKS = ("SubActions", "NextAction", "ActionToExecute", "OnActivateAction", "Actions", "OnTrueAction",
                "OnFalseAction", "ActionToRun", "Action", "ActionIfNoMatch", "ActionToRunIfNoMatch", "OnHitAction",
                "HitAction", "StrongHitAction", "OnIntervalReachedAction", "OnDetectedUnitActionList", "SelfAction",
                "InstigatorAction", "ActionOnTargets", "OnBuffAction", "OnSpawnAction", "OnFinishedAction",
                "ActionOnLanding", "ActionOnGround", "ActionOnTargetReached", "OnKillAction", "OnWarpEndAction")


def action_fx(d: Data, a, depth=0, seen=()) -> dict:
    """What a game action (and the ones it runs) does: damage, areas, buffs, units brought out."""
    out = {}
    if depth > 7:
        return out
    if isinstance(a, list):
        for x in a:
            merge(out, action_fx(d, x, depth + 1, seen))
        return out
    if isinstance(a, str):
        name = a.split(".")[-1]
        if name in seen or not d.has("actions", name):
            return out
        seen = seen + (name,)
        a = d.row("actions", name)
    if not isinstance(a, dict):
        return out
    cls = a.get("ClassType", "")
    if cls == "ActionTakeDamage":
        up(out, "dmg", num(a.get("Damage")) * LEVEL / 1000.0)
    if cls == "ActionHeal":
        up(out, "heal", num(a.get("Value")) * LEVEL / 1000.0)
    for k in ("PushBackDamage", "TetherDamage", "StrongDamage"):
        up(out, "dmg", num(a.get(k)) * LEVEL / 1000.0)
    for k in ("PushBackStrength", "PushbackStrength"):
        up(out, "push", num(a.get(k)) / 3000.0)
    up(out, "radius", num(a.get("PushBackRadius")) / 10000.0)
    data = a.get("SpawnData")
    kind = a.get("SpawnType", "")
    if data is not None:
        if kind == "AreaEffectType":
            merge(out, area_fx(d, data, depth + 1))
        elif kind == "BuffType":
            merge(out, buff_fx(d, data, a.get("SpawnTime", 0)))
        elif kind == "ProjectileType":
            merge(out, shot_fx(d, data, depth + 1))
        elif kind == "CharacterType" or (not kind and d.row("characters", data)):
            kid = d.row("characters", data)
            if kid and not num(kid.get("Hitpoints")):        # (a bomb or a bottle: what it leaves)
                merge(out, unit_death(d, kid), sum_keys=())
            else:
                merge(out, child_fx(d, data, max(1.0, num(a.get("SpawnNumber")))))
                up(out, "every", num(a.get("SpawnInterval")) / 10000.0)
    for k in ("Aeo", "SpawnAEO", "DamageAEO", "DeathAreaEffectData"):
        if a.get(k):
            merge(out, area_fx(d, a[k], depth + 1))
    for k in ("AeoList", "BombAreaEffectObjects"):
        for x in a.get(k) or []:
            merge(out, area_fx(d, x, depth + 1), sum_keys=())
    for k in ("Projectile", "BombProjectile", "ProjectileType", "ReRollProjectile"):
        if a.get(k):
            merge(out, shot_fx(d, a[k], depth + 1))
    for k in ACTION_LINKS:
        if a.get(k):
            merge(out, action_fx(d, a[k], depth + 1, seen))
    return out


def area_fx(d: Data, name, depth=0) -> dict:
    """What a spell area does to those in it."""
    a = d.row("area_effect_objects", name)
    out = {}
    if not a or depth > 7:
        return out
    dmg = a.get("Damage")
    up(out, "dmg", num(dmg) * LEVEL / 1000.0)
    # ("hits_air": it does something to enemy flying units: its target filter is against enemy
    # troops and doesn't leave flying ones out)
    f = d.row("game_object_filters", a.get("Filter"))
    if (num(dmg) or a.get("Buff")) and f.get("MatchTeamEnemy") and f.get("MatchTypeCharacters") \
            and "Flying" not in (f.get("Filters") or []):
        out["hits_air"] = 1.0
    if isinstance(dmg, dict) and num(dmg) and "TowerDamage" in dmg:
        up(out, "tower_cut", 1.0 - num(dmg, "TowerDamage") / num(dmg))
    up(out, "radius", num(a.get("Radius")) / 10000.0)
    up(out, "push", num(a.get("Pushback")) / 3000.0)
    if a.get("Buff"):
        merge(out, buff_fx(d, a["Buff"], a.get("BuffTime", 0)))
        if a.get("LifeDuration") and out.get("time"):
            up(out, "time", num(a["LifeDuration"]) / 10000.0)     # (it lasts while they stay in it)
    up(out, "clone", 1.0 if a.get("Clone") else 0.0)
    if a.get("SpawnAreaEffectObject"):
        merge(out, area_fx(d, a["SpawnAreaEffectObject"], depth + 1))
    if a.get("Projectile"):
        merge(out, shot_fx(d, a["Projectile"], depth + 1))
    if a.get("SpawnCharacter"):
        life, every = num(a.get("LifeDuration")), num(a.get("SpawnInterval"))
        merge(out, child_fx(d, a["SpawnCharacter"], max(1.0, life / every) if every > 0 else 1.0))
    for k in ("OnStartingAction", "OnHitAction", "OnHitSelfAction", "OnLifeTimeEndAction"):
        if a.get(k):
            merge(out, action_fx(d, a[k], depth + 1))
    return out


def shot_fx(d: Data, name, depth=0) -> dict:
    """What a shot (a unit's projectile, a spell in flight) does where it lands."""
    p = d.row("projectiles", name)
    out = {}
    if not p or depth > 7:
        return out
    up(out, "dmg", num(p.get("Damage")) * LEVEL / 1000.0)
    if (num(p.get("Damage")) or p.get("TargetBuff")) and p.get("Radius") and p.get("AoeToAir"):
        out["hits_air"] = 1.0                                # (a splash that reaches flying units)
    up(out, "tower_cut", -num(p.get("CrownTowerDamagePercent")) / 100.0)
    up(out, "radius", max(num(p.get("Radius")), num(p.get("ProjectileRadius"))) / 10000.0)
    up(out, "push", num(p.get("Pushback")) / 3000.0)
    if p.get("TargetBuff"):
        merge(out, buff_fx(d, p["TargetBuff"], p.get("BuffTime", 0)))
    if p.get("SpawnCharacter"):
        merge(out, child_fx(d, p["SpawnCharacter"], max(1.0, num(p.get("SpawnCharacterCount")))))
    if p.get("SpawnAreaEffectObject"):
        merge(out, area_fx(d, p["SpawnAreaEffectObject"], depth + 1))
    if p.get("SpawnProjectile"):
        merge(out, shot_fx(d, p["SpawnProjectile"], depth + 1))
    for k in ("OnHitTargetAction", "OnTargetReachedAction", "OnStartingAction"):
        if p.get(k):
            merge(out, action_fx(d, p[k], depth + 1))
    return out


def put_fx(v: dict, fx: dict, prefix: str, keys) -> None:
    for k in keys:
        if fx.get(k):
            up(v, prefix + k, fx[k])


def shot_cols(d: Data, name) -> dict:
    """A spell in flight (or any shot) as a thing of its own."""
    p = d.row("projectiles", name)
    v = {"is_shot": 1.0}
    fx = shot_fx(d, name)
    up(v, "dmg", fx.get("dmg", 0.0))
    up(v, "splash", fx.get("radius", 0.0))
    up(v, "tower_cut", fx.get("tower_cut", 0.0))
    up(v, "bld_bonus", fx.get("bld_bonus", 0.0))
    up(v, "push", fx.get("push", 0.0))
    up(v, "shot_speed", num(p.get("Speed")) / 2000.0)
    up(v, "homing", 1.0 if p.get("Homing") else 0.0)
    up(v, "chain", num(p.get("ChainedHitCount")) / 5.0)
    up(v, "gnd", 1.0 if p.get("AoeToGround") or not p.get("Radius") else 0.0)
    up(v, "air", 1.0 if p.get("AoeToAir") or not p.get("Radius") else 0.0)
    roll = p
    for _ in range(3):                                       # (The Log: the shot that lands starts one that rolls)
        up(v, "roll", num(roll.get("ProjectileRange")) / 10000.0)
        roll = d.row("projectiles", roll.get("SpawnProjectile")) if roll.get("SpawnProjectile") else {}
    up(v, "splash_air", fx.get("hits_air", 0.0))
    put_fx(v, fx, "hit_", ("stop", "slow", "dot", "heal", "pull", "haste", "curse", "clone", "time"))
    put_fx(v, fx, "", ("spawn_n", "spawn_hp", "spawn_dps"))
    return v


def area_cols(d: Data, name) -> dict:
    """A spell area as a thing of its own."""
    a = d.row("area_effect_objects", name)
    v = {"is_area": 1.0}
    fx = area_fx(d, name)
    up(v, "dmg", fx.get("dmg", 0.0))
    up(v, "splash", fx.get("radius", 0.0))
    up(v, "tower_cut", fx.get("tower_cut", 0.0))
    up(v, "bld_bonus", fx.get("bld_bonus", 0.0))
    up(v, "push", fx.get("push", 0.0))
    up(v, "area_life", num(a.get("LifeDuration")) / 10000.0)
    up(v, "area_every", max(0.0, num(a.get("HitSpeed"))) / 5000.0)
    up(v, "targets", num(a.get("MaximumTargets")) / 5.0)
    # who it hits, from its target filter (game_object_filters): an area against enemy troops hits
    # the ground, and the air unless the filter leaves flying things out (Earthquake, The Log's
    # kin). Areas for one's own troops (Rage, Graveyard's spawner), buildings-only ones and ones
    # with no filter set neither. (Until 2026-12-05 areas set neither, so Earthquake looked like Zap.)
    f = d.row("game_object_filters", a.get("Filter"))
    if f.get("MatchTeamEnemy") and f.get("MatchTypeCharacters"):
        up(v, "gnd", 1.0)
        up(v, "air", 0.0 if "Flying" in (f.get("Filters") or []) else 1.0)
    up(v, "splash_air", fx.get("hits_air", 0.0))
    put_fx(v, fx, "hit_", ("stop", "slow", "dot", "heal", "pull", "haste", "curse", "clone", "time"))
    put_fx(v, fx, "", ("spawn_n", "spawn_hp", "spawn_dps"))
    return v


def unit_cols(d: Data, c: dict, depth=0) -> dict:
    """A troop or building's columns from its row."""
    v = {}
    L = LEVEL / 1000.0
    up(v, "hp", num(c.get("Hitpoints")) * L)
    up(v, "shield", num(c.get("ShieldHitpoints")) * L)
    up(v, "speed", num(c.get("Speed")) / 100.0 if not c.get("IsBuilding") else 0.0)
    up(v, "fly", 1.0 if c.get("FlyingHeight") else 0.0)
    up(v, "bld", 1.0 if c.get("IsBuilding") else 0.0)
    up(v, "life", max(num(c.get("LifeTime")), num(c.get("Lifetime"))) / 60000.0)
    up(v, "mass", num(c.get("Mass")) / 20.0)
    up(v, "size", num(c.get("CollisionRadius")) / 1000.0)
    up(v, "deploy", num(c.get("DeployTime")) / 5000.0)
    up(v, "no_push", 1.0 if c.get("IgnorePushback") else 0.0)
    # its attack: its own damage, its shot's, or its attack sequence's (the strongest)
    shots = [c.get(k) for k in ("Projectile", "CustomFirstProjectile", "Projectile2", "Projectile3") if c.get(k)]
    dmg = num(c.get("Damage"))
    fx = {}
    for step in c.get("AttackSequenceList") or []:
        if isinstance(step, dict):
            dmg = max(dmg, num(step.get("Damage")))
            if step.get("Projectile"):
                shots.append(step["Projectile"])
    for s in shots:
        merge(fx, shot_fx(d, s), sum_keys=())
    dmg_k = max(dmg * L, fx.get("dmg", 0.0))
    n_shots = max(1.0, num(c.get("MultipleProjectiles")))
    every = num(c.get("HitSpeed"))
    attacks = dmg_k > 0 or bool(shots) or bool(c.get("VariableDamage3"))
    if attacks:
        up(v, "dmg", dmg_k)
        up(v, "hit_every", every / 5000.0)
        up(v, "dps", dmg_k * n_shots * 1000.0 / every if every > 0 else 0.0)
        up(v, "first_hit", num(c.get("LoadTime")) / 5000.0)
        up(v, "range", num(c.get("Range")) / 10000.0)
        up(v, "min_range", num(c.get("MinimumRange")) / 10000.0)
        up(v, "melee", 1.0 if not shots and num(c.get("Range")) <= 2000 else 0.0)
        up(v, "gnd", 1.0 if c.get("AttacksGround") else 0.0)
        up(v, "air", 1.0 if c.get("AttacksAir") else 0.0)
        up(v, "splash", max(num(c.get("AreaDamageRadius")) / 10000.0, fx.get("radius", 0.0)))
        up(v, "around_self", 1.0 if c.get("SelfAsAoeCenter") else 0.0)
        up(v, "shots", n_shots / 10.0 if n_shots > 1 else 0.0)
        up(v, "targets", num(c.get("MultipleTargets")) / 5.0)
        up(v, "push", max(num(c.get("AttackPushBack")) / 3000.0, fx.get("push", 0.0)))
        up(v, "tower_cut", max(-num(c.get("CrownTowerDamagePercent")) / 100.0, fx.get("tower_cut", 0.0)))
        up(v, "bld_bonus", fx.get("bld_bonus", 0.0))
        if shots:
            p = d.row("projectiles", shots[0])
            up(v, "shot_speed", num(p.get("Speed")) / 2000.0)
            up(v, "homing", 1.0 if p.get("Homing") else 0.0)
            up(v, "chain", num(p.get("ChainedHitCount")) / 5.0)
            up(v, "roll", num(p.get("ProjectileRange")) / 10000.0)
    up(v, "sight", num(c.get("SightRange")) / 10000.0)
    up(v, "only_bld", 1.0 if c.get("TargetOnlyBuildings") else 0.0)
    up(v, "only_troop", 1.0 if c.get("TargetOnlyTroops") else 0.0)
    # what a hit does: its shots' buffs, a buff on damage, an area on hit, its on-hit actions
    if c.get("BuffOnDamage"):
        merge(fx, buff_fx(d, c["BuffOnDamage"], c.get("BuffOnDamageTime", 0)))
    if c.get("AreaEffectOnHit"):
        merge(fx, area_fx(d, c["AreaEffectOnHit"]) or buff_fx(d, c["AreaEffectOnHit"]), sum_keys=())
    for k in ("OnHitTargetAction", "OnAttackAction", "OnStartingAttackAction"):
        if c.get(k) and depth < 3:
            merge(fx, action_fx(d, c[k]), sum_keys=())
    put_fx(v, fx, "hit_", ("stop", "slow", "dot", "heal", "pull", "haste", "curse", "clone", "time"))
    # special moves
    up(v, "charge", 1.0 if c.get("ChargeRange") else 0.0)
    up(v, "charge_dmg", num(c.get("DamageSpecial")) * L)
    up(v, "charge_speed", num(c.get("ChargeSpeedMultiplier")) / 400.0)
    up(v, "jump", 1.0 if c.get("JumpEnabled") else 0.0)
    up(v, "dash_dmg", num(c.get("DashDamage")) * L)
    up(v, "dash_min", num(c.get("DashMinRange")) / 10000.0)
    up(v, "dash_max", num(c.get("DashMaxRange")) / 10000.0)
    up(v, "dash_radius", num(c.get("DashRadius")) / 10000.0)
    up(v, "ramp_dmg", num(c.get("VariableDamage3")) * L)
    up(v, "ramp_time", (num(c.get("VariableDamageTime1")) + num(c.get("VariableDamageTime2"))) / 10000.0)
    up(v, "kamikaze", 1.0 if c.get("Kamikaze") else 0.0)
    up(v, "hook_range", num(c.get("SpecialRange")) / 10000.0)
    up(v, "hook_min", num(c.get("SpecialMinRange")) / 10000.0)
    up(v, "reflect_dmg", num(c.get("ReflectedAttackDamage")) * L)
    up(v, "reflect_radius", num(c.get("ReflectedAttackRadius")) / 10000.0)
    up(v, "digs", 1.0 if c.get("SpawnPathfindSpeed") or c.get("IngamePathfindSpeed") else 0.0)
    if c.get("BuffWhenNotAttacking") or c.get("BuffWhenNotAttackingTime"):
        idle = buff_fx(d, c.get("BuffWhenNotAttacking") or c.get("Buff") or "")
        up(v, "idle_after", max(num(c.get("BuffWhenNotAttackingTime")), 1.0) / 10000.0)
        up(v, "idle_invis", idle.get("invis", 0.0))
        up(v, "idle_heal", idle.get("heal", 0.0))
    up(v, "hides", 1.0 if c.get("HidesWhenNotAttacking") else 0.0)
    if c.get("ManaCollectAmount") and c.get("ManaGenerateTimeMs"):
        up(v, "elixir_ps", 10.0 * num(c["ManaCollectAmount"]) / (num(c["ManaGenerateTimeMs"]) / 1000.0))
    up(v, "elixir_death", num(c.get("ManaOnDeath")) / 4.0)
    up(v, "elixir_death_opp", num(c.get("ManaOnDeathForOpponent")) / 4000.0)
    if c.get("Ability"):
        v["ability"] = 1.0
        up(v, "ability_cost", num(d.row("character_abilities", c["Ability"]).get("ManaCost")) / 5.0)
    if depth >= 3:
        return v
    # what it brings out while alive
    start = action_fx(d, c["OnStartingAction"]) if c.get("OnStartingAction") else {}
    if c.get("SpawnCharacter"):
        kid = child_fx(d, c["SpawnCharacter"], max(1.0, num(c.get("SpawnNumber"))))
        up(v, "spawn_n", kid.get("spawn_n", 0.0))
        up(v, "spawn_hp", kid.get("spawn_hp", 0.0))
        up(v, "spawn_dps", kid.get("spawn_dps", 0.0))
        up(v, "spawn_fly", 1.0 if d.row("characters", c["SpawnCharacter"]).get("FlyingHeight") else 0.0)
        up(v, "spawn_every", num(c.get("SpawnPauseTime")) / 10000.0)
        up(v, "spawn_first", num(c.get("SpawnStartTime")) / 10000.0)
    elif start.get("spawn_n"):                               # (brought out by its own actions: the Goblin Hut)
        put_fx(v, start, "", ("spawn_n", "spawn_hp", "spawn_dps"))
        up(v, "spawn_every", start.get("every", 0.0))
    # when it lands
    up(v, "start_push", num(c.get("SpawnPushback")) / 3000.0)
    up(v, "start_radius", num(c.get("SpawnPushbackRadius")) / 10000.0)
    up(v, "start_dmg", start.get("dmg", 0.0))
    up(v, "start_radius", start.get("radius", 0.0) if start.get("dmg") or start.get("stop") or start.get("heal") else 0.0)
    up(v, "start_stop", start.get("stop", 0.0))
    up(v, "start_heal", start.get("heal", 0.0))
    # what its death leaves
    death = {}
    for k in ("DeathSpawnCharacter", "DeathSpawnCharacter2", "DeathSpawnCharacter3"):
        kid = d.row("characters", c.get(k)) if c.get(k) else {}
        if not kid:
            continue
        if num(kid.get("Hitpoints")) > 0 and not (kid.get("IsBuilding") and kid.get("DeathAreaEffect")):
            n = max(1.0, num(c.get("DeathSpawnCount" if k.endswith("r") else "DeathSpawnCount" + k[-1])))
            kv = unit_cols(d, kid, depth + 1)
            v["death_n"] = v.get("death_n", 0.0) + n / 10.0
            up(v, "death_hp", kv.get("hp", 0.0))
            up(v, "death_dps", kv.get("dps", 0.0))
        else:                                                # (a bomb: what it leaves when it goes off)
            merge(death, unit_death(d, kid, depth + 1), sum_keys=())
    merge(death, unit_death(d, c, depth), sum_keys=())
    put_fx(v, death, "death_", ("dmg", "radius", "slow", "stop", "haste", "push"))
    # any of its splash reaches flying units: its own splash attack, its shots' or on-hit areas,
    # what it does landing, what its death leaves (2026-12-05)
    own_splash = attacks and num(c.get("AreaDamageRadius")) and c.get("AttacksAir")
    up(v, "splash_air", 1.0 if own_splash or fx.get("hits_air") or start.get("hits_air") or death.get("hits_air") else 0.0)
    return v


def unit_death(d: Data, c: dict, depth=0) -> dict:
    out = {}
    if c.get("DeathAreaEffect"):
        merge(out, area_fx(d, c["DeathAreaEffect"]) or buff_fx(d, c["DeathAreaEffect"]), sum_keys=())
    if c.get("DeathSpawnProjectile"):
        merge(out, shot_fx(d, c["DeathSpawnProjectile"]), sum_keys=())
    if c.get("OnDeathAction"):
        merge(out, action_fx(d, c["OnDeathAction"]), sum_keys=())
    return out


def thing_cols(d: Data, name: str) -> dict | None:
    """Any name the battle can show -> its columns (None: not in the data)."""
    c = d.row("characters", name)
    if c:
        v = unit_cols(d, c)
        if c.get("SpawnPathfindMorph"):                      # (Goblin Drill: digs, then is its building)
            v = {**unit_cols(d, d.row("characters", c["SpawnPathfindMorph"])), "digs": 1.0}
        return v
    if d.has("projectiles", name):
        return shot_cols(d, name)
    if d.has("area_effect_objects", name):
        return area_cols(d, name)
    return None


def card_cols(d: Data, table: str, row: dict) -> dict:
    v = {}
    up(v, "cost", num(row.get("ManaCost")) / 10.0)
    kind = {"spells_characters": "troop", "spells_buildings": "building", "spells_other": "spell"}.get(table)
    summon = row.get("SummonCharacter")
    if kind is None:                                         # (evolved and hero forms: by what they make)
        kind = ("building" if d.row("characters", summon).get("IsBuilding") else "troop") if summon else "spell"
    if row.get("TypeOfSpell") in ("Troop", "Building", "Spell"):
        kind = row["TypeOfSpell"].lower()
    v[kind] = 1.0
    up(v, "enemy_side", 1.0 if row.get("CanDeployOnEnemySide") else 0.0)
    up(v, "radius", num(row.get("Radius")) / 10000.0)
    up(v, "spread", max(num(row.get("SummonRadius")), num(row.get("SummonWidth"))) / 10000.0)
    up(v, "waves", num(row.get("ProjectileWaves")) / 5.0)
    up(v, "shots", num(row.get("MultipleProjectiles")) / 10.0)
    up(v, "stagger", num(row.get("SummonDeployDelay")) / 1000.0)
    up(v, "mirror", 1.0 if row.get("Mirror") else 0.0)
    up(v, "champion", 1.0 if row.get("Rarity") == "Champion" else 0.0)
    up(v, "own_troops", 1.0 if row.get("OnlyOwnTroops") else 0.0)
    up(v, "evo", 1.0 if table == "spells_evolved" else 0.0)
    up(v, "hero", 1.0 if table == "spells_hero_form" else 0.0)
    made = []                                                # [(name, count)]
    if summon:
        made.append((summon, max(1.0, num(row.get("SummonNumber")))))
    if row.get("SummonCharacterSecond"):
        made.append((row["SummonCharacterSecond"], max(1.0, num(row.get("SummonCharacterSecondCount")))))
    for x in row.get("SummonCharactersList") or []:
        if isinstance(x, str) and x not in [m[0] for m in made]:
            made.append((x, 1.0))
    for opt in row.get("Options") or []:                     # (a card with two forms: both)
        sub = d.row("spells_characters", opt.get("SpellData")) if isinstance(opt, dict) else {}
        if sub.get("SummonCharacter"):
            made.append((sub["SummonCharacter"], max(1.0, num(sub.get("SummonNumber")))))
    for k in ("Projectile", "AreaEffectObject"):
        if row.get(k):
            made.append((row[k], 1.0))
    if kind == "spell" and not made and d.has("area_effect_objects", row.get("Name")):
        made.append((row["Name"], 1.0))
    for (name, count), pre, nk in zip(made[:2], ("a_", "b_"), ("n", "n2")):
        cols = thing_cols(d, name) or {}
        if table == "spells_other" and kind == "spell" and d.row("characters", name) and not d.has("projectiles", name):
            # a spell that is a unit going off at once (Rage's bottle, the Heal Spirit): what it leaves
            c = d.row("characters", name)
            death = unit_death(d, c)
            if death:
                cols = {**cols, **{"hit_" + k: death[k] for k in ("stop", "slow", "dot", "heal", "haste", "time") if death.get(k)},
                        "splash": death.get("radius", 0.0), "dmg": max(cols.get("dmg", 0.0), death.get("dmg", 0.0))}
        up(v, nk, count / 15.0)
        for k, x in cols.items():
            if x:
                v[pre + k] = x
    return v


def clean(v: dict, cols) -> dict:
    return {k: round(min(float(v[k]), 20.0), 4) for k in cols if v.get(k)}


def main() -> None:
    root = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else ROOT
    d = Data(root)
    names = json.loads((ROOT / "rl/unit_ids.json").read_text(encoding="utf-8"))["names"]
    units, missing = {}, []
    for n in names:
        cols = thing_cols(d, n)
        if cols is None:
            missing.append(n)
            continue
        scale = next((f for pre, f in TOWER_LEVEL.items() if n.startswith(pre)), None)
        if scale:                                            # (crown towers level up on their own table)
            for k in ("hp", "dmg", "dps"):
                if cols.get(k):
                    cols[k] *= scale / LEVEL
        units[n] = clean(cols, COLS)
    cards = {}
    for table in ("spells_characters", "spells_buildings", "spells_other", "spells_evolved", "spells_hero_form"):
        for name, row in d.t[table].items():
            if name not in cards and not row.get("NotInUse"):
                cards[name] = clean(card_cols(d, table, {**row, "Name": name}), CARD_COLS)
    out = {"about": "What the AI is told about each card and unit from the game's data (tools/make_card_stats.py, "
                    "rl/model.py CardStat / UnitStat). Columns that are 0 are left out. Only add columns at the end.",
           "level": LEVEL, "cols": list(COLS), "card_cols": list(CARD_COLS),
           "units": dict(sorted(units.items())), "cards": dict(sorted(cards.items()))}
    (ROOT / "rl/card_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    used = {k for v in units.values() for k in v}
    playable = json.loads((ROOT / "rl/cards.json").read_text(encoding="utf-8"))
    print(f"{len(units)} units ({len(missing)} names not in the data: {missing[:12]}), {len(cards)} cards; "
          f"{len(COLS)} columns ({len(set(COLS) - used)} never used: {sorted(set(COLS) - used)}); "
          f"{len(CARD_COLS)} card columns; playable cards without stats: {[c for c in playable if c not in cards]}")


if __name__ == "__main__":
    main()
