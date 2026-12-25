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

import math
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVEL = 2.56                    # level 11 of a common: every unit's data is at "common level 1"
# (measured in battles: a King Tower's 2400 is 4824, a Princess Tower's 1400 is 3052)
TOWER_LEVEL = {"KingTower": 2.01, "PrincessTower": 2.18}
# (2026-12-20, the engine's battles: tower troops' HEALTH levels up like the tower they stand on -
# Cannoneer 1200 is 2616, Dagger Duchess 1270 is 2768, Royal Chef 1240 is 2703 and its king 2400 is
# 4824 - while their damage is a card's: the Duchess's 42 is 107. The table had 3072 / 3251 / 3174 / 6144)
TOWER_TROOP_HP = {"ChefTowerKing": 2.01, "ChefTower": 2.18, "Cannoneer": 2.18, "DaggerDuchess": 2.18}
# (2026-12-20, staged engine scenes, watch/table_vs_engine.py: a crown tower's DAMAGE is 2.18 whatever
# its health's scale - the King's 50 is 109 like a Princess Tower's, not 100 - and so is the Royal
# Chef's and its king's (50 -> 109, the table said 128). The Cannoneer's 125 is 320 and the Dagger
# Duchess's 42 is 107: a card's scale.)
TOWER_DMG = {"KingTower": 2.18, "PrincessTower": 2.18, "ChefTowerKing": 2.18, "ChefTower": 2.18}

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
    # how far a charger walks before its charge (2026-12-20, user: it should know it; the engine counts
    # its run-up as ChargeRange x 10 game units: Prince 2.5 tiles, Dark Prince / Battle Ram 3)
    "charge_dist",
    # game numbers the table didn't read until 2026-12-20 (user: "make sure there aren't any others"):
    # dashes (Bandit, Mega Knight, Golden Knight): speed, time between dashes, time it can't be hurt,
    # landing time, air time, push on landing, chain count and reach
    "jump_speed", "dash_every", "dash_safe", "dash_land", "dash_time", "dash_push", "dash_count", "dash_reach",
    # Tesla / Ghost: time to hide and to come up; Inferno's middle damage stage; Electro Giant's reflect
    # to towers and its stun; Monk's third-hit push; Skeleton Barrel's fall time; a first hit it must
    # load (Sparky); evo Battle Ram charging on after a hit; Fisherman's hook load
    "hide_time", "up_time", "ramp_mid", "reflect_tower", "reflect_stop", "push3", "kamikaze_time",
    "load_first", "charge_keep", "hook_load",
    # spawns: how long death spawns take to come in, how far they and live spawns spread, death spawns
    # pushed out (Golem, Lava Hound); crosses the river by hovering (Battle Healer, Ghost); area
    # damage reaches it while invisible (Archer Queen, Ghost); most of a kind at once (evo Skeletons)
    "death_deploy", "death_spread", "spawn_spread", "death_spawn_push", "hover", "area_hits_invis", "group_max",
    # shots and areas: chain reach (Electro Dragon), shortest throw (Executioner, The Log), troops
    # landing from a shot coming in (Goblin Barrel), width (The Log), first spawn of an area
    # (Graveyard, Royal Delivery), an area hitting the biggest targets (Lightning)
    "chain_reach", "shot_min_dist", "land_deploy", "width", "spawn_delay", "hits_biggest",
    # stop-and-go walkers (Giant, Golem, Royal Giant...): walk this long, then stand this long (their
    # "speed" is the file's, their average: 52 a tick while walking for a Giant); the wait after its
    # target is lost mid-swing before it moves on (250 ms for most, own value for some); the evo
    # Electro Dragon's chain that never ends (hops after the 3rd: less damage, no stun); clone / Skeleton
    # King's souls skip it; Fisherman's pull speeds; a champion / hero ability's cast and trigger time
    "walk_for", "stand_for", "finish_wait", "chain_endless", "chain_after_dmg", "no_clone", "no_soul",
    "pull_speed", "self_pull_speed", "ability_cast", "ability_delay",
    # what its scripted game actions do (scripted_moves: evolutions, heroes, champions): the HP share
    # that sets one off, a repeating one's interval and first run, troops it brings out, an area of
    # its own (damage, reach, push), what it does to others (slow, stop, damage over time, a level
    # lost, launched in the air, pulled down from the air, captured), to its own side around it
    # (haste) and to itself (haste, invisible, armor, heal), a hit every Nth attack, a jump back, a
    # snipe's ammo and reach, a barrage's bombs, a reflect, a change of form
    "trig_hp", "loop_every", "loop_first", "act_spawn_n", "act_spawn_hp", "act_spawn_dps", "act_area_dmg",
    "act_area_radius", "act_push", "act_slow", "act_stop", "act_dot", "act_delevel", "act_launch",
    "act_ground_air", "act_capture_dps", "act_capture_radius", "act_aura_haste", "act_self_haste",
    "act_self_invis", "act_self_armor", "act_self_heal", "act_every_hits", "act_warp", "act_ammo", "act_range",
    "act_min_range", "act_shots_n", "act_reflect", "act_transform",
    # (user 2026-12-20) Bats' quick dart into their target as they bite; the most a shot may wait at
    # random before leaving (the Hunter's pellets leave up to 0.2 s apart; each pellet's own wait is
    # drawn in the battle, not known before)
    "attack_dart", "shot_jitter",
    # second pass over the scripted actions (2026-12-20, user: "double check everything"): another
    # attack beyond this distance and its damage (evo Archers' power shot, evo Lumberjack... the
    # enraged Barbarian's throw), a stronger hit inside this distance (evo Executioner), a burst's
    # size and the time one more takes to come back (Dagger Duchess), how long an aura of its own
    # lasts (evo Baby Dragon's wind), its own slow-down (evo Minions while unseen), the time before
    # it returns (hero Mega Minion), how far past full HP a heal may go, how long a taunt holds
    "far_from", "far_dmg", "near_strong", "burst_n", "burst_recharge", "act_area_life", "act_self_slow",
    "act_return", "act_overheal", "act_taunt",
    # (checked against the engine's battles 2026-12-20) a stage past the top one
    "ramp_last",
    # (staged engine scenes 2026-12-20) the second health share at which its move runs again: the evo
    # Goblin Drill moves at 66% and at 33%
    "trig_hp2",
    # a scripted area that builds up by hits (the evo Dart Goblin's poison: 64 a second, 128 from its
    # 4th dart on one target, 307 from its 7th): act_area_dmg is the FIRST, these the next and the top
    "act_area_mid", "act_area_top",
    # (user 2026-12-22) where an area's troops come up: none nearer its middle than this, and whether
    # each one's spot is drawn at random in the battle (the Skeleton King's; Graveyard's are a fixed
    # pattern: the same battle run on under four different dice, 2026-12-22)
    "spawn_min", "spawn_random",
    # (user 2026-12-25) something it brings out - alive, by a scripted move or when it dies - attacks flying
    # units (the Ram Rider's rider, the Goblin Giant's and Goblin Hut's Spear Goblins, the Night Witch's
    # bats, the Lava Hound's pups): its own "air" is only about its own attack
    "brings_air",
    # goes for the nearest target WITHOUT its own effect on it, and for one that has it only when all do
    # (the Ram Rider's snare; on her card too, whose own unit is the ram)
    "fresh_first",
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
    return {"spawn_n": count / 10.0, "spawn_hp": v.get("hp", 0.0), "spawn_dps": v.get("dps", 0.0), "spawn_air": v.get("air", 0.0)}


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
    if num(a.get("TetherDamage")):                       # (Goblinstein's ability: who its tether hurts)
        reach(d, a.get("TetherDamageTargets"), out)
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


def reach(d: Data, name, out: dict) -> None:
    """hits_gnd / hits_air from a target filter: it is against enemy troops; the air unless it leaves flying ones out."""
    f = d.row("game_object_filters", name)
    if f.get("MatchTeamEnemy") and f.get("MatchTypeCharacters"):
        out["hits_gnd"] = 1.0
        if "Flying" not in (f.get("Filters") or []):
            out["hits_air"] = 1.0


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
    if num(dmg) or a.get("Buff"):
        reach(d, a.get("Filter"), out)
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
            does = action_fx(d, a[k], depth + 1)
            if k == "OnHitAction" and any(does.get(x) for x in ("dmg", "dot", "slow", "stop", "pull", "curse")):
                reach(d, a.get("Filter"), out)           # (its harm is in the action: Goblin Curse)
            merge(out, does)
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
    if (num(p.get("Damage")) or p.get("TargetBuff")) and p.get("Radius") and p.get("AoeToGround"):
        out["hits_gnd"] = 1.0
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
    up(v, "chain_reach", num(p.get("ChainedHitRadius")) / 10000.0)
    up(v, "shot_min_dist", num(p.get("MinDistance")) / 10000.0)
    up(v, "land_deploy", num(p.get("SpawnCharacterDeployTime")) / 5000.0)
    up(v, "width", num(p.get("RadiusY")) / 10000.0)
    up(v, "shot_jitter", num(p.get("RandomDelay")) / 1000.0)
    up(v, "gnd", 1.0 if p.get("AoeToGround") or not p.get("Radius") else 0.0)
    up(v, "air", 1.0 if p.get("AoeToAir") or not p.get("Radius") else 0.0)
    roll = p
    for _ in range(3):                                       # (The Log: the shot that lands starts one that rolls)
        up(v, "roll", num(roll.get("ProjectileRange")) / 10000.0)
        roll = d.row("projectiles", roll.get("SpawnProjectile")) if roll.get("SpawnProjectile") else {}
    up(v, "splash_air", fx.get("hits_air", 0.0))
    up(v, "brings_air", fx.get("spawn_air", 0.0))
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
    up(v, "spawn_delay", num(a.get("SpawnInitialDelay")) / 5000.0)
    up(v, "hits_biggest", 1.0 if a.get("HitBiggestTargets") else 0.0)
    if a.get("SpawnCharacter"):
        up(v, "spawn_min", num(a.get("SpawnMinRadius")) / 10000.0)
        up(v, "spawn_random", 1.0 if a.get("SpawnRandomizeSequence") else 0.0)
    # who it hits, from its target filter (game_object_filters): an area against enemy troops hits
    # the ground, and the air unless the filter leaves flying things out (Earthquake, The Log's
    # kin). Areas for one's own troops (Rage, Graveyard's spawner), buildings-only ones and ones
    # with no filter set neither. (Until 2026-12-05 areas set neither, so Earthquake looked like Zap.)
    f = d.row("game_object_filters", a.get("Filter"))
    if f.get("MatchTeamEnemy") and f.get("MatchTypeCharacters"):
        up(v, "gnd", 1.0)
        up(v, "air", 0.0 if "Flying" in (f.get("Filters") or []) else 1.0)
    # (2026-12-25, watch/air_check.py: an area whose own filter is a dummy and that starts the real one by
    # an action - Goblin Curse, Rage's damage, the evo Cannon's bombs, Goblinstein's tether - said neither)
    up(v, "gnd", fx.get("hits_gnd", 0.0))
    up(v, "air", fx.get("hits_air", 0.0))
    up(v, "splash_air", fx.get("hits_air", 0.0))
    up(v, "brings_air", fx.get("spawn_air", 0.0))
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
    # (a stop-and-go walker steps Speed x (stop + wait) / stop while walking - the engine's loader: Giant
    # 52 - and stands WaitMS in every cycle, so on average it covers its Speed: walk_for / stand_for)
    up(v, "walk_for", num(c.get("StopMovementAfterMS")) / 5000.0)
    up(v, "stand_for", num(c.get("WaitMS")) / 1000.0)
    up(v, "no_clone", 1.0 if c.get("IgnoreClone") else 0.0)
    up(v, "no_soul", 1.0 if c.get("IgnoreResurrect") else 0.0)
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
    # (2026-12-20: "the strongest" was wrong for a list that mixes attacks. The evo Musketeer's ordinary
    # shot is 218, her 3 snipe shots 392 - the table said 392 for every shot; the hero Bowler and hero
    # Electro Wizard the same with their ability's attack; the evo Inferno Dragon's four stages read as
    # its top stage from the first hit. Now: the first attack in the list is the ordinary one, the other
    # goes to far_dmg; a list of stages (Manual) is first stage / second / top like the base card's)
    own = max(num(c.get("Damage")) * L, shot_fx(d, c["Projectile"]).get("dmg", 0.0) if c.get("Projectile") else 0.0)
    stepd = [(max(num(s.get("Damage")) * L, shot_fx(d, s["Projectile"]).get("dmg", 0.0) if s.get("Projectile") else 0.0) or own)
             for s in c.get("AttackSequenceList") or [] if isinstance(s, dict)]
    other, stages = 0.0, []
    # (the same for a second kind of shot: the evo Archers' ordinary arrow is the base Archers' 113,
    # their power shot 141 - the engine's battles 2026-12-20: 210 hits of 112, 111 of 140)
    first = next((x for x in (shot_fx(d, c[k]).get("dmg", 0.0) for k in ("Projectile", "CustomFirstProjectile") if c.get(k)) if x), 0.0)
    more = [x for x in (shot_fx(d, c[k]).get("dmg", 0.0) for k in ("Projectile2", "Projectile3") if c.get(k)) if x and abs(x - first) > 1e-6]
    if first and more:
        dmg_k, other = max(num(c.get("Damage")) * L, first), more[0]
    if len({round(x, 6) for x in stepd}) > 1:
        if c.get("AttackSequenceMode") == "Manual":
            stages = sorted(stepd)
            dmg_k = stages[0]
        else:
            dmg_k, other = stepd[0], max(stepd[1:], key=lambda x: abs(x - stepd[0]))
    n_shots = max(1.0, num(c.get("MultipleProjectiles")))
    # (2026-12-20, staged engine scene: the Firecracker's rocket bursts into 5 sparks of 64 - a Giant
    # took 320 a shot; the table had the one spark and no count)
    for x in shots:
        burst = (d.row("projectiles", x) or {}).get("SpawnProjectile")
        n_shots = max(n_shots, num((d.row("projectiles", burst) or {}).get("SpawnCount")) if burst else 1.0)
    every = num(c.get("HitSpeed"))
    # (2026-12-20, staged engine scene: the Executioner throws again only once its axe is back - its
    # hits on a tower came 9 ticks apart, out and back, then 40 ticks later: 2.45 s a throw, not the
    # 0.9 s of its HitSpeed - and the axe hits on the way out and on the way back)
    back = max((num((d.row("projectiles", x) or {}).get("PingpongVisualTime")) for x in shots), default=0.0)
    twice = 2.0 if back else 1.0
    every += back
    attacks = dmg_k > 0 or bool(shots) or bool(c.get("VariableDamage3"))
    if attacks:
        up(v, "dmg", dmg_k)
        up(v, "hit_every", every / 5000.0)
        up(v, "dps", dmg_k * n_shots * twice * 1000.0 / every if every > 0 else 0.0)
        up(v, "first_hit", num(c.get("LoadTime")) / 5000.0)
        up(v, "far_dmg", other)
        if stages:                                   # (a fourth stage: the evo Inferno Dragon's, after 49 hits)
            v["ramp_mid"], v["ramp_dmg"] = stages[1], stages[min(2, len(stages) - 1)]
            if len(stages) > 3:
                v["ramp_last"] = stages[-1]
        # (engine target_lost: LoadAfterRetarget / LoadFirstHit units drop the swing at once; the rest,
        # hitting every 2 ms or more, wait ATTACK_FINISH_TIME_MS 250, or their own AttackFinishTime)
        if not (c.get("LoadAfterRetarget") or c.get("LoadFirstHit")):
            up(v, "finish_wait", (num(c.get("AttackFinishTime")) if c.get("OverrideAttackFinishTime") else 250) / 1000.0)
        up(v, "range", num(c.get("Range")) / 10000.0)
        up(v, "min_range", num(c.get("MinimumRange")) / 10000.0)
        up(v, "melee", 1.0 if not shots and num(c.get("Range")) <= 2000 else 0.0)
        up(v, "gnd", 1.0 if c.get("AttacksGround") else 0.0)
        # (Golem, Ice Golem, Lava Hound: their file says AttacksAir, but they only go for buildings)
        up(v, "air", 1.0 if c.get("AttacksAir") and not c.get("TargetOnlyBuildings") else 0.0)
        up(v, "fresh_first", 1.0 if c.get("IgnoreTargetsWithBuff") and c.get("DeprioritizeTargetsWithBuff") and any(
            (d.row("projectiles", x) or {}).get("TargetBuff") == c["IgnoreTargetsWithBuff"] for x in shots) else 0.0)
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
            up(v, "chain_reach", num(p.get("ChainedHitRadius")) / 10000.0)
            up(v, "shot_jitter", num(p.get("RandomDelay")) / 1000.0)
            up(v, "roll", num(p.get("ProjectileRange")) / 10000.0)
        if c.get("ProjectileSpecial"):                     # (Fisherman's hook)
            h = d.row("projectiles", c["ProjectileSpecial"])
            up(v, "pull_speed", num(h.get("DragBackSpeed")) / 1000.0)
            up(v, "self_pull_speed", num(h.get("DragSelfSpeed")) / 1000.0)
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
    up(v, "charge_dist", num(c.get("ChargeRange")) * 10 / 10000.0)
    up(v, "charge_dmg", num(c.get("DamageSpecial")) * L)
    up(v, "charge_speed", num(c.get("ChargeSpeedMultiplier")) / 400.0)
    up(v, "jump", 1.0 if c.get("JumpEnabled") else 0.0)
    up(v, "dash_dmg", num(c.get("DashDamage")) * L)
    up(v, "dash_min", num(c.get("DashMinRange")) / 10000.0)
    up(v, "dash_max", num(c.get("DashMaxRange")) / 10000.0)
    up(v, "dash_radius", num(c.get("DashRadius")) / 10000.0)
    if not stages:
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
    up(v, "jump_speed", num(c.get("JumpSpeed")) / 1000.0)
    up(v, "attack_dart", num(c.get("AttackDashTime")) / 1000.0)
    up(v, "dash_every", num(c.get("DashCooldown")) / 5000.0)
    up(v, "dash_safe", num(c.get("DashImmuneToDamageTime")) / 1000.0)
    up(v, "dash_land", num(c.get("DashLandingTime")) / 1000.0)
    up(v, "dash_time", num(c.get("DashConstantTime")) / 5000.0)
    up(v, "dash_push", num(c.get("DashPushBack")) / 3000.0)
    up(v, "dash_count", num(c.get("DashCount")) / 10.0)
    up(v, "dash_reach", num(c.get("DashSecondaryRange")) / 10000.0)
    up(v, "hide_time", num(c.get("HideTimeMs")) / 5000.0)
    up(v, "up_time", num(c.get("UpTimeMs")) / 5000.0)
    if not stages:
        up(v, "ramp_mid", num(c.get("VariableDamage2")) * L)
    # (2026-12-20, staged engine scene: the Electro Giant's zap does 97 to a crown tower - this field's
    # 38 is a damage at level 1 like the zap's 75 (192), not a share; the table said "0.38 of it")
    up(v, "reflect_tower", num(c.get("ReflectAttackCrownTowerDamage")) * L)
    up(v, "reflect_stop", num(c.get("ReflectedAttackBuffDuration")) / 5000.0)
    up(v, "push3", num(c.get("MeleePushback3")) / 3000.0)
    up(v, "kamikaze_time", num(c.get("KamikazeTime")) / 5000.0)
    up(v, "load_first", 1.0 if c.get("LoadFirstHit") else 0.0)
    up(v, "charge_keep", 1.0 if c.get("KeepChargingAfterAttack") else 0.0)
    up(v, "hook_load", num(c.get("SpecialLoadTime")) / 5000.0)
    up(v, "death_deploy", num(c.get("DeathSpawnDeployTime")) / 5000.0)
    up(v, "death_spread", num(c.get("DeathSpawnRadius")) / 10000.0)
    up(v, "spawn_spread", num(c.get("SpawnRadius")) / 10000.0)
    up(v, "death_spawn_push", 1.0 if c.get("DeathSpawnPushback") else 0.0)
    up(v, "hover", 1.0 if c.get("Hovering") else 0.0)
    up(v, "area_hits_invis", 1.0 if c.get("AllowAreaDmgWhenInvisible") else 0.0)
    up(v, "group_max", num(c.get("GroupMaxSize")) / 10.0)
    if c.get("ManaCollectAmount") and c.get("ManaGenerateTimeMs"):
        up(v, "elixir_ps", 10.0 * num(c["ManaCollectAmount"]) / (num(c["ManaGenerateTimeMs"]) / 1000.0))
    up(v, "elixir_death", num(c.get("ManaOnDeath")) / 4.0)
    up(v, "elixir_death_opp", num(c.get("ManaOnDeathForOpponent")) / 4000.0)
    if c.get("Ability"):
        v["ability"] = 1.0
        ab = d.row("character_abilities", c["Ability"])
        up(v, "ability_cost", num(ab.get("ManaCost")) / 5.0)
        up(v, "ability_cast", num(ab.get("CastTime")) / 5000.0)
        up(v, "ability_delay", num(ab.get("TriggerDelay")) / 1000.0)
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
        up(v, "brings_air", kid.get("spawn_air", 0.0))
    elif start.get("spawn_n"):                               # (brought out by its own actions: the Goblin Hut)
        put_fx(v, start, "", ("spawn_n", "spawn_hp", "spawn_dps"))
        up(v, "spawn_every", start.get("every", 0.0))
    up(v, "brings_air", start.get("spawn_air", 0.0))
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
            up(v, "brings_air", kv.get("air", 0.0))
        else:                                                # (a bomb: what it leaves when it goes off)
            merge(death, unit_death(d, kid, depth + 1), sum_keys=())
    merge(death, unit_death(d, c, depth), sum_keys=())
    put_fx(v, death, "death_", ("dmg", "radius", "slow", "stop", "haste", "push"))
    up(v, "brings_air", death.get("spawn_air", 0.0))
    # any of its splash reaches flying units: its own splash attack, its shots' or on-hit areas,
    # what it does landing, what its death leaves (2026-12-05)
    own_splash = attacks and num(c.get("AreaDamageRadius")) and v.get("air")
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


def card_cols(d: Data, table: str, row: dict, units: dict | None = None) -> dict:
    """units: the finished unit rows. A card's a_ / b_ numbers are its unit's FINISHED row (2026-12-20:
    they were read afresh from the tables, so a card in hand had none of its unit's scripted-move
    numbers and none of the hand corrections - 79 card rows differed from their unit's row)."""
    v = {}
    up(v, "cost", num(row.get("ManaCost")) / 10.0)
    kind = {"spells_characters": "troop", "spells_buildings": "building", "spells_other": "spell"}.get(table)
    summon = row.get("SummonCharacter")
    if kind is None:                                         # (evolved and hero forms: by what they make)
        # (2026-12-20: the evolved Giant and evolved Elite Barbarians name their troops only in
        # SummonCharactersList and were read as spells - watch/table_vs_engine.py found it)
        lead = summon or next((x for x in row.get("SummonCharactersList") or [] if isinstance(x, str) and x), None)
        kind = ("building" if d.row("characters", lead).get("IsBuilding") else "troop") if lead else "spell"
    if row.get("TypeOfSpell") in ("Troop", "Building", "Spell"):
        kind = row["TypeOfSpell"].lower()
    else:
        # (2026-12-20, the engine: the Furnace walks - it is a troop in the buildings' table - and so
        # does the Heal Spirit, which read as a spell. A card that puts down a unit that walks is a troop)
        lead = summon or next((x for x in row.get("SummonCharactersList") or [] if isinstance(x, str) and x), None)
        c0 = d.row("characters", lead) if lead else None
        if c0 and not c0.get("IsBuilding") and num(c0.get("Speed")) > 0 and num(c0.get("Hitpoints")) > 0:
            kind = "troop"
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
        cols = dict(units[name]) if units and name in units else (thing_cols(d, name) or {})
        if table == "spells_other" and kind == "spell" and d.row("characters", name) and not d.has("projectiles", name):
            # a spell that is a unit going off at once (Rage's bottle, the Heal Spirit): what it leaves
            c = d.row("characters", name)
            death = unit_death(d, c)
            if death:
                cols = {**cols, **{"hit_" + k: death[k] for k in ("stop", "slow", "dot", "heal", "haste", "time") if death.get(k)},
                        "splash": death.get("radius", 0.0), "dmg": max(cols.get("dmg", 0.0), death.get("dmg", 0.0)),
                        "gnd": max(cols.get("gnd", 0.0), death.get("hits_gnd", 0.0)), "air": max(cols.get("air", 0.0), death.get("hits_air", 0.0))}
        rider = d.row("characters", name).get("SpawnCharacter")
        if units and rider in units and units[rider].get("fresh_first"):       # (the Ram Rider: the ram's rider has it)
            cols["fresh_first"] = units[rider]["fresh_first"]
        up(v, nk, count / 15.0)
        for k, x in cols.items():
            if x:
                v[pre + k] = x
    return v


def staged_areas(units: dict, root: Path = ROOT) -> dict:
    """Units whose scripted area builds up in stages (ActionBlowdartGoblinEvoDamage's DamageList):
    name -> act_area_dmg (first stage) / act_area_mid / act_area_top. 2026-12-20: the unit's row had
    the top stage alone - the engine's first darts poison for 64 a second, not 307."""
    import glob
    import tomllib
    out = {}
    L = LEVEL / 1000.0
    for f in sorted(glob.glob(str(root / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        for a in (d.get("ACTION") or {}).values():
            if isinstance(a, dict) and a.get("ClassType") == "ActionBlowdartGoblinEvoDamage" and len(a.get("DamageList") or []) > 1:
                dl = [float(x) * L for x in a["DamageList"]]
                for name in [*(d.get("CHARACTER") or {}), *(d.get("EXT") or {})]:
                    if units.get(name, {}).get("act_area_dmg"):
                        out[name] = {"act_area_dmg": dl[0], "act_area_mid": dl[1] if len(dl) > 2 else 0.0, "act_area_top": dl[-1]}
    return out


# Health and damage in points are whole numbers in the engine, rounded DOWN (value * 256 / 100 in whole
# numbers: an evolved Musketeer's 85 -> 217, not 217.6). 2026-12-20, user: the table matches the engine -
# measured on every card staged in it: 206 of 206 healths and 83 of 83 damages are the rounded-down value
# (the table's 4 decimals had even rounded three UP: Archer Queen 1001 for 1000). Per-second numbers
# (dps, dots), heals and shares keep their fractions.
WHOLE = {"hp", "shield", "dmg", "far_dmg", "charge_dmg", "dash_dmg", "ramp_mid", "ramp_dmg", "ramp_last", "reflect_dmg",
         "reflect_tower", "start_dmg", "death_dmg", "chain_after_dmg", "act_area_dmg", "act_area_mid", "act_area_top",
         "spawn_hp", "death_hp", "act_spawn_hp"}


def clean(v: dict, cols) -> dict:
    """A row while the table is being put together: full precision, so numbers worked out from other
    rows start from the game's value (finish() rounds, once, at the end)."""
    return {k: round(min(float(v[k]), 20.0), 9) for k in cols if v.get(k)}


def finish(row: dict) -> dict:
    """A row as the table stores it: health and damage in points rounded DOWN as the engine has them,
    the rest to 4 decimals."""
    out = {}
    for k, x in row.items():
        if (k[2:] if k[:2] in ("a_", "b_") else k) in WHOLE:
            x = math.floor(x * 1000.0 + 1e-6) / 1000.0
        x = round(x, 4)
        if x:
            out[k] = x
    return out


def action_damage(root: Path = ROOT) -> dict:
    """Damage the game deals through its own action classes rather than a Damage field the tables
    have: name -> columns to set. (2026-12-20: these read as no damage at all.)
      evo Blowdart Goblin's poison clouds (ActionBlowdartGoblinEvoDamage): DamageList[i] to the i-th
        cloud of its controller's AeoList, every HitSpeed ms, CrownDamageDamageMultiplier % to towers
      evo Executioner's axe (ActionExecutionerEvoProjectile): Damage to the _Normal axe of its file,
        StrongDamage to the _Strong ones"""
    import glob
    import tomllib
    out = {}
    L = LEVEL / 1000.0
    for f in sorted(glob.glob(str(root / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        acts = d.get("ACTION") or {}
        for a in acts.values():
            if not isinstance(a, dict):
                continue
            if a.get("ClassType") == "ActionBlowdartGoblinEvoDamage":
                ctl = acts.get(a.get("ActionToGetDataFrom")) or {}
                every = float(a.get("HitSpeed") or 1000)
                for name, dmg in zip(ctl.get("AeoList") or [], a.get("DamageList") or []):
                    out[name] = {"dmg": dmg * L, "area_every": every / 5000.0,
                                 "tower_cut": 1.0 - float(a.get("CrownDamageDamageMultiplier", 100)) / 100.0}
            elif a.get("ClassType") == "ActionExecutionerEvoProjectile":
                for name in [*(d.get("PROJECTILE") or {}), *(d.get("EXT") or {})]:
                    if "_Projectile_Normal" in name:
                        out[name] = {"dmg": float(a["Damage"]) * L}
                    elif "_Projectile_Strong" in name:
                        out[name] = {"dmg": float(a["StrongDamage"]) * L}
    return out


def granted_charge(root: Path = ROOT) -> dict:
    """Troops that get their charge from a buff one of their own actions gives them (OverrideChargeRange:
    evo Royal Recruits charge once their shield breaks): name -> {"charge": 1, "charge_dist"}."""
    import glob
    import tomllib
    out = {}
    for f in sorted(glob.glob(str(root / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        rng = {n: b["OverrideChargeRange"] for n, b in (d.get("BUFF") or {}).items()
               if isinstance(b, dict) and b.get("OverrideChargeRange")}
        acts = {n: rng[a["SpawnData"]] for n, a in (d.get("ACTION") or {}).items()
                if isinstance(a, dict) and a.get("SpawnType") == "BuffType" and a.get("SpawnData") in rng}
        for sect in ("CHARACTER", "EXT"):
            for n, c in (d.get(sect) or {}).items():
                hit = [acts[v] for v in (c.values() if isinstance(c, dict) else ()) if isinstance(v, str) and v in acts]
                if hit:
                    out[n] = {"charge": 1.0, "charge_dist": hit[0] * 10 / 10000.0}
    return out


FIXES = {
    # what the engine shows of the air (watch/air_check.py, 2026-12-25): the Mighty Miner's bomb and the evo
    # Electro Giant's pulse hurt a flyer; the evo Royal Giant's push doesn't, and his hits freeze nothing
    # (a "Freeze" left in his file that the game doesn't use)
    "ElectroGiant_EV1": {"splash_air": 1.0},
    "RoyalGiant_EV1": {"splash_air": 0, "hit_stop": 0, "hit_time": 0},
    # its speed-ups (+100% / +200% hit speed after 3 / 6 hits) are its own, not what its hits do
    "LittlePrince": {"hit_haste": 0, "hit_time": 0, "act_spawn_n": 0.1, "act_spawn_hp": 1.6, "act_spawn_dps": 0.1941},
    # the evo Witch heals from her skeletons' souls (act_self_heal), not when she lands; she brings
    # out 4 more skeletons every 7 s from 8 s (her ordinary skeletons stay as the base Witch's)
    "Witch_EV1": {"start_heal": 0, "spawn_every": 0.7},
    # lives as long as the cube (5 s at most), not for ever; its freeze lasts while it does
    "IceWizardHero_FreezeAeo": {"area_life": 0.5, "hit_time": 0.5},
    # the Skeleton King's graveyard brings out clones: 1 HP (the engine's battles: every one 1 / 1)
    "SkeletonKingSkeleton": {"hp": 0.001},
    # (6 of them, and 1 more a soul up to 16, one every 0.25 s; the area's 10 s would fit 40)
    "SkeletonKingGraveyard": {"spawn_hp": 0.001, "spawn_n": 0.6, "spawn_every": 0.025},
    # Graveyard's 12 skeletons come from a script: the first after 2.2 s, then one every 0.5-0.6 s, all
    # 3.5 tiles from the middle
    "Graveyard_rework": {"spawn_delay": 0.44, "spawn_min": 0.35, "spawn_every": 0.0545},
    # what these buttons do, seen by pressing each one in the engine and not (watch/ability_audit.py,
    # 2026-12-22); the rows didn't say it
    "SkeletonKing": {"act_spawn_n": 0.6, "act_spawn_hp": 0.001, "act_spawn_dps": 0.0745, "spawn_min": 0.25, "spawn_random": 1.0},
    "MightyMiner": {"act_area_dmg": 0.332, "act_area_radius": 0.3, "splash_air": 1.0},
    "BalloonHero": {"act_spawn_n": 0.1, "act_spawn_hp": 0.473, "act_spawn_dps": 0.1862},
    "MusketeerHero": {"brings_air": 1.0, "act_spawn_hp": 1.536, "act_spawn_dps": 0.297},
    "IceWizardHero": {"act_spawn_n": 0.1},
    "ArcherQueen": {"act_self_invis": 0.7},
    "WizardHero_air": {"act_area_dmg": 0.043, "act_area_radius": 0.4},             # (each shot's small whirlwind)
    "GiantBuffer": {"ability": 0, "ability_cast": 0, "ability_delay": 0},       # (the Rune Giant has no button)
    # (staged engine scenes 2026-12-20) the hero Berserker as a bear, 3.5 s: its hits 167 every 0.2 s
    # (102 every 0.6 s before), walking 135 a tick (90) - the form's row had the ordinary numbers
    "BerserkerHero_BearForm": {"dmg": 0.1679, "hit_every": 0.04, "dps": 0.8397, "speed": 1.35},
    # its only repeat is a joke (a sound every 5 s), nothing in the battle
    "MinionGiant": {"loop_every": 0, "loop_first": 0},
}


def scripted_moves(units: dict, root: Path = ROOT) -> dict:
    """What a unit's scripted game actions do, as numbers (2026-12-20, user: "do it now ... make sure
    there's nothing else missing from the scripted actions"). Evolutions, heroes and champions do
    much of what makes them different through the game's action scripts, not table fields: the evo
    Goblin Giant's goblins from half HP on, the evo Electro Giant's pulse, the evo Goblin Cage's
    capture, the evo P.E.K.K.A's heal on a kill... From each unit every action, area, shot and buff
    its own fields name is followed through its file; what each kind of action does is read from its
    own numbers. A buff reached through something that hits others (an area's hit, a shot's hit, an
    attacker's) counts as done to them, one reached straight from the unit's own actions as done to
    itself. name -> columns (the units table: spawned troops' and areas' own numbers)."""
    import glob
    import re
    import tomllib
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_effects as me
    me.ROOT = root
    allbuffs = me.all_buffs()
    L = LEVEL / 1000.0
    OTHERS = {"OnHitAction", "OnHitTargetAction", "TargetBuff", "Buff", "InstigatorAction", "ActionOnTargets",
              "HitAction", "StrongHitAction", "ActionOnDeflector"}
    out = {}
    for f in sorted(glob.glob(str(root / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        objs = {}
        for sect in ("ACTION", "AEO", "PROJECTILE", "BUFF", "ABILITY", "EXT", "VARIABLE"):
            for n, v in (d.get(sect) or {}).items():
                # (an EXT counts only as the shot, area, buff or action it extends: not a troop)
                # (one name can be an action and an area at once: the evo Tesla's appear stun; a
                # list keeps both)
                if isinstance(v, dict) and (sect != "EXT" or str(v.get("Base", "")).startswith(("PROJECTILE.", "AEO.", "BUFF.", "ACTION."))):
                    objs.setdefault(n, []).append((sect, v) if sect != "EXT" else (str(v["Base"]).split(".")[0], v))
        # (no skipping of files without an ACTION section: an action can be written in place,
        # inside the unit's own row - the Dagger Duchess's burst)
        var = {n: v.get("DefaultValue") for n, lst in objs.items() for s, v in lst if s == "VARIABLE"}

        def walk(v, other, seen, found):
            if isinstance(v, dict):
                if v.get("ClassType") and seen:                 # (an action written in place)
                    found.append(("", "ACTION", v, other))
                for k, x in v.items():
                    # ("SuccessAction": what its own move then does to the one it hit - a buff from there
                    # is on that unit (the hero Giant's 2 s stun), an area from there still its own: "t")
                    walk(x, other or ("t" if k == "SuccessAction" else k in OTHERS), seen, found)
            elif isinstance(v, list):
                for x in v:
                    walk(x, other, seen, found)
            elif isinstance(v, str) and v in objs and (v, other) not in seen:
                seen.add((v, other))
                for sect, o in objs[v]:
                    found.append((v, sect, o, other))
                    if sect == "ABILITY":               # (an ability's own "Buff" is one it gives ITSELF:
                        for k, x in o.items():          # the Archer Queen's cloak slows her, not others)
                            if k == "Buff" and isinstance(x, str) and not other:
                                found.extend((x, "SELFBUFF", o2, False) for s2, o2 in objs.get(x, []) if s2 == "BUFF")
                            walk(x, other or (k in OTHERS and k != "Buff"), seen, found)
                        continue
                    walk(o, other or sect in ("AEO", "PROJECTILE"), seen, found)

        for sect in ("CHARACTER", "EXT", "BUILDING"):
            for name, c in (d.get(sect) or {}).items():
                if not isinstance(c, dict) or name not in units:
                    continue
                found = []
                walk(c, False, {("", False)}, found)
                v, spawned = {}, {}
                for on, osect, o, other in found:
                    ct = o.get("ClassType", "")
                    if osect == "ACTION":
                        if ct == "ActionRunActionAtHealth":
                            up(v, "trig_hp", max(o.get("HealthPercentages") or [0]) / 100.0)
                        elif ct == "ActionGoblinDrillEvoRelocate":
                            up(v, "trig_hp", max(o.get("HideHpThresholds") or [0]) / 100.0)
                            up(v, "trig_hp2", (sorted(set(o.get("HideHpThresholds") or []))[-2:-1] or [0])[0] / 100.0)
                        elif ct == "ActionSkeletonBarrelPopBalloon":
                            up(v, "trig_hp", max(o.get("DropBalloonAtHpList") or [0]) / 100.0)
                            up(v, "trig_hp2", (sorted(set(o.get("DropBalloonAtHpList") or []))[-2:-1] or [0])[0] / 100.0)
                        elif ct == "ActionChangeGameObjectData" and o.get("NewCharacterData"):
                            v["act_transform"] = 1.0
                        elif ct in ("ActionInterval", "ActionHunterNetAttack", "ActionCounter") and \
                                num(o.get("Interval") or o.get("Cooldown")) > 500:   # (faster: checks and effects)
                            every = num(o.get("Interval") or o.get("Cooldown")) / 10000.0
                            if not v.get("loop_every") or every < v["loop_every"]:
                                v["loop_every"] = every
                                v["loop_first"] = num(o.get("StartCounterAt") or o.get("InitialCooldown")) / 10000.0
                            if ct == "ActionHunterNetAttack":
                                up(v, "act_range", num(o.get("Range")) / 10000.0)
                            if ct == "ActionCounter":
                                m = None
                                for on2, s2, o2, _ in found:
                                    if o2.get("ClassType") == "ActionTakeDamage" and "AddedDamage" in o2:
                                        m = re.search(r"\*\s*(\d+)", str(o2["AddedDamage"]))
                                up(v, "act_reflect", float(m.group(1)) / 4.0 if m else 0.0)
                        elif ct in ("ActionSpawn", "ActionSpawnToLocation") and o.get("SpawnType") == "CharacterType":
                            s = units.get(o.get("SpawnData"), {})
                            spawned[id(o)] = max(1.0, num(o.get("Count"))) / 10.0      # (once per action)
                            up(v, "act_spawn_hp", s.get("hp", 0.0))
                            up(v, "act_spawn_dps", s.get("dps", 0.0))
                            up(v, "brings_air", s.get("air", 0.0))
                        elif ct == "ActionGhostEvoSpawnSummon":
                            for k in ("LeftSummonType", "RightSummonType"):
                                s = units.get(o.get(k), {})
                                spawned[(id(o), k)] = 0.1
                                up(v, "act_spawn_hp", s.get("hp", 0.0))
                                up(v, "act_spawn_dps", s.get("dps", 0.0))
                        elif ct == "ActionCaptureCharacter":
                            up(v, "act_capture_dps", num(o.get("DamagePerHit")) * 1000.0 / max(1.0, num(o.get("HitFrequency"))) * L)
                            up(v, "act_capture_radius", num(o.get("CaptureRadius")) / 10000.0)
                        elif ct == "ActionMegaKnightUppercut":
                            up(v, "act_push", num(o.get("PushBackStrength")) / 3000.0)
                            m = re.search(r"%\s*(\d+)", str(o.get("ExecuteIfTrue", "")))
                            up(v, "act_every_hits", float(m.group(1)) / 5.0 if m else 0.0)
                        elif ct in ("ActionDamagingPushBack", "ActionSpawnGuard"):
                            up(v, "act_push", num(o.get("PushBackStrength")) / 3000.0)
                            up(v, "act_area_radius", num(o.get("PushBackRadius")) / 10000.0)
                            up(v, "act_area_dmg", num(o.get("PushBackDamage")) * L)
                        elif ct == "ActionExecutionerEvoProjectile":
                            up(v, "near_strong", num(o.get("StrongDamageRange")) / 10000.0)
                            # (its ordinary axe is "Damage" - the engine's battles: 179 - and the
                            # stronger one inside near_strong 241; the row said 241 for both)
                            old = units[name].get("dmg", 0.0)
                            if old and units[name].get("hp") and num(o.get("Damage")) and num(o.get("StrongDamage")):
                                v["dmg"], v["far_dmg"] = num(o["Damage"]) * L, num(o["StrongDamage"]) * L
                                v["dps"] = units[name].get("dps", 0.0) * v["dmg"] / old
                            up(v, "act_push", num(o.get("FirstStrongHitPushback")) / 3000.0)
                        elif ct == "ActionBurstAttack":
                            up(v, "burst_n", num(o.get("MaxChargeCount")) / 10.0)
                            up(v, "burst_recharge", num(o.get("RechargeTime")) / 1000.0)
                        elif ct == "ActionDoPushbackFromInstigator":
                            up(v, "act_push", num(o.get("PushbackStrength")) / 3000.0)
                        elif ct == "ActionMegaMinionHeroAbility":
                            up(v, "act_return", num(o.get("ReturnDelay")) / 10000.0)
                        elif ct == "ActionTaunt" and num(o.get("ValidDuration")) >= 500:
                            up(v, "act_taunt", num(o.get("ValidDuration")) / 10000.0)
                        elif ct in ("ActionFilter", "ActionWaitToActivate"):
                            m = re.search(r"!target_in_range\((\w+)\)", str(o.get("Condition", "")))
                            if m and m.group(1) in var:
                                up(v, "far_from", num(var[m.group(1)]) / 10000.0)
                        elif ct == "ActionWarpCharacter":
                            up(v, "act_warp", abs(num(o.get("WarpY"))) / 10000.0)
                        elif ct == "ActionMusketeerSnipe":
                            up(v, "act_ammo", num(o.get("AmmoCount")) / 10.0)
                            up(v, "act_range", num(o.get("SnipeMaxRange")) / 100000.0)
                            up(v, "act_min_range", num(o.get("SnipeMinRange")) / 10000.0)
                            up(v, "far_from", num(o.get("SnipeMinRange")) / 10000.0)
                        elif ct == "ActionCannonBarrage":
                            up(v, "act_shots_n", len(o.get("BombHorizontalOffsets") or []) / 10.0)
                        elif ct == "ActionKnockback":
                            up(v, "act_launch", num(o.get("Duration")) / 1000.0)
                        elif ct == "ActionAirToGround" and other:     # (the evo Royal Hogs' own landing: not this)
                            up(v, "act_ground_air", num(o.get("TotalDuration")) / 5000.0)
                        elif ct == "ActionSetCharacterLevel" and o.get("RelativeLevelAdjustmentExpression") in var:
                            lv = num(var[o["RelativeLevelAdjustmentExpression"]])
                            if lv < 0:
                                up(v, "act_delevel", -lv / 3.0)
                        if num(o.get("MaxOverHealPercent")) > 100:
                            up(v, "act_overheal", num(o["MaxOverHealPercent"]) / 100.0)
                        if ct == "ActionSpawn" and o.get("SpawnType") == "BuffType" and o.get("SpawnData"):
                            b = me.resolved(o["SpawnData"], allbuffs) if o["SpawnData"] in allbuffs else {}
                            t = num(o.get("SpawnTime"))
                            spd = num(b.get("SpeedMultiplier"))
                            if other:
                                if spd > 100:
                                    up(v, "act_aura_haste", (spd - 100) / 100.0)
                                if spd <= -100 or num(b.get("HitSpeedMultiplier")) <= -95:
                                    up(v, "act_stop", min(t, 5000) / 5000.0)
                                elif spd < 0:
                                    up(v, "act_slow", -spd / 100.0)
                                if num(b.get("DamagePerSecond")) > 0:
                                    up(v, "act_dot", num(b["DamagePerSecond"]) * L)
                            else:
                                if spd > 100 or num(b.get("HitSpeedMultiplier")) > 100:
                                    up(v, "act_self_haste", (max(spd, num(b.get("HitSpeedMultiplier"))) - 100) / 100.0)
                                if -100 < spd < 0:
                                    up(v, "act_self_slow", -spd / 100.0)
                                if num(b.get("MaxOverHealPercent")) > 100:
                                    up(v, "act_overheal", num(b["MaxOverHealPercent"]) / 100.0)
                                if b.get("Invisible") and t < 100000:
                                    up(v, "act_self_invis", t / 5000.0)
                                if num(b.get("DamageReduction")) > 0:
                                    up(v, "act_self_armor", num(b["DamageReduction"]) / 100.0)
                                if num(b.get("HealPerSecond")) > 0:
                                    up(v, "act_self_heal", num(b["HealPerSecond"]) * min(t, 1000) / 1000.0 * L)
                    elif osect == "AEO" and other in (False, "t") and (on in units or o.get("FollowBehaviour")):
                        a = units.get(on, {})
                        if o.get("FollowBehaviour"):                  # (an aura that goes where the unit goes)
                            sh = (d.get("SHAPE") or {}).get(o.get("Shape")) or {}
                            up(v, "act_area_radius", max(num(sh.get("Width")), num(sh.get("Height")), 2 * num(sh.get("Radius"))) / 20000.0)
                            if 1000 <= num(o.get("LifeDuration")) < 100000:
                                up(v, "act_area_life", num(o["LifeDuration"]) / 10000.0)
                        # (an aura that follows the unit and gives its own side and the other side
                        # buffs: the evo Baby Dragon's wind)
                        up(v, "act_area_dmg", a.get("dmg", 0.0))
                        if a.get("dmg") and a.get("splash_air"):
                            v["splash_air"] = 1.0
                        up(v, "act_area_radius", max(a.get("splash", 0.0), num(o.get("MaxRadius")) / 10000.0))
                        up(v, "act_push", a.get("push", 0.0))
                    elif osect == "SELFBUFF":
                        b = me.resolved(on, allbuffs) if on in allbuffs else o
                        spd, hit = num(b.get("SpeedMultiplier")), num(b.get("HitSpeedMultiplier"))
                        if -100 < spd < 0:
                            up(v, "act_self_slow", -spd / 100.0)
                        if spd > 100 or hit > 100:
                            up(v, "act_self_haste", (max(spd, hit) - 100) / 100.0)
                        if num(b.get("DamageReduction")) > 0:
                            up(v, "act_self_armor", num(b["DamageReduction"]) / 100.0)
                    elif osect == "BUFF" and not other and on in allbuffs:
                        b = me.resolved(on, allbuffs)                 # (one its actions give itself, in place)
                        if num(b.get("HealPerSecond")) > 0 and num(b.get("HitFrequency")) <= 50:
                            up(v, "act_self_heal", num(b["HealPerSecond"]) * 0.05 * L)
                        if num(b.get("AllowedOverHealPerc")) > 100:
                            up(v, "act_overheal", num(b["AllowedOverHealPerc"]) / 100.0)
                    elif osect == "BUFF" and other and on in allbuffs:
                        b = me.resolved(on, allbuffs)
                        spd = num(b.get("SpeedMultiplier"))
                        if spd > 100:
                            up(v, "act_aura_haste", (spd - 100) / 100.0)
                        elif -100 < spd < 0:
                            up(v, "act_slow", -spd / 100.0)
                        if num(b.get("DamagePerSecond")) > 0:
                            up(v, "act_dot", num(b["DamagePerSecond"]) * L)
                if spawned:
                    v["act_spawn_n"] = sum(spawned.values())
                if v.get("far_from"):                  # (that other attack's shot: the strongest in its file)
                    own = units[name].get("dmg", 0.0)
                    far = max(((own * num(x["Damage"][1]) / 100.0 if isinstance(x.get("Damage"), list) and x["Damage"][:1] == ["%"]
                                else units.get(n, {}).get("dmg", 0.0))
                               for sect2 in ("PROJECTILE", "EXT") for n, x in (d.get(sect2) or {}).items()
                               if n != name and isinstance(x, dict)), default=0.0)
                    if far > units[name].get("dmg", 0.0):
                        v["far_dmg"] = far
                if v:
                    out[name] = v
    return out


def chain_attacks(root: Path = ROOT) -> dict:
    """Units whose attack is a game chain action (ActionChainProjectileAttack: the evo Electro Dragon):
    name -> its chain columns. MaxChainLength -1 = the chain never ends; the hops past the stunning
    ones use the last projectile (less damage, no stun)."""
    import glob
    import tomllib
    out = {}
    L = LEVEL / 1000.0
    for f in sorted(glob.glob(str(root / "decoded/csv_logic/**/*.toml"), recursive=True)):
        try:
            d = tomllib.loads(Path(f).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError:
            continue
        acts = d.get("ACTION") or {}
        shots = {**(d.get("PROJECTILE") or {}), **(d.get("EXT") or {})}
        for an, a in acts.items():
            if not (isinstance(a, dict) and a.get("ClassType") == "ActionChainProjectileAttack"):
                continue
            groups = {gn for gn, g in acts.items() if isinstance(g, dict) and an in (g.get("SubActions") or [])} | {an}
            last = (a.get("Projectiles") or [""])[-1]
            dmg = num((shots.get(last) or {}).get("Damage"))
            for sect in ("CHARACTER", "EXT"):
                for n, c in (d.get(sect) or {}).items():
                    steps = c.get("AttackSequenceList") if isinstance(c, dict) else None
                    if any(isinstance(st, dict) and st.get("DoAttackAction") in groups for st in steps or []):
                        out[n] = {"chain_endless": 1.0 if a.get("MaxChainLength") == -1 else 0.0,
                                  "chain_after_dmg": dmg * L, "chain_reach": num(a.get("ChainRange")) / 10000.0}
    return out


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
        if scale and cols.get("hp"):                         # (crown towers level up on their own table)
            cols["hp"] *= scale / LEVEL
        dscale = next((f for pre, f in TOWER_DMG.items() if n == pre or (n.startswith(pre) and pre in TOWER_LEVEL)), None)
        if dscale:
            for k in ("dmg", "dps"):
                if cols.get(k):
                    cols[k] *= dscale / LEVEL
        hp_scale = next((f for pre, f in TOWER_TROOP_HP.items() if n == pre), None)
        if hp_scale and cols.get("hp"):
            cols["hp"] *= hp_scale / LEVEL
        units[n] = clean(cols, COLS)
    for n, cols in {**action_damage(root), **granted_charge(root), **chain_attacks(root)}.items():
        if n in units:
            units[n] = clean({**units[n], **cols}, COLS)
    for n, cols in scripted_moves(units, root).items():
        units[n] = clean({**units[n], **cols}, COLS)
    for n, cols in staged_areas(units, root).items():
        units[n] = clean({**units[n], **cols}, COLS)
    # values the field rules got wrong, put right by hand (2026-12-20 audit, each checked in the game
    # files or the engine's battles): a buff a unit gives ITSELF read as one its hits give others, and
    # "forever" (999999 ms) read as a time
    for n, cols in FIXES.items():
        if n in units:
            units[n] = clean({**{k: x for k, x in units[n].items() if k not in cols}, **{k: x for k, x in cols.items() if x}}, COLS)
    cards = {}
    for table in ("spells_characters", "spells_buildings", "spells_other", "spells_evolved", "spells_hero_form"):
        for name, row in d.t[table].items():
            if name not in cards and not row.get("NotInUse"):
                cards[name] = clean(card_cols(d, table, {**row, "Name": name}, units), CARD_COLS)
    out = {"about": "What the AI is told about each card and unit from the game's data (tools/make_card_stats.py, "
                    "rl/model.py CardStat / UnitStat). Columns that are 0 are left out. Only add columns at the end.",
           "level": LEVEL, "cols": list(COLS), "card_cols": list(CARD_COLS),
           "units": {n: finish(r) for n, r in sorted(units.items())}, "cards": {n: finish(r) for n, r in sorted(cards.items())}}
    (ROOT / "rl/card_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    used = {k for v in units.values() for k in v}
    playable = json.loads((ROOT / "rl/cards.json").read_text(encoding="utf-8"))
    print(f"{len(units)} units ({len(missing)} names not in the data: {missing[:12]}), {len(cards)} cards; "
          f"{len(COLS)} columns ({len(set(COLS) - used)} never used: {sorted(set(COLS) - used)}); "
          f"{len(CARD_COLS)} card columns; playable cards without stats: {[c for c in playable if c not in cards]}")
    print("NOT CHECKED YET: run  python -I watch/table_vs_engine.py --table <this table>  (every card staged in the "
          "engine; restarts refuse a table that has not passed)")


if __name__ == "__main__":
    main()
