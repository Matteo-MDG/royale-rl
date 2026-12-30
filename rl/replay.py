"""Battle frames for the viewer (tools/viewer.py), and saving the battles a training run plays.

A frame is one moment of a battle as the viewer draws it (units, both players' elixir and hand,
crowns, recent plays). The trainer (--watch) writes one battle per file into runs/<name>/live/:
a first line {"info": ...}, then one frame per line (with "wall", the seconds since the battle
started, so the viewer can replay it at the pace training played it), then {"end": ...}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rl.decks import CHAMPIONS

_CHAMP_KEYS = {c.replace(" ", "") for c in CHAMPIONS}   # (battle decks name some cards without spaces)

KEEP_FILES = 30
# the game's battle timeline (battle_timelines "Default"): 1x elixir for the first 120 s, 2x for the
# next 120 s (the last minute of the 3:00 and the first of overtime), 3x for the last minute.
# Checked on the backend: 0.356 elixir/s before tick 2400, 0.714 after
RATE_TICKS = ((2400, 1), (4800, 2), (10 ** 9, 3))


def load_starts(path) -> dict:
    """Recorded battles to start training battles from (tools/real_starts.py writes the file; see
    TwoPlayerEnv.replay): {(deck 0's label, deck 1's label): [record]}, each record's "decks" as
    rl.decks.DeckEntry and its "plays" as tuples."""
    from .decks import DeckEntry
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["decks"] = tuple(DeckEntry(**d) for d in r["decks"])
        # (one copy of each card name: every worker holds all the records)
        r["plays"] = [(p[0], p[1], sys.intern(p[2]), *p[3:]) for p in r["plays"]]
        out.setdefault((r["decks"][0].label, r["decks"][1].label), []).append(r)
    return out


def elixir_rate(tick: int) -> int:
    return next(r for t, r in RATE_TICKS if tick < t)


def _status(u):
    """A unit's tags, shield and buffs for the viewer (0 when it has none)."""
    if not (u.flags or u.shield_max or u.buffs):
        return 0
    return [u.flags, u.shield, u.shield_max, [[n, ms] for n, ms in u.buffs]]


RAMP_MS = {"InfernoTower": 2000, "InfernoDragon": 2000, "MightyMiner": 2000}   # (each damage stage; rl/effects.json "ramp")
_VARS: dict = {}


def gauges(u) -> list:
    """The counters a player sees on a unit, for the viewer: [[kind, value, top]...], each measured in the game (watch/gauge_true.py,
    2026-12-29). "stage": damage stages, 1 to top, the fraction = how far to the next one (Inferno Tower / Dragon, Mighty Miner, Little
    Prince, the hero Mini P.E.K.K.A's levels, the evolved Giant's rage); "next": hits counted toward a special attack, which comes at
    top; "ammo": the Dagger Duchess's daggers, the evolved Musketeer's long shots; "souls"; "cook": the Royal Chef's next pancakes, of
    1000; "dart": the evolved Dart Goblin's darts on it (its poison is strongest from 7)."""
    if not _VARS:
        from .env import UNIT_VARS, _java_hash
        _VARS.update({_java_hash(n): n for n in UNIT_VARS})
    v = {_VARS.get(h): n for h, n in u.variables}
    t = (tuple(u.timers) + (-1,) * 21)[:21]
    out = []
    ms = u.clock if u.name in RAMP_MS and u.state == 2 else -1
    if v.get("InfernoDragon_EV1_AttackCount", 0) > 0:          # (evolved: kept from target to target; a hit every 400 ms)
        ms = (v["InfernoDragon_EV1_AttackCount"] + 1) * 400
    if ms > 0:
        out.append(["stage", round(min(3.0, 1 + ms / 2000), 2), 3])
    if v.get("LP_AttackCount", 0) > 0:                         # (faster from his 4th and 7th shot in a row)
        out.append(["stage", round(min(3.0, 1 + v["LP_AttackCount"] / 3), 2), 3])
    if t[5] > 0 and t[7] > 0:                                  # (a bar that fills up to a level)
        out.append(["stage", round(min(float(t[7]), max(0, t[6]) + min(0.99, max(0, t[4]) / t[5])), 2), t[7]])
    if v.get("giant_evo_started_rage"):
        out.append(["stage", min(3, max(1, v.get("giant_evo_current_attack_sequence", 0))), 3])
    if u.enchant >= 0 and u.enchant_n > 1:                     # (a Rune Giant's: the attack made at enchant_n - 1)
        out.append(["next", min(u.enchant, u.enchant_n - 1), u.enchant_n - 1])
    if "MegaKnight_EV1_Do_Uppercut_Counter" in v:
        out.append(["next", v["MegaKnight_EV1_Do_Uppercut_Counter"] % 2, 1])
    if "Princess_EV1_attack_count" in v:                       # (her 1st, 3rd, 5th... volley freezes)
        out.append(["next", 1 - v["Princess_EV1_attack_count"] % 2, 1])
    if "AngryBarbarian_EV_has_projectile" in v:                # (the weapon to throw: in hand or not)
        out.append(["next", int(v["AngryBarbarian_EV_has_projectile"] > 0), 1])
    if t[15] > 0 and t[14] >= 0:
        out.append(["ammo", t[14], t[15]])
    if v.get("SkeletonKing_ResurrectCharges", 0) > 0:
        out.append(["souls", v["SkeletonKing_ResurrectCharges"], 10])
    if t[18] >= 0:
        out.append(["cook", min(1000, t[18]), 1000])
    if v.get("BlowdartEvo_Hits", 0) > 0:
        out.append(["dart", min(7, v["BlowdartEvo_Hits"]), 7])
    return out


def frame_of(env, plays: list) -> dict:
    """units: [id, team, name, x, y, hp, max_hp, air, building, tower, state, target, status], and gauges(u) as a 14th
    where it has any (from run5's restart after 1500). (status: _status), sent: the plays sent in the last 40 ticks as [tick, team, card, x, y].
    Pieces with no HP at all (death bombs on their fuse, the Lumberjack's Rage bottle, a falling
    Skeleton Barrel: battle.bombs) are units too, with hp -1 (from run3 ~16150)."""
    b = env.battle
    tower_ids = {tw.id for tw in b.towers}
    units = [[u.id, u.team, u.name, u.x, u.y, u.hp, u.max_hp, int(u.air), int(u.building),
              int(u.id in tower_ids), u.state, u.target, _status(u)] + ([g] if (g := gauges(u)) else [])
             for u in b.units + getattr(b, "bombs", [])]
    sent = [[s[0], t, s[1], s[2], s[3]] for t in (0, 1) for s in getattr(b, "sent", [[], []])[t]
            if b.tick - s[0] <= 40]
    players = []
    for t in (0, 1):
        pl = b.players[t]
        deck = b.decks[t]
        nxt = deck[pl.queue[0]] if pl.queue and 0 <= pl.queue[0] < len(deck) else None
        ready = [b.slot_ready(t, s) for s in range(4)]       # (also drops pending plays that landed)
        # slots that can't be played whatever the elixir (before the first play, empty, still landing):
        # the viewer lights the rest as the bar fills between frames
        pend = {p[0] for p in getattr(b, "pending", [[], []])[t]}
        blocked = [int(b.tick < b.FIRST_PLAY_TICK or s >= len(pl.hand) or pl.hand[s] in ("-", "") or s in pend)
                   for s in range(4)]
        # the bar as a player sees it: the battle takes a card's cost when it lands, ~1 s after it
        # is played, but the game's bar drops at once (the cost is set aside)
        # (an ability press the same: the game takes its cost ABILITY_TICKS after the press)
        on_way = sum(p[2] for p in getattr(b, "pending", [[], []])[t]) + sum(
            a[2] for a in getattr(b, "abilities", [[], []])[t] if b.tick - a[0] < getattr(b, "ABILITY_TICKS", 21))
        players.append({"elixir": pl.elixir, "bar": max(0.0, pl.elixir - on_way), "hand": pl.hand[:4],
                        "cost": pl.cost[:4], "next": nxt, "ready": ready, "blocked": blocked, "towers": round(b.tower_fraction(t), 4)})
    w = b.winner() if b.over else None
    fx = [list(e) for e in getattr(b, "effects", [])]
    return {"tick": b.tick, "units": units, "fx": fx, "players": players, "crowns": b.crowns(), "plays": plays,
            "sent": sent, "rate": elixir_rate(b.tick),
            "over": b.over, "winner": None if w in (None, -1) else w, "draw": w == -1}


def result_of(env) -> dict:
    b = env.battle
    w = b.winner()
    return {"winner": None if w in (None, -1) else w, "crowns": b.crowns(), "ticks": b.tick}


class PlayLog:
    """The cards played so far in a battle, as [tick, team, card, cost], and the ability presses, as
    [tick, team, unit, cost, 1] (from run3 ~27100), in time order (the frames show the last 12)."""

    def __init__(self):
        self.log, self.seen, self.seen_ab = [], [0, 0], [0, 0]

    def update(self, b) -> list:
        new = []
        for t in (0, 1):
            for p in b.played[t][self.seen[t]:]:
                new.append([p[0], t, p[1], p[2]])
            self.seen[t] = len(b.played[t])
            ab = getattr(b, "abilities", [[], []])[t]
            # named by the deck's champion card (a deck holds one; Goblinstein's button is on its
            # doctor unit), else by the unit
            champ = next((c for c in b.decks[t] if c.replace(" ", "") in _CHAMP_KEYS), None)
            for p in ab[self.seen_ab[t]:]:
                new.append([p[0], t, champ or p[1], p[2], 1])
            self.seen_ab[t] = len(ab)
        self.log += sorted(new, key=lambda e: e[0])
        return self.log[-12:]


class BattleWriter:
    """Writes the battles one env plays into a folder, one file per battle (the last KEEP_FILES kept)."""

    def __init__(self, folder: Path, tag: str = "", keep: int | None = KEEP_FILES):
        self.folder, self.keep = Path(folder), keep          # (keep None: every battle kept - a recorded match)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tag, self.f, self.n = tag, None, 0
        self.t0 = 0.0
        self.plays = PlayLog()
        self.last_tick = None

    def start(self, env, info: dict):
        self.end_battle(None)
        info = {**info, **battle_forms(env)}
        name = f"battle_{time.strftime('%Y%m%d_%H%M%S')}_{self.tag}{self.n:05d}.jsonl"
        self.n += 1
        self.f = (self.folder / name).open("w", encoding="utf-8", buffering=1)   # line by line: the viewer follows it
        self.t0 = time.time()
        self.plays = PlayLog()
        self.last_tick = None
        self.f.write(json.dumps({"info": info}) + "\n")
        self.frame(env)
        old = sorted(self.folder.glob("battle_*.jsonl")) if self.keep else []
        for p in old[:-self.keep] if self.keep else []:
            try:
                p.unlink()
            except OSError:
                pass

    def frame(self, env):
        """One frame, unless one at this tick was written already (from run3 ~18800 the recorded
        env also calls this between engine runs: env.on_run, at most env.max_run ticks apart)."""
        if self.f is None or env.battle.tick == self.last_tick:
            return
        self.last_tick = env.battle.tick
        fr = frame_of(env, self.plays.update(env.battle))
        fr["wall"] = round(time.time() - self.t0, 3)
        self.f.write(json.dumps(fr, separators=(",", ":")) + "\n")

    def end_battle(self, env):
        if self.f is None:
            return
        if env is not None:
            self.f.write(json.dumps({"end": result_of(env)}) + "\n")
        self.f.close()
        self.f = None


def battle_forms(env) -> dict:
    """Each side's special slots and tower troop, for the viewer (from run3 ~29423): {"forms":
    [{card: "e" (evo slot) | "h" (hero slot)}] per side, "evo_cycles": [{evo-slot card: its cycles}],
    "towers": [tower troop display name, "" = the Tower Princess]}."""
    b = getattr(env, "battle", None)
    if b is None:
        return {}
    ev = getattr(b, "evo_slot", (set(), set()))
    he = getattr(b, "hero_slot", (set(), set()))
    cards = getattr(env, "cards", None)
    return {"forms": [{**{c: "e" for c in ev[t]}, **{c: "h" for c in he[t]}} for t in (0, 1)],
            "evo_cycles": [{c: cards.evo_cycles(c) for c in ev[t]} if cards is not None else {} for t in (0, 1)],
            "towers": [getattr(d, "tower", "") or "" for d in getattr(env, "decks", ("", ""))]}


def display_names(cards) -> dict:
    """Internal name -> the name players know, from the card list: the card itself
    (RageBarbarian -> Lumberjack) and the single unit of a multi-unit card (Bat -> Bat, from
    Bats). The viewer splits other names into words."""
    out = {}
    for key, c in cards.cards.items():
        disp = c["display_name"]
        out[key] = disp
        if key.endswith("s"):
            out.setdefault(key[:-1], disp[:-1] if disp.endswith("s") else disp)
    return out
