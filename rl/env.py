"""Gymnasium environments around a battle backend (rl/engine.py: an external battle program).

ClashEnv       single-agent: the learner plays one side, `opponent` plays the other.
TwoPlayerEnv   both sides act every step (simultaneous self-play).

Everything is from the acting player's point of view: the board is mirrored for the
team-1 player so "my king" is always at the bottom and one policy can play both sides.
The opponent's hand and elixir are not read from the battle; each player keeps what a player
who counts would know (OpponentView): the cards the opponent has played, in order, and an
elixir count from those plays.

Observation (dict):
  grid     float32 (C, 32, 18)  per-tile HP sums: own / enemy x ground / air / building / tower,
                                then own / enemy unit counts
  units    float32 (64, F)      per-unit features: position, HP, kind flags, state (walking /
                                attacking / deploying / other), attack clock and load, target
                                (offset and whether it is a tower), movement per tick, and flags
                                for spells in flight, spell areas and units underground. A unit
                                underground (Miner, Goblin Drill), either side's, shows its trail, not
                                its health or its target;
                                a spell in flight shows where it is and how it moves
  unit_ids int64   (64,)        unit identity index (hashed name, 0 = padding), for embeddings
  hand     int64   (5,)         card index of the 4 hand cards + next card
  cycle    int64   (3,)         its own cycle after the next card: the cards it played last (most
                                recent last), 0 where it hasn't played enough cards to know yet
  opp      int64   (8,)         opponent cards seen: [0..3] their last four plays, most recent
                                first ([3] returns to their hand next), [4..7] the others seen
                                (in their hand); 0 = not seen yet
  scalars  float32 (S,)         elixir, clock, crowns, tower HP, hand costs/affordability and the
                                opponent's counted elixir
  plays    float32 (96, P)      the last plays of both sides as this player saw them, newest first
                                (PlayHistory): whose, where (in its own view), how long ago (3 scales)
  play_ids int64   (96,)        the card of each of those plays (0 = no play)
  unit_fx  float32 (64, X)      the effects on each unit (FX): what its buffs do to it (stopped,
                                slowed, raged, poisoned, healing, invisible, cursed, pulled, ...
                                and how long they last), its shield, and for a spell area how
                                much of its time is left
  unit_bits int64  (64, 2)      each unit's game tags as the game's own word (63 bits: charging,
                                dashing, asleep, untargetable, ...) and its state number
  unit_state float32 (64, K)    each unit's timers from the game's own actions (UNIT_STATE): its
                                next repeat, its timed effect, its quest bar, waiting to switch
                                on, its ability's cooldown and charges, card cooldowns, charges,
                                uses made, a build-up bar, and its named variables (counters,
                                timers, yes/no)
  shots    float32 (16, 10)     shots in flight that land where they were aimed (a Mortar's shell,
                                a Bowler's rock...): where each is, how it moves, where and when it lands
  shot_ids int64   (16,)        which shot each is (the unit ids' table)
  card_live float32 (16, 4)     each read card's evolution cycle: on, evolved next, how far through,
                                plays to go (all 0 without evolutions)
  tower_kind int64 (2,)         its own tower troop and the opponent's (the unit ids' table; 0 = the
                                Tower Princess)
  deck     int64   (8,)         its own deck's 8 cards, sorted by card id (not in cycle order)
  card_level float32 (16, 2)    each read card's level above / below the known cards' average (all 0
                                at one level for all, tournament standard)

Action (Discrete):
  i < len(WAITS)          wait WAITS[i] ticks, then decide again (sooner if something happens);
                          with no card or ability to use, only the longest (IDLE_WAIT)
  ABILITY2                press the second button (offered when two different ones are ready)
  ABILITY                 press a champion's or hero's ability button (offered when the game
                          would take the press and its elixir is free)
  SAVE_BASE + slot        save up for hand[slot]: wait until its cost is free to spend
  SAVE_BANK               save up to BANK (9) elixir free to spend
  SAVE_ABILITY            save up for a champion's or hero's ability: until its cost is free to
                          spend (offered when the game would take the press but for the elixir)
                          While saving only threats wake it (see _woken), not a card becoming
                          affordable or a card played on the far side
  PLAY_BASE + slot*576 + row*18 + col
                          play hand[slot] at tile (col, row) now; decide again next tick
A play on a later tick is a wait followed by a play.
wait_action() and play_action() build the indices (WAIT = the usual 10-tick wait), tile_mask()
reads the tiles a slot may go on.
action_masks() -> bool array marking legal actions (use with masked policies).

Each player has its own next decision tick: a step advances to the earliest one, and
info["acting"] says whether that player decides now (other players' actions are ignored).
Every wait ends early (wake_on_events, default on) when something happens that the player
may want to answer: a card played by either side, a new enemy unit, an enemy crossing onto
its half, damage to one of its towers, one of its units dying, a card in its hand becoming
affordable, 9 elixir (FULL_WAKE), or the first tick plays are taken. A save-up only ends for
what it saves for or a threat (an enemy crossing onto its half or appearing there, damage to one
of its towers, one of its units dying).
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cards import CardTable, can_hit, spell_reach
from .decks import DeckPool, tower_row
from .engine import ARENA_H, ARENA_W, MIRROR, TOWER_PLAIN, EngineBattle, drill_moves

W, H = 18, 32
TILE = 1000
# Left-right view of each side (user 2026-12-10, stage 8). Every side has always seen its own king at the
# bottom (view_y); left-right was the arena's for both, so red saw a mirror image, not the game's
# 180-degree turn, and self-play was always left lane vs left lane (the AI plays ~100% on its own
# left). FLIP_MODES: "off" - that old view; "turn" - red turned 180 degrees as in the game (blue as
# is); "random" - each side's view also flipped left-right at random, each battle, on its own (from
# the battle's seed). The play log and replays keep the arena's columns, whatever the view.
# "off" unless CRFLIP says otherwise (the trainer's --flip sets it, for its battles and its exams'):
# stage 8 trains with "random" (user 2026-12-10: from stage 8 on), the earlier stages saw "off".
FLIP_MODES = ("off", "turn", "random")
FLIP = os.environ.get("CRFLIP", "off")
if FLIP not in FLIP_MODES:
    raise ValueError(f"CRFLIP={FLIP!r}: one of {FLIP_MODES}")
# Which way round the one-pass symmetric network (rl/model.py, --canon) reads the board, kept from decision
# to decision (user 2026-12-21; until then worked out afresh at each one, with ~2 turns a battle, nearly all
# mid-fight). The side it goes by is today's (the towers' health left against right, then the newest plays'
# lanes: read_side); the modes say when a battle's direction may change to it:
#   "off"     always (as before: obs "read" stays 0 and the network works it out itself)
#   "margin"  the towers' health differs by more than READ_MARGIN (thousands), or it is level and
#             READ_PLAYS more of the newest plays went to that side
#   "empty"   only while nothing but towers stands on the board
#   "mix"     on an empty board, or once the towers' health differs by more than READ_FAR
#   "never"   the first direction is kept all battle
# Every mode is exactly symmetric: a mirrored battle is read the other way at every decision.
# "margin" unless CRREAD says otherwise (the trainer's --read-dir sets it, for its battles and its exams');
# "off" was how every network read until update 30695 (the matches between them: watch/read_dir_match.py,
# watch/read_dir_h2h.py, 2026-12-21)
READ_MODES = ("off", "margin", "empty", "mix", "never")
READ_DIR = os.environ.get("CRREAD", "margin")
if READ_DIR not in READ_MODES:
    raise ValueError(f"CRREAD={READ_DIR!r}: one of {READ_MODES}")
READ_MARGIN, READ_PLAYS, READ_FAR = 0.5, 4, 2.0
CELLS = W * H
N_SLOTS = 4
# ticks a wait runs before the player decides again (an event ends it sooner). Any later tick is
# reached by waiting again, so a play on any tick is a wait (or a few) and a play
WAITS = (1, 2, 3, 5, 10, 20, 40)
# With no card and no ability to use now, only the longest wait is offered (and the save-ups; once
# the battle is decided and no more plays are taken, that wait alone): the
# shorter ones time nothing then (every way a card becomes playable - its cost reached, its own
# last play landing, the first tick plays are taken - ends any wait on that tick, as does anything
# to answer: see _woken; an ability's button becoming pressable too since 2026-12-05 - its
# cooldown ending stops the run there, its elixir is in _afford_at - before that a press could
# come up to 40 ticks late; no champion in run3's decks then). Run3 stage 6 (16700-17250) had turned ~300-360
# decisions a battle into 0.15 s re-checks; with only the waits under 5 ticks taken away (17295)
# it moved to the 5-tick one within 100 updates (waits 205 -> 360 a battle)
IDLE_WAIT = len(WAITS) - 1
ABILITY = len(WAITS)
# a second button (2026-12-23): with two different champions / heroes out and both ready, ABILITY presses the one
# whose unit id is lower and ABILITY2 the other (ability_buttons); offered only then - a lone ready button is
# always ABILITY. Until then one move stood for both and the engine picked. Every move after it is one further on
# than before; a network without it (rl.model.ClashNet) never chooses it
ABILITY2 = ABILITY + 1
# save up to this much elixir free to spend: one decision instead of saying "not yet" every time a
# card becomes affordable (which is how a player who spends at ~3 elixir never gets to an 8-elixir
# Golem). It still wakes for anything to answer, and at full elixir
# Saving up for a card in hand (one per slot: its cost, whatever the deck) or to BANK elixir for a
# big push. BANK is 9, not 10: a play takes its elixir only when it lands (~1 s), so a bar woken
# at 10 wastes what it gains meanwhile (0.35 elixir, 0.7 in double elixir). (Until run3 update
# ~1940 the saves were to 6, 8 and 10 elixir and every event woke them: they rarely got to 8.)
BANK = 9
SAVES = tuple(f"slot{s}" for s in range(N_SLOTS)) + (f"bank{BANK}", "ability")
SAVE_BASE = ABILITY2 + 1
SAVE_BANK = SAVE_BASE + N_SLOTS
# Saving up for an ability's elixir, as for a card in hand (2026-12-20: until then a press it could
# not pay for yet had no save-up, only waits to re-check with; user: the cards have one, even the
# 1 and 2 elixir ones). The last of the save-ups: every move after it is one further on than in a
# network saved before it (rl.model.upgrade_state_dict)
SAVE_ABILITY = SAVE_BANK + 1
SAVE_LONG = 600                        # (ticks: a save ends by its elixir or a threat well before this)
FULL_WAKE = 9.0                        # a normal wait ends at this much elixir (see BANK)
PLAY_BASE = SAVE_BASE + len(SAVES)
N_ACTIONS = PLAY_BASE + N_SLOTS * CELLS
# shared move draws (rl.model.draw_table): rows of the table a paired search copy draws its moves from
DRAW_ROWS = 1024
MAX_UNITS = 64
UNDERGROUND = 6                        # unit state while travelling underground (Miner, Goblin Drill)
LANE_SWITCH = 7                        # Mighty Miner's, digging to the other side with his ability (no card on its way)
DIGS = (UNDERGROUND, LANE_SWITCH)
GRID_C = 10
UNIT_F = 25
# HP read into the inputs at most this much: the engine gives helper objects huge HP (the hero
# Tombstone's TombstoneHero_visual_dummy: 2,559,997), which read as 2560 overflowed half precision and
# made training's first update with heroes NaN (2026-12-19). The largest real one is a King Tower's ~4,800.
HP_CAP = 20000
# Pieces the engine keeps only to draw something, left out of the AI's inputs (2026-12-20, user): the hero
# Tombstone is three pieces on one tile - the building (529 HP), the sleeping monster, and a dummy with
# 2,559,997 filler HP that nothing can hit. A player sees one tombstone; the AI got the dummy as a third
# unit with 20,000 HP, in its unit list and in the board picture's building health.
# (watch/table_vs_engine.py fails on any new piece born with filler HP until it is listed here or explained.)
GRAPHICS_ONLY = frozenset({"TombstoneHero_visual_dummy", "TombstoneHero_broken_visual_dummy"})
# Pieces that are really there but whose engine health is a filler: a Goblin Drill travelling underground
# is its own piece with 2,560 "health" until it comes up as the drill (1,313). Its owner was shown 2,560 /
# 2,560 while it dug (the opponent nothing, as for any enemy underground); now no health for either side
# (2026-12-20, user: a drill's health isn't known before it surfaces).
FILLER_HP = frozenset({"GoblinDrillDig", "GoblinDrill_EV1_Dig"})
N_SCALARS = 27
N_UNIT_IDS = 1024
# the play history (PlayHistory): the last MAX_PLAYS plays of both sides, PLAY_F numbers each.
# A battle has ~25-35 plays a side, so the newest RECENT_PLAYS (32) reach back a minute or two
# (rl.model.PlayHist reads those) and the older ones, to 96, the rest of the battle, overtime included (PlayLong;
# 2026-12-03 stall plan step 1, was 32)
MAX_PLAYS = 96
RECENT_PLAYS = 32
# (10th: played through a Mirror, user 2026-12-09; 11th-13th: the play's place in its card's evolution
# cycle as both players see it - came out evolved, plays into the cycle (/its cycle: 1 = the evolved
# one), the cycle's length (/3) - so a 1-cycle and a 2-cycle evolution read apart, user 2026-12-19;
# 14th: came out as a hero - its card in its team's hero slot, where every play is the hero; the
# opponent's shows as it lands, so every play the history holds can show it, user 2026-12-19)
PLAY_F = 14
PLAY_F_OLD = 10                        # (the width before the evolution numbers: the reading-direction rule's draws)
PLAY_AGES = (100, 1200, 6000)          # a play's age on three scales (ticks: 5 s, 60 s, 5 min), each capped at 1
PLAY_EXPIRES = 60                      # ticks after which a play that never landed is forgotten
# the effects on a unit ("unit_fx", filled by Effects from rl/effects.json: the game's own buff
# data). Everything a buff can do to the unit carrying it, by what it does and not by its name, so
# a buff of a card not played yet reads the same; "other": it has a buff that does none of these
FX = ("buffs",                                  # how many buffs it carries (/4)
      "stopped", "slowed", "faster",            # movement: frozen / stunned / snared; by how much
      "hit_stopped", "hit_slowed", "hit_faster",    # the same for its attack speed
      "hurting", "healing", "invisible",        # damage over time (Poison, Earthquake), heal, can't be targeted
      "dmg_up", "dmg_down", "armor", "exposed",     # hits harder / weaker, takes less / more damage
      "cursed", "spawns",                       # dying leaves a unit for the other side / its own
      "pulled", "clone", "charmed", "grown", "other",
      "stop_left", "buff_left",                 # time left: of what stops it (/5 s), of its longest buff (/10 s)
      "shield", "shield_share",                 # its shield's HP (/1000) and how much of it is left
      "area_left", "area_secs", "area_age",     # a spell area: share of its time left, seconds left / down (/10)
      # the last FX_RESERVED: the network's weights on them start at 0, so one filled in after the
      # layer went in (they were all 0 until then) changes no play until training finds a use for it.
      # "ramp": how far a unit whose damage builds up on one target has got (Inferno Tower / Dragon:
      # 0.5 = its second stage, 1 = full), "deploy_left": the share of its deploy time a unit still
      # has to wait, "spawner": 1 for a unit that keeps making troops or elixir (Tombstone, Witch,
      # Goblin Hut, Furnace, Elixir Collector...) and "spawn_clock": the time to its next one, in
      # 10 s (all four filled in from run3 13295). "third_hit": a unit enchanted by a Rune Giant -
      # how close its next attack is to the one that gets the extra damage (1/3, 2/3, 1 = the next
      # one), "shot_dmg" / "shot_time": the damage already on its way to the unit from homing shots,
      # as a share of its HP (1 = it is about to die), and the time until it lands, in s. Still 0:
      # "life_left" (a building's life runs down as HP, which `units` has)
      "ramp", "spawn_clock", "deploy_left", "life_left", "spawner", "third_hit", "shot_dmg", "shot_time")
FX_F = len(FX)
FX_RESERVED = 8
# a unit's timers ("unit_state", from the battle program's R line: the game's own action
# runtimes, so they work for any card that uses them). Shared by mechanism, not by card:
#   "rep_left" / "rep_share": its soonest repeating action (Interval: the Furnace's fire spirits,
#     the Ice Wizard hero's cube, evolutions' pulses...) - time to the next run (/10 s) and the
#     share of its interval left
#   "timed_left" / "timed_share": its longest timed effect (WithDuration: a king waking up, a hero
#     ability's run, the bar timers heroes show; Goblinstein's tether, the Mega Minion hero's
#     return, being pulled down by Vines / the Hunter evo) - time left (/10 s) and share left
#   "quest" / "quest_stage": a quest bar (the Mini P.E.K.K.A hero's, TimerQuest) - how full this
#     stage is, and the stage reached out of all
#   "waiting": 1 while it waits for a condition to switch on (a king tower asleep, a Goblin Hut
#     with no enemy near...)
#   "ability_cd" / "ability_charges" / "ability_ready": a champion's or hero's ability - share of
#     its cooldown left, charges (/3), and 1 when the game would take a press of its button now
#     (the ABILITY action; the elixir it costs is in `scalars` as the player's elixir)
#   "cd_left" / "cd_share": its soonest card-specific cooldown (the Hunter evo's net, the Rune
#     Giant's buff, the Dagger Duchess's next dagger, Ronin's parry, the Goblin Machine's next
#     rocket) - time left (/10 s) and share left
#   "charges": charges left out of its most (the Dagger Duchess's daggers, the Musketeer evo's ammo)
#   "uses_made": one-time uses made out of all (the Goblin Drill evo's resurfacings)
#   "build_up": a bar filling to an effect (the Royal Chef's cooking)
#   "var_count" / "var_timer" / "var_flags": the game's named per-unit variables (UNIT_VARS) -
#     a counter's share of its top (an evolution's attack count...), a variable timer's ms left
#     (/10 s), and how many of its yes/no variables are on (/2)
# Repeats faster than every 0.5 s (visual timers) and "timed effects" of a minute or more (the
# game's way of saying "for good") are left out: they tell nothing.
UNIT_STATE = ("rep_left", "rep_share", "timed_left", "timed_share", "quest", "quest_stage", "waiting",
              "ability_cd", "ability_charges", "ability_ready", "cd_left", "cd_share", "charges", "uses_made", "build_up",
              "var_count", "var_timer", "var_flags",
              # added after the layer went in (run3 ~14800; their weights start at 0, see ClashNet.load_state_dict):
              # "idle_prog" / "idle_left": a unit with a buff for when it isn't attacking (the Royal
              # Ghost going invisible, the Battle Healer healing herself) - how far the wait has run
              # (0 while it attacks, 1 = the buff is on) and the time left (/5 s);
              # "charge": how far a charging unit (Prince, Dark Prince, Battle Ram, Ram Rider) has
              # run toward its charge (1 = charging)
              "idle_prog", "idle_left", "charge",
              # (run3 ~14900) "level": its level (/16: level 11 -> 0.69), as a player reads it off
              # the unit's badge; "level_up" / "level_down": levels above / below the average level
              # of the cards this player knows in the battle (its own eight and the opponent's seen:
              # card_levels), /3 - a Mirrored card, a troop fed the Royal Chef's pancakes, one the evo
              # Electro Giant de-levelled, or in a game with mixed levels one of a higher level card
              # (from ~15000; ~14900 compared with its side's King Tower);
              # "level_gain" / "level_loss" (~15000): levels gained / lost since it came on the board
              # (the pancakes, the de-level), /3
              "level", "level_up", "level_down", "level_gain", "level_loss",
              # (2026-12-24, user) the evolved Goblin Drill, from when it first came up: where it comes up next ("next_on" 1, and how
              # far left-right / up-down that is from where it is, as a target's) and the time after ("last_..."). They follow from
              # its first spot (rl/engine.py drill_path), so both players are told; its first spot, never before it is up
              "next_on", "next_dx", "next_dy", "last_on", "last_dx", "last_dy")
US_F = len(UNIT_STATE)
# shots in flight that don't follow their target (obs "shots" / "shot_ids": a Mortar's shell, a
# Bowler's rock, a Magic Archer's arrow, a Princess's arrows...): they land where they were aimed,
# whatever moves meanwhile. SHOT_F numbers each: 1 (a shot), where it is (x, y), 1 if its own,
# its movement per tick (dx, dy), where it lands relative to where it is (dx, dy), 1 when its
# time to land is known, that time (/5 s). The ones that follow their target are in each unit's
# "shot_dmg" / "shot_time"; spells in flight are rows of "units"
MAX_SHOTS = 16
SHOT_F = 10
# each card's evolution cycle (obs "card_live": a row for each of the 16 cards the network reads -
# its hand and next card, its last three plays, the opponent's eight). CL_F numbers: 1 when the
# card's evolution is on, 1 when its next play comes out evolved, how far through the cycle it is
# (plays since its last evolved one / the cycle), plays still to go (/3), 1 when the card is in a
# hero slot (2026-12-18). All 0 while no deck has evolutions or heroes. An opponent's card: its evo
# slot once its first play's diamond showed (DIAMOND_SPEED), its hero slot once played; with the
# old all-cards switch (evo_cards) only once it has been seen evolved
CARD_SLOTS = 16
CL_F = 5
# the diamond over an evo-slot card's play shows at once, except for these two (the game's
# EvoInfoSpeed): when the barrel lands / the drill surfaces, distance from the king tower / speed
# ticks after the play lands (measured 2026-12-18, watch/diamond_timing_check.py: 20 ticks + that)
DIAMOND_SPEED = {"GoblinBarrel": 400, "GoblinDrill": 275}
DIAMOND_LAND_TICKS = 20
# each read card's level (obs "card_level": a row for each of the 16 cards the network reads, as
# "card_live"): levels above / below the average of the cards this player knows the levels of
# (its own eight from the start, the opponent's as each is played), /3. All 0 when every card is
# at one level (tournament standard), so only games with mixed levels make it count
CLV_F = 2
# a card's own level index counts within its rarity (the battle program's card +0x18: common 10,
# rare 8, epic 5, legendary 2, champion 0 are all level 11); units and towers are on one scale
# (index 10 = level 11). The rarity's first level - 1, to go from one to the other
RARITY_BASE = {"Common": 0, "Rare": 2, "Epic": 5, "Legendary": 8, "Champion": 10}
# its own deck (obs "deck": the 8 cards it brought, sorted by card id so they say nothing of the
# order they come in - it knows its deck going in, not its rotation)
DECK_N = 8
# each side's tower troop (obs "tower_kind": its own, the opponent's - both are in plain sight): the
# unit id of that side's princess towers, 0 for the Tower Princess (so while every deck plays her
# the input is all 0). It stays once the towers have fallen
N_TAG_BITS = 63                        # the game's unit tags (62 today), one bit each (unit_bits[..., 0])
N_STATES = 16                          # unit states (unit_bits[..., 1]): 0 idle, 1 walking, 2 attacking, 3 dashing,
                                       # 4 deploying, 5 charge hit, 6 underground, 11-14 special (Fisherman's hook...)
# the observation's parts. "opp_kind" (which kind of opponent this battle is against, one-hot over
# OPP_KINDS) is for training's win prediction only: the policy never reads it, a player wouldn't
# know it. The env leaves it 0; the trainer fills it in for the learner's side
# "opp_real" (the opponent's real hand, its next card and its cycle, as "hand" + "cycle" are for
# itself) is the same: the win prediction's only (user 2026-12-10), the policy never reads it. In a
# search's battle copy it is the opponent's guessed cards there
# "opp_elixir" (the opponent's real elixir, as "scalars" has its own; user 2026-12-28): the win prediction's only too.
# The policy reads the count a player can keep (OpponentView), in "scalars"
OPP_COUNT = 24                         # (the counted elixir's place in "scalars")
# "read": the direction the battle is read in (READ_DIR): +1 mirrored, -1 as it is, 0 not settled (the
# one-pass symmetric network works it out itself). Not an input: only which way round the others are read
OBS_KEYS = ("grid", "units", "unit_ids", "hand", "cycle", "opp", "scalars", "opp_kind", "plays", "play_ids",
            "unit_fx", "unit_bits", "unit_state", "shots", "shot_ids", "card_live", "tower_kind", "deck", "card_level",
            "opp_real", "opp_elixir", "read")
OPP_KINDS = ("heuristic", "random", "self", "snapshot")


def read_side(obs: dict) -> tuple:
    """-> (the towers' health on the left minus the right, thousands, the enemy's counted 1.37 times; of the
    newest 8 plays whose place is known, those on the left minus those on the right): the two numbers
    rl/model.py ClashNet._canon_steady picks the reading direction by, from one observation."""
    g = obs["grid"]
    d = g[..., :W // 2] - g[..., W // 2:][..., ::-1]
    p = obs["plays"][:8]
    known = (p[:, 0] > 0) & (p[:, 4] > 0)
    x = p[:, 2]
    return (float(d[3].sum() + 1.37 * d[7].sum()),
            int(((x < 0.5 - 1e-4) & known).sum()) - int(((x > 0.5 + 1e-4) & known).sum()))


def read_next(mode: str, s: int, tw: float, ln: int, empty: bool) -> int:
    """The reading direction after a decision whose read_side is (tw, ln), from the one before it, s
    (+1 mirrored, -1 as it is, 0 none yet). read_next(mode, -s, -tw, -ln, empty) is exactly minus it."""
    sign = lambda x: (x > 0) - (x < 0)                      # noqa: E731
    want = sign(tw) or sign(ln)
    if not s or not want:
        return s or want
    if mode == "margin":
        return sign(tw) if abs(tw) > READ_MARGIN else sign(ln) if tw == 0 and abs(ln) >= READ_PLAYS else s
    if mode == "empty":
        return want if empty else s
    if mode == "mix":
        return want if empty or abs(tw) > READ_FAR else s
    return s                                                # ("never")


def play_action(slot: int, col: int, row: int) -> int:
    """The action that plays hand[slot] on tile (col, row) of the player's view now."""
    return PLAY_BASE + slot * CELLS + row * W + col


def tile_mask(mask: np.ndarray, slot: int) -> np.ndarray:
    """(CELLS,) the tiles hand[slot] may be played on, from an action mask."""
    return mask[PLAY_BASE:].reshape(N_SLOTS, CELLS)[slot]


REP_MIN_MS = 500                       # repeats faster than this: visual timers, left out
TIMED_MAX_MS = 60000                   # timed effects this long or longer: "for good", left out


_US = {n: i for i, n in enumerate(UNIT_STATE)}


def unit_timers(out: np.ndarray, r: tuple) -> None:
    """Fill out (US_F,) (UNIT_STATE) from a unit's R-line numbers r = (rep, rep_len, dur, dur_len,
    quest, quest_len, stage, stages, wait, ab_cd, ab_cd_full, ab_charges, cd, cd_full, chg, chg_max,
    used, used_max, prog, ab_check, ab_cost); -1 = none (an older backend's shorter line: the rest
    as none)."""
    r = (tuple(r) + (-1,) * 21)[:21]
    rep, rep_len, dur, dur_len, qt, q_len, stage, stages, wait, ab_cd, ab_full, ab_n = r[:12]
    cd, cd_full, chg, chg_max, used, used_max, prog, ab_check, _ab_cost = r[12:21]
    if rep >= 0 and rep_len >= REP_MIN_MS:
        out[_US["rep_left"]] = min(1.0, rep / 10000.0)
        out[_US["rep_share"]] = min(1.0, rep / rep_len)
    if dur >= 0 and 0 < dur_len < TIMED_MAX_MS:
        out[_US["timed_left"]] = min(1.0, dur / 10000.0)
        out[_US["timed_share"]] = min(1.0, dur / dur_len)
    if q_len > 0:
        out[_US["quest"]] = min(1.0, max(0, qt) / q_len)
        out[_US["quest_stage"]] = min(1.0, max(0, stage) / max(1, stages))
    out[_US["waiting"]] = float(wait > 0)
    if ab_full > 0 and ab_cd > 0:
        out[_US["ability_cd"]] = min(1.0, ab_cd / ab_full)
    if ab_n > 0:
        out[_US["ability_charges"]] = min(1.0, ab_n / 3.0)
    out[_US["ability_ready"]] = float(ab_check == 0)
    if cd >= 0 and cd_full > 0:
        out[_US["cd_left"]] = min(1.0, cd / 10000.0)
        out[_US["cd_share"]] = min(1.0, cd / cd_full)
    if chg_max > 0 and chg >= 0:
        out[_US["charges"]] = min(1.0, chg / chg_max)
    if used_max > 0 and used >= 0:
        out[_US["uses_made"]] = min(1.0, used / used_max)
    if prog >= 0:
        out[_US["build_up"]] = min(1.0, prog / 1000.0)


def _java_hash(name: str) -> int:
    """The key the game files a unit's named variable under: the name's Java String hash with its
    top bit cleared (seen: "LP_AttackCount" hashes to -1410922164, the game reports 736561484)."""
    h = 0
    for ch in name:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    return h & 0x7FFFFFFF


# the game's named per-unit variables that a player can see the effect of: name -> ("count", top),
# ("cycle", n) (the effect comes every n-th: the count mod n, out of n - 1), ("timer", _) (ms
# left) or ("flag", _). Purely visual ones are left out (Bowler_hero_tower_in_range_effect,
# Furnace_EV1_Spawn_Side_Ticker, ...), and so are set-up constants (ranges, decay times)
UNIT_VARS = {
    "LP_AttackCount": ("count", 7), "InfernoDragon_EV1_AttackCount": ("count", 50),
    # (his souls: his ability brings out 6 skeletons + 1 a soul, 16 at most, so 10 count; read as full at 3
    # until 2026-12-22)
    "SkeletonKing_ResurrectCharges": ("count", 10), "giant_evo_attack_amount": ("count", 3),
    "giant_evo_current_attack_sequence": ("count", 3), "ElectroGiant_EV1_Delevel_Counter": ("count", 5),
    "AngryBarbarian_EV1_attack_sequence": ("count", 3), "MiniPekkaHero_levelStack": ("count", 3),
    "BalloonHero_Skeletrooper_Speed_Rampup": ("count", 80), "MegaKnight_EV1_Do_Uppercut_Counter": ("cycle", 2),
    "Princess_EV1_attack_count": ("cycle", 2),
    "InfernoDragon_EV1_AttackDecayCounter": ("timer", 0), "LP_GraceTimer": ("timer", 0),
    "ValkyrieHero_SpinDuration": ("timer", 0), "WARP_TIME": ("timer", 0),
    "WizardHero_is_flying": ("flag", 0), "IceWizardHero_is_pending_ability": ("flag", 0),
    "IceWizardHero_cube_inflight": ("flag", 0), "IceWizardHero_ability_from_kill": ("flag", 0),
    "IceWizardHero_has_spawn_cube": ("flag", 0), "AngryBarbarian_EV_has_projectile": ("flag", 0),
    "BowlerHero_is_playing_ability": ("flag", 0), "MinionHorde_EV1_has_taken_damage": ("flag", 0),
    "BarbLog_hero_another_deploy": ("flag", 0), "BarbLog_hero_ability_played": ("flag", 0),
    "MegaMinion_override_button": ("flag", 0), "MegaMinion_has_returned": ("flag", 0),
    "Tombstone_Destroy_Sequence_Started": ("flag", 0), "Tombstone_Champion_Inactive": ("flag", 0),
    "ElectroGiant_EV1_Charge_Reset": ("flag", 0), "MiniPekkaHero_ability_played": ("flag", 0),
    "giant_evo_started_rage": ("flag", 0),
    "Furnace_EV1_Spawn_Side_Ticker": ("flag", 0),           # (its next spirit comes out on the other side)
    # (not the game's own: our battle program reports the Dart Goblin evo's darts on a unit, from
    # its poison controller on that unit, under this name; the poison is strongest from 7)
    "BlowdartEvo_Hits": ("count", 7),
}
VAR_KIND = {_java_hash(n): k for n, k in UNIT_VARS.items()}


def unit_vars(out: np.ndarray, pairs: tuple) -> None:
    """Fill out's var_count / var_timer / var_flags from a unit's V-line
    (hash, value) pairs; unknown names are skipped."""
    count = timer = 0.0
    flags = 0
    for h, v in pairs:
        k = VAR_KIND.get(h)
        if k is None:
            continue
        kind, n = k
        if kind == "count":
            count = max(count, min(1.0, max(0, v) / n))
        elif kind == "cycle":
            count = max(count, (v % n) / (n - 1))
        elif kind == "timer":
            timer = max(timer, min(1.0, max(0, v) / 10000.0))
        elif v:
            flags += 1
    out[_US["var_count"]], out[_US["var_timer"]], out[_US["var_flags"]] = count, timer, min(1.0, flags / 2.0)


def wait_action(ticks: int) -> int:
    """The wait of `ticks` (one of WAITS)."""
    return WAITS.index(ticks)


def save_action(slot: int | str | None = None) -> int:
    """Save up for hand[slot]'s card, (slot None) to BANK elixir, or (slot "ability") for an ability."""
    return SAVE_BANK if slot is None else SAVE_ABILITY if slot == "ability" else SAVE_BASE + slot


WAIT = wait_action(10)                 # the usual wait: half a second, or until something happens


TICK_MS = 50
REGULATION_TICKS = 180 * 1000 // TICK_MS
OVERTIME_END_TICK = REGULATION_TICKS + 120 * 1000 // TICK_MS      # 6000: two minutes of overtime


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    draw: float = -0.5            # both sides: a draw needs equal lowest towers, i.e. a stalemate
    tower_damage: float = 0.0     # x fraction of the enemy's total tower HP removed (minus own lost); off:
                                  # only the result counts, trading tower HP for a win is fine
    crown: float = 0.0            # bonus per crown taken (minus crowns lost)
    elixir_waste: float = 0.0     # penalty per second spent at full elixir
    # x fraction of the enemy's total tower HP removed by the player's own cards costing big_cost
    # or more: their units (Golem and its Golemites, X-Bow, Balloon, Three Musketeers...: a damaged
    # tower's loss is split evenly among the units attacking it, and the big cards' units' share
    # counts) and their spells (Rocket, Lightning...: damage no unit was dealing, within
    # BIG_SPELL_TICKS of a big spell leaving the hand). Off by default; the trainer sets it per
    # batch, fading to 0 (train_selfplay.py --big-damage)
    big_damage: float = 0.0
    big_cost: int = 5


PLACEMENT_FILE = Path(__file__).resolve().parent / "placement.json"
_PLACEMENT: dict = {}


# the game's tiles in a player's own view (row 0 = its back row)
BACK_ROW = np.zeros(W, bool)
BACK_ROW[6:12] = True                    # the 6 tiles behind the king
KING_TILES = (slice(1, 5), slice(7, 11))     # the king tower, 4x4
PRINCESS_ROWS = slice(5, 8)                  # the princess towers, 3x3 (columns 2-4 and 13-15)


def _placement_maps(team: int) -> dict:
    """The measured placement maps of a team as (H, W) bool arrays in its own view: troop /
    building / pocket ('#' tiles: the unit lands there) and taken (not refused). Only the viewer
    still reads these (to draw the board's edges); the action mask uses the game's own drop check
    (Encoder.action_mask, EngineBattle.zones)."""
    if team not in _PLACEMENT:
        doc = json.loads(PLACEMENT_FILE.read_text(encoding="utf-8"))[f"team{team}"]
        troop = np.array([list(row) for row in doc["troop"][::-1]])        # stored back row last
        # the game's own tiles on top of what the backend takes (it is more lenient: it snaps a
        # play to a tile centre and accepts one more spot in the back row, and plays on the
        # tower tiles, pushing the troop out): the 6 back-row tiles behind the king, nothing on
        # the king tower's 4x4 tiles (the princess towers' 3x3: see placement()), and nothing past
        # the front row: the backend also takes the first bridge tile, the game doesn't show it
        own = troop == "#"
        own[0] &= BACK_ROW
        own[KING_TILES] = False
        bridge = own[15].copy()
        own[15:] = False
        # buildings: the same own-half tiles, but not the back row or the bridges (the backend
        # moves them off those; the measured building map is noisy from buildings left standing)
        building = own.copy()
        building[0] = False
        building[15:] = False
        # a fallen enemy princess tower opens its side: the bridge and the five rows past the
        # river, not the river-bank corners (the measured pocket map, cleaned the same way)
        pocket = np.zeros((H, W), bool)
        pocket[15] = bridge
        pocket[16] = bridge
        pocket[17:22] = True
        pocket[17] &= troop[17] != "."
        _PLACEMENT[team] = {"troop": own, "building": building, "pocket": pocket, "taken": troop != "."}
    return _PLACEMENT[team]


EFFECTS_FILE = Path(__file__).resolve().parent / "effects.json"
_EFFECTS: dict = {}


class Effects:
    """What the effects on a unit do (the observation's "unit_fx"), from the game's own data
    (rl/effects.json, written by tools/make_effects.py): each buff by its columns, each spell
    area's life. Until 2026-12-02 the AI was told none of this: a frozen troop, an invisible
    Royal Ghost, a raged Lumberjack or a Dark Prince's shield looked like any other unit."""

    def __init__(self, path: Path = EFFECTS_FILE):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        self.tags = tuple(doc["tags"])
        self.buffs = doc["buffs"]
        self.area_life = doc["area_life"]
        self.ramp = doc.get("ramp", {})                 # unit -> the attack-clock times its next stages start at
        self.deploy = doc.get("deploy", {})             # unit -> its deploy time, ms

    @classmethod
    def shared(cls) -> "Effects":
        if "fx" not in _EFFECTS:
            _EFFECTS["fx"] = cls()
        return _EFFECTS["fx"]

    def tag(self, name: str) -> int:
        """The bit of a game tag in a unit's tag word (Unit.tags)."""
        return 1 << self.tags.index(name)

    def unit(self, out: np.ndarray, u) -> None:
        """Fill out (FX_F,) for unit u from its buffs ((name, ms left)...) and its shield."""
        I = FX.index
        if u.shield_max > 0:
            out[I("shield")] = max(0, u.shield) / 1000.0
            out[I("shield_share")] = max(0, u.shield) / u.shield_max
        if not u.buffs:
            return
        up = lambda k, v: out.__setitem__(I(k), max(out[I(k)], v))                # noqa: E731
        for name, ms in u.buffs:
            d = self.buffs.get(name)
            left = min(1.0, max(0, ms) / 10000.0)
            up("buff_left", left)
            if not d:                           # (not in the data, or it does none of the things listed)
                out[I("other")] = 1.0
                continue
            for col, stop, slow, fast in (("speed", "stopped", "slowed", "faster"),
                                          ("hit", "hit_stopped", "hit_slowed", "hit_faster")):
                v = d.get(col, 0)
                if v <= -100:
                    out[I(stop)] = 1.0
                    up("stop_left", min(1.0, max(0, ms) / 5000.0))
                elif v < 0:
                    up(slow, -v / 100.0)
                elif v > 100:
                    up(fast, (v - 100) / 100.0)
            for col, key in (("dot", "hurting"), ("heal", "healing"), ("invisible", "invisible"), ("curse", "cursed"),
                             ("spawn", "spawns"), ("pull", "pulled"), ("clone", "clone"), ("charm", "charmed"),
                             ("grow", "grown")):
                if d.get(col):
                    out[I(key)] = 1.0
            dm = d.get("dmg", 0)
            if dm > 100:
                up("dmg_up", (dm - 100) / 200.0)
            elif dm < 0:
                up("dmg_down", min(1.0, -dm / 100.0))
            ar = d.get("armor", 0)
            if ar > 0:
                up("armor", min(1.0, ar / 100.0))
            elif ar < 0:
                up("exposed", min(1.0, -ar / 100.0))
        out[I("buffs")] = min(1.0, len(u.buffs) / 4.0)

    def timers(self, out: np.ndarray, u, deploying_ms: float | None, left_ms: float | None = None) -> None:
        """Fill out (FX_F,) with unit u's damage ramp (from its attack clock: the game picks the
        stage by it), its spawner's clock and, while it deploys (for deploying_ms so far, or
        left_ms to go by the game's own countdown), the share of that left."""
        if u.enchant >= 0 and u.enchant_n > 0:
            out[FX.index("third_hit")] = min(1.0, (u.enchant + 1) / u.enchant_n)
        if u.incoming > 0 and u.incoming_ms > 0:
            out[FX.index("shot_dmg")] = min(1.0, u.incoming / max(1, u.hp))
            out[FX.index("shot_time")] = min(1.0, u.incoming_ms / 1000.0)
        if u.spawn >= 0:
            out[FX.index("spawner")] = 1.0
            out[FX.index("spawn_clock")] = min(u.spawn, 20000) / 10000.0
        steps = self.ramp.get(u.name)
        if steps and u.state == 2 and u.clock > 0:
            out[FX.index("ramp")] = min(1.0, u.clock / steps[-1])
        if left_ms is not None:
            out[FX.index("deploy_left")] = min(1.0, max(0.0, left_ms / (self.deploy.get(u.name, 1000) or 1000)))
        elif deploying_ms is not None:
            total = self.deploy.get(u.name, 1000) or 1000
            out[FX.index("deploy_left")] = min(1.0, max(0.0, 1.0 - deploying_ms / total))

    def area(self, out: np.ndarray, name: str, age_ms: float) -> None:
        """Fill out (FX_F,) for a spell area that has been down age_ms."""
        I = FX.index
        out[I("area_age")] = min(1.0, max(0.0, age_ms) / 10000.0)
        life = self.area_life.get(name, 0)
        if 0 < life < 600000:                   # (a few last "for ever": 999999)
            left = max(0.0, life - age_ms)
            out[I("area_left")] = left / life
            out[I("area_secs")] = min(1.0, left / 10000.0)


class Vocab:
    """Stable integer ids for cards (hand) and units (board: a hash of the unit's name)."""

    def __init__(self, cards: CardTable):
        self.cards = ["<pad>"] + cards.playable_cards()
        self.card_id = {n: i for i, n in enumerate(self.cards)}
        self.units = ["<pad>"] + [f"#{i}" for i in range(1, N_UNIT_IDS)]

    def unit(self, name: str) -> int:
        """Its id: one of its own for every name in rl/unit_ids.json (see UNIT_IDS)."""
        i = _UNIT_CACHE.get(name)
        if i is None:
            i = UNIT_IDS["moved"].get(name)
            if i is None:
                i = 1 + zlib.crc32(name.encode()) % (N_UNIT_IDS - 1)
                if name not in _UNIT_NAMES and i in _UNIT_TAKEN:
                    i = UNIT_IDS["unknown"]         # (a name not listed yet: never another unit's id)
            if name and name not in _UNIT_NAMES:
                # (said once per process: a new card's names belong in the table, or two new names
                # could share an id, the "unknown" one or a hash id of their own)
                UNIT_UNLISTED.add(name)
                print(f"unit name {name!r} is not in rl/unit_ids.json (id {i} for now): add it", file=sys.stderr, flush=True)
            _UNIT_CACHE[name] = i
        return i


# Unit ids by name (user 2026-12-03): every unit, spell in flight and spell area the game's data has -
# evolutions and heroes included - has an id no other name shares. A name keeps its hash id unless it
# is in "moved" (where two names hashed to one id, the one the AI had been seeing kept it; the rest
# moved to free ids: from run3 ~14466 Cannon, Mega Knight, Firecracker, from ~14500 Poison, the Goblin
# Barrel in flight, the Balloon bomb's explosion and names not in any deck yet). A name not listed
# whose hash id a listed one holds gets the "unknown" id. When cards are added, list their names.
UNIT_IDS = json.loads((Path(__file__).resolve().parent / "unit_ids.json").read_text(encoding="utf-8"))
_UNIT_NAMES = frozenset(UNIT_IDS["names"])
_UNIT_TAKEN = frozenset(UNIT_IDS["moved"].get(n, 1 + zlib.crc32(n.encode()) % (N_UNIT_IDS - 1)) for n in _UNIT_NAMES)
_UNIT_CACHE: dict = {}
UNIT_UNLISTED: set = set()          # names met that the table doesn't list (each said once)


class Encoder:
    """Observations and action masks for one player, in Python, from the backend's state."""

    def __init__(self, cards: CardTable):
        self.cards, self.vocab = cards, Vocab(cards)
        self.fx = Effects.shared()
        self.flip = [False, False]              # each side's view flipped left-right (FLIP: set per battle by the env)
        self._names, self._rarity_base = None, {}   # (remembered look-ups: _card_names, unified_level)

    def view_x(self, team, x):
        """An arena x in `team`'s view (the left-right flip is its own inverse)."""
        return ARENA_W - x if self.flip[team] else x

    def view_col(self, team, col):
        """An arena tile column in `team`'s view and back (its own inverse)."""
        return W - 1 - col if self.flip[team] else col

    def real_cards(self, b, team) -> np.ndarray:
        """A side's real cards as its own "hand" + "cycle" show them: its 4 hand cards (slot order),
        its next card, then the three after the next (its last three plays, most recent last; 0
        until played). For the other side's win prediction only (obs "opp_real")."""
        out = np.zeros(8, np.int64)
        pl = b.players[team]
        for s, c in enumerate(pl.hand[:4]):
            out[s] = self.vocab.card_id.get(c, 0)
        deck = b.decks[team]
        nxt = deck[pl.queue[0]] if pl.queue and 0 <= pl.queue[0] < len(deck) else None
        if nxt:
            out[4] = self.vocab.card_id.get(nxt, 0)
        last = [c for _, c, _ in b.played[team]][-3:]
        for k, c in enumerate(last):
            out[8 - len(last) + k] = self.vocab.card_id.get(c, 0)
        return out

    @staticmethod
    def view_y(team, y):
        return y if team == 0 else ARENA_H - y

    @property
    def _spell_names(self) -> tuple:
        """Names that start a spell's projectile (FireballSpell, BarbLogProjectileRolling, ...)."""
        if not hasattr(self, "_spells"):
            self._spells = tuple(sorted((k for k in self.cards.playable_cards() if self.cards.kind(k) == "spell"),
                                        key=len, reverse=True))
        return self._spells

    def observe(self, b: EngineBattle, team: int, view=None, history=None) -> dict:
        """view: the player's OpponentView, history: the battle's PlayHistory (without them the
        parts they fill stay empty)."""
        grid = np.zeros((GRID_C, H, W), np.float32)
        units = np.zeros((MAX_UNITS, UNIT_F), np.float32)
        ids = np.zeros(MAX_UNITS, np.int64)
        unit_fx = np.zeros((MAX_UNITS, FX_F), np.float32)
        unit_bits = np.zeros((MAX_UNITS, 2), np.int64)
        unit_state = np.zeros((MAX_UNITS, US_F), np.float32)
        king_y = 3000
        rows, shot_rows = [], []
        own_lv, opp_lv, mean_lv = self.known_levels(b, team)
        # (with the death bombs on their fuse: no HP, their fuse is their deploy timer - from run3 ~14300)
        for u in b.units + getattr(b, "bombs", []):
            if u.name in GRAPHICS_ONLY:
                continue
            vy = self.view_y(team, u.y)
            row = min(H - 1, max(0, vy // TILE))
            # (a unit whose middle is exactly on the line between two columns - the King Towers, 4 tiles
            # wide on the arena's middle line - half in each: until 2026-12-14 it went in the right-hand
            # one, so the picture of a left-right symmetric board wasn't symmetric)
            cx = int(u.x // TILE)
            cols = (cx - 1, cx) if u.x == cx * TILE and 0 < cx < W else (min(W - 1, max(0, cx)),)
            share = 1.0 / len(cols)
            own = u.team == team
            cat = 3 if u.tower else 2 if u.building else 1 if u.air else 0
            for c in cols:
                col = self.view_col(team, c)
                if u.state not in DIGS and u.hp > 0 and u.name not in FILLER_HP:     # underground: no HP shown
                    grid[(0 if own else 4) + cat, row, col] += share * min(u.hp, HP_CAP) / 1000.0
                grid[8 if own else 9, row, col] += share
            rows.append((0 if own else 1, abs(vy - king_y), u, vy, own))
        # spells on their way (from the king tower) and spell areas on the board: where they are and
        # how they move, never where they are going (a player reads that from the flight path)
        for e in getattr(b, "effects", []):
            eid, kind, eteam, name, ex, ey = e[:6]
            if kind == 4 and not name.startswith(self._spell_names):
                # a unit's or tower's shot: one that doesn't follow its target goes to "shots"
                to = getattr(b, "shot_to", {}).get(eid)
                if to is not None and not to[2] and "Deco" not in name:      # ("...Deco": extra arrows for show)
                    shot_rows.append((0 if eteam != team else 1, eid, e, to))
                continue
            evy = self.view_y(team, ey)
            rows.append((0 if eteam == team else 1, abs(evy - king_y), e, evy, eteam == team))
        rows.sort(key=lambda r: (r[0], r[1]))
        by_id = {u.id: u for u in b.units}
        sgn = 1.0 if team == 0 else -1.0
        sx = -1.0 if self.flip[team] else 1.0           # (x the same way: its left-right flip)
        # (2026-12-15, speed only: the rows are gathered as lists and written in one go at the end,
        # x in its view worked out in place - the same numbers)
        flipped = self.flip[team]
        urows = []
        fx, unit_id = self.fx, self.vocab.unit
        fx_born, dig_target = getattr(b, "fx_born", {}), getattr(b, "dig_target", {})
        time_left = getattr(b, "time_left", {})         # (the game's own countdowns; else timed from our first look)
        deploy_from, level_first = getattr(b, "deploy_from", {}), getattr(b, "level_first", {})
        drill_next = getattr(b, "drill_next", {})
        us_idle_prog, us_idle_left, us_charge, us_level = _US["idle_prog"], _US["idle_left"], _US["charge"], _US["level"]
        us_up, us_down, us_gain, us_loss = _US["level_up"], _US["level_down"], _US["level_gain"], _US["level_loss"]
        for i, (_, _, u, vy, own) in enumerate(rows[:MAX_UNITS]):
            if isinstance(u, tuple):                      # a spell in flight (kind 4) or an area (3)
                kind, name, ex, ey, edx, edy = u[1], u[3], u[4], u[5], u[6], u[7]
                # a spell flying from the king tower: where it lands (its effect shows that in the game)
                land = u[8] if len(u) > 8 else None
                tdx = sx * (land[0] - ex) / ARENA_W if land else 0.0
                tdy = sgn * (land[1] - ey) / ARENA_H if land else 0.0
                urows.append([(ARENA_W - ex if flipped else ex) / ARENA_W, vy / ARENA_H] + [0.0] * 2 + [float(own)]
                             + [0.0] * 4 + [1.0] + [0.0] * 6 + [float(land is not None), tdx, tdy, 0.0]
                             + [sx * edx / 100.0, sgn * edy / 100.0, float(kind == 4), float(kind == 3), 0.0])
                ids[i] = unit_id(name)
                if kind == 3:                     # an area: how long it has been down, how long it has left
                    left = time_left.get(u[0])
                    born = fx_born.get(u[0], b.tick)
                    fx.area(unit_fx[i], name, left[1] - left[0] if left else (b.tick - born) * TICK_MS)
                continue
            # a unit travelling underground (Miner, Goblin Drill): its trail shows (the engine routes
            # it by a bridge, so many targets share the same path), not its target or its HP - to
            # EITHER player (2026-12-20, user: neither sees an underground Miner's or drill's health
            # or where it comes up; until then its owner was shown all of it)
            # (Mighty Miner's dig the same, and where he comes up: in plain sight, the same spot on the other side; 2026-12-29)
            under = u.state in DIGS
            hidden = under
            # (a King Tower asleep - inactive, or waiting to switch on - has the enemy's right-hand princess
            # tower as its target in the engine, though it shoots nothing: not shown, 2026-12-14, as it told
            # the AI which side is its right)
            asleep = "i" in u.flags or (len(u.timers) > 8 and u.timers[8] == 1)
            tg = None if hidden or asleep else by_id.get(u.target)
            tdx = sx * (tg.x - u.x) / ARENA_W if tg else 0.0
            tdy = sgn * (tg.y - u.y) / ARENA_H if tg else 0.0
            dig = dig_target.get(u.id) if hidden else None
            if dig:                               # a mirrored digger: its effect shows where it comes up
                tdx, tdy = sx * (dig[0] - u.x) / ARENA_W, sgn * (dig[1] - u.y) / ARENA_H
            hp, mhp = ((0, 0) if hidden or u.hp < 0 or u.name in FILLER_HP      # (a bomb: no HP)
                       else (min(u.hp, HP_CAP), min(u.max_hp, HP_CAP)))
            urows.append([(ARENA_W - u.x if flipped else u.x) / ARENA_W, vy / ARENA_H, hp / max(1, mhp), hp / 1000.0,
                          float(own), float(u.air), float(u.building), float(u.tower), mhp / 1000.0, 1.0,
                          float(u.state == 1), float(u.state == 2), float(u.state == 4),
                          float(u.state not in (0, 1, 2, 4)),
                          max(0, u.clock) / 2000.0, max(0, u.load) / 2000.0,
                          float(tg is not None or bool(dig)), tdx, tdy, float(bool(tg and tg.tower)),
                          sx * u.dx / 100.0, sgn * u.dy / 100.0, 0.0, 0.0, float(under)])
            ids[i] = unit_id(u.name)
            # the effects on it: its game tags, its state, what its buffs do, its shield (an enemy
            # underground: only that it is underground)
            unit_bits[i, 1] = min(max(int(u.state), 0), N_STATES - 1)
            if not hidden:
                unit_bits[i, 0] = u.tags
                if u.buffs or u.shield_max > 0:
                    fx.unit(unit_fx[i], u)
                if (u.state == 4 or u.spawn >= 0 or u.incoming_ms > 0 or u.enchant >= 0
                        or u.name in fx.ramp):
                    since = deploy_from.get(u.id) if u.state == 4 else None
                    left = time_left.get(u.id) if u.state == 4 else None
                    fx.timers(unit_fx[i], u, None if since is None else (b.tick - since) * TICK_MS, left[0] if left else None)
                if u.timers:
                    unit_timers(unit_state[i], u.timers)
                if u.variables:
                    unit_vars(unit_state[i], u.variables)
                if getattr(u, "idle_full", -1) > 0:       # (a FakeBattle's unit has none of these)
                    waiting = u.idle if u.state != 2 else u.idle_full       # (attacking: the wait starts after)
                    unit_state[i, us_idle_prog] = min(1.0, max(0.0, 1.0 - waiting / u.idle_full))
                    unit_state[i, us_idle_left] = min(1.0, max(0, waiting) / 5000.0)
                if getattr(u, "charge", -1) >= 0:
                    unit_state[i, us_charge] = min(1.0, u.charge / 10000.0)
                lv = getattr(u, "level", -1)
                if lv >= 0:
                    unit_state[i, us_level] = min(1.0, (lv + 1) / 16.0)
                    if mean_lv is not None:
                        unit_state[i, us_up] = min(1.0, max(0.0, lv - mean_lv) / 3.0)
                        unit_state[i, us_down] = min(1.0, max(0.0, mean_lv - lv) / 3.0)
                    first = level_first.get(u.id, lv)
                    unit_state[i, us_gain] = min(1.0, max(0, lv - first) / 3.0)
                    unit_state[i, us_loss] = min(1.0, max(0, first - lv) / 3.0)
            to = drill_next.get(u.id)
            if to:                                # an evolved Goblin Drill: the spots left (underground too: it follows from the first)
                for (tx, ty), k in zip(to[drill_moves(u.timers):], (_US["next_on"], _US["last_on"])):
                    unit_state[i, k:k + 3] = 1.0, sx * (tx - u.x) / ARENA_W, sgn * (ty - u.y) / ARENA_H
        if urows:
            units[:len(urows)] = urows
        vx = lambda x: (ARENA_W - x if flipped else x) / ARENA_W
        sgn_ = 1.0 if team == 0 else -1.0
        shots = np.zeros((MAX_SHOTS, SHOT_F), np.float32)
        shot_ids = np.zeros(MAX_SHOTS, np.int64)
        for i, (_, _, e, to) in enumerate(sorted(shot_rows, key=lambda r: r[:2])[:MAX_SHOTS]):
            ex, ey, edx, edy = e[4], e[5], e[6], e[7]
            speed = float(np.hypot(edx, edy))                      # (per tick; 0 the first time it is seen)
            left = float(np.hypot(to[0] - ex, to[1] - ey)) / speed * TICK_MS / 1000.0 if speed > 0 else 0.0
            shots[i] = [1.0, vx(ex), self.view_y(team, ey) / ARENA_H, float(e[2] == team),
                        sx * edx / 100.0, sgn_ * edy / 100.0, sx * (to[0] - ex) / ARENA_W, sgn_ * (to[1] - ey) / ARENA_H,
                        float(speed > 0), min(1.0, left / 5.0)]
            shot_ids[i] = self.vocab.unit(e[3])
        pl = b.players[team]
        hand = np.zeros(5, np.int64)
        for s, c in enumerate(pl.hand[:4]):
            hand[s] = self.vocab.card_id.get(c, 0)
        deck = b.decks[team]
        nxt = deck[pl.queue[0]] if pl.queue and 0 <= pl.queue[0] < len(deck) else None
        if nxt:
            hand[4] = self.vocab.card_id.get(nxt, 0)
        crowns = b.crowns()
        sc = np.zeros(N_SCALARS, np.float32)
        sc[0] = b.free_elixir(team) / 10.0
        sc[1] = b.tick / REGULATION_TICKS
        sc[2] = float(b.tick > REGULATION_TICKS)
        sc[3], sc[4] = crowns[team] / 3.0, crowns[1 - team] / 3.0
        for k, side in enumerate((team, 1 - team)):
            tw = b.towers[3 * side:3 * side + 3]
            mx = b.tower_max[3 * side:3 * side + 3]
            for j in range(3):
                # (the princess towers in its view's order, left then right: with its view flipped
                # left-right the arena's right one is on its left - until 2026-12-13 they stayed in the
                # arena's order, so in stage 8 half its battles had them the wrong way round)
                jj = 3 - j if j and self.flip[team] else j
                sc[5 + 3 * k + j] = (max(0, tw[jj].hp) / max(1, mx[jj])) if jj < len(tw) else 0.0
            sc[11 + k] = b.tower_fraction(side) if b.towers else 0.0
        for s in range(4):
            cost = pl.cost[s] if s < len(pl.cost) else 0
            sc[13 + s] = cost / 10.0
            sc[17 + s] = float(b.slot_ready(team, s))
        sc[21] = (self.cards.cost(nxt) / 10.0) if nxt else 0.0
        sc[22] = sum(1 for r in rows if r[4]) / 20.0
        sc[23] = sum(1 for r in rows if not r[4]) / 20.0
        # its own cycle, as a player who tracks it knows it: each card played goes to the back of
        # the queue, so the last three plays are the three cards after the next one (most recent
        # last); until three cards have been played, the earlier positions are unknown (0)
        cycle = np.zeros(3, np.int64)
        mine = [c for _, c, _ in b.played[team]][-3:]
        for k, c in enumerate(mine):
            cycle[3 - len(mine) + k] = self.vocab.card_id.get(c, 0)
        opp = np.zeros(8, np.int64)
        if view is not None:
            for i, c in enumerate(view.cards()):
                opp[i] = self.vocab.card_id.get(c, 0) if c else 0
            sc[OPP_COUNT] = view.elixir / 10.0
            sc[25] = len(view.order) / 8.0
        sc[26] = float(b.tick >= b.FIRST_PLAY_TICK)
        # (not which side it plays, true blue / red: a player isn't shown that - it was an input from
        # update 15395 to ~15400 and was taken out, user 2026-12-03. The game isn't mirror-perfect, so
        # it can still work it out from what it sees, as a player does)
        # the last plays of both sides as this player saw them, newest first (PlayHistory.seen_by)
        plays = np.zeros((MAX_PLAYS, PLAY_F), np.float32)
        play_ids = np.zeros(MAX_PLAYS, np.int64)
        if history is not None:
            prows, pids = [], []
            a0, a1, a2 = PLAY_AGES[0], PLAY_AGES[1], PLAY_AGES[2]
            card_id = self.vocab.card_id
            evo = self.play_evo_view(b, team)
            hero = getattr(b, "hero_slot", (set(), set()))
            for mine, card, x, y, age, on_way, mirrored, k in history.seen_by(team, b.tick)[:MAX_PLAYS]:
                where = x is not None
                cyc = evo(team if mine else 1 - team, card) if (k is not None and not mirrored) else 0
                stage = k % (cyc + 1) if cyc > 0 else 0
                prows.append([1.0, float(mine), (ARENA_W - x if flipped else x) / ARENA_W if where else 0.0,
                              (y if team == 0 else ARENA_H - y) / ARENA_H if where else 0.0, float(where),
                              min(1.0, age / a0), min(1.0, age / a1), float(on_way),
                              min(1.0, age / a2),               # (the 5-minute scale: added later)
                              float(mirrored),                  # (played through a Mirror)
                              float(cyc > 0 and stage == cyc), stage / cyc if cyc > 0 else 0.0,
                              cyc / 3.0,                        # (its evolution cycle)
                              float(not mirrored and card in hero[team if mine else 1 - team])])  # (a hero: added last)
                pids.append(card_id.get(card, 0))
            if prows:
                plays[:len(prows)] = prows
                play_ids[:len(pids)] = pids
        return {"grid": grid, "units": units, "unit_ids": ids, "hand": hand, "cycle": cycle, "opp": opp,
                "scalars": sc, "opp_kind": np.zeros(len(OPP_KINDS), np.float32), "opp_real": self.real_cards(b, 1 - team),
                "opp_elixir": np.array([b.players[1 - team].elixir / 10.0], np.float32),
                "read": np.zeros(1, np.float32),                # (the env's: TwoPlayerEnv._obs)
                "plays": plays, "play_ids": play_ids, "unit_fx": unit_fx, "unit_bits": unit_bits,
                "unit_state": unit_state, "shots": shots, "shot_ids": shot_ids,
                "card_live": self.card_live(b, team, hand, cycle, opp),
                "tower_kind": self.tower_kind(b, team),
                "deck": self.own_deck(b, team),
                "card_level": self.card_levels(b, team, hand, cycle, opp, own_lv, opp_lv, mean_lv)}

    def card_index(self, card: str, level: int) -> int:
        """An in-game card level (11 = tournament standard) as the card's own level index."""
        r = (self.cards.cards.get(card) or {}).get("Rarity")
        return int(level) - 1 - RARITY_BASE.get(r, 0)

    def unified_level(self, card: str, idx: int) -> int:
        """A card's own level index (within its rarity) on the units' one scale (10 = level 11)."""
        base = self._rarity_base.get(card)
        if base is None:                        # (remembered per card: asked for every card at every observation)
            r = (self.cards.cards.get(card) or {}).get("Rarity")
            base = self._rarity_base[card] = RARITY_BASE.get(r, 0)
        return idx + base

    def _card_names(self) -> dict:
        """{card id: name} (the vocabulary's card ids the other way round), made once and again if
        the vocabulary grew (it was made anew at every observation: 12% of one, 2026-12-15)."""
        ids = self.vocab.card_id
        if self._names is None or self._names[0] != len(ids):
            self._names = (len(ids), {i: c for c, i in ids.items()})
        return self._names[1]

    def known_levels(self, b, team: int):
        """-> (its own cards' levels {card: level index on the units' scale}, the opponent's played
        cards', the average over both); ({}, {}, None) from a backend that doesn't say."""
        own, opp = {}, {}
        for c, lv in zip(b.decks[team], getattr(b, "deck_lvls", ([], []))[team]):
            if lv >= 0:
                own[c] = self.unified_level(c, lv)
        for (_, c, _), lv in zip(b.played[1 - team], getattr(b, "played_lvls", ([], []))[1 - team]):
            if lv >= 0 and c != MIRROR:
                opp[c] = self.unified_level(c, lv)
        vals = list(own.values()) + list(opp.values())
        return own, opp, (sum(vals) / len(vals) if vals else None)

    def card_levels(self, b, team: int, hand, cycle, opp, own_lv, opp_lv, mean_lv) -> np.ndarray:
        """obs "card_level": each read card's level above / below the known cards' average (CLV_F
        a row, rows as "card_live"); a Mirror's: the level it would play at."""
        out = np.zeros((CARD_SLOTS, CLV_F), np.float32)
        if mean_lv is None:
            return out
        name = self._card_names()
        pl = b.players[team]
        rows = [(int(i), own_lv, team) for i in hand] + [(int(i), own_lv, team) for i in cycle]             + [(int(i), opp_lv, 1 - team) for i in opp]
        got, vals = [], []
        for k, (cid, known, side) in enumerate(rows[:CARD_SLOTS]):
            card = name.get(cid)
            lv = known.get(card)
            if k < 4 and k < len(pl.levels) and pl.levels[k] >= 0 and card:      # (a hand card: its own)
                lv = self.unified_level(card, pl.levels[k])
            if card == MIRROR:
                # a Mirror plays its player's last card one level up, and the game shows that level
                # on the card (user 2026-12-09): the copied card's level + 1 (nothing to copy yet,
                # or its level not known: the Mirror's own, else the average). The opponent's last
                # card is one this player saw played. (Until run3 ~22500 a Mirror read as any card.)
                src = b.mirrored(side)
                base = known.get(src) if src else None
                lv = (base if base is not None else lv if lv is not None else mean_lv) + 1
            if lv is None:
                continue
            got.append(k)
            vals.append([min(1.0, max(0.0, lv - mean_lv) / 3.0), min(1.0, max(0.0, mean_lv - lv) / 3.0)])
        if got:
            out[got] = vals                     # (written in one go: the same numbers)
        return out

    def own_deck(self, b, team: int) -> np.ndarray:
        """obs "deck": the 8 cards of its own deck as card ids, sorted (no order information)."""
        ids = sorted(self.vocab.card_id.get(c, 0) for c in b.decks[team])[:DECK_N]
        out = np.zeros(DECK_N, np.int64)
        out[:len(ids)] = ids
        return out

    def tower_kind(self, b, team: int) -> np.ndarray:
        """obs "tower_kind": [its own tower troop, the opponent's] as the unit id of that side's
        princess towers; 0 for the Tower Princess."""
        out = np.zeros(2, np.int64)
        for k, t in enumerate((team, 1 - team)):
            tw = b.towers[3 * t + 1:3 * t + 2]
            if tw and tw[0].name != TOWER_PLAIN:
                out[k] = self.vocab.unit(tw[0].name)
        return out

    # ------------------------------------------------------------------ actions
    def decode(self, team: int, action: int):
        """-> ("wait", ticks) | ("ability", which button: 0 | 1) | ("save", slot, None for the bank or "ability" for an
        ability's elixir) | (slot, x, y): play hand[slot] at (x, y) in arena coordinates now."""
        if action < ABILITY:
            return ("wait", WAITS[max(0, action)])
        if action in (ABILITY, ABILITY2):
            return ("ability", action - ABILITY)
        if action < PLAY_BASE:
            return ("save", None if action == SAVE_BANK else "ability" if action == SAVE_ABILITY else action - SAVE_BASE)
        slot, cell = divmod(action - PLAY_BASE, CELLS)
        row, col = divmod(cell, W)
        return slot, self.view_col(team, col) * TILE + TILE // 2, self.view_y(team, row * TILE + TILE // 2)

    @staticmethod
    def save_cost(b: EngineBattle, team: int, slot: int):
        """The elixir to save up for hand[slot] (its cost), None when there is no card to save
        for (an empty slot, a play of it on its way, a Mirror with nothing to mirror, over 10)."""
        pl = b.players[team]
        if slot >= len(pl.hand) or pl.hand[slot] in ("-", "") or slot >= len(pl.cost):
            return None
        if any(p[0] == slot for p in b.pending[team]):
            return None
        if pl.hand[slot] == MIRROR and b.mirrored(team) is None:
            return None
        cost = pl.cost[slot]
        return cost if 0 < cost <= 10 else None

    def ability_buttons(self, b: EngineBattle, team: int) -> list:
        """The ability buttons `team` can press now: a unit for each different champion / hero, by unit id (as the
        network finds them on the board: rl.symnet), two at most - ABILITY and ABILITY2."""
        first = {}
        for u in b.ability_units(team):
            first.setdefault(self.vocab.unit(u.name), u)
        return [first[i] for i in sorted(first)][:2]

    @staticmethod
    def ability_save_cost(b: EngineBattle, team: int):
        """The elixir to save up for an ability: the cost of `team`'s cheapest ability whose button
        the game would take now (its own check, unit timer 19: cooldown over, charges left, no
        press on its way) but for the elixir (timer 20, above what is free to spend). None when
        there is none - no champion or hero out, on cooldown, affordable (then the press itself is
        offered: EngineBattle.ability_units), or plays aren't taken."""
        if b.over or b.tick < b.FIRST_PLAY_TICK:
            return None
        free = b.free_elixir(team)
        short = [u.timers[20] for u in b.units if u.team == team and len(getattr(u, "timers", ())) >= 21
                 and u.timers[19] == 0 and free < u.timers[20] <= 10]
        return min(short) if short else None

    @staticmethod
    def decided(b: EngineBattle) -> bool:
        """No more plays are taken and the battle is only winding down (it ends 70-200 ticks
        later): a king tower is down, the 3:00 are up with the crowns unequal, or overtime is up
        (the tiebreak follows). Measured: the last tick a play is taken is 3600 with a crown lead
        and 6000 at the end of overtime."""
        if any(b.towers[3 * k].hp <= 0 for k in (0, 1) if len(b.towers) > 3 * k):
            return True
        if b.tick > OVERTIME_END_TICK:
            return True
        c = b.crowns()
        return b.tick > REGULATION_TICKS and c[0] != c[1]

    def card_live(self, b, team: int, hand, cycle, opp) -> np.ndarray:
        """obs "card_live": each read card's evolution cycle (CL_F numbers a row; rows as the
        network reads the cards: hand and next card, the last three plays, the opponent's eight).
        A card with its evolution on comes out evolved on every (cycles + 1)th play, so where it
        is in its cycle follows from how often it has been played - which both players see. An
        opponent's card shows only once it has come out evolved (until then a player can't know
        its evolution is on)."""
        out = np.zeros((CARD_SLOTS, CL_F), np.float32)
        on = getattr(b, "evo_cards", None) or set()   # (the all-cards switch: cards seen with theirs on)
        slot = getattr(b, "evo_slot", (set(), set()))  # (each team's evolution slots)
        hero = getattr(b, "hero_slot", (set(), set()))
        if not on and not any(slot) and not any(hero):
            return out
        name = self._card_names()
        n_played = [{}, {}]
        for t in (0, 1):
            for _, c, _ in b.played[t]:
                n_played[t][c] = n_played[t].get(c, 0) + 1
        ids = [(int(i), team) for i in hand] + [(int(i), team) for i in cycle] + [(int(i), 1 - team) for i in opp]
        for k, (cid, t) in enumerate(ids[:CARD_SLOTS]):
            card = name.get(cid)
            n = n_played[t].get(card, 0)
            if card in hero[t] and (t == team or n > 0):
                out[k, 4] = 1.0
            in_slot = card in slot[t]
            cyc = self.cards.evo_cycles(card) if (in_slot or card in on) else 0
            if cyc <= 0:
                continue
            if t != team and not (self.diamond_seen(b, t, card) if in_slot else n > cyc):
                continue
            stage = n % (cyc + 1)
            out[k, :4] = [1.0, float(stage == cyc), stage / cyc, (cyc - stage) / 3.0]
        return out

    def play_evo_view(self, b, team: int):
        """-> f(t, card): the evolution cycle `team` knows team t's `card` has (0: none, or not known),
        by card_live's rule - its own evo slots from the start, the opponent's once the diamond
        showed (with the old all-cards switch once seen evolved). For the play history's evolution
        numbers: play k of a card (0 = its first) came out evolved when k % (cycle + 1) == cycle."""
        on = getattr(b, "evo_cards", None) or set()
        slot = getattr(b, "evo_slot", (set(), set()))
        if not on and not any(slot):
            return lambda t, card: 0
        memo: dict = {}
        def f(t, card):
            if (t, card) not in memo:
                in_slot = card in slot[t]
                cyc = self.cards.evo_cycles(card) if (in_slot or card in on) else 0
                if cyc > 0 and t != team:
                    n = sum(1 for _, c, _ in b.played[t] if c == card)
                    if not (self.diamond_seen(b, t, card) if in_slot else n > cyc):
                        cyc = 0
                memo[(t, card)] = cyc
            return memo[(t, card)]
        return f

    @staticmethod
    def diamond_seen(b, t: int, card: str) -> bool:
        """Has team t's evo-slot card shown its diamond yet: on its first play's landing, or for the
        Goblin Barrel / Drill once it lands / surfaces (DIAMOND_SPEED)."""
        if not any(c == card for _, c, _ in b.played[t]):
            return False
        speed = DIAMOND_SPEED.get(card)
        if speed is None:
            return True
        first = getattr(b, "first_sent", ({}, {}))[t].get(card)
        if first is None:                       # (a play not sent through this battle object: at once)
            return True
        tick, x, y = first[0], first[2], first[3]
        k = b.towers[3 * t] if len(b.towers) > 3 * t else None
        d = math.hypot(x - k.x, y - k.y) if k is not None else 0.0
        return b.tick >= tick + DIAMOND_LAND_TICKS + d / speed

    def corner_cards(self) -> tuple[str, ...]:
        """Cards dropped on a tile's lower-left corner (2x2 buildings: see _apply)."""
        return tuple(c for c in self.cards.playable_cards() if self.cards.anchor(c) == "corner")

    def action_mask(self, b: EngineBattle, team: int) -> np.ndarray:
        """Where each card may go is the game's own drop check, run by the backend for the hand
        it holds (EngineBattle.zones: the client's drag check, which moves a card's ghost to the
        spot the play would use, and the server's position check): a tile is offered
        when a drop there stays where it was aimed. That covers every card's rules: the own half up
        to the front row, the towers' tiles, buildings already on the board, a building's whole
        footprint, the pocket once a princess tower falls, cards that go anywhere."""
        mask = np.zeros(N_ACTIONS, bool)
        mask[:ABILITY] = True                   # the waits
        if b.over or self.decided(b):
            # no more plays are taken: nothing left to choose, so one wait (as with nothing to
            # use, IDLE_WAIT). Run3 17478-17500 spent ~28 decisions a battle, 8% of a batch, here
            mask[:IDLE_WAIT] = False
            return mask
        free = b.free_elixir(team)
        mask[ABILITY:ABILITY + len(self.ability_buttons(b, team))] = True      # the champions' / heroes' buttons the game would take now
        if b.tick >= b.FIRST_PLAY_TICK:
            pl = b.players[team]
            for s in range(N_SLOTS):            # for a card in hand it can't pay for yet
                cost = self.save_cost(b, team, s)
                mask[SAVE_BASE + s] = cost is not None and free < cost
            mask[SAVE_BANK] = free < BANK
            mask[SAVE_ABILITY] = self.ability_save_cost(b, team) is not None     # an ability it can't pay for yet
        zones = b.zones
        plays = mask[PLAY_BASE:].reshape(N_SLOTS, CELLS)                # a view into mask
        pl = b.players[team]
        for s, c in enumerate(pl.hand[:4]):
            if not b.slot_ready(team, s):
                continue
            if c == MIRROR and b.mirrored(team) is None:
                continue                        # nothing to copy yet
            p = zones[team][s]
            if p is not None:
                if self.flip[team]:
                    # (the arena's columns as its view's. A corner card goes on the tile's lower-left
                    # corner in the player's own view (_play_now): flipped, that is the arena tile's
                    # right corner - the left corner of the tile to its right, which is where the
                    # game's drop check for the arena's tile c + 1 was made)
                    if self.cards.anchor(b.mirrored(team) if c == MIRROR else c) == "corner":
                        p = np.concatenate([p[:, 1:], np.zeros((p.shape[0], 1), bool)], 1)
                    p = p[:, ::-1]
                plays[s] = p.reshape(-1)
        if not (mask[ABILITY] or plays.any()):
            mask[:IDLE_WAIT] = False            # nothing to time: see IDLE_WAIT
        return mask


def observation_space(enc: Encoder) -> spaces.Dict:
    return spaces.Dict({
        "grid": spaces.Box(0, np.inf, (GRID_C, H, W), np.float32),
        "units": spaces.Box(-1, np.inf, (MAX_UNITS, UNIT_F), np.float32),
        "unit_ids": spaces.Box(0, len(enc.vocab.units), (MAX_UNITS,), np.int64),
        "hand": spaces.Box(0, len(enc.vocab.cards), (5,), np.int64),
        "cycle": spaces.Box(0, len(enc.vocab.cards), (3,), np.int64),
        "opp": spaces.Box(0, len(enc.vocab.cards), (8,), np.int64),
        "scalars": spaces.Box(-np.inf, np.inf, (N_SCALARS,), np.float32),
        "opp_kind": spaces.Box(0, 1, (len(OPP_KINDS),), np.float32),
        "opp_real": spaces.Box(0, len(enc.vocab.cards), (8,), np.int64),
        "opp_elixir": spaces.Box(0, 1, (1,), np.float32),
        "read": spaces.Box(-1, 1, (1,), np.float32),
        "plays": spaces.Box(0, 1, (MAX_PLAYS, PLAY_F), np.float32),
        "play_ids": spaces.Box(0, len(enc.vocab.cards), (MAX_PLAYS,), np.int64),
        "unit_fx": spaces.Box(0, np.inf, (MAX_UNITS, FX_F), np.float32),
        "unit_bits": spaces.Box(0, np.iinfo(np.int64).max, (MAX_UNITS, 2), np.int64),
        "unit_state": spaces.Box(-1, 1, (MAX_UNITS, US_F), np.float32),
        "shots": spaces.Box(-np.inf, np.inf, (MAX_SHOTS, SHOT_F), np.float32),
        "shot_ids": spaces.Box(0, N_UNIT_IDS, (MAX_SHOTS,), np.int64),
        "card_live": spaces.Box(0, 1, (CARD_SLOTS, CL_F), np.float32),
        "tower_kind": spaces.Box(0, N_UNIT_IDS, (2,), np.int64),
        "deck": spaces.Box(0, len(enc.vocab.cards), (DECK_N,), np.int64),
        "card_level": spaces.Box(0, 1, (CARD_SLOTS, CLV_F), np.float32),
    })


# The elixir bar's refill, the same for both players (measured on the engine, mana per tick,
# 10000 = 1 elixir): normal, double from tick 2401, triple from 4801, none from 6004 (the end).
REFILL = ((2, 0), (2401, 178), (4801, 357), (6004, 537))        # (first tick of the next rate, rate before it)


def refill(t0: int, t1: int) -> float:
    """Elixir the bar refills in ticks (t0, t1] (before the cap of 10)."""
    total, lo = 0, t0 + 1
    for until, rate in REFILL:
        hi = min(t1, until - 1)
        if hi >= lo:
            total += (hi - lo + 1) * rate
            lo = hi + 1
    return total / 10000


def transit_objects(b: EngineBattle, team: int) -> list[tuple[int, str]]:
    """(id, name) of `team`'s things on their way: spell projectiles flying from its king tower
    and its units underground."""
    out = [(e[0], e[3]) for e in getattr(b, "effects", []) if e[2] == team and e[1] == 4 and e[3].endswith("Spell")]
    out += [(u.id, u.name) for u in b.units if u.team == team and u.state == UNDERGROUND]
    return out


def transit_names(b: EngineBattle, team: int) -> set:
    return {n for _, n in transit_objects(b, team)}


class OpponentView:
    """What one player can know about the other from what it sees, as a player who counts
    would: the cards played so far (in order: the last four are at the back of their cycle, the
    rest of those seen are in their hand) and an elixir count (both start equal, both gain at the
    rate as this player, each play and each ability costs what it costs, and the drops it sees the opponent
    get from Elixir Collectors and Elixir Golems add what they give)."""

    def __init__(self, team: int, b: EngineBattle, cards: CardTable | None = None):
        self.team, self.opp = team, 1 - team
        self.table = cards
        # the opponent's cards still on their way (a spell flying from their king, a unit
        # underground): seen when played, and noticed again when they arrive. [card, cost, seen, tick played]
        self.in_transit: list[list] = []
        self.arrived = 0                  # how many arrived in the last update (a wake event)
        self.elixir = b.players[team].elixir
        self.order: list[str] = []        # cards seen played, most recent last
        self._n = [len(b.played[0]), len(b.played[1])]
        self.bonus = 0.0                  # elixir seen gained from Collectors / Elixir Golems (for tests)

    def update(self, b: EngineBattle, own_before: float, dt: int, opp_before: float | None = None):
        """dt ticks passed. The count grows by the refill (the same for both bars) and by what this
        player sees the opponent gain: an Elixir Collector's drop, Elixir Golem pieces dying (both
        show in the game); it shrinks by each card they play. A gain is read off the opponent's bar
        only as the jump beyond refill and plays, i.e. exactly the drops a player sees, whenever they
        come (a stunned or frozen Collector produces late)."""
        regen = refill(b.tick - dt, b.tick)
        new = b.played[self.opp][self._n[self.opp]:]
        gained = spent = 0.0
        if opp_before is not None:
            now = b.players[self.opp].elixir
            jump = now - opp_before + sum(c for _, _, c in new) - regen
            if jump > 0.3 and opp_before < 10:
                # drops come in 1 and 0.5; one that fills the bar shows only the part that fitted
                gained = math.ceil(jump * 2 - 1e-6) / 2 if now >= 9.999 else round(jump * 2) / 2
            # (a champion's or hero's ability costs elixir too: both players see it used and know its price. It is
            # the drop beyond plays, whole elixir; until 2026-12-24 it was left out, so the count stayed 1-3 too high.
            # Against a full bar the refill that didn't fit isn't a drop)
            drop = min(10.0, opp_before + regen) - sum(c for _, _, c in new) - now
            if drop > 0.3:
                spent = float(math.ceil(drop - 0.15))
        self.bonus += gained
        self.elixir = max(0.0, max(min(10.0, self.elixir + regen + gained), spent) - spent)
        for _, card, cost in new:
            if card == MIRROR:                  # it travels like the card it copies
                last = [c for c in self.order if c != MIRROR]
                real = last[-1] if last else None
            else:
                real = card
            self._seen(card, cost)
            card = real or card
            if self.table is not None and self.table.transit(card):
                self.in_transit.append([card, cost, False, b.tick])
        self._n = [len(b.played[0]), len(b.played[1])]
        # a card on its way has arrived when nothing of it is still flying / underground
        moving = transit_names(b, self.opp)
        self.arrived = 0
        for entry in list(self.in_transit):
            card, cost, seen, t0 = entry
            if any(n.startswith(card) for n in moving):
                entry[2] = True
            elif seen or b.tick - t0 > 150:
                self.in_transit.remove(entry)
                self.arrived += 1

    def _seen(self, card: str, cost: int):
        self.elixir = max(self.elixir, cost) - cost           # they had at least that much
        if card in self.order:
            self.order.remove(card)
        self.order.append(card)

    def cards(self) -> list:
        """8 entries: [0..3] the last four plays, most recent first (they are in the opponent's
        cycle; [3] comes back into their hand next), [4..7] other cards seen (in their hand);
        None where nothing is known yet."""
        recent = self.order[::-1]
        return [recent[i] if i < len(recent) else None for i in range(8)]


class PlayHistory:
    """Every card played in a battle - by whom, where, when - and what each player has seen of it.
    The battle itself keeps only the card and the tick (EngineBattle.played); the place is noted
    here when the env sends the play. Nothing here is read from the other player's side:
      * its own plays a player knows from the moment it sends them (one that never lands - refused,
        or expired - is forgotten again);
      * the opponent's it sees when the card comes out (lands, ~1 s after it was sent), with the
        place it was played on, as the game shows it: a spell flying from their king tower shows
        where it lands. A Miner or Goblin Drill travels underground first: the card is seen at
        once but not where it is going, until it has come up (a mirrored one shows its target, as
        its effect does in the game).
    A play that didn't go through the env (sent to the battle directly) is listed without a place."""

    def __init__(self, cards: CardTable | None = None):
        self.table = cards
        # [team, card it plays as, x, y, tick sent, tick landed or None, place hidden from the
        #  opponent, seen underground, card in hand (Mirror for a mirrored card), its number among
        #  this team's landed plays of that hand card (0 = the first; None until it lands)]
        self.log: list[list] = []
        self._count = [{}, {}]                       # (each team's landed plays per hand card)
        self._n, self._r = [0, 0], 0                 # the battle's played / refused entries read so far

    def sent(self, b: EngineBattle, team: int, card: str, real: str | None, x: int, y: int):
        """`team` just sent hand card `card` (playing as `real`: a Mirror's copy) to (x, y)."""
        real = real or card
        if card == MIRROR:                           # (it copies the last card down when it RUNS: one still on its way goes first)
            real = next((e[8] for e in self.log[::-1] if e[0] == team and e[5] is None and e[8] != MIRROR), real)
        digs = bool(self.table is not None and self.table.transit(real) and self.table.kind(real) != "spell")
        self.log.append([team, real, x, y, b.tick, None, digs and card != MIRROR, False, card, None])

    def update(self, b: EngineBattle):
        """After each run of the battle: which plays landed, which never will, which diggers came up."""
        for t in (0, 1):
            for at, (tick, card, _) in enumerate(b.played[t][self._n[t]:], self._n[t]):
                e = next((e for e in self.log if e[0] == t and e[5] is None and e[8] == card), None)
                if e is None:                           # (not sent through the env: no place known)
                    e = [t, card, None, None, tick, None, False, False, card, None]
                    self.log.append(e)
                e[5] = tick
                if card == MIRROR:                      # (what it really copied: the card down just before it)
                    e[1] = next((c for _, c, _ in b.played[t][:at][::-1] if c != MIRROR), e[1])
                e[9] = self._count[t].get(card, 0)
                self._count[t][card] = e[9] + 1
            self._n[t] = len(b.played[t])
        for tick, team, card, _ in getattr(b, "refused", [])[self._r:]:
            e = next((e for e in self.log[::-1] if e[0] == team and e[5] is None and e[8] == card), None)
            if e is not None:
                self.log.remove(e)
        self._r = len(getattr(b, "refused", []))
        self.log = [e for e in self.log if e[5] is not None or b.tick - e[4] <= PLAY_EXPIRES]
        under = None
        for e in self.log:
            if e[6] and e[5] is not None:
                if under is None:
                    under = [[u.name for u in b.units if u.team == t and u.state == UNDERGROUND] for t in (0, 1)]
                if any(n.startswith(e[1]) for n in under[e[0]]):
                    e[7] = True
                elif e[7] or b.tick - e[5] > 150:       # (as OpponentView counts one arrived)
                    e[6] = False

    def seen_by(self, team: int, tick: int) -> list[tuple]:
        """The plays `team` has seen, newest first: (its own?, card, x, y in arena coordinates
        (None, None: place not known), ticks since it saw it, still on its way (its own, not
        landed yet), played through a Mirror, its number among that side's plays of the card (0 = the
        first: its place in the card's evolution cycle; an own play on its way counts as the next)).
        A mirrored play is listed as the card it copied and marked: the game shows a Mirror play as
        one, both players see it (user 2026-12-09)."""
        out, ahead = [], {}
        for t, card, x, y, sent, landed, hidden, _, hand, k in self.log:
            if t == team and landed is None:            # (on its way: numbered after the landed ones)
                n = ahead.get(hand, self._count[t].get(hand, 0))
                ahead[hand] = n + 1
                k = n
            if t == team:
                out.append((sent, True, card, x, y, tick - sent, landed is None, hand == MIRROR, k))
            elif landed is not None:
                out.append((landed, False, card, None if hidden else x, None if hidden else y, tick - landed, False,
                            hand == MIRROR, k))
        out.reverse()                                   # (newest entry first, as before the sort)
        out.sort(key=lambda r: -r[0])                   # (stable: of two seen on one tick, the later sent first)
        return [r[1:] for r in out]


class _Base:
    def __init__(self, cards: CardTable | None = None, deck_pool: DeckPool | None = None, *,
                 level: int | None = None, reward: RewardConfig | None = None,
                 seed: int | None = None, max_ticks: int = 12000, wake_on_events: bool = True,
                 fast_wake: bool = True):
        self.cards = cards or CardTable()
        self.pool = deck_pool or DeckPool.default(self.cards)
        self.enc = Encoder(self.cards)
        self.level, self.max_ticks = level, max_ticks
        self.wake_on_events = wake_on_events
        # fast_wake: the backend checks the wake events itself (the "wake" command), so a wait
        # is one round trip; off, the battle is run one tick per round trip and checked here
        # (the viewer uses that to record every tick)
        self.fast_wake = fast_wake
        # the recorded battle (train_selfplay --watch, with fast_wake): on_run() is called at least
        # every max_run ticks of a wait (the engine runs in pieces that long: advance_until_event
        # frames), so the viewer gets a frame that often. The battle plays out the same
        # (tests: test_short_runs_same_battle)
        self.max_run: int | None = None
        self.on_run = None
        self.rcfg = reward or RewardConfig()
        self.rng = random.Random(seed)
        self.flip_mode = FLIP
        self._seed = None                      # (the seed reset was given: this battle's flips come from it)
        self.battle: EngineBattle | None = None
        self.decks = (None, None)
        self.observation_space = observation_space(self.enc)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def battle_flip(self) -> list:
        """Each side's left-right view flip for a new battle (FLIP_MODES): red turned 180 degrees as in
        the game, and with "random" each side flipped again at random, on its own - from the seed reset
        was given, so a battle played again (an exam's, a replay) has the same views."""
        if self.flip_mode == "off":
            return [False, False]
        turn = [False, True]
        if self.flip_mode == "turn":
            return turn
        r = random.Random(f"flip{self._seed}") if self._seed is not None else self.rng
        return [t != bool(r.getrandbits(1)) for t in turn]

    def _new_battle(self, decks=None):
        old, self.battle = self.battle, None     # its backend process plays the next battle
        if decks is None:
            decks = (self.pool.sample(self.rng), self.pool.sample(self.rng))
        self.decks = decks
        self.enc.flip = self.battle_flip()
        self.read_dir = [0, 0]                 # each side's reading direction, in the arena's left-right (READ_DIR)
        # every card play as (tick, team, hand card, col, row) - replay's form - and whether that
        # is the whole battle (no ability used: replay sends card plays only)
        self.play_log, self.play_log_whole = [], True
        # the units of each side's big cards (see RewardConfig.big_damage): the card's own name,
        # plus the units some leave behind or come as
        self.big_units = [self._big_units(d) for d in decks]
        self.last_big = [0.0, 0.0]
        # save-ups for a big card (5+ elixir), measured only: the one under way per player and,
        # per card, how they ended and what came next (see _track_save, save_summary)
        self.save_track = [None, None]
        self.save_log = [{}, {}]
        # measured only: each player's spells (what was in reach when cast, see _track_spell) and
        # the opponent's X-Bows (how long each stood, see _track_xbows)
        self.spell_log = [{}, {}]
        self.spell_pending = [[], []]          # spells cast and not landed yet (see _check_spells)
        self.finish = [{}, {}]                 # per player: enemy tower index -> "open" / "spell" (see _track_finish)
        self.enemy_xbows = [{}, {}]            # per player: the opponent's X-Bow id -> [first tick seen, last]
        # measured only (user 2026-12-09: it seemed to place X-Bows in front of its own): per player
        # and siege building (SIEGE), [its plays, with one of its own of that kind standing then, with
        # one within SIEGE_NEAR of the spot, the enemy's tower HP its units took (a share of the total),
        # with the new one in front of a standing one (user 2026-12-10: stacking further forward):
        # 1+ tile nearer the enemy, within SIEGE_NEAR to either side]
        self.siege = [{n: [0, 0, 0, 0.0, 0] for n in self.SIEGE} for _ in (0, 1)]
        # the battle takes each deck in cycle order (the first 4 are the starting hand); the
        # shuffle is part of setting the match up, as in the game
        perm = [self.rng.sample(range(len(d.cards)), len(d.cards)) for d in decks]
        order = [[d.cards[i] for i in p] for d, p in zip(decks, perm)]
        # each card's level (DeckEntry.levels: in-game levels, 11 = tournament standard) as the
        # battle program takes it: the card's own index within its rarity
        lvls = tuple([self.enc.card_index(d.cards[i], d.levels[i]) for i in p] if getattr(d, "levels", None) else None
                     for d, p in zip(decks, perm))
        self.battle = EngineBattle(order[0], order[1], seed=self.rng.randrange(1, 2 ** 31), level=self.level,
                                   max_ticks=self.max_ticks, reuse=old, zones=self.enc.corner_cards(),
                                   towers=tuple(tower_row(getattr(d, "tower", "")) for d in decks),
                                   levels=lvls if any(lvls) else None,
                                   forms=tuple(getattr(d, "forms", None) or None for d in decks))
        if not self.battle.crashed and all(z is None for t in (0, 1) for z in self.battle.zones[t]):
            self.battle.close()
            raise RuntimeError("the battle backend reports no drop zones: rebuild it (tools/parity/host/build.sh)")
        self._last = self._score()
        self.busy = [self.battle.tick, self.battle.tick]     # each player's next decision tick
        self.save_to = [None, None]            # elixir a player is saving up to (a save action), else None
        self.save_tier = [0, 0]                # ...and how threats wake it (SAVE_TIERS: 0 the wide list)
        self.views = [OpponentView(t, self.battle, self.cards) for t in (0, 1)]
        self.history = PlayHistory(self.cards)     # both sides' plays, as each player saw them
        # measured only (see end_summary): each bar at the start, whether overtime was reached, and
        # how and when the battle was decided
        self._elx0 = (self.battle.tick, [p.elixir for p in self.battle.players])
        self._overtime = False
        self._end = None
        # measured only (see _track_falls): per player, its towers that fell and its state then
        self._fallen = set()
        self.tower_falls = [[], []]
        # measured only: plays (all, and with no enemy on the player's half: _count_play) and the
        # elixir each player held, summed over ticks (_track_end), until the battle is decided
        self.play_count, self.calm_plays = [0, 0], [0, 0]
        self.building_plays = [{}, {}]         # card -> [plays, with an enemy on its half] (building_summary)
        self.role_plays = [{}, {}]             # card -> [plays, enemy troop on its half, placed on one] (role_summary)
        self.lane_def = [[0, 0, 0, 0], [0, 0, 0, 0]]   # (lane_defense)
        self._held = [0.0, 0.0]
        self._held_tick = self.battle.tick

    def _end_now(self) -> tuple:
        """(how the battle stands decided, tick, each bar, the elixir each side's plays and ability
        presses cost so far - 2026-12-18: the presses too, else every hero / champion press read as
        elixir wasted at a full bar)."""
        b = self.battle
        king = any(b.towers[3 * k].hp <= 0 for k in (0, 1) if len(b.towers) > 3 * k)
        how = ("king" if king else "tiebreak" if b.tick > OVERTIME_END_TICK
               else "overtime" if self._overtime else "regulation")
        return (how, b.tick, [p.elixir for p in b.players],
                [sum(c or 0 for _, _, c in b.played[t]) + sum(a[2] or 0 for a in getattr(b, "abilities", ([], []))[t])
                 for t in (0, 1)])

    def _track_end(self):
        """Measured only: keeps how the battle was decided and each bar at that moment (what a bar
        gains while the battle winds down can't be spent, so it isn't counted as wasted). A battle
        decided on the first look after the 3:00 was decided by them (a crown lead)."""
        b = self.battle
        if self._end is None and not b.crashed:
            self._track_falls()
            # the elixir held since the last look, taken at its level now (it only rises between
            # decisions, so this reads a little high within one wait)
            dt = b.tick - self._held_tick
            if dt > 0 and b.tick >= b.FIRST_PLAY_TICK:
                for t in (0, 1):
                    self._held[t] += b.free_elixir(t) * dt
            self._held_tick = b.tick
        if self._end is None and not b.crashed and (b.over or self.enc.decided(b)):
            self._end = self._end_now()
        self._overtime = self._overtime or b.tick > REGULATION_TICKS

    FALL_SPENT_TICKS = 200                 # (10 s: "what it had spent just before" a tower fell)

    def _track_falls(self):
        """Measured only: for each tower that fell since the last look (before the battle was
        decided), its owner's state at that moment: the elixir it had free to spend, the
        opponent's, what its own plays cost in the 10 s before, and whether it was saving up then
        (for a card: which, and its SAVE_TIERS tier; or to BANK). The look comes after each
        advance, so a fall is seen up to one wait late (a wait is at most a few seconds; tower
        damage wakes most save-ups much earlier)."""
        b = self.battle
        for i, tw in enumerate(b.towers):
            if i in self._fallen or tw.hp > 0:
                continue
            self._fallen.add(i)
            t = tw.team
            if t not in (0, 1):
                continue
            tr = self.save_track[t]
            save = None if self.save_to[t] is None else (tr["card"] if tr else "bank" if self.save_to[t] == BANK else "card")
            self.tower_falls[t].append({
                "tick": b.tick, "king": i == 3 * t,
                "free": round(b.free_elixir(t), 2), "free_opp": round(b.free_elixir(1 - t), 2),
                "spent10": sum(c or 0 for tk, _, c in b.played[t] if b.tick - tk <= self.FALL_SPENT_TICKS),
                "save": save, "tier": self.save_tier[t] if save is not None else None})

    def falls_summary(self, team) -> dict:
        """Sums over `team`'s towers that fell this battle (see _track_falls): n, free (elixir it
        had), free_opp (the opponent's), spent10, low (2 elixir or less), saving (any save-up),
        saving_win (for a tier-1 card: a win condition)."""
        fs = self.tower_falls[team]
        return {"n": len(fs), "free": round(sum(f["free"] for f in fs), 2),
                "free_opp": round(sum(f["free_opp"] for f in fs), 2), "spent10": sum(f["spent10"] for f in fs),
                "low": sum(f["free"] <= 2 for f in fs), "saving": sum(f["save"] is not None for f in fs),
                "saving_win": sum(f["tier"] == 1 for f in fs)}

    def end_summary(self, team) -> dict:
        """How this battle ended, for `team` (measured only): "how" ("king": a King Tower fell,
        "regulation": a crown lead when the 3:00 were up, "overtime": a tower taken in overtime,
        "tiebreak": overtime ran out), "crowns" [own, enemy] and "leak" [own, enemy]: the elixir
        each bar would have gained while it stood full, up to the moment the battle was decided
        (what it started with + the refill - what its plays cost - what it held then; elixir from
        Elixir Collectors and the like is not counted, so with those it reads low)."""
        b = self.battle
        how, t1, held, spent = self._end or self._end_now()
        t0, start = self._elx0
        leak = [round(max(0.0, start[t] + refill(t0, t1) - spent[t] - held[t]), 2) for t in (0, 1)]
        c = b.crowns()
        span = max(1, t1 - max(t0, b.FIRST_PLAY_TICK))
        avg = [round(self._held[t] / span, 2) for t in (0, 1)]
        return {"how": how, "crowns": [c[team], c[1 - team]], "leak": [leak[team], leak[1 - team]],
                "falls": self.falls_summary(team),
                # the elixir it held on average (free to spend), own and the opponent's, and its plays:
                # [all, with no enemy on its half], own then the opponent's
                "held": [avg[team], avg[1 - team]],
                "plays": [self.play_count[team], self.calm_plays[team], self.play_count[1 - team], self.calm_plays[1 - team]]}

    def _obs(self, team):
        obs = self.enc.observe(self.battle, team, self.views[team], self.history)
        if READ_DIR != "off":
            # (kept in the arena's left-right, so it doesn't matter which way this side's view is flipped;
            # asked twice at one moment, the same answer)
            b, way = self.battle, -1 if self.enc.flip[team] else 1
            empty = not getattr(b, "effects", None) and all(u.tower for u in b.units)
            s = read_next(READ_DIR, way * self.read_dir[team], *read_side(obs), empty)
            self.read_dir[team] = way * s
            obs["read"][0] = s
        return obs

    def _mask(self, team):
        return self.enc.action_mask(self.battle, team)

    def _score(self):
        b = self.battle
        return ([b.tower_fraction(0), b.tower_fraction(1)], b.crowns())

    def _apply(self, team, action):
        """Action index -> wait / ability / card play; sets the player's next decision tick."""
        b = self.battle
        d = self.enc.decode(team, int(action))
        self._track_save(team, d)
        self._track_finish(team)
        if d[0] not in ("wait", "ability", "save"):
            self._queue_spell(team, self._slot_card(team, d[0]), d[1], d[2])
        wait = WAITS[WAIT]
        self.save_to[team] = None
        self.save_tier[team] = 0
        if d[0] == "wait":
            wait = d[1]                        # decide again in that many ticks (or at an event)
        elif d[0] == "save":
            # until that much is free to spend (the wake below), or a threat
            target = (BANK if d[1] is None else self.enc.ability_save_cost(b, team) if d[1] == "ability"
                      else self.enc.save_cost(b, team, d[1]))
            self.save_to[team], wait = (target, SAVE_LONG) if target else (None, WAITS[WAIT])
            if target and d[1] not in (None, "ability"):
                self.save_tier[team] = SAVE_TIERS.get(self._slot_card(team, d[1]), 0)
        elif d[0] == "ability":
            self.play_log_whole = False        # (replay sends card plays only: this battle can't be replayed)
            ready = self.enc.ability_buttons(b, team)
            # (one button ready: the first the game takes, as always; two: the one chosen, by its unit)
            b.use_ability(team, ready[d[1]] if len(ready) > 1 else None)
            wait = 1                           # free to follow up on the next tick
        else:
            slot, x, y = d
            self._count_play(team, slot, x, y)
            card = self._slot_card(team, slot)
            # (each play as replay takes it: the tick, team, hand card and tile in its own view -
            # --loss-start-share starts battles from its own losses again)
            cell = (int(action) - PLAY_BASE) % CELLS
            # (the arena's column, whatever its view: a replay works in any view, and older logs stay good)
            self.play_log.append((b.tick, team, b.players[team].hand[slot], self.enc.view_col(team, cell % W), cell // W))
            real = b.mirrored(team) if card == MIRROR else card
            if self._play_now(team, slot, x, y):
                self.history.sent(b, team, card, real, x, y)     # (the tile it picked, for both players' history)
                self._finish_cast(team, real, x, y)
            wait = 1                           # free to follow up (or wait) on the next tick
        self.busy[team] = b.tick + max(1, wait)

    def _count_play(self, team, slot=None, x=None, y=None):
        """Measured only: counts the player's plays before the battle is decided, and those made
        with no enemy troop or building on its half ("calm": nothing to answer, so the elixir goes
        to an attack or to a card placed ahead of time)."""
        if self._end is not None:
            return
        b, view = self.battle, self.enc.view_y
        self.play_count[team] += 1
        threat = any(u.team != team and not u.tower and view(team, u.y) < ARENA_H // 2 for u in b.units)
        if not threat:
            self.calm_plays[team] += 1
        card = self._slot_card(team, slot)
        if threat and x is not None and card and self.cards.kind(card) != "spell":
            self._count_lane_def(team, x)
        if card in self.BUILDING_CARDS:
            c = self.building_plays[team].setdefault(card, [0, 0])
            c[0] += 1
            c[1] += int(threat)
        if card in self.ROLE_CARDS and x is not None:
            foes = [u for u in b.units if u.team != team and not u.tower and not u.building
                    and view(team, u.y) < ARENA_H // 2]
            c = self.role_plays[team].setdefault(card, [0, 0, 0])
            c[0] += 1
            c[1] += int(bool(foes))
            c[2] += int(any(math.hypot(u.x - x, u.y - y) <= self.ON_ENEMY for u in foes))

    # troops that can defend or lead a push, whose plays are counted by which they were (role_summary):
    # P.E.K.K.A (2026-12-01: 71% of its plays with no enemy troop on its half, 14% placed on one); Mega
    # Knight and Three Musketeers from 2026-12-02, to compare
    ROLE_CARDS = ("Pekka", "MegaKnight", "ThreeMusketeers")
    ON_ENEMY = 5 * TILE                    # "placed on" an enemy troop: within this of it

    def role_summary(self, team) -> dict:
        """{card of ROLE_CARDS: [plays, plays with an enemy troop on its half, plays placed within
        ON_ENEMY of one]} this battle (measured only, until the battle is decided)."""
        return {c: list(v) for c, v in self.role_plays[team].items()}

    def lane_summary(self, team) -> list:
        """[left, right, view left, view right]: its troop and building plays this battle by lane
        (measured only; user 2026-12-11, for stage 8's random left-right view flip). Left as the game
        shows the board from its seat (red's turned 180 degrees: the arena's right side), and as its own
        view showed it (FLIP); the two middle columns and spells (they go where the enemy is) left
        out, and a battle begun part way counts only the plays after it took over."""
        out = [0, 0, 0, 0]
        since = getattr(self, "started_at", 0)
        for tick, t, card, col, _ in self.play_log:
            if t != team or tick < since or not card or col in (W // 2 - 1, W // 2) or self.cards.kind(card) == "spell":
                continue
            out[0 if (col < W // 2) != (team == 1) else 1] += 1
            out[2 if self.enc.view_col(team, col) < W // 2 else 3] += 1
        return out

    def _count_lane_def(self, team, x):
        """Measured only (user 2026-12-12): a troop or building played while enemy troops are on its
        half - which lane, as its own view shows the board, the push is down (the side holding more of
        the enemy's hit points there) and whether the play went to that lane. The middle two columns
        are left out, as in lane_summary."""
        col = min(W - 1, max(0, int(x) // TILE))
        if col in (W // 2 - 1, W // 2):
            return
        view = self.enc.view_y
        hp = [0, 0]                                     # enemy hit points on its half: view left, view right
        for u in self.battle.units:
            if u.team != team and not u.tower and u.hp > 0 and view(team, u.y) < ARENA_H // 2:
                uc = min(W - 1, max(0, int(u.x) // TILE))
                hp[0 if self.enc.view_col(team, uc) < W // 2 else 1] += u.hp
        if not any(hp):
            return
        push = 0 if hp[0] >= hp[1] else 1
        played = 0 if self.enc.view_col(team, col) < W // 2 else 1
        c = self.lane_def[team]
        c[2 * push] += 1
        c[2 * push + 1] += int(played == push)

    def lane_defense(self, team) -> list:
        """[pushes down its view-left lane, plays on that lane, pushes down its view-right lane, plays on
        that lane]: its troop and building plays made while enemy troops were on its half, by the lane
        the push came down as its own view showed it, and how many went to that lane (_count_lane_def;
        until the battle is decided)."""
        return list(self.lane_def[team])

    BUILDING_CARDS = ("Cannon", "Tesla", "InfernoTower", "Bomb Tower", "BombTower", "Tombstone", "GoblinCage")

    def building_summary(self, team) -> dict:
        """{building card: [plays, plays with an enemy troop or building on its half]} this battle
        (measured only, until the battle is decided)."""
        return {c: list(v) for c, v in self.building_plays[team].items()}

    BIG_SAVE_COST = 5                      # the save-ups measured: for cards costing this much or more

    def _slot_card(self, team, slot):
        hand = self.battle.players[team].hand
        # (None: the bank; "ability": an ability's save-up - neither is a card)
        return hand[slot] if isinstance(slot, (int, np.integer)) and 0 <= slot < len(hand) else None

    def _track_save(self, team, d):
        """Measure save-ups for big cards (nothing here changes play). At each decision: the
        save-up under way ends - 'reached' (what it saved for is free to spend) or 'interrupted'
        (woken first: a threat, or the 30 s limit) - and what it does now is counted: for an
        interrupted one, 'resaved' (saves for the same card again), 'played_it', 'other_card' or
        'waited' (a wait, or saving for something else); for a reached one, 'played_it' or not.
        Then a new save-up for a big card starts one."""
        log = self.save_log[team]
        tr = self.save_track[team]
        if tr is not None:
            c = log[tr["card"]]
            reached = self.battle.free_elixir(team) >= tr["target"]
            c["reached" if reached else "interrupted"] += 1
            if d[0] == "save":
                nxt = "resaved" if self._slot_card(team, d[1]) == tr["card"] else "waited"
            elif d[0] in ("wait", "ability"):
                nxt = "waited"
            else:
                nxt = "played_it" if self._slot_card(team, d[0]) == tr["card"] else "other_card"
            c[("r_" if reached else "i_") + nxt] += 1
        self.save_track[team] = None
        if d[0] == "save" and d[1] not in (None, "ability"):
            card = self._slot_card(team, d[1])
            try:
                big = card is not None and card != MIRROR and self.cards.cost(card) >= self.BIG_SAVE_COST
            except (KeyError, TypeError):
                big = False
            if big:
                self.save_track[team] = {"card": card, "target": self.enc.save_cost(self.battle, team, d[1])}
                log.setdefault(card, {k: 0 for k in self.SAVE_KEYS})["started"] += 1

    SAVE_KEYS = ("started", "reached", "interrupted", "ended", "r_played_it", "r_other_card", "r_resaved", "r_waited",
                 "i_resaved", "i_played_it", "i_other_card", "i_waited")

    # what each spell reaches (tiles): a circle of that radius around where it lands, or for a
    # rolling one (The Log, Barbarian Barrel) a strip that wide either side, rolling that far
    # forward (game data: tools/effect_radius.json, the cards' ranges)
    SPELL_AREA = {"Fireball": ("circle", 2.5), "Rocket": ("circle", 2.0), "Lightning": ("circle", 3.5),
                  "Tornado": ("circle", 5.5), "Zap": ("circle", 2.5), "Poison": ("circle", 3.5),
                  "Freeze": ("circle", 3.0), "Earthquake": ("circle", 3.5), "Snowball": ("circle", 2.5),
                  "Arrows": ("circle", 4.0), "Log": ("roll", 1.95, 10.1), "BarbLog": ("roll", 1.3, 4.5),
                  "RoyalDelivery": ("circle", 3.0)}
    # spells that land later than their card goes out, shown by a unit they bring: Royal Delivery's box
    # (not in the battle's units) hits its area when its Royal Recruit comes out, ~2 s after the play
    SPELL_LANDS_WITH = {"RoyalDelivery": "DeliveryRecruit"}
    # (user 2026-12-17) blind: cast where no enemy unit it can hit stood in its area; ahead: of those, ones that
    # hit an enemy unit placed after the cast (a spell sent ahead of the opponent's play - predicted)
    SPELL_KEYS = ("casts", "units", "empty", "tower", "blind", "ahead")

    def _queue_spell(self, team, card, x, y):
        """A spell just cast: measured when it lands (_check_spells)."""
        if card in self.SPELL_AREA:
            n = sum(1 for _, c, _ in self.battle.played[team] if c == card)
            lands = self.SPELL_LANDS_WITH.get(card)
            had = {u.id for u in self.battle.units if u.team == team and u.name == lands} if lands else set()
            reach = spell_reach(card)
            foes = [u for u in self.battle.units if u.team != team]
            blind = not any(u.hp > 0 and u.state not in DIGS and not u.tower and (reach is None or can_hit(reach, u))
                            and self._in_spell_area(team, card, x, y, u, 0.5) for u in foes)
            self.spell_pending[team].append({"card": card, "x": x, "y": y, "t": self.battle.tick, "n": n, "had": had,
                                             "blind": blind, "board": {u.id for u in foes}})

    def _spell_fx(self, team, p):
        """The projectile of a pending spell still flying from the king tower, if any."""
        for e in getattr(self.battle, "effects", []):
            if e[2] == team and e[1] == 4 and e[3].startswith(p["card"]) and e[3].endswith("Spell"):
                tgt = e[-1]
                if not tgt or (abs(tgt[0] - p["x"]) <= 600 and abs(tgt[1] - p["y"]) <= 600):
                    return e[0]
        return None

    def _check_spells(self, before):
        """Measure the spells that landed in the last run (after each run of the battle): a spell
        has landed once its card has gone out (the play landed) and, for one flying from the king
        tower (Fireball, Rocket), its projectile is gone. Enemy units that died in that run count
        as hit when their last position was in the area. One that never lands (refused, expired)
        is dropped after 10 s."""
        b = self.battle
        for team in (0, 1):
            keep = []
            for p in self.spell_pending[team]:
                out = sum(1 for _, c, _ in b.played[team] if c == p["card"]) > p["n"]
                lands = self.SPELL_LANDS_WITH.get(p["card"])
                if lands and out:                  # (landed once a new unit it brings is out near its target)
                    out = any(u.team == team and u.name == lands and u.id not in p["had"]
                              and abs(u.x - p["x"]) <= 1500 and abs(u.y - p["y"]) <= 1500 for u in b.units)
                if not out or self._spell_fx(team, p) is not None:
                    if b.tick - p["t"] <= 200:
                        keep.append(p)
                    continue
                now = {u.id for u in b.units}
                killed = [_Pos(*v, id=i) for i, v in before[0].items() if v[0] != team and i not in now and not v[3]]
                self._track_spell(team, p["card"], p["x"], p["y"], killed, p)
            self.spell_pending[team] = keep

    def _pending_spell_fx(self) -> list:
        """The projectiles of both players' pending spells (the battle run stops when one lands)."""
        return [i for t in (0, 1) for p in self.spell_pending[t] for i in [self._spell_fx(t, p)] if i is not None]

    def _track_spell(self, team, card, x, y, killed=(), cast=None):
        """Measure a spell where it lands (nothing here changes play): the enemy units in its area
        (troops and buildings, not towers; within half a tile of the edge, for their size; ones it
        just killed included), whether it reaches an enemy tower, and casts that reach neither
        ('empty'). (Until run3 update ~4700 this was measured when cast.) cast: its _queue_spell
        record - a cast on an empty area ('blind') that hits a unit placed after it counts 'ahead'."""
        if card not in self.SPELL_AREA:
            return
        inside = lambda u, pad: self._in_spell_area(team, card, x, y, u, pad)     # noqa: E731
        foes = [u for u in self.battle.units if u.team != team and u.hp > 0 and u.state not in DIGS] + list(killed)
        # only the units it can hit (game data: The Log, Barbarian Barrel and Earthquake don't hit
        # air units; user 2026-12-06 - before ~20400 every unit in its area counted)
        reach = spell_reach(card)
        hit = [u for u in foes if not u.tower and inside(u, 0.5) and (reach is None or can_hit(reach, u))]
        units = len(hit)
        tower = any(u.tower and inside(u, 1.5) for u in foes)
        c = self.spell_log[team].setdefault(card, {k: 0 for k in self.SPELL_KEYS})
        c["casts"] += 1
        c["units"] += units
        c["tower"] += int(tower)
        c["empty"] += int(units == 0 and not tower)
        if cast is not None and cast.get("blind"):
            c["blind"] = c.get("blind", 0) + 1
            c["ahead"] = c.get("ahead", 0) + int(any(getattr(u, "id", None) is not None and u.id not in cast["board"]
                                                     for u in hit))

    def _in_spell_area(self, team, card, x, y, u, pad) -> bool:
        """Whether unit `u` is in the area of `team`'s spell `card` landing at (x, y) (SPELL_AREA),
        within `pad` tiles of its edge (for the unit's size)."""
        area = self.SPELL_AREA.get(card) or self.FINISH_AREA[card]
        dx, dy = (u.x - x) / TILE, (u.y - y) / TILE
        if area[0] == "circle":
            return dx * dx + dy * dy <= (area[1] + pad) ** 2
        along = dy * (1 if team == 0 else -1)          # rolling spells roll toward the enemy
        return abs(dx) <= area[1] + pad and -pad <= along <= area[2] + pad

    # each spell's damage to a crown tower at level 11 (measured in the battle program, 2026-12-05:
    # one cast on a full Princess Tower, nothing else on the board). Poison and Earthquake: their whole
    # time. Left out: Barbarian Barrel (its roll can't reach a tower from its side), Goblin Barrel and
    # Graveyard (their troops do the damage), Royal Delivery (not measured)
    FINISH_DMG = {"Rocket": 342, "Lightning": 265, "Poison": 168, "Fireball": 159, "Earthquake": 147, "Arrows": 75,
                  "Zap": 48, "Rage": 46, "Snowball": 45, "Freeze": 38, "Log": 35, "Tornado": 25}
    FINISH_AREA = {"Rage": ("circle", 3.0)}    # (its damage's area, game data; not in SPELL_AREA, whose spells the AI's inputs show)

    def _finish_dmg(self, team, card) -> float:
        """`team`'s spell `card`'s crown tower damage at its level in this battle (FINISH_DMG, 10% a
        level from level 11: the game's own steps are close to that); 0 for a card not in the table."""
        base = self.FINISH_DMG.get(card, 0)
        if not base:
            return 0.0
        b = self.battle
        try:
            lv = getattr(b, "deck_lvls", ([], []))[team][b.decks[team].index(card)]
            u = self.enc.unified_level(card, lv) if lv >= 0 else 10
        except (ValueError, IndexError, AttributeError):
            u = 10
        return base * 1.1 ** (u - 10)

    def _track_finish(self, team):
        """Measured only, at each decision of `team` before the battle is decided: an enemy crown tower
        low enough for a spell it holds, ready and paid for, to end on its own (FINISH_DMG) is a finish
        chance, counted once a tower (finish_summary)."""
        if self._end is not None:
            return
        b = self.battle
        pl = b.players[team]
        best = 0.0
        for slot in range(min(N_SLOTS, len(pl.hand))):
            card = pl.hand[slot]
            if b.slot_ready(team, slot):
                best = max(best, self._finish_dmg(team, b.mirrored(team) if card == MIRROR else card))
        if best <= 0:
            return
        for i, tw in enumerate(b.towers):
            if tw.team == 1 - team and 0 < tw.hp <= best:
                self.finish[team].setdefault(i, "open")

    def _finish_cast(self, team, card, x, y):
        """`team` just sent spell `card` to (x, y): each enemy tower it can end that it reaches (within
        1.5 tiles of its area, as _track_spell's tower count) is a finish chance taken."""
        if self._end is not None or (card not in self.SPELL_AREA and card not in self.FINISH_AREA):
            return
        dmg = self._finish_dmg(team, card)
        for i, tw in enumerate(self.battle.towers):
            if (tw.team == 1 - team and 0 < tw.hp <= dmg and self.finish[team].get(i) == "open"
                    and self._in_spell_area(team, card, x, y, tw, 1.5)):
                self.finish[team][i] = "spell"

    def finish_summary(self, team) -> list:
        """[finish chances (enemy towers a spell it held could have ended), taken (it sent that spell
        at them), fell to something else] of this battle; the rest stood (missed)."""
        f = self.finish[team]
        towers = self.battle.towers
        other = sum(1 for i, s in f.items() if s == "open" and i < len(towers) and towers[i].hp <= 0)
        return [len(f), sum(1 for s in f.values() if s == "spell"), other]

    def _track_xbows(self):
        """Measured only: for each player, the opponent's X-Bows on the board and the ticks they stood."""
        for u in self.battle.units:
            if u.name == "Xbow" and u.hp > 0:
                t = self.enemy_xbows[1 - u.team].setdefault(u.id, [self.battle.tick, self.battle.tick])
                t[1] = self.battle.tick

    def spell_summary(self, team) -> dict:
        """{spell: {casts, units (enemy units in reach, summed), empty, tower, blind, ahead}} of this battle."""
        return {c: dict(v) for c, v in self.spell_log[team].items()}

    def xbow_summary(self, team) -> list:
        """[the opponent's X-Bows, seconds they stood in all, how many fell within 25 s (an X-Bow
        lasts about 30 s on its own; one still up when the battle ended doesn't count as fallen)]."""
        end = self.battle.tick
        xs = list(self.enemy_xbows[team].values())
        return [len(xs), round(sum((b - a) * TICK_MS / 1000 for a, b in xs), 1),
                sum(1 for a, b in xs if (b - a) * TICK_MS / 1000 < 25 and b < end - 2)]

    def siege_summary(self, team) -> dict:
        """{siege building: [its plays this battle, with one of its own of that kind standing, with
        one within SIEGE_NEAR of the new one's spot, the share of the enemy's total tower HP its
        units took, placed in front of a standing one]} for the ones it played (measured only)."""
        return {n: v[:3] + [round(v[3], 5)] + v[4:] for n, v in self.siege[team].items() if v[0]}

    def save_summary(self, team) -> dict:
        """{card: counts} of this battle's big-card save-ups (SAVE_KEYS); one still under way
        when the battle ended counts as 'ended'."""
        tr = self.save_track[team]
        if tr is not None:
            self.save_log[team][tr["card"]]["ended"] += 1
            self.save_track[team] = None
        return {c: dict(v) for c, v in self.save_log[team].items()}

    SIEGE = ("Xbow", "Mortar")             # the siege buildings measured (siege_summary)
    SIEGE_NEAR = 3000                      # (3 tiles: both are 3 wide)

    def _play_now(self, team, slot, x, y) -> bool:
        hand = self.battle.players[team].hand
        card = hand[slot] if slot < len(hand) else None
        if card == MIRROR:
            card = self.battle.mirrored(team)
        if card is not None and self.cards.anchor(card) == "corner":
            # the tile's lower-left corner in the player's view: lands the same way for both sides,
            # and with its view flipped left-right (FLIP) too
            x, y = self.enc.view_x(team, self.enc.view_x(team, x) - TILE // 2), self.enc.view_y(team, self.enc.view_y(team, y) - TILE // 2)
        # (its own of that kind standing before this play: the new one never counts itself)
        siege = card in self.SIEGE
        own = [u for u in self.battle.units if u.name == card and u.team == team and u.hp > 0] if siege else []
        ok = self.battle.play(team, slot, x, y)
        if ok and siege:
            st = self.siege[team][card]
            st[0] += 1
            st[1] += bool(own)
            st[2] += any((u.x - x) ** 2 + (u.y - y) ** 2 <= self.SIEGE_NEAR ** 2 for u in own)
            vy = Encoder.view_y(team, y)
            st[4] += any(vy - Encoder.view_y(team, u.y) >= TILE and abs(u.x - x) <= self.SIEGE_NEAR for u in own)
        return ok

    def _acting(self, team):
        return not self.battle.over and self.battle.tick >= self.busy[team]

    def _snapshot(self):
        b = self.battle
        return ({u.id: (u.team, u.hp, u.y, u.tower, u.state, u.x) for u in b.units}, [b.players[t].elixir for t in (0, 1)],
                [len(b.played[t]) for t in (0, 1)], [b.free_elixir(t) for t in (0, 1)],
                [bool(b.ability_units(t)) for t in (0, 1)])

    @staticmethod
    def _ability_cd_ticks(b, team) -> int | None:
        """Ticks until the soonest of `team`'s abilities on cooldown comes off it (None: none on
        cooldown). Its timers: [9] the cooldown left in ms, [19] the game's own check (0: it may
        be pressed). A run of the battle stops there (_advance), so a wait ends on that tick:
        the backend's own wake list has no cooldown in it."""
        left = [u.timers[9] for u in b.units if u.team == team and len(u.timers) >= 21
                and u.timers[19] != 0 and u.timers[9] > 0]
        return max(1, -(-min(left) // TICK_MS)) if left else None

    TOWER_REACH = 7500                     # a princess tower's range (7.5 tiles): an enemy this close threatens it

    @classmethod
    def near_my_towers(cls, units, team, x, y) -> bool:
        """Is (x, y) within TOWER_REACH of one of `team`'s towers still standing? units: the
        battle's units (towers with hp > 0 among them)."""
        return any(u.tower and u.team == team and u.hp > 0 and (u.x - x) ** 2 + (u.y - y) ** 2 <= cls.TOWER_REACH ** 2
                   for u in units)

    def _woken(self, team, before) -> bool:
        """Did something happen since `before` that a waiting player may want to answer? (The
        backend checks the same list every tick: tools/parity/host/scen.c woke.)

        A player saving up (save_to) answers only threats: reaching what it saves for, damage to
        one of its towers, and by what it saves for (save_tier, SAVE_TIERS):
          1, a big win condition (Golem, X-Bow...): an enemy coming within reach of one of its
             standing towers (TOWER_REACH: arriving, appearing or coming up there), nothing
             further off;
          2, a big spell (Rocket, Lightning...): an enemy crossing onto its half or appearing /
             coming up there, not one of its units dying;
          0, anything else (defensive buildings like Inferno Tower, cheap cards, banking to 9):
             that, and one of its units dying.
        (stage 7: Royal Hogs, Ram Rider and Giant Skeleton too, the new families' 5+ win conditions:
        83-88% of their save-ups were cut short on the wide list.)
        (run3: with one wide list 98% of the Golem's save-ups were cut short; tier 1 for every
        5+ card, ~3880-3990, also delayed Inferno Tower's and Log Bait fell ~9 points.)
        A normal wait ends for a card played on either side, any new enemy unit, one crossing
        onto its half, one of its units dying, a spell of theirs arriving, a card becoming
        affordable, 9 elixir (FULL_WAKE: a play takes its elixir only when it lands ~1 s later,
        so waking at 10 wastes what the bar gains meanwhile), the first tick plays are taken and
        an ability button becoming pressable (its cooldown over: _advance stops the run there; its
        elixir reached: _afford_at)."""
        b = self.battle
        units, elixir, played, free = before[:4]
        pl = b.players[team]
        save = self.save_to[team]
        mine = (lambda y: y < ARENA_H // 2) if team == 0 else (lambda y: y >= ARENA_H // 2)
        if save is not None:
            if b.tick >= b.FIRST_PLAY_TICK and free[team] < save <= b.free_elixir(team):
                return True                                       # saved up as far as it meant to
        else:
            if len(b.played[team]) > played[team]:
                return True                                       # a card of mine landed
            if len(b.played[1 - team]) > played[1 - team]:
                return True                                       # the opponent played a card
            if self.views[team].arrived:
                return True                                       # one of theirs on its way arrived (hit)
            if b.tick == b.FIRST_PLAY_TICK:
                return True                                       # plays are taken from now on
            if pl.elixir >= FULL_WAKE > elixir[team]:
                return True                                       # (nearly) full elixir
            if b.tick >= b.FIRST_PLAY_TICK:
                f = b.free_elixir(team)
                if any(free[team] < c <= f for c in pl.cost[:4]):
                    return True                                   # a card became affordable
            if len(before) > 4 and not before[4][team] and b.ability_units(team):
                return True                                       # an ability button may be pressed now
        now = set()
        tier = self.save_tier[team] if save is not None else 0
        towers_then = [_Pos(*v) for v in units.values() if v[3] and v[0] == team]
        for u in b.units:
            now.add(u.id)
            old = units.get(u.id)
            if u.team == team:
                if old is not None and u.tower and u.hp < old[1]:
                    return True                                   # my tower took damage
            elif u.state == UNDERGROUND:
                continue                                          # noticed when it comes up
            elif tier == 1:
                # saving for a big win condition: an enemy now within reach of a standing tower
                # of mine that wasn't before
                if self.near_my_towers(b.units, team, u.x, u.y) and not (
                        old is not None and old[4] != UNDERGROUND
                        and self.near_my_towers(towers_then, team, old[5], old[2])):
                    return True
            elif old is None:
                if save is None or mine(u.y):
                    return True                                   # a new enemy unit (saving: on my half)
            elif mine(u.y) and not mine(old[2]):
                return True                                       # it crossed onto my half
            elif save is not None and old[4] == UNDERGROUND and mine(u.y):
                return True                                       # it came up on my half
        if tier:
            return False                                          # (tiers 1-2: not for one of mine dying)
        return any(v[0] == team and i not in now for i, v in units.items())   # one of mine died

    def _afford_at(self, team) -> float:
        """The elixir bar level at which the next card of `team`'s hand becomes affordable
        (pending plays count as spent), 0 when there is none or plays aren't taken yet; while
        saving up, minus the elixir it saves up to (see EngineBattle.advance_until_event)."""
        b = self.battle
        if b.tick < b.FIRST_PLAY_TICK:
            return 0.0
        free = b.free_elixir(team)
        if self.save_to[team] is not None:
            # saving up: the backend wakes it when that much is free to spend (given as a negative
            # level, whole elixir), not when a card becomes affordable
            # (+100 x its tier: the backend wakes it by the tier's list, see _woken)
            return -float(self.save_to[team] + 100 * self.save_tier[team]) if self.save_to[team] > free else 0.0
        above = [c for c in b.players[team].cost[:4] if c > free]
        # (and an ability off cooldown waiting only for its elixir: the backend wakes it there)
        above += [u.timers[20] for u in b.units if u.team == team and len(u.timers) >= 21
                  and u.timers[19] == 0 and u.timers[20] > free]
        return min(above) + (b.players[team].elixir - free) if above else 0.0

    def _advance(self, ticks) -> int:
        """Run up to `ticks`; with wake_on_events one at a time, ending a player's wait at the
        first event. Returns the ticks run."""
        b, t0 = self.battle, self.battle.tick
        if self.wake_on_events and self.fast_wake:
            # the backend runs tick by tick and stops on the first event for a waiting player:
            # one round trip instead of one per tick (more only when a run stops with nobody woken)
            while b.tick - t0 < ticks and not b.over:
                before = self._snapshot()
                t1 = b.tick
                waiting = [self.busy[t] > b.tick for t in (0, 1)]
                run = ticks - (b.tick - t0)
                # a play that never lands stops counting as spent when it expires; the backend
                # can't see that, so the run also stops there and the check below sees it
                expiries = [p[3] for t in (0, 1) if waiting[t] for p in b.pending[t] if p[3] > b.tick]
                expiries += [e for t in (0, 1) if waiting[t] for e in b.hold_expiries(t)]
                # (an ability coming off cooldown: no backend wake for it, so the run stops there)
                expiries += [b.tick + n for t in (0, 1) if waiting[t] and self.save_to[t] is None
                             for n in [self._ability_cd_ticks(b, t)] if n]
                if expiries:
                    run = min(run, min(expiries) - b.tick)
                # (a player saving up isn't woken by their spells arriving: only by what they hit)
                watch = [i for t in (0, 1) if waiting[1 - t] and self.save_to[1 - t] is None
                         for i, _ in transit_objects(b, t)]
                # (and stop when a player's own spell lands, to measure it there: no decision changes)
                watch += [i for i in self._pending_spell_fx() if i not in watch]
                b.advance_until_event(run, waiting, [self._afford_at(t) for t in (0, 1)], watch,
                                      frames=(self.max_run, self.on_run) if self.max_run and self.on_run else None)
                self._check_spells(before)
                for t in (0, 1):
                    self.views[t].update(b, before[1][t], b.tick - t1, before[1][1 - t])
                self.history.update(b)
                woke = False
                for t in (0, 1):
                    if waiting[t] and self.busy[t] > b.tick and self._woken(t, before):
                        self.busy[t], woke = b.tick, True
                if woke:
                    break
                if self.on_run and b.tick - t0 < ticks and not b.over:
                    self.on_run()           # (a run that ends the step: its frame is the caller's)
            return max(1, b.tick - t0)
        while b.tick - t0 < ticks and not b.over:
            before = self._snapshot()
            t1 = b.tick
            step = 1 if self.wake_on_events else ticks - (b.tick - t0)
            b.advance(step)
            self._check_spells(before)
            for t in (0, 1):
                self.views[t].update(b, before[1][t], b.tick - t1, before[1][1 - t])
            self.history.update(b)
            if not self.wake_on_events:
                continue
            woke = False
            for t in (0, 1):
                if self.busy[t] > b.tick and self._woken(t, before):
                    self.busy[t], woke = b.tick, True
            if woke:
                break
        return max(1, b.tick - t0)

    # units a card leaves behind or comes as, under other names than the card's
    BIG_EXTRA_UNITS = {"Golem": ("Golemite",), "ThreeMusketeers": ("Musketeer",)}
    BIG_SPELL_TICKS = 80                  # a big spell's tower damage comes within 4 s of playing it

    def _big_units(self, deck) -> set:
        """The unit names of `deck`'s troop and building cards costing big_cost or more (its
        spells are found by cost when they are played: see _big_damage)."""
        out = set()
        for c in getattr(deck, "cards", ()) or ():
            try:
                big = self.cards.cost(c) >= self.rcfg.big_cost and self.cards.kind(c) in ("troop", "building")
            except (KeyError, TypeError):
                continue
            if big:
                out.add(c)
                out.update(self.BIG_EXTRA_UNITS.get(c, ()))
        return out

    def _big_damage(self, before) -> list[float]:
        """For each side: the fraction of the enemy's total tower HP its big cards' units removed
        since `before` ({id: (team, name, target, hp)} of every unit then)."""
        b = self.battle
        now = {u.id: u for u in b.units}
        total = [sum(m for tw, m in zip(b.towers, b.tower_max) if tw.team == t) or 1 for t in (0, 1)]
        out = [0.0, 0.0]
        for tid, (team, _, _, hp) in before.items():
            tw = now.get(tid)
            if not (tid in self._tower_ids):
                continue
            lost = hp - (tw.hp if tw is not None else 0)
            if lost <= 0:
                continue
            side = 1 - team                                          # who did it
            # the units attacking it, before or after (a unit may have died doing it)
            hitters = {i for i, v in before.items() if v[0] == side and v[2] == tid}
            hitters |= {u.id for u in b.units if u.team == side and u.target == tid}
            if not hitters:
                # no unit was on it: a spell. Credited when one of the side's big spells left its
                # hand in the last BIG_SPELL_TICKS
                if self._big_spell_lately(side):
                    out[side] += lost / total[team]
                continue
            names = [before[i][1] if i in before else now[i].name for i in hitters]
            big = sum(1 for n in names if n in self.big_units[side])
            for n in names:                                          # (siege_summary: its share too)
                if n in self.SIEGE:
                    self.siege[side][n][3] += lost / total[team] / len(hitters)
            out[side] += big / len(hitters) * lost / total[team]
        return out

    def _big_spell_lately(self, side) -> bool:
        """Did one of `side`'s spells costing big_cost or more leave its hand in the last
        BIG_SPELL_TICKS? (Its plays, newest last: only the recent end is looked at.)"""
        b = self.battle
        for tk, card, cost in reversed(b.played[side]):
            if b.tick - tk > self.BIG_SPELL_TICKS:
                return False
            try:
                if (cost or 0) >= self.rcfg.big_cost and self.cards.kind(card) == "spell":
                    return True
            except (KeyError, TypeError):
                continue
        return False

    def _advance_and_reward(self, ticks=None):
        """ticks (default: to the earliest next decision), then [reward of team 0, of team 1]."""
        b, rc = self.battle, self.rcfg
        if ticks is None:
            ticks = max(1, min(self.busy) - b.tick)
        full = [b.players[t].elixir >= 10 for t in (0, 1)]
        measure = rc.big_damage or getattr(self, "measure_big", False)
        if measure:
            self._tower_ids = {u.id for u in b.towers}
            before = {u.id: (u.team, u.name, u.target, u.hp) for u in b.units}
        ticks = self._advance(ticks)
        self._track_xbows()
        self._track_end()
        (f0, c0), (f1, c1) = self._last, self._score()
        self._last = (f1, c1)
        big = self._big_damage(before) if measure else [0.0, 0.0]          # (measure_big: logged, not rewarded)
        self.last_big = big
        out = []
        for t in (0, 1):
            o = 1 - t
            r = rc.tower_damage * ((f0[o] - f1[o]) - (f0[t] - f1[t]))
            r += rc.big_damage * big[t]
            r += rc.crown * ((c1[t] - c0[t]) - (c1[o] - c0[o]))
            if full[t]:
                r -= rc.elixir_waste * ticks * TICK_MS / 1000
            if b.over and not b.crashed:        # a battle whose backend died has no result
                w = b.winner()
                r += rc.draw if w in (None, -1) else rc.win if w == t else rc.loss
            out.append(float(r))
        return out

    def _info(self, team, with_battle=True):
        """`battle` is only included for rule-based agents (it isn't comparable/serialisable)."""
        b = self.battle
        w = b.winner()
        info = {"t_ms": b.tick * TICK_MS, "winner": None if w in (None, -1) else w, "crowns": b.crowns(),
                "deck": self.decks[team].label or self.decks[team].source,
                "opp_deck": self.decks[1 - team].label or self.decks[1 - team].source, "team": team,
                "acting": self._acting(team), "crashed": b.crashed}
        if with_battle:
            info["battle"] = b
            info["encoder"] = self.enc
        return info

    def close(self):
        if self.battle is not None:
            self.battle.close()
            self.battle = None


class ClashEnv(_Base, gym.Env):
    """Single-agent env. `opponent(obs, mask, info) -> action` plays the other side.

    side="random" puts the learner on either team each episode (the board is mirrored,
    so this only matters for robustness).
    """
    metadata = {"render_modes": []}

    def __init__(self, opponent=None, side: str | int = "random", **kw):
        super().__init__(**kw)
        from .agents import HeuristicAgent
        self.opponent = opponent or HeuristicAgent(seed=self.rng.randrange(2 ** 31))
        self.side_mode = side
        self.me = 0

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._seed = seed
        if seed is not None:
            self.rng = random.Random(seed)
            if hasattr(self.opponent, "seed"):
                self.opponent.seed(seed + 1)
        self._new_battle((options or {}).get("decks"))
        self.me = self.rng.randrange(2) if self.side_mode == "random" else int(self.side_mode)
        return self._obs(self.me), self._info(self.me, with_battle=False)

    def action_masks(self):
        return self._mask(self.me)

    def step(self, action):
        """The learner's action, then the battle runs (the opponent deciding on its own ticks)
        until the learner's next decision; the reward is everything that came in meanwhile."""
        b, me, op = self.battle, self.me, 1 - self.me
        self._apply(me, action)
        r = 0.0
        while not b.over:
            if self._acting(op):
                self._apply(op, self.opponent(self._obs(op), self._mask(op), self._info(op)))
            r += self._advance_and_reward()[me]
            if self._acting(me):
                break
        return self._obs(me), r, b.over, False, self._info(me, with_battle=False)


# How a save-up is woken, by the card it saves for (see TwoPlayerEnv._woken); others: tier 0.
# 1: big win conditions - cards whose job is damaging towers and that you save up for to start a
#    push (guides: Sportskeeda / Red Bull / SkyCoach "win condition"); 2: big spells, used to finish
#    a tower or punish a push. Cheap win conditions (Hog Rider, Goblin Barrel, Miner...) need no
#    tier: saving for them takes a couple of seconds. Defensive buildings stay 0: they must be down
#    before a push arrives.
# P.E.K.K.A (2026-12-01): no win condition, but a 7-elixir card bridge spam must save up for; under
# tier 0 2.9% of its save-ups got there (its own Bandits / Ghosts dying woke them) against 19-30% for
# the tier 1 cards. The same 64 battles (PEKKA Bridge Spam vs the bot's 8 decks) under tier 0 / 2 / 1:
# 21 / 19 / 31 wins, towers lost 1.56 / 1.62 / 1.44 a battle.
# Royal Recruits (2026-12-02, user OK): the same for a 7-elixir split push; Royal Hogs Recruits vs
# the bot's 20 decks, 60 battles, tier 0 / 2 / 1: 43 / 50 / 49 wins, 0.37 / 0.97 / 1.27 Royal
# Recruits a battle, 2.8% / 13.8% / 18.5% of its save-ups reached. (Checked and left as they are:
# Three Musketeers tier 1 49 wins vs 44 / 44 at 0 / 2; Mega Knight tier 0 54 wins vs 51 / 51.)
SAVE_TIERS = {**{c: 1 for c in ("Golem", "Xbow", "LavaHound", "ElectroGiant", "ThreeMusketeers", "Giant",
                                "RoyalGiant", "GoblinGiant", "Balloon", "Mortar", "Pekka", "RoyalRecruits",
                                "RoyalHogs", "RamRider", "GiantSkeleton")},
              **{c: 2 for c in ("Rocket", "Lightning", "Graveyard")}}


class _Pos:
    """A unit as _snapshot keeps it (team, hp, y, tower, state, x), for near_my_towers."""
    __slots__ = ("team", "hp", "y", "tower", "state", "x", "id")

    def __init__(self, team, hp, y, tower, state, x, id=None):
        self.team, self.hp, self.y, self.tower, self.state, self.x, self.id = team, hp, y, tower, state, x, id


class TwoPlayerEnv(_Base):
    """Both players act each step: step((a0, a1)) -> (obs, rewards, done, info) per player."""

    def reset(self, seed=None, decks=None, start=None):
        """start: {"plays": [(tick, team, card, col, row)], "until": tick} - a recorded battle's
        opening played again first (replay; needs that battle's seed and decks), the players
        taking over at `until`. started_at: the tick they took over at (0: a battle from the start)."""
        self._seed = seed
        if seed is not None:
            self.rng = random.Random(seed)
        self._new_battle(decks)
        self.started_at, self.start_matched = 0, True
        if start:
            self.start_matched = self.replay(start["plays"], start["until"], start.get("chunk"))
            self.started_at = self.battle.tick
        return [self._obs(t) for t in (0, 1)], [self._info(t) for t in (0, 1)]

    def replay(self, plays, until, chunk=None) -> bool:
        """Play a recorded battle's plays again: each (tick, team, card, col, row) - the tile in its
        player's own view, as play_action - sent on its tick, the battle run to tick `until`. With
        the recorded battle's seed and decks this is that battle again, tick for tick (the battle
        program is exact; the play history, what each side has seen of the other and the measures
        fill in as they did). Stops at a play that can't be made - its card isn't in the hand or the
        game refuses it: not the same battle after all - and the players take over there.
        -> whether every play up to `until` was made. chunk: run at most that many ticks at a time
        (the same battle), so replay_fell - the tick each team's first tower fell, None if none
        did - is known to within chunk ticks (else only to the next play). An ability press is
        (tick, team, "*", button, 0): button 0 or 1 of ability_buttons (human games: watch/human_starts_file.py)."""
        b, far, i = self.battle, 10 ** 9, 0
        self.replay_fell = [None, None]
        while not b.over and b.tick < until:
            while i < len(plays) and plays[i][0] <= b.tick:
                _, team, card, col, row = plays[i]
                i += 1
                if card == "*":
                    if not self._mask(team)[ABILITY + col]:
                        self.busy = [b.tick, b.tick]
                        return False
                    self._apply(team, ABILITY + col)
                    continue
                col = self.enc.view_col(team, col)         # (logged in the arena's columns)
                hand = list(b.players[team].hand[:N_SLOTS])
                if card not in hand or not self._mask(team)[play_action(hand.index(card), col, row)]:
                    self.busy = [b.tick, b.tick]
                    return False
                self._apply(team, play_action(hand.index(card), col, row))
            self.busy = [far, far]                 # (nobody decides: an event that would wake a player just ends a run)
            nxt = min(until, plays[i][0]) if i < len(plays) else until
            self._advance_and_reward(max(1, min(nxt - b.tick, chunk or far)))
            for t in (0, 1):                       # (crowns()[1 - t]: towers team t has lost)
                if self.replay_fell[t] is None and b.crowns()[1 - t]:
                    self.replay_fell[t] = b.tick
        self.busy = [b.tick, b.tick]
        self.save_to, self.save_tier = [None, None], [0, 0]
        return True

    def action_masks(self):
        return [self._mask(t) for t in (0, 1)]

    def step(self, actions, observe: bool = True):
        """The actions of the players deciding now (the others' are ignored), then the battle
        runs to the earliest next decision. observe False: no observations or infos are made
        (-> None, rewards, over, None): for a caller that makes only the ones it needs (rl/search.py:
        the players deciding next), as two in three were made for nothing."""
        for t in (0, 1):
            if self._acting(t):
                self._apply(t, actions[t])
        rew = self._advance_and_reward()
        if not observe:
            return None, rew, self.battle.over, None
        obs = [self._obs(t) for t in (0, 1)]
        return obs, rew, self.battle.over, [self._info(t) for t in (0, 1)]


def make_env(seed=0, **kw):
    """Factory for gymnasium.vector.AsyncVectorEnv([lambda: make_env(i) for i in range(n)])."""
    return ClashEnv(seed=seed, **kw)
