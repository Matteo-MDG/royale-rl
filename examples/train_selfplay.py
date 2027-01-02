"""Self-play PPO on the battle backend (rl/engine.py; CPU, multi-process).

    python -I examples/train_selfplay.py --workers 14 --iterations 2000
    python -I examples/train_selfplay.py --smoke            (tiny run to check everything works)

Battles run in the external battle program configured for rl/engine.py (ROYALE_BATTLE_CMD or
rl/backend_local.json); each environment keeps one such process running.

Each iteration:
  1. the learner's weights are saved to runs/<name>/latest.pt;
  2. every worker process plays `--steps` decisions spread over its --envs-per-worker battles,
     each against an opponent drawn from the league (current policy / past snapshot / heuristic
     / random). Workers don't run the network: they send the observations to the main process,
     which picks the moves for all workers at once on the GPU (rl/infer.py; workers never load
     PyTorch, which sets aside ~1.4 GB of memory per process);
  3. the main process runs a PPO update on all segments (masked categorical policy, GAE).
     With --overlap (the default when the update runs on the GPU) the workers already play the
     next batch during the update, with the weights from before it.
Every --snapshot-every iterations the policy joins the league; every --eval-every it is
scored against the heuristic bot. Deck mix comes from rl.decks.DeckPool (archetypes,
regular-match and ladder decks if data/decks/*.json exist, plus random decks).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import json
import math
import os
import multiprocessing as mp
import random
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Nothing at this level imports PyTorch: the workers are started fresh ("spawn") and import this
# file again, and PyTorch would set aside ~1.4 GB of memory in each of them. The main process
# imports it in main().
from rl.agents import HeuristicAgent, RandomAgent  # noqa: E402
from rl.cards import CardTable  # noqa: E402
from rl.decks import DeckStage, knows_families  # noqa: E402
from rl.env import (ABILITY, ABILITY2, N_ACTIONS, OBS_KEYS, OPP_KINDS, PLAY_BASE, PLAY_F_OLD, RECENT_PLAYS, SAVE_ABILITY, SAVE_BASE, WAIT, RewardConfig,  # noqa: E402
                    TwoPlayerEnv, Vocab)
from rl import room as memory  # noqa: E402
from rl.infer import PolicyClient  # noqa: E402

torch = None                # PyTorch, imported by main()

# ----------------------------------------------------------------------------- workers
# Each worker plays --envs-per-worker battles side by side. Once per decision round it asks the
# main process (rl/infer.py) for the moves of every player deciding: the learner's and the "self"
# opponents' from the current policy in one request, each league snapshot's in another.
_W = {}
_ONE_HOT = {k: np.eye(len(OPP_KINDS), dtype=np.float32)[i] for i, k in enumerate(OPP_KINDS)}
_ONE_HOT[None] = np.zeros(len(OPP_KINDS), np.float32)
_ONE_HOT["frozen"] = _ONE_HOT["snapshot"]        # (a fixed saved AI: to the win prediction, a snapshot)
_ONE_HOT["royalefish"] = _ONE_HOT["snapshot"]    # (RoyaleFish, --real-start-rf: another fixed AI)
OTHERS = ("golemsmash", "lightning", "v275")      # (other people's AIs in the opponent mix: rl/others.py KINDS)
_ONE_HOT |= {k: _ONE_HOT["snapshot"] for k in OTHERS}


def _as_kept(ob: dict) -> dict:
    """An observation as the learning step will see it: decimals rounded to half precision, the way
    each decision is stored (see the "buf" append in the battle loop), so the move server picks the
    move from exactly the inputs it is later learned from. Until 2026-12-04 the server saw the full
    values: ~1.2% of the card placements' recorded chances didn't match what the learning step
    works out (waits and saves never: few choices); a CPU test rounding 1610 decisions gave the
    same picture (placements 5.4% off by more than 0.02, the rest 0%). A copy: the battle's own
    arrays stay as they are."""
    return {k: x.astype(np.float16).astype(np.float32) if x.dtype == np.float32 else x for k, x in ob.items()}


def opp_kind(spec: str) -> str:
    """How battles against an opponent spec are logged: "frozen" for a saved AI given by its path
    (.pt: a stage's fixed opponent, e.g. stage 3's stage 2 winner), else its kind (random@0.2 ->
    random)."""
    return "frozen" if spec.endswith(".pt") else spec.split("@")[0]


def opp_text(spec: str) -> str:
    """An opponent spec in words: "the heuristic bot", "the frozen run3_stage2_passed_snap007050"."""
    return f"the frozen {Path(spec).stem}" if spec.endswith(".pt") else f"the {spec} bot"


# Changes to how training works that no setting shows (the network, the reward, the losses...):
# every start logs them with its settings, and the viewer draws a line on the graphs where one
# first appears (and where a setting changed). Only changes to training itself: not what is
# logged or measured, not the viewer. Add an entry with every such change; never reuse an id.
CHANGES = {
    "recent-self": "Goes on from the AI that was pulled toward its own recent self from 1505 to 1700, and keeps that pull",
    "ability-inputs": "Mirror named after what it copies, hero Bowler's and Electro Wizard's abilities read as faster attacks, 2 deploy times fixed",
    "dig-tesla": "The AI is told when a Tesla is hidden, and sees Mighty Miner's dig like a Miner's",
    "bomb-spots": "Allowed spots fixed: next to leftover bombs, and for a mirrored Goblin Drill or Tesla",
    "averaged-exams": "Exams play the average of its last 8 snapshots",
    "real-elixir": "The win prediction sees the opponent's real elixir (it had the count a player can keep)",
    "area-times": "Time left on 42 areas the AI couldn't see: hero and evo areas (Ice Wizard's freeze, evo Zap, evo Giant's rage...), Suspicious Bush",
    "hero-numbers": "Game numbers (HP, damage, speed...) for hero troops, their shots and 4 evo areas: they read as zeros",
    "special-damage": "Damage the AI couldn't see: evo Blowdart Goblin's poison clouds, evo Executioner's axe; poisoned units count as hurt",
    "charge-dist": "New unit number: how far a charger walks before charging; evo Royal Recruits marked as chargers",
    "more-numbers": "42 more game numbers per unit: dashes, Tesla timing, chain reach, spawn delays, stop-and-go walking, evo E-Dragon's endless chain...",
    "scripted-moves": "Numbers for evo/hero/champion scripted moves (evo Goblin Giant's goblins, evo E-Giant pulse, Cage capture...); 5 wrong values fixed",
    "scripted-more": "Every card checked in the engine: ~20 cards' damage, health, hit speed or kind fixed, numbers rounded down like the engine; 14 new unit numbers",
    "ability-save": "New move: save up for a champion's or hero's ability",
    "form-ids": "Evo and hero forms start from their base card's learned unit id (they had unrelated random ones)",
    "underground-hidden": "Underground Miner / Goblin Drill: no health or target shown to either side; hero Tombstone's graphics-only piece hidden",
    "evo-plays": "Play history marks each play's place in its evo cycle: evolved or not, 1-cycle vs 2-cycle",
    "hero-plays": "Play history marks each play that came out as a hero",
    "forms": "Evos, heroes and tower troops: each list plays its real picks; the AI sees evo cycles, diamonds and hero slots",
    "champion-press-newest": "Ability press goes to the last placed champion (with two of one out it was refused)",
    "card-timers": "Card timers the AI couldn't see: Goblin Hut spawns and sleep, Ronin's parry, Goblin Machine's rocket, Goblinstein's tether; hero/evo pieces get ids of their own",
    "still-boost": "Weights that never moved in stage 7 (champion button, ability inputs, champions' rows) learn at 5x",
    "ability-floor": "Champion ability floor: each champion pressed on at least 2% of the moves it can be (training only)",
    "mirror": "Mirror training: card plays, ability presses and 1 in 10 waits also learned flipped left-right",
    "mirror-full": "Mirrored lessons count fully (they counted ~35%: weighted by how likely it found the mirrored move)",
    "mirror-good": "Rolled back to 26400: mirrored lessons' loss blew up from 26420 (lanes split); now capped, only moves that went well",
    "mirror-bad": "Mirrored moves that went badly teach again, under the cap (good ones alone spread its plays)",
    "mirror-cap": "Mirrored bad moves capped like good ones (1.2x, was 3x: they outpushed good ones, lanes slid back)",
    "mirror-ratio": "Rolled back to 26400: mirrored lessons weighted by how likely it makes the move again (full weight slid every time)",
    "mirror-value-back": "Rolled back to 26700: win estimate learns from mirrored moves again (real-only: exam 50% -> 37.5%)",
    "core3": "Third attention core layer: starts as a no-op, learns at 5x",
    "where-when": "Also guesses where (lane, depth) and how soon the opponent plays next",
    "where-when-ability": "Where/when guesses also count the opponent's champion ability presses",
    # (agree, live 27788-27797: every minibatch, the learning step 3x slower - off; agree-epoch below,
    # 256 decisions a pass once per epoch, live 27801-~27830: still ~2x - off while it is measured)
    "agree-first": "Agreement lesson back: learned before each epoch's first minibatch, its memory freed first",
    # "sym": "Left-right symmetric network: each move scored with its mirror move in the flipped view",
    # (in when --sym 1 goes live: a line on the graphs only for a change that is in)
    "canon": "Exact left-right symmetry in one pass; sleeping Kings show no target, Kings centered in the board picture",
    "spawn-spots": "The AI is told Skeleton King's skeletons land at random, 2.5+ tiles out, and what 6 more buttons bring",
    "drill-spots": "Evolved Goblin Drill: the two spots it comes up at next, once it is up",
    "game-timers": "Countdowns come from the game itself, and the opponent's elixir count takes off its abilities",
    "sk-souls": "Skeleton King's souls counted up to the 10 his ability uses: they read as full at 3",
    "elixir-once": "Elixir fix: a play's cost also stayed locked for 3 s after the card landed; now it is taken once, as in the real game",
    "read-margin": "Reading direction kept until the lanes' tower health differs by 500 HP: ~1.3 turns a battle, was ~2",
    "canon-steady": "Reading direction picked by tower health, then recent plays' lanes: flips ~6x a battle, not ~48",
    "tower-order": "Princess tower health inputs follow its flipped view (in half of stage 8's battles they were swapped)",
    "teachers-off": "Both search teachers off (tiles, wait-or-play): a two-exam test",
    "champions": "Champions in the decks: 19 lists hold one (118 lists); the frozen stage 7 AI plays every list",
    # (keep these short: one line on the graph, user 2026-12-03)
    "slots-shared": "Hand slots share one scorer: slot order no longer changes its choices (warm-started from its old choices)",
    "choice-fast": "Wait-or-play searches step their battle copies at once: about twice the lessons",
    "opp-real": "Win prediction sees the opponent's real hand, next card and cycle (its moves still don't)",
    "paired-copies": "Searches compare options on shared futures (each copy's dice and card guess the same for every option)",
    "level-boost-clock": "Card-level layer's 5x boost runs out (its clock no longer restarts without mixed levels)",
    "paired-moves": "Search copies also share their move draws: options compared on the same moves where the battles still look alike",
    "choice-two-teachers": "A second wait-or-play teacher: 2 tile and 2 wait-or-play teachers",
    "choice-teacher-back": "Wait-or-play lessons back at weight 30, on their own teacher, from bigger searches (16 copies, 30 s)",
    "choice-graded": "Wait-or-play lessons graded like tile lessons (every kind of move it tried teaches), 8 copies",
    "mirror-mark": "Plays in the play history marked when played through a Mirror (both sides)",
    "mirror-level": "A Mirror reads the level it plays at: the copied card's + 1",
    "royalefish-off": "No RoyaleFish games or replays: its 15% of battles goes to self-play",
    "choice-teacher-off": "Move-choice lessons (wait or play) off; tile lessons stay",
    "roll-back-21850": "Rolled back again, to snapshot 21850: fully before the stronger move-choice lessons",
    "roll-back-21900": "Rolled back to snapshot 21900: move-choice lessons back to 0.5, no 3-elixir aim, no pre-tower-fall tile searches",
    "aux-damage": "Also learns to predict the tower damage it takes in the next 30 s (shapes what it sees, not a reward)",
    "aux-dealt": "Also learns to predict the tower damage it deals in the next 30 s (the damage-taken guess's pair)",
    "aux-next": "Also learns to guess the opponent's next card in the next 10 s (shapes what it sees, never picks moves)",
    "lower-share-floors": "Behind decks played more: even floor 32% of battles (was 80%), pairing floor 16% (was 32%)",
    "rf-own-handover": "Replayed losses to RoyaleFish get their own start time, moved by their own wins",
    "tile-fall-search": "A third of tile searches go to its plays in the 15 s before one of its towers fell",
    "choice-lessons-30": "Move-choice lessons weigh like tile ones (30, was 0.5); half aimed at plays leaving 3 elixir or less",
    "new-wincon-save-tier": "Royal Hogs, Ram Rider and Giant Skeleton save-ups wake only for threats to towers",
    "rf-records-off": "Old recorded RoyaleFish battles dropped; RoyaleFish 15% of opponents (was 10%)",
    "two-passes": "Two learning passes over each batch (was 3): ~30% more updates an hour",
    "core": "Attention core on: units, cards and plays look at each other (2 layers, starts as a no-op)",
    "search-teacher": "Search teacher: learns the tiles a tile search beside training finds best",
    "teach-sure": "Search teacher teaches only tiles clearly better than its own top tile",
    "teach-weight": "Search teacher: a label weighs like 20 decisions (was ~100); teachers no longer wait",
    "teach-graded": "Search teacher option: graded lessons from every search, over the tiles it tried only",
    "teach-rank": "Search teacher option: ranking lessons - clearly better tile above worse, until it is",
    "teach-outside": "Search teacher option: also tries random tiles outside its top 8",
    "teach-choice": "Search teacher option: also compares wait, save-up and each card (--teach-choice)",
    "teach-anchor": "Graded lessons option: a fixed target (its odds when the search came in), reached then still",
    "loss-back": "Replayed losses to the frozen copy hand over earlier while it wins under 35% of them",
    "rf-band": "RoyaleFish's handicap now aims for 35-65% AI wins (was 20-50%)",
    "rf-skip-scaled": "RoyaleFish's skips last 6 s x its handicap (3 s at 50%), so both shrink as the AI wins",
    "rf-skip-3s": "RoyaleFish's skipped plays hold it back 3 s (was 0.5 s, too weak to matter)",
    "rf-handicap": "RoyaleFish's replayed battles: it skips some plays, adjusted so the AI wins 20-50% (hand-over fixed)",
    "rf-plays-on": "RoyaleFish plays on in its replayed battles, from shortly before the AI's first tower fell",
    "families": "Stage 7 decks: 27 families, one of a family's lists drawn each battle (102 lists)",
    "loss-starts-rf": "Battles lost to RoyaleFish restart too, like its losses to the frozen copy",
    "loss-starts": "Some battles vs the frozen copy restart shortly before one of its recent losses to it",
    "splash-air": "New card number: splash / death bomb reaches air (Balloon, Wall Breakers, Bomb Tower...)",
    "spell-targets":"Spell data: Earthquake ground-only, area spells hit air + ground; aim graphs count real targets",
    "graph-learn-off": "Recorded learning pass off again: no real gain (--graph-learn 1 turns it on)",
    "graph-learn": "Learning pass through the network recorded once and replayed (same maths, less CPU work)",
    "aim-first-pass": "Faster learning step: spell-aim and placement numbers measured on the first pass only",
    "ability-wake": "Waits end when a champion's ability comes off cooldown (no champions in the decks yet)",
    "server-side-by-side":"Move server answers its networks side by side again, now exact (own capture stream each)",
    "server-rounded-inputs":"Move server sees inputs rounded as the learning step stores them",
    "stage5-again":"Back to stage 5 from snapshot 16000, the last trained before the move-server bug",
    "server-one-net": "Move server answers one network at a time (live 17676): together they gave wrong odds since 15996",
    "decided-one-wait": "Once the battle is decided only the 2 s wait is offered",
    "idle-one-wait": "With nothing playable only the 2 s wait is offered (and the save-ups)",
    "quick-waits-playable": "Waits under 0.25 s offered only while a card or ability can be played",
    "stage-6": "Stage 6: self-play on the 20 decks vs its frozen stage 5 winner, from snapshot 16550",
    "tiles-playable-rows": "Faster learning step: tiles scored only where a card can be played (same result)",
    "older-plays-only": "Older plays layer reads only the plays before the newest 32 (was all 96)",
    "true-side-off": "Side input taken back out: a player isn't shown which side they're on",
    "true-side": "New input: which side it plays (true blue / true red): the game isn't mirror-perfect",
    "play-history-96": "Play history: the whole battle's plays (96, was 32) in a new layer, ages up to 5 min",
    "card-unit-stats": "New layers: the game's numbers for every card and unit (hp, damage, range, tower damage ...)",
    "shots-idle-charge": "New inputs: shots that land where aimed (Mortar shell...), the Ghost's invisibility countdown, charge build-up",
    "evo-cycle": "New input for later: each card's evolution cycle (all 0 until decks have evolutions)",
    "tower-troops": "New input for later: both sides' tower troops (all Tower Princess until decks have others)",
    "own-deck-levels": "New inputs: its whole deck from the start (not the order), each unit's level and level changes",
    "card-levels": "Card levels in hand; unit levels vs the battle's cards; idle layers' boost waits for input",
    "calm-tile-push": "Empty-board troops: a tile holding over half of them all gets pushed down (tile only)",
    "unit-ids-all": "Every unit, evo and hero name gets an id of its own (Poison, Goblin Barrel in flight, Balloon bomb blast moved)",
    "unit-ids": "Cannon, Mega Knight and Firecracker get unit ids of their own (were shared)",
    "tower-rows": "Tower graphs: 3 rows above and below each princess tower (was 2)",
    "calm-one-tile": "New graph: empty-board troops on one tile (measured only)",
    "bombs-seen": "The AI sees death bombs, Lumberjack rage bottles and falling barrels, with their timers",
    "lava-corner-3x3": "Lava Hound back corner: the 3x3 tiles in each back corner (was 5 rows x 5 columns)",
    "bridge-jumpers": "Bridge graphs: river jumpers and fliers count the whole width; new Lava Hound back graph",
    "xbow-reach": "Placement graphs redrawn: X-Bow reach, 3-column bridges, back by the king, 2 tiles round towers",
    "unit-timers": "New layer: units' timers, cooldowns, charges and counters; ability button added",
    "third-hit-shots": "The AI sees damage already flying at each unit and Rune Giant third-hit progress",
    "ramp-deploy": "The AI sees Inferno ramp-up, deploy time left and spawners' next spawn",
    "unit-effects": "New layer: effects on units (frozen, stunned, slowed, raged, poisoned, shields...)",
    "bot-mirror-20": "Pass marks use every deck's mirror results again (none qualified with 20 decks)",
    "roll-back-clean": "A rollback switches later-added layers off again and keeps their boost where it was",
    "server-speed-2": "Faster move-picking: bot-only steps skip the queue, weights copied in one piece",
    "play-history": "New layer: play history, the last 32 plays of both sides",
    "server-stream": "Faster move-picking: its own GPU lane, weights copied only when they change",
    "card-floor-by-deck": "Card floor judged per deck, not per card over all decks",
    "pair-blend": "Pairing shares blend each pairing's results with its deck's, so they start at once",
    "deck-share-scaled": "Minimum deck share scaled to 20 decks (0.04 each; was 0.1)",
    "decks-pre-evo": "8 deck lists moved to their pre-evolution versions (RoyaleAPI 2022-23)",
    "recruits-save-tier": "Royal Recruits save-ups wake only for threats to towers, like P.E.K.K.A",
    "pekka-save-tier": "P.E.K.K.A save-ups wake only for threats to towers, like the big tanks",
    "self-odds-since-change": "Matchup marks count self-play only since either deck's list last changed",
    "deck-classics": "Decks moved to the game's Classic Decks lists (Golem, LavaLoon, RG Fisherman, WB Miner)",
    "deck-variants": "Deck lists checked against played versions (WB Miner Poison, RG Fisherman)",
    "tile-pos": "Tiles get their own position features: the AI can learn where on the board to play",
    "stage-4": "Stage 4: 8 decks vs the bot (4 new); stage 3 moved on from by hand",
    "stage3-mark-70": "Stage 3 mirror mark 65% → 70%",
    "save-wakes": "Save-ups are cut short only by threats to its towers (an enemy within tower range, tower damage)",
    "save-wakes-big": "Tower-range wake rule only for 5+ elixir save-ups",
    "save-tiers": "Save-up tiers: win conditions, big spells, the rest",
    "new-layer-boost": "New layers learn at 5x for their first 1000 updates",
    "stage-5": "Stage 5: all 20 decks vs the bot, from stage 4's best snapshot 11550",
    "tile-pickers": "Tile pickers per card kind, bigger tile features, each card's own tile map",
    "bot-mirror-marks": "Pass marks allow for how well the bot plays each deck",
    "tiles-boost": "Units on tiles learns at 5x until 11000",
    "unit-tiles": "New layer: units on tiles (the tile picker sees which unit is where)",
    "pass-allowances": "Pass allowances: decks 4 points under their mark (was 8), overall 1.5 under",
    "pair-winnable": "Pairing shares favour pairings far below a high mark",
    "pass-last-3": "Stage pass: each deck at its mark in one of the last 3 exams",
    "deck-focus": "Training battles weighted toward the decks furthest below 80% on recent exams (exams stay even)",
    "spell-aim": "Spell-aim floor: half of each spell's odds where it hits something",
    "spell-aim-targets": "Spell-aim targets: enemy troops and buildings, and a tower only when low (1,000 HP or less)",
    "golem-save": "Golem save floor: at least a 6% chance to save up for a Golem in hand",
    "spell-aim-off-rollback": "Spell-aim floor off; rolled back to snapshot 6200 (exams 76% → 61%)",
    "matchup-self": "Matchup marks from how the AI plays the decks against itself (was: community guides' odds)",
    "pair-teach": "Pairing shares by what a pairing can teach",
    "barrel-push":"Temporary push: Goblin Barrels on a tower at least 30% of their odds (until ~6750, gone by ~6950)",
    "spell-aim-towers-neutral":"Spell-aim floor: a cast that would only hit a healthy tower is neutral (it counted as a miss)",
    "pair-shares": "Training battles drawn by pairing, furthest below their marks most",
    "matchup-marks": "Stage 2 pass marks per matchup (mirror 85%)",
    "deck-share-side": "Deck shares go to the AI's own deck",
    "deck-share-90":"Deck shares: by each deck's gap below the stage's 90% mark (was below 80%)",
    "self-play-stage": "Stage 3: 50% itself, 20% frozen stage 2 winner, 20% bot, 10% snapshots",
}


OWN_DECKS = ("archetypes:", "families:")       # deck specs where each side draws its own deck (see rl.decks.DeckStage)


def exam_draws(spec: str, games: int, cards, balanced: bool = False, frozen: bool = False) -> dict:
    """How often the fixed exam of `games` battles draws each pairing (rl/exam.py _game; frozen:
    its opponent is a saved AI, which in a "families" stage plays the 20 archetypes)."""
    from collections import Counter
    from rl.exam import draw_decks
    stage = DeckStage.parse(spec, cards)
    drawn = Counter()
    for g in range(games):
        side = g % 2
        d = draw_decks(stage, g, side, balanced, frozen)
        drawn[(d[side].label, d[1 - side].label)] += 1
    return dict(drawn)


def self_odds(totals: dict, labels: list, prior: float) -> dict:
    """{(mine, theirs): odds between equal players} measured from the AI's battles against itself
    (`totals`: {"mine vs theirs": [wins, battles]}). Both directions of a pairing count (a win for
    one side is a loss for the other), a mirror is even, and each pairing starts from the guides'
    odds (rl.decks.MATCHUP_ODDS) worth `prior` battles, so a pairing with few battles stays near
    them. Clamped to 2%-98%."""
    from rl.decks import MATCHUP_ODDS
    out = {}
    for x in labels:
        for y in labels:
            if x == y:
                out[(x, y)] = 0.5
                continue
            w1, n1 = totals.get(f"{x} vs {y}", (0.0, 0))
            w2, n2 = totals.get(f"{y} vs {x}", (0.0, 0))
            guide = MATCHUP_ODDS.get((x, y), 0.5)
            p = (w1 + (n2 - w2) + prior * guide) / (n1 + n2 + prior)
            out[(x, y)] = min(0.98, max(0.02, p))
    return out


def matchup_targets(spec: str, mirror: float, games: int, cards, odds: dict | None = None,
                    drawn: dict | None = None, bot_edge: dict | None = None) -> tuple | None:
    """Pass marks that allow for the matchup, for a stage where each side draws its own deck
    ("archetypes:..."; None for any other). Each pairing (AI's deck, bot's deck) gets the odds
    between equal players shifted by one fixed skill edge in log-odds (as in Elo, skill and
    matchup add up there), sized so a mirror needs `mirror`. The odds: `odds` (self_odds: as the
    AI plays the decks against itself), else the guides' (rl.decks.MATCHUP_ODDS, even when not
    listed). -> ({(mine, theirs): mark}, {deck: its pairings' marks averaged, as the exam's per-deck
    score averages its pairings}, the overall mark: the pairings' marks weighted by how often the
    fixed exam of `games` battles draws each (`drawn`, exam_draws), as its score weights them).
    `bot_edge` ({bot's deck: log-odds edge}): the edge for the pairings against that deck instead
    of the mirror's (bot_edges: lower where the bot plays the deck well; never higher)."""
    if not mirror or not spec.startswith(OWN_DECKS):
        return None
    from rl.decks import MATCHUP_ODDS
    logit = lambda p: math.log(p / (1 - p))                   # noqa: E731
    edge = logit(mirror)
    labels = [s.strip() for s in spec.partition(":")[2].split("|") if s.strip()]
    src = odds if odds is not None else MATCHUP_ODDS
    be = bot_edge or {}
    drawn = drawn if drawn is not None else exam_draws(spec, games, cards)
    # ("families" against a frozen AI: it plays 20 of the families, the only ones with a mark against them)
    theirs = [y for y in labels if y in {k[1] for k in drawn}] if spec.startswith("families:") else []
    theirs = theirs or labels
    marks = {(x, y): 1 / (1 + math.exp(-(logit(src.get((x, y), 0.5)) + min(edge, be.get(y, edge)))))
             for x in labels for y in theirs}
    per_deck = {x: sum(marks[(x, y)] for y in theirs) / len(theirs) for x in labels}
    overall = sum(marks[k] * n for k, n in drawn.items()) / max(1, sum(drawn.values()))
    return marks, per_deck, overall


def bot_edges(mirrors: dict, mirror: float, weight: float, prior: float = 0.0) -> dict:
    """{bot's deck: log-odds skill edge for the pairings against it} from {deck: (wins, battles)}
    in the mirror against the bot (the AI and the bot with the same deck: an even matchup, so the
    result is the skill gap with that deck alone). The marks assume one edge for every deck
    (`mirror`: 85%); where the bot plays a deck better than that (run3 ~11000: the AI won its
    PEKKA Bridge Spam mirror 49%, the marks against that deck assumed 85%: Royal Giant needed 72%
    and won 15%) the edge comes down `weight` of the way to the measured one (0.5: halfway - all
    the way would make a mirror's mark its own result). Never above the mirror's edge. `prior`:
    the measured result starts from the assumed one (`mirror`) worth that many battles, so a deck
    with few mirror battles stays near the assumed edge (0: from an even 1 of 2, as until
    2026-12-02, when it needed 30 mirror battles to count at all)."""
    logit = lambda p: math.log(p / (1 - p))                   # noqa: E731
    e = logit(mirror)

    def measured(w, n):
        return (w + prior * mirror) / (n + prior) if prior > 0 else (w + 1) / (n + 2)
    return {d: e + weight * min(0.0, logit(min(0.999, max(0.001, measured(w, n)))) - e)
            for d, (w, n) in mirrors.items()}


def pair_shares(pairs: dict, min_share: float, max_share: float, focus: float, teach: bool,
                teach_floor: float = 0.0) -> dict | None:
    """{pairing: share of training battles} from {pairing: (wins, battles, mark)}. Each pairing's
    weight is its gap below its mark (to the power `focus`); with `teach`, times p * (1 - p), p its
    win rate (a little smoothed): with wins-only rewards a pairing it almost never wins (or always
    wins) teaches almost nothing, one it wins sometimes the most (run3 ~6325-6440: Hog vs Golem at
    ~1% drew ~20% of the battles while the pairings it gave up slid, the 16 pairings' average 70% ->
    64%). With `teach_floor`, p counts as at least that share of the pairing's mark: the mark says
    how winnable the pairing is (as the AI plays both decks), so one far below a high mark is "not
    learned yet" and keeps a share, one with a low mark stays low (2026-12-01: against the bot's
    PEKKA Bridge Spam, Royal Giant at 7% with a 78% mark drew less than Golem at 47%). Each gets
    min_share, the rest by weight, none above max_share (the excess goes to the others by weight).
    None when no pairing is below its mark."""
    keys = list(pairs)
    weight = {}
    for k, (w, n, mark) in pairs.items():
        p = w / n if n else 0.0
        g = max(0.0, mark - p) ** focus
        if teach:
            q = max((w + 1) / (n + 2), teach_floor * mark)
            g *= q * (1 - q)
        weight[k] = g
    if sum(weight.values()) <= 0:
        return None
    share = {k: min_share for k in keys}
    free = [k for k in keys if weight[k] > 0]
    rest = max(0.0, 1.0 - min_share * len(keys))
    while rest > 1e-9 and free:
        total = sum(weight[k] for k in free)
        add = {k: rest * weight[k] / total for k in free}
        capped = [k for k in free if share[k] + add[k] > max_share]
        if not capped:
            for k in free:
                share[k] += add[k]
            rest = 0.0
            break
        for k in capped:                                   # up to the cap; the rest goes round again
            rest -= max_share - share[k]
            share[k] = max_share
        free = [k for k in free if k not in capped]
    if rest > 1e-9:                                        # (everyone at the cap: spread what is left)
        for k in keys:
            share[k] += rest / len(keys)
    return {k: round(v, 4) for k, v in share.items()}


def blend_pairs(pairs: dict, prior: float, min_battles: int) -> dict | None:
    """{pairing: (wins, battles, mark)} -> the same with each pairing's results blended with `prior`
    battles' worth of its deck's average gap below the marks (its deck: the AI's, the first in
    "mine vs theirs", against every opponent; battles weighted): a pairing with no battles counts as
    its mark less its deck's gap, one with many as its own results. None while a deck has fewer
    than `min_battles` in all. prior 0: as they are, None while a pairing has fewer than min_battles."""
    if not prior:
        return None if any(n < min_battles for _, n, _ in pairs.values()) else dict(pairs)
    deck = {}
    for k, (w, n, mark) in pairs.items():
        d = deck.setdefault(k.split(" vs ")[0], [0.0, 0])
        d[0] += n * mark - w                               # (its gap below the marks, in battles)
        d[1] += n
    if any(n < min_battles for _, n in deck.values()):
        return None
    out = {}
    for k, (w, n, mark) in pairs.items():
        g, m = deck[k.split(" vs ")[0]]
        p = min(1.0, max(0.0, (w + prior * (mark - g / m)) / (n + prior)))
        out[k] = (p * (n + prior), n + prior, mark)
    return out


def list_shares(stats: dict, families: dict, focus: float, prior: float, min_frac: float,
                min_battles: int) -> dict | None:
    """{list: its share of its family's battles as the AI's deck} from {list: (score, battles)}
    (score: wins + half the draws) and {family: its lists}. Inside a family a list is drawn by how
    often it loses, (1 - q) ** focus, q its win rate blended with `prior` battles' worth of the
    family's (so a few battles move it little); each list gets at least min_frac of its even share,
    the rest by that weight. A family's own share of battles is not changed (the pairing / deck
    shares pick the family, this only the list inside it). A family with one list, or with a list
    under min_battles, is left out (drawn evenly). None when no family is in. (2026-12-08: inside 8
    of the 27 families one list lagged far beyond chance, Royal Hogs EQ 10% against Royal Hogs
    Recruits 73%, while the family's results only showed the average)"""
    out = {}
    for _fam, names in families.items():
        if len(names) < 2:
            continue
        st = [tuple(stats.get(n, (0.0, 0))) for n in names]
        if min(b for _, b in st) < max(1, min_battles):
            continue
        p = sum(s for s, _ in st) / sum(b for _, b in st)
        w = [max(1e-6, 1.0 - (s + prior * p) / (b + prior)) ** focus for s, b in st]
        floor = min(1.0, max(0.0, min_frac)) / len(names)
        rest = 1.0 - floor * len(names)
        out.update({n: round(floor + rest * x / sum(w), 4) for n, x in zip(names, w)})
    return out or None


def snap_shares(stats: dict, names: list, focus: float, prior: float, min_frac: float) -> dict | None:
    """{snapshot: its share of the battles against past snapshots} from {snapshot: (score, battles)}
    (score: wins + half the draws, the AI's): drawn by how often the AI loses to it, (1 - q) ** focus,
    q its win rate against it blended with `prior` battles at 50% (a new one starts as an even match,
    a few battles move it little); each keeps at least min_frac of its even share, so the ones it
    beats are still met. (Queue item "Old snapshots we lose to get more battles", PFSP; user
    2026-12-11: stage 7 flat at 61-63% for 9 exams.) None with no snapshots."""
    if not names:
        return None
    w = []
    for n in names:
        sc, b = stats.get(n, (0.0, 0))
        w.append(max(1e-6, 1.0 - (sc + 0.5 * prior) / (b + prior)) ** focus)
    floor = min(1.0, max(0.0, min_frac)) / len(names)
    rest = 1.0 - floor * len(names)
    return {n: round(floor + rest * x / sum(w), 4) for n, x in zip(names, w)}


def deck_weights(exams: list, decks: list, mark, min_share: float, focus: float) -> dict | None:
    """{deck: share of training battles} from recent exams' per-deck scores (`exams`: a list of
    {deck: score}): each deck gets min_share, the rest goes to the decks below `mark` (one for all,
    or {deck: its own}), by how far below raised to `focus` (2: a deck twice as far gets four times
    as much). None (all alike) when no exam has these decks or every deck is at the mark. Exams
    themselves stay even."""
    avg = {}
    for d in decks:
        v = [e[d] for e in exams if d in e]
        if v:
            avg[d] = sum(v) / len(v)
    if len(avg) < len(decks):
        return None
    gap = {d: max(0.0, (mark[d] if isinstance(mark, dict) else mark) - avg[d]) ** focus for d in decks}
    total = sum(gap.values())
    if total <= 0:
        return None
    # (min_share is for 8 decks: with more, scaled so the minimums keep 80%% and the rest still goes to
    # the decks behind - stage 5's 20 decks at 0.1 each took 200%%, every deck drawn alike; 2026-12-02)
    min_share *= min(1.0, 8 / max(1, len(decks)))
    rest = max(0.0, 1.0 - min_share * len(decks))
    return {d: round(min_share + rest * gap[d] / total, 3) for d in decks}


def deck_scores(by_matchup) -> dict:
    """{deck: score} from an exam's by_matchup ("A vs B": score): each deck's matchups averaged."""
    out = {}
    for k, v in (by_matchup or {}).items():
        out.setdefault(k.split(" vs ")[0], []).append(v)
    return {d: sum(v) / len(v) for d, v in out.items()}


def overall_met(scores: list, need: float, margin: float) -> bool:
    """Whether the overall exam scores (`scores`: the stage's last --deck-pass-exams exams, newest
    last) average at least `need` less `margin`: an average of 3 swings ~1.2 points against one
    exam's ~2 (simulated 2026-12-01 at every goal: passes 46%% -> 83%%; 3 points under every goal
    5%% -> 8%%; a single exam at -3 let 34%% through)."""
    return bool(scores) and sum(scores) / len(scores) >= need - margin


def decks_met(history: list, lines: dict) -> bool:
    """Whether each deck reached its line ({deck: least score}) in at least one of `history`'s
    exams ({deck: score} each): the per-deck part of a stage pass over the last --deck-pass-exams
    exams, so several decks needn't all have their good exam at once (each has ~48 battles of an
    exam: a swing of about 6 points)."""
    return all(any(h.get(d, 0.0) >= t for h in history) for d, t in lines.items())


def add_end(to: dict, e: dict) -> None:
    """Adds one finished battle's ending (e["end"], TwoPlayerEnv.end_summary) to a deck's logged
    sums, to["ends"][won / lost / draw]: battles (n), how each ended (king / regulation / overtime
    / tiebreak), seconds, crowns taken and given up, elixir it and the opponent let run over. Every
    whole battle, from the learner's side (until 2026-12-07 against a bot only; user: all battles)."""
    en = e.get("end")
    if not en:
        return
    res = to.setdefault("ends", {}).setdefault("draw" if e["draw"] else "won" if e["won"] else "lost", {})
    for k, v in (("n", 1), (en["how"], 1), ("secs", e["ticks"] * 0.05), ("crowns", en["crowns"][0]),
                 ("crowns_opp", en["crowns"][1]), ("leak", en["leak"][0]), ("leak_opp", en["leak"][1])):
        res[k] = round(res.get(k, 0) + v, 2)
    # its own towers that fell, and its state each time (TwoPlayerEnv.falls_summary): fall_n, ...
    for k, v in (en.get("falls") or {}).items():
        res["fall_" + k] = round(res.get("fall_" + k, 0) + v, 2)
    # elixir held on average (per battle, summed: the viewer divides by n), and plays: all / with
    # no enemy on its half, its own and the bot's
    if "held" in en:
        for k, v in zip(("held", "held_opp", "plays", "calm", "plays_opp", "calm_opp"), en["held"] + en["plays"]):
            res[k] = round(res.get(k, 0) + v, 2)


def _card_counts(deck_cards, played) -> dict:
    """{card: times played} over a deck's cards (0 for one never played), from (tick, card, cost)."""
    out = {c: 0 for c in deck_cards}
    for _, c, _ in played:
        out[c] = out.get(c, 0) + 1
    return out


_CHAMPS: list = []


def _champion_in(cards) -> str | None:
    """The champion among a deck's cards (internal names), None if it has none."""
    if not _CHAMPS:
        from rl.cards import CardTable
        from rl.decks import CHAMPIONS, to_internal
        _CHAMPS.extend(to_internal(CardTable(), list(CHAMPIONS)))
    return next((c for c in cards if c in _CHAMPS), None)


# the units that carry a card's ability button under another name than the card's (or the card's + "Hero"): read from the
# game for all 26 cards with a button (2026-12-25, watch/button_units.py)
BUTTON_UNITS = {"BarbLogBarbarianHero": "BarbLog", "GoblinHero_Flag_Building": "Goblins", "goblinstein_doctor": "Goblinstein"}


def ability_counts(cards, heroes, pressed) -> dict:
    """{champion, or "hero:" + a card in a hero slot: times its ability was pressed} for a deck's cards (0 for one never
    pressed); pressed: the names of the units whose buttons were. A press none of them explains is kept under "?"."""
    _champion_in(())
    out = {**{c: 0 for c in cards if c in _CHAMPS}, **{"hero:" + c: 0 for c in cards if c in heroes}}
    for unit in pressed:
        c = BUTTON_UNITS.get(unit) or unit.split("Hero")[0]
        k = next((k for k in (c, "hero:" + c) if k in out), next(iter(out)) if len(out) == 1 else "?")
        out[k] = out.get(k, 0) + 1
    return out


def _make_net(vocab):
    from rl.model import ClashNet
    return ClashNet(len(vocab.units), len(vocab.cards))


def _worker_init(wid, seed, reward_kw, n_envs, deck_spec, watch_dir=None, real=None, teach=None, others=None, infer_conn=None,
                 rf_conn=None):
    from rl.cards import CardTable
    from rl.decks import DeckStage
    data = CardTable()
    slots = [{"env": TwoPlayerEnv(data, reward=RewardConfig(**reward_kw),
                                  seed=seed + wid * 1000 + j), "obs": None} for j in range(n_envs)]
    for s in slots:
        s["env"].measure_big = True            # big cards' tower damage is logged, rewarded only with --big-damage
    if not getattr(TwoPlayerEnv._obs, "_timed", False):     # (measured only: the time building observations)
        plain = TwoPlayerEnv._obs

        def timed_obs(*args, **kw):
            t = time.perf_counter()
            try:
                return plain(*args, **kw)
            finally:
                _OBS_T["obs"] += time.perf_counter() - t
        timed_obs._timed = True
        TwoPlayerEnv._obs = timed_obs
    _W.update(slots=slots, version=None, client=PolicyClient(infer_conn, slots=n_envs), data=data,
              rng=random.Random(seed + wid), stage=DeckStage.parse(deck_spec, data), deck_spec=deck_spec, wid=wid)
    if real and real[0] and real[1] > 0:       # (--real-starts: recorded battles to start some of its own battles from)
        from rl.replay import load_starts
        _W["real"] = (load_starts(real[0]), float(real[1]))
    if real and len(real) > 2 and real[2] > 0:  # (--loss-start-share: its own recent losses to the frozen AI)
        _W["loss"] = {"share": float(real[2]), "back": tuple(real[3]), "pool": collections.deque(maxlen=LOSS_KEEP),
                      "rf_pool": collections.deque(maxlen=LOSS_KEEP)}       # (its whole battles lost to RoyaleFish)
    if real and len(real) > 4 and real[4] and rf_conn is not None:
        # --real-start-rf: in battles begun from a RoyaleFish record RoyaleFish plays on (its tables
        # and stun buffs: real[4]), handing over shortly before the AI's first tower fell (real[3])
        _W["rf"] = {"conn": rf_conn, "tables": real[4][0], "stun": real[4][1], "back": tuple(real[3])}
    if others:                              # (other people's AIs in the mix: where their networks answer)
        from rl.others import Others
        _W["others"] = Others(data, others)
    if teach is not None:                   # --teach: learner card plays handed to the search teachers (rl/teach.py)
        from rl.teach import TeachLink
        _W["teach"] = TeachLink(*teach)
    if watch_dir and wid == 1:          # one battle of the first worker is saved for tools/viewer.py --run
        from rl.replay import BattleWriter
        w, env = BattleWriter(Path(watch_dir), tag="w1_"), slots[0]["env"]
        slots[0]["writer"] = w
        # a frame at least every 4 ticks (0.2 s), not only at decisions (avg ~9, gaps of 100+):
        # the same battle, in shorter engine runs (rl/env.py max_run)
        env.max_run, env.on_run = 4, (lambda: w.frame(env))


def _pick_opponent(league, mix):
    """-> (kind, opp): opp is a league snapshot path, an agent callable, or None for the current policy."""
    rng = _W["rng"]
    kind = rng.choices(list(mix), weights=list(mix.values()))[0]
    if kind == "snapshot" and _W.get("snap_weights"):
        # (--snapshot-focus: the stage's snapshots drawn by how often it loses to them, snap_shares)
        sw = _W["snap_weights"]
        return "snapshot", rng.choices(list(sw), weights=list(sw.values()))[0]
    if kind == "snapshot" and league:
        return "snapshot", rng.choice(league)
    if kind.endswith(".pt"):                    # a fixed saved AI (a stage's opponent): moves from its network
        return "frozen", kind
    if kind == "heuristic":
        return "heuristic", HeuristicAgent(seed=rng.randrange(2 ** 31))
    if kind == "royalefish":                    # (a whole battle against RoyaleFish: _new_episode sets it up)
        return ("royalefish", None) if "rf" in _W else ("self", None)
    if kind in OTHERS:                          # (a whole battle against that AI: _new_episode sets it up)
        return (kind, None) if "others" in _W else ("self", None)
    if kind.startswith("random"):
        # "random@0.2": plays a random card on 20% of its decisions (plain "random": 5%)
        p = float(kind.split("@")[1]) if "@" in kind else 0.05
        return "random", RandomAgent(act_prob=p, seed=rng.randrange(2 ** 31))
    return "self", None


# --real-starts: the players take over between 10 s in and 80% of the recorded battle's length
# (first values, not measured: early enough that the battle is still open)
REAL_START_FROM, REAL_START_TO = 200, 0.8
# --loss-start-share: each worker keeps its last LOSS_KEEP whole battles lost to the frozen AI
LOSS_KEEP = 60
# --royalefish: RoyaleFish's handicap (the share of its plays it waits out) goes up RF_HC_STEP
# while it wins under RF_WIN_LOW of its last RF_SEEN battles against RoyaleFish (whole battles when
# "royalefish" is in the opponent mix, else the ones replayed from its records), down again over
# RF_WIN_HIGH, at most once every RF_STEP_EVERY updates, from RF_HC_START, within 0..RF_HC_MAX
# (first values, not measured: so these battles stay ones it can win; 2026-12-06 moving the hand-over
# earlier instead couldn't: it wins ~6% against RoyaleFish from the start of a battle too)
RF_WIN_LOW, RF_WIN_HIGH, RF_SEEN, RF_STEP_EVERY = 0.35, 0.65, 100, 10   # (35-65%: around 50%, where a
                                                                        # battle's result says the most)
RF_HC_START, RF_HC_STEP, RF_HC_MAX = 0.3, 0.05, 0.9
# --loss-start-share: the hand-over in its replayed losses moves LOSS_BACK_STEP ticks earlier while
# it wins under RF_WIN_LOW of its last RF_SEEN of them, later again over RF_WIN_HIGH (the same pace
# as the handicap), from --loss-start-back, within LOSS_BACK_MIN..MAX; losses to the frozen copy and
# to RoyaleFish each have their own (user 2026-12-07: RoyaleFish's moved with the frozen copy's results)
# (2026-12-07: ~15% came back from 10-20 s before; it wins ~60% of whole battles against it, so
# earlier finds where the loss was still open)
LOSS_BACK_STEP, LOSS_BACK_MIN, LOSS_BACK_MAX = 100, 0, 3000


def loss_start_window(rec: dict, back) -> tuple[int, int]:
    """Where a battle begun from one of its losses (--loss-start-share) hands over to the players:
    [lo, hi) ticks, `back` = (min, max) ticks before its first tower fell (rec["fell"]); a loss with
    no tower down (decided on tower HP) anywhere from 10 s in to 80% of its length, as --real-starts.
    Never before REAL_START_FROM."""
    if rec.get("fell"):
        lo = max(REAL_START_FROM, rec["fell"] - back[1])
        return lo, max(lo + 1, rec["fell"] - back[0])
    return REAL_START_FROM, max(REAL_START_FROM + 1, int(rec["ticks"] * REAL_START_TO))


def step_loss_back(lb: list, seen, it: int) -> int:
    """--loss-start-share: where replayed losses hand over after update `it` (lb = [ticks before the
    first tower fell, window width, the update it last moved]; seen = their recent scores): earlier
    by LOSS_BACK_STEP while they're won under RF_WIN_LOW of the last RF_SEEN, later over RF_WIN_HIGH,
    at most once every RF_STEP_EVERY updates (the count starts again after a step)."""
    step = 0
    if len(seen) >= RF_SEEN and it - lb[2] >= RF_STEP_EVERY:
        won = sum(seen) / len(seen)
        if won < RF_WIN_LOW and lb[0] < LOSS_BACK_MAX:
            step = LOSS_BACK_STEP
        elif won > RF_WIN_HIGH and lb[0] > LOSS_BACK_MIN:
            step = -LOSS_BACK_STEP
    if step:
        lb[2] = it
        seen.clear()
    return min(LOSS_BACK_MAX, max(LOSS_BACK_MIN, lb[0] + step))


# --aux-damage: each decision's target is how much of its own towers' health (the share of all three,
# as the observation's tower_fraction) it lost in the next DMG_AHEAD_MS of battle, or until the battle
# ended if sooner (user 2026-12-07: so it connects an overcommit to the counter-push that follows);
# a decision whose window runs past its batch's end has none (NaN)
DMG_AHEAD_MS = 30000


def settle_dmg(wait: list, out: list, now_ms: int, frac_now: float, final: bool = False) -> None:
    """--aux-damage: the decisions in `wait` [(index in out, battle ms, own tower share then)] whose
    DMG_AHEAD_MS are up at `now_ms` (all of them when `final`: the battle is over) get out[index] =
    the share lost since; the rest stay waiting."""
    keep = []
    for i, t0, f0 in wait:
        if final or now_ms - t0 >= DMG_AHEAD_MS:
            out[i] = max(0.0, f0 - frac_now)
        else:
            keep.append((i, t0, f0))
    wait[:] = keep


def aux_damage_loss(pred, tgt):
    """--aux-damage: the damage-taken prediction's squared error over the decisions that have a
    target (tgt not NaN) -> (mean loss, the mask of those)."""
    ok = ~torch.isnan(tgt)
    if not bool(ok.any()):
        return pred.new_zeros(()), ok
    return (pred[ok].float() - tgt[ok]).pow(2).mean(), ok


# --aux-next: each decision's answer is the card the opponent plays next if that comes within
# NEXT_AHEAD_MS of battle (its vocabulary id), 0 if it plays nothing in that time, -1 where it can't be
# told (the battle ended first, or the segment did: the waiting ones are left out)
NEXT_AHEAD_MS = 10000           # (run5: 5000 to update 640 and again from 724, 10000 between and since; user 2026-12-28)


def settle_next(wait: list, out: list, played_op: list, now_tick: int, card_id, final: bool = False) -> None:
    """--aux-next: the decisions in `wait` [(index in out, battle tick, the opponent's plays then)] get
    out[index] = card_id(the card of the opponent's first play after it) once that play is in
    `played_op` (the battle's [(tick, card, cost)]; 0 if it came later than NEXT_AHEAD_MS), or 0 once
    NEXT_AHEAD_MS has gone by with none; on the battle's end (`final`) the rest drop out at -1."""
    from rl.env import TICK_MS
    ahead = NEXT_AHEAD_MS // TICK_MS
    keep = []
    for i, t0, n0 in wait:
        if len(played_op) > n0:
            tk, card, _ = played_op[n0]
            out[i] = card_id(card) if tk - t0 <= ahead else 0
        elif now_tick - t0 >= ahead:
            out[i] = 0
        elif not final:
            keep.append((i, t0, n0))
    wait[:] = keep


# --aux-where / --aux-when (2026-12-13, beside --aux-next's card): where the opponent's next play goes and
# how soon - a card play or a champion's ability press, whichever comes first (presses since 2026-12-14,
# user: the press's area is where its champion stands). WHERE: its lane in the deciding player's own view (left, right) times how deep: the
# opponent's back (from its princess towers back), its front up to the river, or across it onto the
# deciding player's side - 6 areas. WHEN: the time from the decision to that play being sent, in the
# bins WHEN_EDGES_MS make - under 1 s, 1-2, 2-5, 5-10, 10 s or more. Both -1 where it can't be told; a
# play 10 s or more away has no area (too far ahead to guess).
WHEN_EDGES_MS = (1000, 2000, 5000, 10000)
WHERE_N, WHEN_N = 6, len(WHEN_EDGES_MS) + 1
WHERE_BACK_Y, RIVER_Y = 24000, 16000            # (in the deciding player's view: its own back row is y 0)


def where_class(vx: float, vy: float) -> int:
    """An arena point in the deciding player's own view -> its WHERE area (3 * lane + depth)."""
    from rl.engine import ARENA_W
    depth = 0 if vy >= WHERE_BACK_Y else 1 if vy >= RIVER_Y else 2
    return 3 * int(vx >= ARENA_W / 2) + depth


def settle_where_when(wait: list, where: list, when: list, played_op: list, sent_op: list, now_tick: int,
                      view, final: bool = False, presses: list = ()) -> None:
    """--aux-where / --aux-when: the decisions in `wait` [(index, battle tick, the opponent's plays then)]
    get where[index] / when[index] once the opponent's first play after it is in `played_op` (the
    battle's [(tick, card, cost)]): its time from the place it was sent (`sent_op`, the battle's
    [(tick, card, x, y, mirror)]: the latest sending of that card up to 60 ticks before it left the
    hand; when none is kept, the time it left the hand and no area), and its area by `view(x, y)`;
    or when = the last bin once 10 s have gone by with none. On the battle's end (`final`) the
    rest drop out at -1. An ability press counts as a play too: `presses` the battle's [(tick, unit,
    cost, x, y)], a wait entry's 4th number how many it had then; the press answers when it came
    before the card play (or no card play is known yet and none was sent between the decision and
    it), its area where its unit stood."""
    import bisect
    from rl.env import TICK_MS
    horizon = WHEN_EDGES_MS[-1] // TICK_MS
    keep = []
    for e_ in wait:
        i, t0, n0 = e_[:3]
        ev = None                               # (the next play: its tick and where, or None for no area)
        if len(played_op) > n0:
            tk, card, _ = played_op[n0]
            sent = [e for e in sent_op if e[0] <= tk and tk - e[0] <= 60 and (e[1] == card or e[4])]
            ev = (sent[-1][0], sent[-1][2:4]) if sent else (tk, None)
        if len(e_) > 3 and len(presses) > e_[3]:
            pr = presses[e_[3]]
            at = (pr[3], pr[4]) if len(pr) >= 5 else None
            if ev is not None:
                if pr[0] < ev[0]:
                    ev = (pr[0], at)
            elif not any(t0 <= e[0] <= pr[0] for e in sent_op):     # (no card on its way before it)
                ev = (pr[0], at)
        if ev is not None:
            ms = max(0, ev[0] - t0) * TICK_MS
            when[i] = bisect.bisect_right(WHEN_EDGES_MS, ms)
            where[i] = view(*ev[1]) if ev[1] is not None and ms < WHEN_EDGES_MS[-1] else -1
        elif now_tick - t0 >= horizon:
            when[i] = WHEN_N - 1
        elif not final:
            keep.append(e_)
    wait[:] = keep


def agree_loss(la, ma, lb, mb, corner):
    """--agree: how far a decision's two views disagree. la/ma: the moves' scores and legal moves in the
    decision's own view; lb/mb: in its left-right mirrored view (rl.mirror); corner: rl.mirror.slot_corner.
    Each view's chances are pulled toward the mean of the two views' chances (held fixed), on the moves
    both views have: a card the two views agree to play keeps its total chance, only its lane evens out
    (averaging the scores instead halved the cards played: run3 2026-12-13). -> [B] KL to the mean, summed
    over both views; 0 for a decision whose views already agree."""
    from rl.model import mirror_index
    idx, ok = mirror_index(corner)
    neg = torch.tensor(float("-inf"), device=la.device)
    lpa = torch.log_softmax(torch.where(ma, la.float(), neg), -1)
    lpb = torch.log_softmax(torch.where(mb, lb.float(), neg), -1).gather(1, idx)
    both = ok & ma & mb.gather(1, idx)
    lpa, lpb = torch.where(both, lpa, torch.zeros_like(lpa)), torch.where(both, lpb, torch.zeros_like(lpb))
    with torch.no_grad():
        t = torch.where(both, 0.5 * (lpa.exp() + lpb.exp()), torch.zeros_like(lpa))
        lt = torch.where(t > 0, t.clamp(min=1e-30).log(), torch.zeros_like(t))
    return (t * (2 * lt - lpa - lpb)).sum(-1)


def aux_next_loss(logits, tgt):
    """--aux-next: the next-play guess's cross-entropy over the decisions that have an answer
    (tgt >= 0) -> (mean loss, the mask of those)."""
    import torch.nn.functional as Fn
    ok = tgt >= 0
    if not bool(ok.any()):
        return logits.new_zeros(()), ok
    return Fn.cross_entropy(logits[ok].float(), tgt[ok].long()), ok


def _new_episode(s, league, mix):
    s.pop("saves", None)
    s.pop("waits", None)
    s.pop("big", None)
    s.pop("fell", None)
    s.pop("their", None)
    s.pop("broke", None)
    # (--teach-tile-fall: its recent card plays, and how many towers it had lost, to tell a fall)
    s["recent"], s["lost_n"] = collections.deque(maxlen=12), 0
    s["side"] = _W["rng"].randrange(2)
    seed = _W["rng"].randrange(2 ** 31)
    # (the opponent first: which kind of battle may start part way, and in a "families" stage one
    # from before the families - a frozen AI or a snapshot older than stage 7 - is given one of
    # the 20 decks it knows)
    opp = _pick_opponent(league, mix)
    old = opp[0] == "frozen" and not knows_families(opp[1])
    if opp[0] == "snapshot" and _W.get("since") is not None:
        # (older than the stage, and than the families: a stage 7 snapshot in stage 8 plays every list)
        m = re.search(r"snap_0*(\d+)", str(opp[1]))
        old = bool(m) and int(m.group(1)) - 1 < _W["since"] and not knows_families(opp[1])
    decks = _W["stage"].sample(_W["rng"], s["side"], frozen=old)
    real, loss, start = _W.get("real"), _W.get("loss"), None
    s["loss_start"] = False
    s["rf_side"] = s["rf_rec"] = None          # (a RoyaleFish record's: its side, and how it did there)
    s["rf_play"] = False                       # (--real-start-rf: RoyaleFish plays on in this one)
    if real:
        # --real-starts: a share of its battles against itself begin part way through a recorded
        # battle with the same two decks (the record's opening is played again, then both sides are
        # the AI)
        recs = real[0].get((decks[0].label, decks[1].label)) if decks else None
        if opp[0] == "self" and recs and _W["rng"].random() < real[1]:
            rec = _W["rng"].choice(recs)
            lo, hi = REAL_START_FROM, max(REAL_START_FROM + 1, int(rec["ticks"] * REAL_START_TO))
            seed, decks = rec["seed"], rec["decks"]
            s["rf_side"], s["rf_rec"] = rec.get("rf_side"), rec.get("rf_result")
            if "rf" in _W and s["rf_side"] is not None:
                # --real-start-rf: it takes the side the AI played, RoyaleFish plays on with its
                # own, from shortly before the AI's first tower fell (loss_start_window)
                s["side"], s["rf_play"] = 1 - s["rf_side"], True
                fell = (rec.get("fell") or [None, None])[s["side"]]
                lo, hi = loss_start_window({"fell": fell, "ticks": rec["ticks"]}, _W["rf"]["back"])
            start = {"plays": rec["plays"], "until": _W["rng"].randrange(lo, hi)}
    if loss and opp[0] == "frozen" and _W["rng"].random() < loss["share"]:
        # --loss-start-share: a share of its battles against the frozen AI begin again from one of
        # its recent losses to it, shortly before its first tower fell (loss_start_window): the same
        # seed, decks and sides, both sides' plays replayed to there, then it tries again
        recs = [r for r in loss["pool"] if r["opp"] == opp[1]]
        if recs:
            rec = _W["rng"].choice(recs)
            seed, decks, s["side"] = rec["seed"], rec["decks"], rec["side"]
            start = {"plays": rec["plays"], "until": _W["rng"].randrange(*loss_start_window(rec, loss["back"]))}
            s["loss_start"] = True
    if loss and opp[0] == "royalefish" and loss["rf_pool"] and _W["rng"].random() < loss["share"]:
        # the same for its whole battles lost to RoyaleFish (user 2026-12-07): replayed to shortly
        # before its first tower fell, then RoyaleFish plays on with its side (held back as now)
        rec = _W["rng"].choice(loss["rf_pool"])
        seed, decks, s["side"] = rec["seed"], rec["decks"], rec["side"]
        back = loss.get("rf_back", loss["back"])
        start = {"plays": rec["plays"], "until": _W["rng"].randrange(*loss_start_window(rec, back))}
        s["loss_start"] = s["rf_play"] = True
    elif opp[0] == "royalefish":
        # a whole battle against RoyaleFish ("royalefish" in the opponent mix): it plays any of the
        # deck families' lists (rl.royalefish.rf_plays); another deck drawn for it is swapped for one of those
        from rl.royalefish import rf_plays
        known = [d for d in _W["stage"].decks if rf_plays(d.label)]
        if decks is None or not known:
            opp = ("self", None)                # (no deck here that it plays: against itself instead)
        else:
            if not rf_plays(decks[1 - s["side"]].label):
                decks = tuple(decks[t] if t == s["side"] else _W["rng"].choice(known) for t in (0, 1))
            s["rf_play"] = True
    elif opp[0] in OTHERS:
        two = _W["others"].decks(opp[0], _W["stage"], _W["rng"], s["side"], decks)
        opp, decks = (opp, two) if two is not None else (("self", None), decks)     # (no deck it plays: against itself instead)
    s["obs"], s["info"] = s["env"].reset(seed=seed, decks=decks, start=start)
    if start and s["env"].battle.over:         # (the record ended before the take-over: a whole battle instead)
        seed = _W["rng"].randrange(2 ** 31)
        s["obs"], s["info"] = s["env"].reset(seed=seed, decks=decks)
        s["loss_start"], s["rf_play"] = False, opp[0] == "royalefish"
        s["rf_side"] = s["rf_rec"] = None
    s["ep_seed"], s["ep_decks"] = seed, decks   # (to start from this battle again: --loss-start-share)
    s["opp_kind"], s["opp"] = opp
    if s["rf_play"]:
        if "rf_agent" not in s:                 # (one RoyaleFish player per battle slot, all on the worker's pipe)
            from rl.royalefish import Inputs, RoyaleFishAgent
            rf = _W["rf"]
            s["rf_agent"] = RoyaleFishAgent(rf["conn"], Inputs(rf["tables"], rf["stun"]),
                                            random.Random(_W["rng"].randrange(2 ** 31)))
        s["rf_agent"].reset(s["env"].history, _W["rf"].get("handicap", 0.0))
        s["opp_kind"], s["opp"] = "royalefish", s["rf_agent"]
    elif opp[0] in OTHERS:
        s["opp"] = _W["others"].player(s, opp[0], _W["rng"], s["env"].history)
    s["ep_ret"] = 0.0
    if "writer" in s:
        env = s["env"]
        # (against itself with --both-sides both learn: "policy" on both)
        both = _W.get("both") and s["opp_kind"] == "self"
        names = ["policy" if t == s["side"] or both else s["opp_kind"] for t in (0, 1)]
        # its place in the run: battles finished before its batch began (28 play at once, so it
        # is about the next one), and the update it started in
        s["writer"].start(env, {"names": names, "decks": [getattr(env.decks[t], "name", "") or env.decks[t].label
                                                           or env.decks[t].source for t in (0, 1)],
                                "version": _W["version"], "battle_no": _W.get("battles", 0) + 1,
                                "update": _W["version"]})


# where a worker's time goes (logged as worker_time: each part's share of all workers' time):
#   moves   waiting for the move server's answer          send   handing it the request
#   engine  the battle program running                    parse  reading its answer into the battle here
#   obs     building what each player sees                rules  the rest of a step (applying moves, wake rules, measures)
#   mask    working out the legal moves                   bot    the bot choosing its moves
#   new     starting the next battle                      ship   sending the finished batch to the trainer
#   idle    waiting for the next batch to be asked for    other  whatever is left
WORKER_PARTS = ("moves", "engine", "parse", "obs", "rules", "mask", "bot", "send", "new", "ship", "idle", "other")
_OBS_T = {"obs": 0.0}                      # this process's seconds in TwoPlayerEnv._obs (see _worker_init)


def time_shares(times: list) -> dict:
    """{part: its share of the workers' time} from each worker's seconds by part (_rollout's fourth
    result; None from a worker that sent none)."""
    tot = {k: sum(float((t or {}).get(k, 0.0)) for t in times) for k in WORKER_PARTS}
    s = sum(tot.values())
    return {k: round(v / s, 4) for k, v in tot.items()} if s > 0 else {}


def _policy(key, obs_list, mask_list):
    """Moves from the main process's network `key` ("play" = the policy collecting this batch,
    else a league snapshot's path): -> (actions, log-probabilities, values)."""
    return _W["client"].policy(key, obs_list, mask_list)


def _new_record() -> dict:
    """An empty recording of one player's decisions (_record)."""
    return {"buf": {k: [] for k in _W.get("keep", OBS_KEYS)},
            "traj": {k: [] for k in ("act", "logp", "val", "rew", "done", "mask", "t_ms", "deck", "wall", "dmg", "dealt", "nxt",
                                     "nwhere", "nwhen")},
            "dmg_wait": [],                     # (--aux-damage: this segment's decisions waiting for their target)
            "dealt_wait": [],                   # (--aux-dealt: the same, for the opponent's towers)
            "nxt_wait": [],                     # (--aux-next: and for the opponent's next play)
            "ww_wait": []}                      # (--aux-where / --aux-when: and for where and when it comes)


def _record(s, rec, me, mine, mask, r, done, ninfo, pre):
    """One battle step of slot s into player me's recording rec. mine: its decision (move, log-probability, value), None when
    it had none (waiting out a wait, or a forced one); pre: the battle's tick, cards and ability presses of both sides as the
    decision saw them."""
    op, tr, b_ = 1 - me, rec["traj"], s["env"].battle
    if mine is not None:
        a, lp, v = mine
        for k in rec["buf"]:
            x = s["obs"][me][k]
            rec["buf"][k].append(x.astype(np.float16) if x.dtype == np.float32 else x)
        tr["act"].append(a); tr["logp"].append(lp); tr["val"].append(v)
        tr["t_ms"].append(s["info"][me]["t_ms"])        # battle time of this decision
        tr["wall"].append(s.get("asked_wall", 0.0))
        dk = s["env"].decks[me]
        tr["deck"].append(dk.label or dk.source)            # (its learning numbers per deck)
        tr["rew"].append(r[me] + rec.pop("carry", 0.0)); tr["done"].append(done)
        tr["mask"].append(np.packbits(mask[me]))
        tr["dmg"].append(float("nan"))
        rec["dmg_wait"].append((len(tr["dmg"]) - 1, s["info"][me]["t_ms"], float(s["obs"][me]["scalars"][11])))
        tr["dealt"].append(float("nan"))
        rec["dealt_wait"].append((len(tr["dealt"]) - 1, s["info"][me]["t_ms"], float(s["obs"][me]["scalars"][12])))
        tr["nxt"].append(-1)            # (recorded whether --aux-next is on or not: a few list steps)
        rec["nxt_wait"].append((len(tr["nxt"]) - 1, pre[0], pre[1][op]))
        tr["nwhere"].append(-1); tr["nwhen"].append(-1)     # (recorded either way, as nxt)
        rec["ww_wait"].append((len(tr["nwhen"]) - 1, pre[0], pre[1][op], pre[2][op]))
    elif tr["rew"] and not tr["done"][-1]:
        # while the learner waits, what comes in belongs to its last decision
        tr["rew"][-1] += r[me]
        tr["done"][-1] = done
    else:                               # (none yet in this battle: its first decision's)
        rec["carry"] = rec.get("carry", 0.0) + r[me]
    crashed = done and b_.crashed
    if crashed:
        for k in ("dmg_wait", "dealt_wait", "nxt_wait", "ww_wait"):
            rec[k] = []
    if rec["dmg_wait"]:                 # (--aux-damage: the waiting decisions whose 30 s are up)
        settle_dmg(rec["dmg_wait"], tr["dmg"], ninfo[me]["t_ms"], b_.tower_fraction(me) if b_.towers else 0.0, final=done)
    if rec["dealt_wait"]:               # (--aux-dealt: the same, the opponent's towers)
        settle_dmg(rec["dealt_wait"], tr["dealt"], ninfo[me]["t_ms"], b_.tower_fraction(op) if b_.towers else 0.0, final=done)
    if rec["nxt_wait"]:                 # (--aux-next: the waiting decisions whose answer is in)
        cid = s["env"].enc.vocab.card_id
        settle_next(rec["nxt_wait"], tr["nxt"], b_.played[op], b_.tick, lambda c: cid.get(c, -1), final=done)
    if rec["ww_wait"]:                  # (--aux-where / --aux-when: the same)
        enc_ = s["env"].enc
        settle_where_when(rec["ww_wait"], tr["nwhere"], tr["nwhen"], b_.played[op], b_.sent[op], b_.tick,
                          lambda x, y: where_class(enc_.view_x(me, x), enc_.view_y(me, y)), final=done,
                          presses=getattr(b_, "abilities", [[], []])[op])
    if done:
        rec.pop("carry", None)


def _rollout(args):
    version, league, mix, n_steps, battles, *more = args
    slots = _W["slots"]
    _W["version"], _W["battles"] = version, battles
    if len(more) > 1:                          # the big-card damage reward's weight now (it fades)
        for s in slots:
            s["env"].rcfg.big_damage = more[1]
    if more and more[0] and more[0] != _W["deck_spec"]:
        # the curriculum moved to a stage with other decks: battles from now on draw from them
        # (the ones already running finish with theirs)
        from rl.decks import DeckStage
        _W["stage"], _W["deck_spec"] = DeckStage.parse(more[0], _W["data"]), more[0]
    if len(more) > 2:
        # how often each deck is drawn for the learner's battles (deck_weights; None: all alike)
        w = more[2]
        _W["stage"].weights = [w.get(d.label, 0.0) for d in _W["stage"].decks] if w else None
    if len(more) > 3:
        # how often each pairing (learner's deck, opponent's) is drawn (pair_weights; None: by the
        # deck weights above)
        pw, by = more[3], {d.label: d for d in _W["stage"].decks}
        _W["stage"].pair_weights = ([(by[k.split(" vs ")[0]], by[k.split(" vs ")[1]], v) for k, v in pw.items()
                                     if k.split(" vs ")[0] in by and k.split(" vs ")[1] in by] if pw else None)
    if len(more) > 8:
        # (--list-focus: how often each list is drawn inside its family for the AI's deck; None: evenly)
        _W["stage"].list_weights = more[8]
    if len(more) > 10 and more[10]:
        # (--human-share: this share of the battles between decks people play)
        if "human" not in _W:
            from rl.decks import DeckStage
            _W["human"] = DeckStage.parse("human:train", _W["data"])
        _W["stage"].human = (_W["human"], float(more[10]))
    if len(more) > 11:
        _W["keep"] = more[11]                   # (the inputs its network learns from: the symmetrical one has no board picture)
    both, skip = (bool(x) for x in more[12]) if len(more) > 12 else (False, False)     # (--both-sides, --skip-forced)
    _W["both"] = both
    if len(more) > 9:
        _W["snap_weights"] = more[9]            # (--snapshot-focus: {snapshot path: share}; None: the league evenly)
    if len(more) > 6:
        _W["since"] = more[6]                   # (the first update of the stage now: which snapshots are from before it)
    if len(more) > 5 and more[5] is not None and "loss" in _W:
        # (--loss-start-share: where its replayed losses hand over now, moved to keep them open)
        _W["loss"]["back"] = tuple(more[5])
    if len(more) > 7 and more[7] is not None and "loss" in _W:
        _W["loss"]["rf_back"] = tuple(more[7])  # (the same for its replayed losses to RoyaleFish)
    if len(more) > 4 and more[4] is not None and "rf" in _W:
        # (--real-start-rf: RoyaleFish's handicap now, moved to keep its battles winnable)
        _W["rf"]["handicap"] = float(more[4])
    if not _W.get("started"):
        # workers start their backend processes one after another, not all at the same moment
        time.sleep((_W["wid"] - 1) * 0.5)
        _W["started"] = True
    for s in slots:
        if s["obs"] is None:
            _new_episode(s, league, mix)
        carry = [x.get("carry") for x in s.get("recs", ())]
        s["recs"] = [_new_record(), _new_record()]          # (its own decisions; --both-sides: the other side's)
        for rec, c in zip(s["recs"], carry):
            if c is not None:
                rec["carry"] = c
    finished, crashed = [], 0
    client = _W["client"]
    t_ask, t_all = [0.0], time.perf_counter()
    from rl import engine as _eng
    spent = lambda: (_eng.TIMES["engine"], _eng.TIMES["parse"], _OBS_T["obs"])      # noqa: E731
    base = spent()
    t_x = {"forced": 0, "mask": 0.0, "bot": 0.0, "moves": 0.0, "new": 0.0, "new_in": [0.0, 0.0, 0.0]}

    def ask(i):
        """Send the request for battle i's next moves (answered in order; see the loop below):
        the learner and a "self" opponent from the current policy, a league snapshot from its
        own network. A player waiting out a wait action has no decision."""
        s = slots[i]
        t_m = time.perf_counter()
        mask = s["env"].action_masks()
        t_x["mask"] += time.perf_counter() - t_m
        acting = [s["info"][t]["acting"] for t in (0, 1)]
        me, op = s["side"], 1 - s["side"]
        # which kind of opponent each side faces, for the win prediction only (see rl/env.py OBS_KEYS)
        s["obs"][me]["opp_kind"] = _ONE_HOT[s["opp_kind"]]
        s["obs"][op]["opp_kind"] = _ONE_HOT["self"] if s["opp_kind"] == "self" else _ONE_HOT[None]
        play = [t for t in (me, op) if acting[t] and (t == me or s["opp_kind"] == "self")]
        snap = [op] if s["opp_kind"] in ("snapshot", "frozen") and acting[op] else []
        forced = {}
        if skip:                        # (--skip-forced: the only move there is needs no network, and teaches nothing)
            for t in play + snap:
                a = client.forced("play" if t in play else s["opp"], mask[t])
                if a is not None:
                    forced[t] = a
            play, snap = [t for t in play if t not in forced], [t for t in snap if t not in forced]
            t_x["forced"] += len(forced)
        parts = [("play", [_as_kept(s["obs"][t]) for t in play], [mask[t] for t in play])]
        if snap:
            parts.append((s["opp"], [s["obs"][op]], [mask[op]]))
        if s["opp_kind"] in OTHERS and acting[op] and "their" not in s and not s.get("broke"):
            # (another AI starts thinking now, on a thread of its own, while the other battles go on; a move
            # left over from the last batch still stands: the battle hasn't moved since)
            s["thinker"].ask(s["opp"], s["obs"][op], mask[op], s["info"][op])
            s["their"] = s["env"].battle.tick
        t_s = time.perf_counter()
        if play or snap:
            client.send(parts, slot=i)
            asked_out.append(i)         # (the server answers in the order asked)
        else:
            asked_free.append(i)        # nothing to ask (only the bot moves, or nobody): it can step now
        t_ask[0] += time.perf_counter() - t_s
        s["asked"] = (mask, acting, play, snap, forced)
        s["asked_wall"] = time.time()   # (measured only: when it was asked, see beside_update)

    # Pipelined: every battle has its next step asked for at all times - a request out at the move
    # server (asked_out, answered in that order), or nothing to ask (asked_free). Each turn steps
    # one battle and asks again for it: the one whose answer has come already, else one with
    # nothing to ask, else it waits for the oldest request out. So while one battle waits for its
    # moves the others go on (until 2026-12-02 the battles were stepped strictly in turn: a step
    # that asked nothing still waited behind the other battle's answer, ~13 ms, and half of all
    # steps ask nothing).
    asked_out: list = []
    asked_free: list = []
    late: list = []             # (battles whose network's answer has come while the other AI there still thinks)
    thinking = lambda i: "their" in slots[i] and slots[i]["thinker"].busy      # noqa: E731

    def next_up():
        """With other people's AIs in the mix: the next battle whose moves are all there -> (battle, its answer, the rest).
        The same turn as without them, but one whose opponent still thinks is passed over."""
        from multiprocessing.connection import wait
        other = _W["others"]
        while True:
            j = next((j for j, (i, _) in enumerate(late) if not thinking(i)), None)
            if j is not None:
                i, (a, *more_) = late.pop(j)
                return i, a, more_
            j = next((j for j, i in enumerate(asked_free) if not thinking(i)), None)
            come = bool(asked_out) and client.conn.poll()
            if j is not None and not come:
                return asked_free.pop(j), ((), (), ()), []
            if come:
                i, (a, *more_) = asked_out.pop(0), client.recv()
                if not thinking(i):
                    return i, a, more_
                late.append((i, (a, *more_)))
                continue
            t_a = time.perf_counter()
            wait([other.wake] + ([client.conn] if asked_out else []))
            t_x["moves" if asked_out else "bot"] += time.perf_counter() - t_a
            other.drain()
    for i in range(len(slots)):
        ask(i)
    timing = os.environ.get("CRTIMING")         # (debug) where a worker's time goes
    t_wait = t_step = 0.0
    for _ in range(max(1, n_steps // len(slots))):
        for _ in slots:
            if "others" in _W:
                i, (pa, pl, pv), rest = next_up()
            elif asked_free and not (asked_out and client.conn.poll()):
                i, (pa, pl, pv), rest = asked_free.pop(0), ((), (), ()), []
            else:
                i = asked_out.pop(0)
                t_a = time.perf_counter()
                (pa, pl, pv), *rest = client.recv()
                t_wait += time.perf_counter() - t_a
            s = slots[i]
            mask, acting, play, snap, forced = s.pop("asked")
            me, op = s["side"], 1 - s["side"]
            moves = [WAIT, WAIT]
            for t, a in forced.items():
                moves[t] = a
            mine, got = None, {}
            for t, a, lp, v in zip(play, pa, pl, pv):
                moves[t] = a
                got[t] = (a, lp, v)
                if t == me:
                    mine = (a, lp, v)
                    if SAVE_BASE <= a < PLAY_BASE:
                        s["saves"] = s.get("saves", 0) + 1          # (how often it saves up: logged)
                        if a == SAVE_ABILITY:
                            s["ab_saves"] = s.get("ab_saves", 0) + 1  # (for an ability's elixir: logged apart too)
                    elif a < ABILITY:
                        s["waits"] = s.get("waits", 0) + 1          # (and how often it just waits: logged)
                    elif a in (ABILITY, ABILITY2):
                        s["presses"] = s.get("presses", 0) + 1      # (its champion's ability: logged)
                        up = s["env"].enc.ability_buttons(s["env"].battle, me)         # (and whose button it was)
                        s.setdefault("pressed", []).append(up[(a - ABILITY) if len(up) > 1 else 0].name if up else "?")
                    if mask[me][ABILITY]:
                        s["offered"] = s.get("offered", 0) + 1      # (and how often it could press it)
            if snap:
                moves[op] = rest[0][0][0]
            if mine is not None and "teach" in _W:
                # (--teach: a teacher with nothing to do gets this play's situation, a copy of the
                # battle as it stands; the battle goes on with the network's move as always)
                _W["teach"].offer(s["env"], me, s["obs"][me], mask[me], mine[0], _W["deck_spec"], version)
                if mine[0] >= PLAY_BASE and _W["teach"].want_fall is not None and "recent" in s:
                    s["recent"].append((s["env"].battle.tick, s["obs"][me], mask[me], mine[0]))
                    s.setdefault("ways", {})[s["env"].battle.tick] = list(s["env"].read_dir)
            if s["opp_kind"] in ("heuristic", "random", "royalefish") and acting[op]:
                t_o = time.perf_counter()
                moves[op] = s["opp"](s["obs"][op], mask[op], s["info"][op])
                t_x["bot"] += time.perf_counter() - t_o
            elif s["opp_kind"] in OTHERS and acting[op]:
                if s.get("broke"):                                  # (the bot plays this one on)
                    moves[op] = s["opp"](s["obs"][op], mask[op], s["info"][op])
                elif s.pop("their") != s["env"].battle.tick:
                    raise RuntimeError(f"{s['opp_kind']}'s move is for another moment of the battle")
                else:
                    moves[op] = _W["others"].answer(s, s["obs"][op], mask[op], s["info"][op], _W["rng"])
            t_c = time.perf_counter()
            b_ = s["env"].battle
            # (--aux-next: the battle as this decision saw it, and its ability presses: --aux-where / --aux-when)
            pre = (b_.tick, [len(x) for x in b_.played], [len(x) for x in getattr(b_, "abilities", [[], []])])
            nobs, r, done, ninfo = s["env"].step(tuple(moves))
            s["big"] = s.get("big", 0.0) + s["env"].last_big[me]       # (logged)
            if "loss" in _W and "fell" not in s and s["env"].battle.crowns()[op]:
                s["fell"] = s["env"].battle.tick          # (its first tower down: --loss-start-share)
            if "teach" in _W and _W["teach"].want_fall is not None and "recent" in s:
                # (--teach-tile-fall: one of its towers fell, or it lost: a teacher free for it gets one
                # of its card plays shortly before, with what rebuilds that moment by replay)
                b_, lost = s["env"].battle, s["env"].battle.crowns()[op]
                if lost > s["lost_n"] or (done and b_.over and b_.winner() == op):
                    s["lost_n"] = lost
                    env_ = s["env"]
                    if _W["teach"].want_fall.value > 0 and env_.play_log_whole and s.get("ep_seed") is not None:
                        from rl.teach import fall_pick
                        pick = fall_pick(s["recent"], b_.tick, _W["rng"])
                        if pick is not None:
                            _W["teach"].offer_fall(env_, me, pick, {"seed": s["ep_seed"], "decks": s["ep_decks"],
                                                                    "plays": [p for p in env_.play_log if p[0] < pick[0]],
                                                                    "until": pick[0], "read_dir": s.get("ways", {}).get(pick[0])},
                                                   _W["deck_spec"], version)
            t_step += time.perf_counter() - t_c
            if "writer" in s:
                s["writer"].frame(s["env"])
            for t, rec in zip((me, op), s["recs"]):
                # (its own decisions; with --both-sides, in a battle against itself, the other side's too, a recording of its own)
                if t == me or both and s["opp_kind"] == "self":
                    _record(s, rec, t, got.get(t), mask, r, done, ninfo, pre)
            s["ep_ret"] += r[me]
            if done:
                b = s["env"].battle
                if b.crashed:
                    # the backend died mid-battle: no result, nothing counted. If it keeps
                    # happening the backend itself is broken: stop instead of spinning.
                    _W["crashes"] = _W.get("crashes", 0) + 1
                    crashed += 1
                    if _W["crashes"] > 5:
                        raise RuntimeError("the battle backend died in 6 battles in a row")
                else:
                    _W["crashes"] = 0
                    w = b.winner()
                    finished.append({"ret": s["ep_ret"], "won": w == me, "draw": w in (None, -1),
                                     "opp": s["opp_kind"], "ticks": b.tick, "plays": len(b.played[me]),
                                     # (a past snapshot: which one, for --snapshot-focus)
                                     "snap": os.path.basename(str(s["opp"])) if s["opp_kind"] == "snapshot" else None,
                                     # (a battle begun part way through a recorded one: the tick it took over at)
                                     "start_tick": getattr(s["env"], "started_at", 0),
                                     "saves": s.pop("saves", 0), "waits": s.pop("waits", 0), "big": s.pop("big", 0.0),
                                     "presses": s.pop("presses", 0), "offered": s.pop("offered", 0),
                                     "ab_saves": s.pop("ab_saves", 0),
                                     # (each champion and hero of its deck: how often it pressed that one's button)
                                     "abil": ability_counts(s["env"].decks[me].cards, getattr(b, "hero_slot", ((), ()))[me],
                                                            s.pop("pressed", [])),
                                     # (the champion in its list, if any: the presses by champion and family)
                                     "champ": _champion_in(s["env"].decks[me].cards),
                                     "big_plays": sum(1 for _, _, c in b.played[me] if (c or 0) >= 5),
                                     "deck": s["env"].decks[me].label or s["env"].decks[me].source,
                                     "opp_deck": s["env"].decks[1 - me].label or s["env"].decks[1 - me].source,
                                     # (a "families" stage: the list it played inside its deck's family)
                                     "list": getattr(s["env"].decks[me], "name", ""),
                                     # how often it played each card of its deck (0 for one it never did)
                                     "cards": _card_counts(s["env"].decks[me].cards, b.played[me]),
                                     # its save-ups for big cards: how they ended, what came next
                                     "big_saves": s["env"].save_summary(me),
                                     # its spells (what they reached) and the opponent's X-Bows (how long they stood)
                                     "spells": s["env"].spell_summary(me), "enemy_xbows": s["env"].xbow_summary(me),
                                     # its X-Bows / Mortars: {name: [played, one of its own standing then,
                                     # one within 3 tiles, enemy tower HP its units took (share)]}
                                     "siege": s["env"].siege_summary(me),
                                     # enemy towers low enough for a spell it held to end: [chances, sent it, fell otherwise]
                                     "finish": s["env"].finish_summary(me),
                                     # how it ended (King Tower / crown lead at 3:00 / overtime / tiebreak),
                                     # the crowns, and the elixir each side let run over at a full bar
                                     "end": s["env"].end_summary(me),
                                     # its defensive buildings: plays, and those with an enemy on its half
                                     "buildings": s["env"].building_summary(me),
                                     # its troop and building plays by lane: [left, right, view left, view right]
                                     "lanes": s["env"].lane_summary(me),
                                     "lane_def": s["env"].lane_defense(me),
                                     # its P.E.K.K.As: plays, with an enemy troop on its half, placed on one
                                     "roles": s["env"].role_summary(me),
                                     "loss_start": s.get("loss_start", False),
                                     # (its opponent, another AI, met something it can't handle: the bot played on)
                                     "broke": s.get("broke", False),
                                     # (begun from a RoyaleFish record: how its side did now, a draw
                                     # half, and in the record)
                                     "rf_now": (None if s.get("rf_side") is None else
                                                0.5 if w in (None, -1) else float(w == s["rf_side"])),
                                     "rf_rec": s.get("rf_rec"),
                                     "refused": len(b.refused)})
                    env_ = s["env"]
                    if ("loss" in _W and s["opp_kind"] in ("frozen", "royalefish") and w not in (None, -1, me)
                            and not getattr(env_, "started_at", 0) and env_.play_log_whole and s.get("ep_seed") is not None):
                        # (--loss-start-share: a whole battle lost to the frozen AI or to RoyaleFish,
                        # kept to begin from again; each kind its own last LOSS_KEEP, so the older
                        # ones drop out as new losses come in)
                        rf_ = s["opp_kind"] == "royalefish"
                        _W["loss"]["rf_pool" if rf_ else "pool"].append(
                            {"seed": s["ep_seed"], "decks": s["ep_decks"], "side": me, "opp": "royalefish" if rf_ else s["opp"],
                             "plays": list(env_.play_log), "ticks": b.tick, "fell": s.get("fell")})
                if "writer" in s:
                    s["writer"].end_battle(s["env"])
                t_n, in0 = time.perf_counter(), spent()
                _new_episode(s, league, mix)
                t_x["new"] += time.perf_counter() - t_n
                for j, x in enumerate(spent()):          # (its battle-program and observation time: counted as "new")
                    t_x["new_in"][j] += x - in0[j]
            else:
                s["obs"], s["info"] = nobs, ninfo
            ask(i)
    t_a = time.perf_counter()
    for _ in asked_out:                 # the requests still out: not played this batch
        client.recv()
    for s in slots:
        s.pop("asked", None)
    t_wait += time.perf_counter() - t_a
    if timing:
        print(f"worker {_W['wid']}: waiting for moves {t_wait:.1f} s, battles {t_step:.1f} s, sending "
              f"{t_ask[0]:.1f} s, all {time.perf_counter() - t_all:.1f} s", file=sys.stderr, flush=True)
    t_a = time.perf_counter()
    # each recording's win estimate where it is cut off (none needed when its last battle is over)
    ends = [(j_, i_, s["side"] ^ i_, rec) for j_, s in enumerate(slots) for i_, rec in enumerate(s["recs"]) if rec["traj"]["act"]]
    open_ = [(j_, t) for j_, _, t, rec in ends if not rec["traj"]["done"][-1]]
    masks_ = {j_: slots[j_]["env"].action_masks() for j_, _ in open_}
    last_v = dict(zip(open_, _policy("play", [slots[j_]["obs"][t] for j_, t in open_], [masks_[j_][t] for j_, t in open_])[2]))
    t_wait += time.perf_counter() - t_a
    segs = []
    for j_, i_, t, rec in ends:          # (a player that waited through the whole segment has none)
        tr, buf = rec["traj"], rec["buf"]
        segs.append({"obs": {k: np.stack(buf.pop(k)) for k in list(buf)}, "act": np.array(tr["act"]),
                     "logp": np.array(tr["logp"]), "val": np.array(tr["val"], np.float32),
                     "rew": np.array(tr["rew"], np.float32), "done": np.array(tr["done"]),
                     "mask": np.stack(tr["mask"]), "last_val": float(last_v.get((j_, t), 0.0)),
                     "t_ms": np.array(tr["t_ms"], np.int64), "t_end": int(slots[j_]["info"][t]["t_ms"]),
                     "deck": tr["deck"], "wall": np.array(tr["wall"], np.float64),
                     "dmg": np.array(tr["dmg"], np.float32), "dealt": np.array(tr["dealt"], np.float32),
                     "nxt": np.array(tr["nxt"], np.int16),
                     "nwhere": np.array(tr["nwhere"], np.int8), "nwhen": np.array(tr["nwhen"], np.int8),
                     # (which worker slot played it: measuring only, --dump-rows follows a battle by it; the other side's + 500)
                     "sid": int(_W.get("wid") or 0) * 1000 + 500 * i_ + j_})
    # where this worker's time went (WORKER_PARTS; seconds): the steps' battle-program, reading and
    # observation time, less what starting new battles took of them
    eng, par, ob = (x - b - n for x, b, n in zip(spent(), base, t_x["new_in"]))
    times = {"moves": t_wait, "engine": eng, "parse": par, "obs": ob, "rules": max(0.0, t_step - eng - par - ob),
             "mask": t_x["mask"], "bot": t_x["bot"], "send": t_ask[0], "new": t_x["new"]}
    times["moves"] += t_x["moves"]
    times["other"] = max(0.0, time.perf_counter() - t_all - sum(times.values()))
    times["ship"], times["idle"] = _W.pop("ship", 0.0), _W.pop("idle", 0.0)      # (since its last batch)
    times["forced"] = t_x["forced"]     # (--skip-forced: moments with one possible move, how many)
    if "teach" in _W:                   # (--teach: situations handed over, failed, seconds; in "other" above)
        tl = _W["teach"]
        times["teach"] = (tl.sent, tl.failed, tl.seconds)
        tl.sent = tl.failed = 0
        tl.seconds = 0.0
    return segs, finished, crashed, times


def _worker_main(conn, wid, initargs, infer_conn, rf_conn=None):
    """A worker process: set up its battles, then play one batch per task received (asking for
    moves over infer_conn, RoyaleFish's over rf_conn)."""
    try:
        _worker_init(wid, *initargs, infer_conn=infer_conn, rf_conn=rf_conn)
        t_sent = None
        while True:
            task = conn.recv()
            if task is None:
                break
            if t_sent is not None:                      # (logged: the wait for this batch to be asked for)
                _W["idle"] = time.perf_counter() - t_sent
            try:
                out = _rollout(task)
                t_s = time.perf_counter()
                conn.send(("ok", out))
                t_sent = time.perf_counter()
                _W["ship"] = t_sent - t_s               # (logged: sending the batch to the trainer)
            except Exception as e:                      # noqa: BLE001 (reported, the worker is replaced)
                conn.send(("err", f"{type(e).__name__}: {e}"))
                break
    except (EOFError, OSError, KeyboardInterrupt):      # the trainer is gone
        pass
    finally:
        for s in _W.get("slots", []):
            try:
                s["env"].close()
            except Exception:                           # noqa: BLE001
                pass
        if "client" in _W:
            _W["client"].close()


class Workers:
    """The worker processes, each on its own pipe (no shared pool: a pool waits forever for a
    worker that died mid-batch, and can deadlock cleaning up after one). A worker that dies,
    reports an error or stays silent for `timeout` seconds is replaced by a fresh one, which
    plays that worker's part of the batch again."""

    MAX_RESTARTS = 6            # per batch, then the run stops (it can be resumed)

    def __init__(self, n, initargs, timeout, problem, rf=False):
        self.ctx = mp.get_context("spawn")
        self.initargs, self.timeout, self.problem, self.rf = initargs, timeout, problem, rf
        self.w = [self._start(i + 1) for i in range(n)]

    def _start(self, wid):
        parent, child = self.ctx.Pipe()
        iparent, ichild = self.ctx.Pipe()               # its move requests (rl/infer.py)
        # (--real-start-rf: RoyaleFish's move requests, rl/royalefish.py RFServer)
        rparent, rchild = self.ctx.Pipe() if self.rf else (None, None)
        p = self.ctx.Process(target=_worker_main, args=(child, wid, self.initargs, ichild, rchild), daemon=True)
        p.start()
        for c in (child, ichild, rchild):
            if c is not None:
                c.close()
        return {"wid": wid, "proc": p, "conn": parent, "iconn": iparent, "rconn": rparent, "task": None,
                "since": time.time()}

    def infer_connections(self):
        """The workers' move-request pipes, for the policy server (re-read every round)."""
        return [w["iconn"] for w in self.w]

    def rf_connections(self):
        """The workers' RoyaleFish request pipes (--real-start-rf), for its server."""
        return [w["rconn"] for w in self.w if w["rconn"] is not None]

    def _send(self, k, task):
        w = self.w[k]
        w["task"], w["since"] = task, time.time()
        try:
            w["conn"].send(task)
        except (OSError, ValueError):
            pass                                        # found dead in gather()

    def _replace(self, k, why):
        w = self.w[k]
        self.problem(f"worker {w['wid']}: {why}; restarted")
        try:
            w["proc"].kill()
            w["conn"].close()
            w["iconn"].close()
            if w["rconn"] is not None:
                w["rconn"].close()
        except Exception:                               # noqa: BLE001
            pass
        self.w[k] = self._start(w["wid"])
        self._send(k, w["task"])

    def submit(self, task):
        for k in range(len(self.w)):
            self._send(k, task)

    def gather(self):
        """The results of the submitted task, one per worker, in worker order."""
        from multiprocessing.connection import wait
        results, restarts = {}, 0
        seen = time.time()
        while len(results) < len(self.w):
            # time this loop didn't see pass (each round takes ~1 s) is the computer asleep or
            # frozen, not the workers being slow: don't count it against them
            gap = time.time() - seen
            if gap > 30:
                for w in self.w:
                    w["since"] += gap
            seen = time.time()
            waiting = {w["conn"]: k for k, w in enumerate(self.w) if k not in results}
            failed = {}
            for c in wait(list(waiting), timeout=1.0):
                k = waiting[c]
                try:
                    kind, payload = c.recv()
                except (EOFError, OSError):
                    kind, payload = "err", "its process ended"
                if kind == "ok":
                    results[k] = payload
                else:
                    failed[k] = payload
            now = time.time()
            for c, k in waiting.items():
                if k in results or k in failed:
                    continue
                if not self.w[k]["proc"].is_alive():
                    failed[k] = "its process ended"
                elif now - self.w[k]["since"] > self.timeout:
                    failed[k] = f"no batch for {int(self.timeout)} s"
            for k, why in failed.items():
                restarts += 1
                if restarts > self.MAX_RESTARTS:
                    self.problem(f"worker {self.w[k]['wid']}: {why}; too many restarts in one batch, stopping")
                    raise SystemExit("stopped: the workers keep failing (see the problems above). "
                                     "The run can be resumed with the same command.")
                self._replace(k, why)
        return [results[k] for k in range(len(self.w))]

    def close(self):
        for w in self.w:
            try:
                w["conn"].send(None)
            except Exception:                           # noqa: BLE001
                pass
        deadline = time.time() + 5
        for w in self.w:
            w["proc"].join(max(0.0, deadline - time.time()))
            if w["proc"].is_alive():
                w["proc"].kill()


# ----------------------------------------------------------------------------- PPO
def gae(rew, val, done, last_val, t_ms, t_end, gamma, lam):
    """GAE over decisions that are unevenly spaced in time: gamma and lam are per second of
    battle time, so a decision 2 s before the next is discounted as much as eight 0.25 s ones."""
    adv = np.zeros_like(rew)
    nxt, run = last_val, 0.0
    t_next = t_end
    for t in range(len(rew) - 1, -1, -1):
        nonterm = 0.0 if done[t] else 1.0
        dt = max(0, t_next - t_ms[t]) / 1000
        g, l = gamma ** dt, lam ** dt
        delta = rew[t] + g * nxt * nonterm - val[t]
        run = delta + g * l * nonterm * run
        adv[t] = run
        nxt, t_next = val[t], t_ms[t]
    return adv, adv + val


def save_batch(run_dir, segs, it: int, net, side=None):
    """(measuring only, nothing in training reads it) Asked by a file <run>/save_batch.txt with a number of decisions in it:
    this update's first whole pieces of battles up to that many, with the network and the side predictions as they are before
    it learns from them, go to <run>/batch_<update>.pt, and the asking file is taken away. -> the file, or None."""
    ask = Path(run_dir) / "save_batch.txt"
    if not ask.exists():
        return None
    want = ask.read_text(encoding="utf-8").strip()
    ask.unlink()                                    # (first: a save that fails isn't tried again every update)
    some, n = [], 0
    for s in segs:
        if n >= int(want):
            break
        some.append(s)
        n += len(s["act"])
    out = Path(run_dir) / f"batch_{int(it):06d}.pt"
    torch.save({"it": int(it), "segs": some, "net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "side": side.saved() if side is not None else None}, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    print(f"save_batch: {n} decisions of update {it} in {out.name}", flush=True)
    return out


def dump_rows(segs, it: int, a, wait: bool = False):
    """(--dump-rows N: measuring only, nothing in training reads it) Saves N randomly picked decisions of each
    rollout piece of this update - what the AI saw, its move, its win estimate - with every piece's battle-end
    marks and results, to <--dump-dir>/rows_<update>.npz, for tools/ceiling_test.py (how well a network can
    predict who wins on battles it has not seen). The numbers are halved in precision and the file packed in a
    thread of its own; writing stops for good once the folder holds --dump-max-gb. -> the thread, or None."""
    import threading
    k = int(getattr(a, "dump_rows", 0) or 0)
    out = Path(getattr(a, "dump_dir", "") or "")
    if k <= 0 or not str(out) or getattr(a, "_dump_full", False):
        return None
    if not hasattr(a, "_dump_bytes"):
        out.mkdir(parents=True, exist_ok=True)
        a._dump_bytes = sum(f.stat().st_size for f in out.glob("rows_*.npz"))
    if a._dump_bytes >= float(getattr(a, "dump_max_gb", 8.0)) * 2**30:
        a._dump_full = True
        print(f"dump-rows: {out} holds {a._dump_bytes / 2**30:.1f} GB, no more is saved", flush=True)
        return None
    rng = np.random.default_rng(20261217 + int(it))
    cols = {key: [] for key in OBS_KEYS}
    row = {key: [] for key in ("seg", "at", "act", "val", "logp", "mask", "t_ms", "dmg", "dealt", "nxt", "nwhere", "nwhen")}
    seg = {key: [] for key in ("sid", "n", "t_end", "last_val")}
    done, rew, decks = [], [], []
    for j, s in enumerate(segs):
        n = len(s["act"])
        pick = np.sort(rng.choice(n, size=min(k, n), replace=False))
        for key in OBS_KEYS:
            x = np.asarray(s["obs"][key])[pick]
            cols[key].append(x.astype(np.float16) if x.dtype.kind == "f" else x)
        row["seg"].append(np.full(len(pick), j, np.int32))
        row["at"].append(pick.astype(np.int32))
        for key in ("act", "val", "logp", "mask", "t_ms"):
            row[key].append(np.asarray(s[key])[pick])
        for key, fill, kind in (("dmg", np.nan, np.float32), ("dealt", np.nan, np.float32), ("nxt", -1, np.int16), ("nwhere", -1, np.int8), ("nwhen", -1, np.int8)):
            x = np.asarray(s[key]) if s.get(key) is not None and len(s[key]) == n else np.full(n, fill, kind)
            row[key].append(x[pick])
        d = s.get("deck")
        decks.extend((d[i] or "") if d else "" for i in pick)
        seg["sid"].append(int(s.get("sid", -1)))
        seg["n"].append(n)
        seg["t_end"].append(int(s["t_end"]))
        seg["last_val"].append(float(s["last_val"]))
        done.append(np.asarray(s["done"]).astype(bool))
        rew.append(np.asarray(s["rew"], np.float32))
    arrays = {"obs_" + key: np.concatenate(v) for key, v in cols.items()}
    arrays.update({"row_" + key: np.concatenate(v) for key, v in row.items()})
    arrays.update({"seg_" + key: np.array(v) for key, v in seg.items()})
    arrays.update(done=np.concatenate(done), rew=np.concatenate(rew), row_deck=np.array(decks), it=np.array(int(it)),
                  n_actions=np.array(N_ACTIONS))     # (the move list these rows' moves and legal-move bits are numbered by)

    def save():
        try:
            tmp = out / f"rows_{int(it):06d}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            a._dump_bytes += tmp.stat().st_size
            tmp.replace(out / f"rows_{int(it):06d}.npz")
        except Exception as e:          # noqa: BLE001 (measuring only: never in training's way)
            print(f"dump-rows: update {it} not saved: {e!r}", file=sys.stderr, flush=True)
    th = threading.Thread(target=save, name="dump-rows", daemon=True)
    th.start()
    if wait:
        th.join()
    return th


def gpu_out_of_memory(e: BaseException) -> bool:
    """Whether `e` is the GPU running out of memory: torch's own OutOfMemoryError, or a CUDA error
    'out of memory' raised from a kernel or library (torch.AcceleratorError, 2026-12-17)."""
    import torch as _t                  # (the module's torch is set only by main())
    return isinstance(e, _t.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def unit_attn_effect(net, obs, mask, n: int = 512):
    """How much the unit attention (rl.model.UnitAttn) changes its choices now, on n of the
    batch's decisions: (the share of the move odds it moves, on average: half the summed
    difference between the odds with and without it; the share of decisions whose most likely
    move it changes). None for a network without it. Measured only."""
    # (n was 1,024 until 2026-12-17: 512 halves this check's extra GPU memory - the card runs ~3.8 of 4 GB
    # in training, and a 1,024-row check ran it out at update 28874)
    from rl.symnet import SymNet
    sym = isinstance(net, SymNet)                   # (whose units look at each other in its shared layers: that alone left out)
    att = getattr(net, "unit_attn", None)
    if att is None and not sym:
        return None
    from rl.model import masked_dist
    idx = torch.randperm(len(mask), device=mask.device)[:n]
    ob = {k: obs[k][idx].float() if obs[k].dtype == torch.float16 else obs[k][idx] for k in OBS_KEYS}
    ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        p1 = odds_of(net, ob, mask[idx])
        if sym:
            net.units_apart = True
        else:
            real = att.forward
            att.forward = lambda u, present: u
        try:
            p0 = odds_of(net, ob, mask[idx])
        finally:
            if sym:
                net.units_apart = False
            else:
                att.forward = real
    moved = float(0.5 * (p1 - p0).abs().sum(-1).mean())
    top = float((p1.argmax(-1) != p0.argmax(-1)).float().mean())
    return moved, top


GAP_VERSIONS = 4                        # (gap_probe: the earlier updates' weights kept, ~7 MB each)


def wait_counts(act, mask) -> dict:
    """The batch's decisions by kind, measured only: {wait_can: how many times each wait (in
    rl.env.WAITS order) was taken with a card or ability to use, wait_idle: the same with nothing
    to use, dec_idle: decisions with nothing to use, dec_play / dec_save / dec_ability: the
    others' counts}. Per update, of its own decisions (the row's "steps")."""
    can = mask[:, PLAY_BASE:].any(1) | mask[:, ABILITY]
    wait = act < ABILITY
    cnt = lambda sel: torch.bincount(act[sel], minlength=ABILITY)[:ABILITY].tolist()   # noqa: E731
    return {"wait_can": cnt(wait & can), "wait_idle": cnt(wait & ~can), "dec_idle": int((~can).sum()),
            "dec_play": int((act >= PLAY_BASE).sum()), "dec_ability": int(((act == ABILITY) | (act == ABILITY2)).sum()),
            "dec_save": int(((act > ABILITY2) & (act < PLAY_BASE)).sum())}


# where the main process was when a decision was asked for (beside_update)
BESIDE = ("carried", "upd_prep", "upd_learn", "upd_measure", "after", "quiet")


def beside_update(wall, times, marks=None):
    """What the main process was doing when each decision of a batch was asked for (wall: the
    workers' clock at the ask, seconds) -> BESIDE's index for each. A batch is handed out just
    before the update on the batch before it, so it is played beside that update: times = (handed
    out, that update and its measuring over, the main process waiting for the batch again), marks
    = (that update's batch on the GPU, its passes done) or None. carried: asked before the batch
    was handed out (each battle's request still out when the batch before ended); upd_prep / _learn
    / _measure: while the update put its batch on the GPU / probed and learned / measured the
    Layers numbers; after: its logging and saving; quiet: nothing beside it. No times (the first
    batch after a start): all quiet. Measured only (2026-12-04: are the decisions no weights
    explain, gap_probe, the ones answered while an update shares the GPU?)."""
    wall = np.asarray(wall, np.float64)
    if not times or times[0] is None:
        return np.full(len(wall), len(BESIDE) - 1)
    t_out, t_upd, t_idle = times
    a, b = marks if marks and t_out <= marks[0] <= marks[1] <= t_upd else (t_out, t_upd)
    edges = np.maximum.accumulate(np.array([t_out, a, b, t_upd, t_idle], np.float64))
    return np.searchsorted(edges, wall, side="right")


# (decisions a probe compares: 256 since run3 22441. At 1024 - 5 full-precision passes of them, the
# move server held up meanwhile - a probe took 2-11 s, the move rounds beside it twice as long, and
# the GPU's cache sat 0.9 GB higher; 256 still shows the 4-7% a wrong move server gave as 10-18 moves)
GAP_N = 256


def gap_probe(net, past, obs, mask, act, old_logp, n: int = GAP_N, tol: float = 0.02, spare=None,
              when=None, t_ms=None) -> dict:
    """How far the policy about to learn is from the one that played the batch, before any step,
    on n of its decisions, and why: each decision's recorded log chance against the chance this
    network gives its move now, and against what each of `past` gives it (the weights the last
    updates started from, newest first: the battles are played with those while an update runs).
    {gap_start: the average gap (recorded - now); gap_fresh: the share this network explains
    (within tol); gap_old: the share one of the earlier ones explains instead (battles played
    before the last update ended); gap_age: how many updates old those are on average;
    gap_unexpl: the share none explains - the move server and the learning step disagreeing;
    gap_unexpl_by: how far off the closest is on those; gap_med: the median distance to the
    closest (the rounding between the two); gap_versions: earlier weights compared}. In full
    precision, as the move server plays. Measured only (2026-12-04: the first-pass gap kl0 had
    gone from 0.007 to 0.03-0.16 at update 15996). `spare`: a copy of the network the earlier
    weights are loaded into - never `net` itself, whose weights the optimizer holds by identity
    (torch.func.functional_call on `net` swapped its tied weights for new objects: the first run
    with it stopped at its third update, saving).
    gap_by: where the unexplained ones are, each [unexplained, decisions] of the n - by kind of
    move (wait / save / ability / play), by opponent (rl.env.OPP_KINDS, none: the frozen one),
    idle (no card or ability to use) and only_waits (nothing legal but waits); gap_who: for the
    unexplained and for all n, [recorded log chance, legal moves, units on the board, battle
    time 0-1] on average; gap_sign: recorded minus closest on the unexplained (above 0: the
    move server gave the move a higher chance than the learning step works out). With `when`
    (beside_update's index per decision) gap_by also has at_<BESIDE name>, and with `t_ms` (battle
    time) t_0_60 / t_60_120 / t_120_180 / t_over (seconds; over: overtime)."""
    from rl.model import masked_dist
    idx = torch.randperm(len(act), device=act.device)[:n]
    ob = {k: obs[k][idx].float() if obs[k].dtype == torch.float16 else obs[k][idx] for k in OBS_KEYS}
    ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
    m, ac, old = mask[idx], act[idx], old_logp[idx]
    with torch.no_grad():
        lp = [masked_dist(net(ob, m)[0].float(), m).log_prob(ac)]
        for sd in (past if spare is not None else ()):
            spare.load_state_dict(sd)
            lp.append(masked_dist(spare(ob, m)[0].float(), m).log_prob(ac))
        d = (old[None] - torch.stack(lp)).abs()                 # [versions, n]
        best, which = d.min(0)
        fresh = d[0] < tol
        aged = ~fresh & (best < tol)
        unexpl = ~fresh & ~aged
        out = {"gap_start": round(float((old - lp[0]).mean()), 5), "gap_fresh": round(float(fresh.float().mean()), 4),
               "gap_old": round(float(aged.float().mean()), 4), "gap_unexpl": round(float(unexpl.float().mean()), 4),
               "gap_age": round(float(which[aged].float().mean()), 2) if bool(aged.any()) else 0.0,
               "gap_unexpl_by": round(float(best[unexpl].mean()), 4) if bool(unexpl.any()) else 0.0,
               "gap_med": round(float(best.median()), 5), "gap_versions": len(lp) - 1}
        pair = lambda sel: [int((unexpl & sel).sum()), int(sel.sum())]     # noqa: E731
        can = m[:, PLAY_BASE:].any(1) | m[:, ABILITY]
        ok = ob["opp_kind"]
        by = {"wait": pair(ac < ABILITY), "save": pair((ac > ABILITY2) & (ac < PLAY_BASE)),
              "ability": pair((ac == ABILITY) | (ac == ABILITY2)), "play": pair(ac >= PLAY_BASE), "idle": pair(~can),
              "only_waits": pair(~m[:, ABILITY:].any(1)), "opp_none": pair(ok.sum(1) == 0)}
        for j, name in enumerate(OPP_KINDS):
            by["opp_" + name] = pair(ok[:, j] > 0)
        if when is not None:
            for j, name in enumerate(BESIDE):
                by["at_" + name] = pair(when[idx] == j)
        if t_ms is not None:
            ts = t_ms[idx]
            for name, lo, hi in (("t_0_60", 0, 60000), ("t_60_120", 60000, 120000), ("t_120_180", 120000, 180000),
                                 ("t_over", 180000, 1 << 40)):
                by[name] = pair((ts >= lo) & (ts < hi))
        signed =(old[None] - torch.stack(lp)).gather(0, which[None])[0]
        who = torch.stack([old, m.sum(1).float(), (ob["unit_ids"] > 0).sum(1).float(), ob["scalars"][:, 1].float()])
        avg = lambda sel: [round(float(x), 3) for x in who[:, sel].mean(1)] if bool(sel.any()) else []   # noqa: E731
        out.update({"gap_by": by, "gap_who": {"unexpl": avg(unexpl), "all": avg(torch.ones_like(unexpl))},
                    "gap_sign": round(float(signed[unexpl].mean()), 4) if bool(unexpl.any()) else 0.0})
    return out


# the groups of numbers (rl.env observe: scalars) input_use measures one at a time
INPUT_NUMBERS = {"use_towers": list(range(3, 13)),        # crowns, each tower's HP, the share standing
                 "use_clock": [1, 2, 26],                 # time, overtime, plays allowed yet
                 "use_hand_costs": list(range(13, 22)),   # its cards' costs, which are ready, the next card's cost
                 "use_opp_elixir": [24, 25],              # the opponent's counted elixir, cards seen so far
                 "use_elixir": [0]}                       # its own elixir


MEASURE_PIECE = 0                       # (the two measuring passes: this many rows at a time, 0: all at once)


def measure_piece(a) -> int:
    """How many rows the measuring passes take at a time in this update (--measure-piece; 0: all). Below zero, to compare the
    two ways beside each other: every other measured update in pieces of that size, the ones between all at once."""
    k = getattr(a, "measure_piece", 0) or 0
    if k >= 0:
        return k
    return -k if (a._measure_n // max(1, getattr(a, "measure_every", 1))) % 2 else 0


def odds_of(net, ob, m):
    """Each row's move odds, MEASURE_PIECE rows at a time: a row's odds don't depend on the others, and a pass over
    fewer rows needs that much less of the graphics card's memory at once (2026-12-27)."""
    from rl.model import masked_dist
    k = MEASURE_PIECE or len(m)
    out = [masked_dist(net({q: v[i:i + k] for q, v in ob.items()}, m[i:i + k])[0], m[i:i + k]).probs for i in range(0, len(m), k)]
    return out[0] if len(out) == 1 else torch.cat(out)


def input_use(net, obs, mask, n: int = 512, act=None) -> dict:
    """How much the AI's choices depend on each part of what it sees, on n of the batch's
    decisions: each part knocked out in turn (set to what it reads with nothing there) and the
    share of the move odds that moves (half the summed difference), as unit_attn_effect does for
    the attention. {use_board: the grid, use_units: the unit list, use_cards: the opponent's cards
    seen and its own cycle (and each alone: use_opp_cards, use_cycle), use_history: the play
    history (use_old_plays: only the plays older than the newest 32, rl.model.PlayLong), use_effects: the effects on units (rl.model.UnitFx), use_timers: the units' timers
    (rl.model.UnitState), use_card_stats / use_unit_stats: the game's numbers for cards / units
    (rl.model.CardStat / UnitStat, switched off), use_numbers: the scalars (and
    their groups: INPUT_NUMBERS), use_tilepos: the tiles' own features}. The
    parts overlap (the board and the unit list show some of the same things), so they don't add
    up to 100%. Measured only (2026-12-01, a 3,587-decision test: board 69%, cards seen 29%, own
    cycle 20%, numbers 17%, units 12%, tile positions 11%, attention 4%).
    Its ~16 full-precision passes took ~6.8 s of a ~11 s update on 1024 decisions (2026-12-02), so
    it runs on 512 (the viewer averages 20 updates anyway) with TF32 on while it runs: the same
    numbers to ~0.0002 in half the time (bf16 is no good here: it moves them by up to 0.5).
    With `act` (the batch's moves, 2026-12-04): half of the n are card plays and half the rest
    (waits, save-ups, the ability), each number weighted back to the batch's own mix, and the
    two halves' own numbers go out as layers_play / layers_hold ({name without use_: share}) -
    run3 stage 6 had ~94% waits and save-ups in a batch, where the board matters less."""
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        return _input_use(net, obs, mask, n, act)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def _input_use(net, obs, mask, n: int, act=None) -> dict:
    from rl.model import masked_dist
    idx = torch.randperm(len(mask), device=mask.device)[:n]
    grp, w_play, parts = None, 0.0, []
    if act is not None:
        is_play = act >= PLAY_BASE
        pi, hi = is_play.nonzero()[:, 0], (~is_play).nonzero()[:, 0]
        if len(pi) and len(hi):
            pi = pi[torch.randperm(len(pi), device=pi.device)[:n // 2]]
            hi = hi[torch.randperm(len(hi), device=hi.device)[:n - len(pi)]]
            idx = torch.cat([pi, hi])
            grp = torch.arange(len(idx), device=idx.device) < len(pi)      # (the plays first)
            w_play = float(is_play.float().mean())
    ob = {k: obs[k][idx].float() if obs[k].dtype == torch.float16 else obs[k][idx] for k in OBS_KEYS}
    ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
    m = mask[idx]
    zero = lambda k: torch.zeros_like(ob[k])                                     # noqa: E731
    out = {}
    with torch.no_grad():
        run = lambda o: odds_of(net, o, m)                                       # noqa: E731
        p1 = run(ob)
        def moved(p):
            d = 0.5 * (p1 - p).abs().sum(-1)
            if grp is None:
                return round(float(d.mean()), 5)
            dp, dh = float(d[grp].mean()), float(d[~grp].mean())
            parts.append((dp, dh))                  # (one per number, in the order they go into out)
            return round(w_play * dp + (1 - w_play) * dh, 5)
        from rl.symnet import SymNet
        if not isinstance(net, SymNet):                      # (which doesn't read the board picture)
            out["use_board"] = moved(run({**ob, "grid": zero("grid").contiguous(memory_format=torch.channels_last)}))
        out["use_units"] = moved(run({**ob, "units": zero("units"), "unit_ids": zero("unit_ids")}))
        out["use_cards"] = moved(run({**ob, "opp": zero("opp"), "cycle": zero("cycle")}))
        out["use_opp_cards"] = moved(run({**ob, "opp": zero("opp")}))
        out["use_cycle"] = moved(run({**ob, "cycle": zero("cycle")}))
        if "plays" in ob:                                    # the play history (rl.model.PlayHist)
            out["use_history"] = moved(run({**ob, "plays": zero("plays"), "play_ids": zero("play_ids")}))
            if ob["plays"].shape[1] > RECENT_PLAYS:          # the plays older than the newest 32 (PlayLong)
                old_p, old_i = ob["plays"].clone(), ob["play_ids"].clone()
                old_p[:, RECENT_PLAYS:], old_i[:, RECENT_PLAYS:] = 0, 0
                out["use_old_plays"] = moved(run({**ob, "plays": old_p, "play_ids": old_i}))
        if "unit_fx" in ob:                                  # the effects on units (rl.model.UnitFx)
            out["use_effects"] = moved(run({**ob, "unit_fx": zero("unit_fx"), "unit_bits": zero("unit_bits")}))
        if "unit_state" in ob:                               # the units' timers (rl.model.UnitState)
            out["use_timers"] = moved(run({**ob, "unit_state": zero("unit_state")}))
        if "shots" in ob:                                    # shots in flight (rl.model.Shots)
            out["use_shots"] = moved(run({**ob, "shots": zero("shots"), "shot_ids": zero("shot_ids")}))
        if "card_live" in ob:                                # the cards' evolution cycles (rl.model.CardLive)
            evo_p = ob["plays"].clone() if "plays" in ob else None   # (and the plays' evolution numbers, 2026-12-19)
            if evo_p is not None:
                evo_p[..., PLAY_F_OLD:] = 0
            out["use_evo"] = moved(run({**ob, "card_live": zero("card_live"), **({"plays": evo_p} if evo_p is not None else {})}))
        if "tower_kind" in ob:                               # the tower troops (rl.model.TowerKind)
            out["use_tower_troops"] = moved(run({**ob, "tower_kind": zero("tower_kind")}))
        if "deck" in ob:                                     # its whole deck (rl.model.OwnDeck)
            out["use_own_deck"] = moved(run({**ob, "deck": zero("deck")}))
        if "card_level" in ob:                               # the cards' levels (rl.model.CardLevel)
            out["use_card_levels"] = moved(run({**ob, "card_level": zero("card_level")}))
        out["use_numbers"] = moved(run({**ob, "scalars": zero("scalars")}))
        for name, idx in INPUT_NUMBERS.items():
            sc = ob["scalars"].clone()
            sc[:, idx] = 0
            out[name] = moved(run({**ob, "scalars": sc}))
        ut = getattr(net, "unit_tiles", None)                # the units on tiles (part of the unit list)
        if ut is not None:
            real = ut.forward
            from rl.env import H as _H, W as _W
            ut.forward = lambda u, present, xy: torch.zeros(u.shape[0], ut.net[-1].out_channels, _H, _W, dtype=u.dtype, device=u.device)
            try:
                out["use_unit_tiles"] = moved(run(ob))
            finally:
                ut.forward = real
        if isinstance(net, SymNet):                          # (SymNet's own three: 2026-12-25)
            from rl.env import MAX_UNITS
            real = net.put.forward                           # the units on their tiles (its shots and plays stay)

            def no_units(x):
                y = real(x).clone()
                y[:, :, :MAX_UNITS] = 0
                return y
            net.put.forward = no_units
            try:
                out["use_unit_tiles"] = moved(run(ob))
            finally:
                del net.put.forward
            net.board.forward = lambda m: m                  # the layers over the board: each tile then knows only what is on it
            try:
                out["use_board_layers"] = moved(run(ob))
            finally:
                del net.board.forward
            if len(net.blocks) > 1:                          # its attention layers: all of them skipped, then each one alone
                deep = net.blocks
                net.blocks = torch.nn.ModuleList()
                try:                                         # (all four: "use_attention" kept the first, so it was no total, user 2026-12-27)
                    out["use_attention_all"] = moved(run(ob))
                    for i in range(len(deep)):
                        net.blocks = torch.nn.ModuleList(b for j, b in enumerate(deep) if j != i)
                        out[f"use_attention_{i + 1}"] = moved(run(ob))
                finally:
                    net.blocks = deep
            for key, buf in (("use_unit_stats", net.stats_unit_real), ("use_card_stats", net.stats_card_real)):
                keep = buf.clone()                           # the game's numbers for units and for cards
                buf.zero_()
                try:
                    out[key] = moved(run(ob))
                finally:
                    buf.copy_(keep)
        if getattr(net, "core", None) is not None:           # the attention core (rl.model.Core), left out
            net.core_off = True
            try:
                out["use_core"] = moved(run(ob))
            finally:
                net.core_off = False
        # the tile pickers by kind of ~11650 (with the cards' own tile maps below): every kind given
        # the three pickers' average (they started as copies of one, so this is how far apart they
        # have learnt)
        qs, cs = getattr(net, "queries", None), getattr(net, "cells", None)
        if qs is not None and cs is not None and len(qs) > 1:
            groups = [list(cs), list(qs)]
            saved = [[{k: v.detach().clone() for k, v in mod.state_dict().items()} for mod in g] for g in groups]
            try:
                for g, sv in zip(groups, saved):
                    mean = {k: sum(x[k] for x in sv) / len(sv) for k in sv[0]}
                    for mod in g:                   # (not m: that is the mask)
                        mod.load_state_dict(mean)
                out["use_kind_pickers"] = moved(run(ob))
            finally:
                for g, sv in zip(groups, saved):
                    for mod, x in zip(g, sv):
                        mod.load_state_dict(x)
        ct = getattr(net, "card_tile", None)                 # each card's own tile map
        if ct is not None:
            keep = ct.weight.data.clone()
            ct.weight.data.zero_()
            try:
                out["use_card_tile"] = moved(run(ob))
            finally:
                ct.weight.data.copy_(keep)
        # the game's numbers for cards and for units (rl.model.CardStat / UnitStat): each switched off
        for key, name in (("use_card_stats", "card_stat"), ("use_unit_stats", "unit_stat")):
            mod = getattr(net, name, None)
            if mod is not None:
                keep_w, keep_b = mod.out.weight.data.clone(), mod.out.bias.data.clone()
                mod.out.weight.data.zero_()
                mod.out.bias.data.zero_()
                try:
                    out[key] = moved(run(ob))
                finally:
                    mod.out.weight.data.copy_(keep_w)
                    mod.out.bias.data.copy_(keep_b)
        tp = getattr(net, "tile_pos", None)
        tp = tp.pos if tp is not None else getattr(net, "spot", None)            # (SymNet's: the same thing)
        if tp is not None:
            keep = tp.data.clone()
            tp.data.zero_()
            try:
                out["use_tilepos"] = moved(run(ob))
            finally:
                tp.data.copy_(keep)
    if grp is not None and len(parts) == len(out):
        names = [k[4:] if k.startswith("use_") else k for k in out]
        out["layers_play"] = {k: round(dp, 4) for k, (dp, _) in zip(names, parts)}
        out["layers_hold"] = {k: round(dh, 4) for k, (_, dh) in zip(names, parts)}
    return out


# added layers for features not in play yet, and the observation part each needs: their 5x boost
# (layer_boost) starts only once a batch has that input
WAITING_LAYERS = {"card_live": "card_live", "tower_kind": "tower_kind", "card_level": "card_level"}


def wait_for_input(born: dict, it: int, has_input: dict) -> None:
    """Move a waiting layer's start (born, as layer_boost takes it) to the next update while no
    update has had its input yet; from the first update that has it, its clock runs and is never
    moved again. Until 2026-12-10 it moved on every update without the input: card levels differ
    in only some battles, so card_level's clock went back every 5-20 updates and its 5x boost
    never ran out (user: fix it). A start of `it` means the clock has not run yet."""
    for n in WAITING_LAYERS:
        if n in born and born[n] >= it and not has_input.get(n):
            born[n] = it + 1


# --still-boost: the weights that never moved between two snapshots, which learn at the new-layer
# boost from the start that adds it ("x": that boost now; "w": [(parameter, its places: one index
# tensor per dimension, still_places)] on the device). Module-level, not on the settings: those go
# to the worker processes
_STILL = {"x": 1.0, "w": []}


def still_weights(net, old_path, new_path, skip=(), born: int = 0) -> dict:
    """The weights of `net` equal in two saved networks: none of the updates between them moved
    them (2026-12-12, stage 8: the champion button's row of the move-type head, the units' ability
    inputs and the champions' card and unit rows sat still all of stage 7, with nothing to learn
    from). Parameters of the layers in `skip`, or missing or shaped differently in either file,
    are left out. -> {"born": the start that adds them, "idx": {parameter name: flat indices}}."""
    import torch

    def load(path):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        return sd["net"] if isinstance(sd, dict) and "net" in sd else sd
    old, new = load(old_path), load(new_path)
    idx = {}
    for name, p in net.named_parameters():
        if name.split(".")[0] in skip or name not in old or name not in new:
            continue
        if tuple(old[name].shape) != tuple(p.shape) or tuple(new[name].shape) != tuple(p.shape):
            continue
        same = (old[name] == new[name]).reshape(-1).nonzero().squeeze(1)
        if len(same):
            idx[name] = same
    return {"born": int(born), "idx": idx, "from": [str(old_path), str(new_path)]}


def still_places(p, ix):
    """Flat indices into parameter `p` (row-major, as still_weights makes them) as one index tensor
    per dimension: a parameter's memory need not be one plain block (a flat view of one failed at
    the first update, 2026-12-12), its elements are reached this way whatever their layout."""
    import torch
    return torch.unravel_index(ix.to(p.device), tuple(p.shape))


def still_step(step) -> None:
    """Run the optimizer's `step` with the --still-boost weights moved _STILL["x"] times as far as
    it moves them (the same as a learning rate that many times higher, for those weights only)."""
    import torch
    w = _STILL["w"] if _STILL["x"] != 1.0 else []
    before = [p.detach()[at] for p, at in w]                   # (indexing copies)
    step()
    if w:
        with torch.no_grad():
            for (p, at), b0 in zip(w, before):
                p.data[at] = b0 + _STILL["x"] * (p.data[at] - b0)


def layer_boost(it: int, born: int | None, boost: float, length: int, taper: int) -> float:
    """How many times the rest's learning rate a layer added at update `born` (rl.model.ADDED_LAYERS)
    learns at, at update `it`: `boost` for `length` updates, then down in a straight line to 1 over
    `taper` updates; 1 for a layer the network was built with (born None). A layer added switched
    off starts at zero and moves about one learning-rate step per optimizer step, and its earlier
    parts get almost no signal until its last one moves: at the run's rate that took hundreds of
    updates (run3: units on tiles at 0.2% of the move odds 500 updates after it went in at 9998;
    5x from ~10520 got it going). Not for good: a big rate keeps a working layer jumpy."""
    if born is None or boost <= 1:
        return 1.0
    until = born + length
    if it >= until + taper:
        return 1.0
    if it < until:
        return float(boost)
    return float(boost - (boost - 1) * (it - until) / max(1, taper))


def opt_layout(opt, net) -> list:
    """Each of the optimizer's groups as its parameters' names (saved beside its state, so a later
    start can match each parameter's history up however the groups change)."""
    name = {id(p): n for n, p in net.named_parameters()}
    return [[name[id(p)] for p in g["params"]] for g in opt.param_groups]


def old_opt_layout(so: dict, net) -> list:
    """opt_layout for a state saved without one: one group (the network in its parameters' order;
    any added since came last), or two (the rest, then the units on tiles: run3 ~10520-11720)."""
    names = [n for n, _ in net.named_parameters()]
    sizes = [len(g["params"]) for g in so["param_groups"]]
    if len(sizes) == 1:
        return [names[:sizes[0]]]
    rest = [n for n in names if not n.startswith("unit_tiles.")]
    tiles = [n for n in names if n.startswith("unit_tiles.")]
    if sizes != [len(rest), len(tiles)]:
        raise ValueError(f"saved optimizer groups {sizes}: no known layout")
    return [rest, tiles]


def fresh_rows(opt, p, rows):
    """No momentum for these rows of parameter p in the optimizer's history (rows just overwritten:
    copy_form_ids); their step-size history stays (the same kind of row, as often seen)."""
    st = opt.state.get(p, {})
    if torch.is_tensor(st.get("exp_avg")) and st["exp_avg"].shape == p.shape and rows:
        st["exp_avg"][torch.as_tensor(rows, device=st["exp_avg"].device)] = 0


def fit_save_rows(opt, net):
    """The optimizer's running averages for the type head's save-up rows, loaded from a state saved
    with an older set of them. From no save-ups, or the old fixed ones: none yet (zeros), like a new
    parameter's. From before the ability's save-up (2026-12-20): its new row takes the ability
    press's step-size history (the squared average: the same layer, a move as rare; with none its
    first steps would be about 3 times the usual size) and no momentum."""
    from rl.env import SAVES
    from rl.model import OLD_SAVES, OWN_SAVE, OWN_SAVE_ABILITY       # (the type head's own rows)
    for p in net.parameters():
        for k, v in list(opt.state.get(p, {}).items()):
            if not (torch.is_tensor(v) and v.dim() >= 1 and v.shape != p.shape):
                continue
            old = {p.shape[0] - len(SAVES): 0, p.shape[0] - len(SAVES) + OLD_SAVES: OLD_SAVES}.get(v.shape[0])
            if old is not None:
                pad = v.new_zeros((len(SAVES),) + tuple(v.shape[1:]))
                opt.state[p][k] = torch.cat([v[:OWN_SAVE], pad, v[OWN_SAVE + old:]], 0)
            elif v.shape[0] == p.shape[0] - 1 and (p is net.pi_type.weight or p is net.pi_type.bias):
                row = v[ABILITY:ABILITY + 1].clone() if k == "exp_avg_sq" else v.new_zeros((1,) + tuple(v.shape[1:]))
                opt.state[p][k] = torch.cat([v[:OWN_SAVE_ABILITY], row, v[OWN_SAVE_ABILITY:]], 0)


def regroup_opt_state(so: dict, layout: list, opt, net) -> dict:
    """A saved optimizer state (`so`, its groups holding the parameters `layout` names) -> one for
    `opt`'s groups now: each parameter keeps its own history wherever its group puts it, one the
    state didn't have starts with none, each group gets the saved first group's settings (the
    learning rates are set afresh after: set_lrs)."""
    ids = {n: i for g, names in zip(so["param_groups"], layout) for i, n in zip(g["params"], names)}
    nxt = max([-1] + [i for g in so["param_groups"] for i in g["params"]]) + 1
    groups, used = [], set()
    for names in opt_layout(opt, net):
        params = []
        for n in names:
            if n in ids:
                params.append(ids[n])
                used.add(ids[n])
            else:
                params.append(nxt)
                nxt += 1
        groups.append({**so["param_groups"][0], "params": params})
    return {"state": {i: v for i, v in so["state"].items() if i in used}, "param_groups": groups}


# --half: the two learning signals count as the same from this cosine up (passes measure 0.997-1.0),
# and a later update's audit compares this many rows (a quarter of a minibatch: ~0.1 s and no more
# GPU memory than the update's own pass). 0.98 until 2026-12-11: stage 7's 12 trips fell in two
# groups, 0.935-0.977 (7: each ~15 min of full-precision learning at 70-170 s an update) and
# 0.73-0.81 or broken numbers (5), nothing between; two halves of the same rows' exact signals agree
# only about 0.0 (-0.08 to 0.06), so the near misses sit far inside the noise every step has. User:
# 0.90, the gap between the groups
HALF_COS, HALF_AUDIT_ROWS = 0.90, 256
# (a check under HALF_COS still counts as the network's own jumpy spot when half precision is no
# more than KINK_MARGIN further from full than full precision is from itself one learning step on:
# run3's checks landed within +-0.003 of that, 8 of them tripping by under 0.003 - rounding, not a
# real difference. User 2026-12-11)
KINK_MARGIN = 0.01
# (a failed check: that one update learns in full precision and the next is back in half, checked
# again before it learns - user 2026-12-14; it was 10 clean checks in a row in full precision first,
# which on the 4 GB card beside an exam cost 80-230 s an update, ~15 minutes at 28192)


def ppo_live(ratio, adv, clip):
    """PPO's clip as a switch per row: True where the row's policy term pushes (its ratio inside the
    band, or outside it on the side that makes things worse), False where the clip has switched it off
    (a gain past 1 + clip, a loss past 1 - clip)."""
    return ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))


def ppo_policy_loss(ratio, adv, live):
    """PPO's policy term with the clip's switches given (ppo_live): the same signal as
    -min(ratio * adv, clamp(ratio) * adv).mean() when `live` is the ratio's own, the switched-off rows
    adding nothing to the signal."""
    return -(ratio * adv * live).sum() / max(1, ratio.numel())


def step_nudge_cos(net, ob, m, act, old_logp, adv, ret, a, lrs: dict, draws: int = 5, live=None) -> list:
    """How alike full precision's own learning signal on these rows stays when every weight moves by
    about one learning step (a random nudge of its group's learning rate, the size of an Adam step),
    `draws` times: [cosine against the signal before the nudge]. The weights move like that between
    any two minibatches anyway. The tile head's ReLUs make the signal jumpy: a hidden unit sitting
    at 0 on one tile switches on or off with a change that small and the signal swings with it (run3
    21713: one row of 256, one unit on one tile at -0.0004 in full precision and +0.0001 in half;
    nudges of 0.00005 gave full precision against itself 0.81-0.83 in 3 of 4 draws, the same swing).
    The weights are put back exactly. live: the clip's switches to use (ppo_live; half_check's,
    from full precision before the nudge), so a row at the clip's edge can't swing it either."""
    import torch

    from rl.model import masked_dist

    def grad():
        logits, v = net(ob, m)
        logp = masked_dist(logits.float(), m).log_prob(act)
        ratio = torch.exp(logp - old_logp)
        pol = (ppo_policy_loss(ratio, adv, live) if live is not None
               else -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean())
        loss = pol + a.vf * 0.5 * (v.float() - ret).pow(2).mean()
        net.zero_grad()
        loss.backward()
        return torch.cat([p.grad.reshape(-1).float() for p in net.parameters() if p.grad is not None])
    params = list(net.parameters())
    saved = [p.detach().clone() for p in params]
    gen = torch.Generator(device=saved[0].device).manual_seed(0)
    out = []
    try:
        g0 = grad()
        for _ in range(draws):
            with torch.no_grad():
                for p, s in zip(params, saved):
                    p.copy_(s + lrs.get(id(p), a.lr) * torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype))
            out.append(round(float(torch.nn.functional.cosine_similarity(g0, grad(), dim=0)), 5))
    finally:
        with torch.no_grad():
            for p, s in zip(params, saved):
                p.copy_(s)
        net.zero_grad()
    return out


def half_check(net, scaler, ob, m, act, old_logp, adv, ret, a, reps: int = 3) -> dict:
    """half_compare, with the scale halved while half precision's numbers run over. The scaler doubles its scale every 2,000 steps
    until they do: a learning step then halves it and goes on, but a check that met it first took it for a failure, and that
    update learned in full precision for ~5 min (run5 123, 492, 533 and 537, all at 131072 or 262144). A signal that is no
    number at a scale of 1024 either is a real failure (the scale is put back)."""
    out = half_compare(net, scaler, ob, m, act, old_logp, adv, ret, a, reps)
    start = scaler.get_scale()
    while not out["finite"] and scaler.get_scale() > 1024:
        scaler.update(scaler.get_scale() / 2)
        out = half_compare(net, scaler, ob, m, act, old_logp, adv, ret, a, 1)
    if not out["finite"]:
        scaler.update(start)
    elif scaler.get_scale() != start:
        out["scale_cut"] = [start, scaler.get_scale()]
    return out


def half_compare(net, scaler, ob, m, act, old_logp, adv, ret, a, reps: int = 3) -> dict:
    """One minibatch through the network and back both ways, in full and in half precision (--half),
    nothing learned from it: -> {ms32, ms16: the time of each (the best of `reps`), finite: no number went
    wrong in half, grad_cos: how alike the two learning signals are (the cosine between the two
    gradients, 1 = the same direction), grad_norm_ratio: their sizes, logp_diff / logp_diff_max: how
    far the log chance of the move played is off in half, clip_flips: rows whose clip switch half
    precision would set the other way, live: full precision's switches}. The loss here is PPO's own
    two parts (policy and value), without the floors. Both passes use full precision's clip switches
    (ppo_live): a row sitting at the clip's edge switches its whole push on or off with any change at
    all - half precision's rounding, or full precision one learning step on - and one such row with
    a big advantage swung the comparison to 0.62 at run3 24747 (row 156 of 256: ratio 0.8029 against
    the edge at 0.80, advantage -5.46, 78% of the batch's signal). With the switches shared, the
    comparison measures the arithmetic only (user 2026-12-11)."""
    from rl.model import masked_dist
    out, grads, logps = {}, {}, {}
    live = None
    kind = act.device.type

    def done():
        if kind == "cuda":
            torch.cuda.synchronize()
    for name, on in (("32", False), ("16", True)):
        best = None
        for _ in range(reps):
            done()
            t0 = time.perf_counter()
            with torch.autocast(kind, dtype=torch.float16, enabled=on):
                logits, v = net(ob, m)
            logits, v = logits.float(), v.float()
            logp = masked_dist(logits, m).log_prob(act)
            ratio = torch.exp(logp - old_logp)
            own = ppo_live(ratio.detach(), adv, a.clip)
            if not on:
                live = own
            else:
                out["clip_flips"] = int((own != live).sum())
            loss = ppo_policy_loss(ratio, adv, live) + a.vf * 0.5 * (v - ret).pow(2).mean()
            net.zero_grad()
            (scaler.scale(loss) if on else loss).backward()
            done()
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        k = scaler.get_scale() if on else 1.0
        grads[name] = torch.cat([p.grad.reshape(-1).float() for p in net.parameters() if p.grad is not None]) / k
        logps[name] = logp.detach()
        out["ms" + name] = round(1000 * best, 1)
    net.zero_grad()
    g32, g16 = grads["32"], grads["16"]
    out["finite"] = bool(g16.shape == g32.shape and torch.isfinite(g16).all() and torch.isfinite(logps["16"]).all())
    if out["finite"]:
        out["grad_cos"] = round(float(torch.nn.functional.cosine_similarity(g32, g16, dim=0)), 5)
        out["grad_norm_ratio"] = round(float(g16.norm() / g32.norm().clamp_min(1e-20)), 4)
        diff = (logps["32"] - logps["16"]).abs()
        out["logp_diff"], out["logp_diff_max"] = round(float(diff.mean()), 5), round(float(diff.max()), 5)
    out["live"] = live
    return out


def graph_check(net, scaler, ob, m, act, old_logp, adv, ret, a) -> dict:
    """Record the network's body for the learning step (rl.model.graph_body, --graph-learn) and
    check it on one minibatch against the plain pass, both in half precision, nothing learned:
    -> {ms_plain, ms_graph: each one's time there and back (the best of 3), grad_cos: how alike the
    two learning signals are (1 = the same), grad_diff: their largest difference over the largest
    value, logp_diff_max: the log chance of the move played, largest difference}. The recording is
    left in use (net._graphed); the caller takes it out when the check fails."""
    from rl.model import masked_dist, graph_body
    out, grads, logps = {}, {}, {}
    kind = act.device.type
    # (recorded first: a pass whose learning graph is still alive keeps each weight's gradient step
    # tied to the stream it ran on, the default one, and a recording may not wait on that stream)
    gb = graph_body(net, ob)
    for name in ("graph", "plain"):
        net._graphed = gb if name == "graph" else None
        best = None
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast(kind, dtype=torch.float16):
                logits, v = net(ob, m)
            logits, v = logits.float(), v.float()
            logp = masked_dist(logits, m).log_prob(act)
            ratio = torch.exp(logp - old_logp)
            loss = (-torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                    + a.vf * 0.5 * (v - ret).pow(2).mean())
            net.zero_grad()
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        grads[name] = torch.cat([p.grad.reshape(-1).float() if p.grad is not None else p.new_zeros(p.numel()).float()
                                 for p in net.parameters()])
        logps[name] = logp.detach()
        out["ms_" + name] = round(1000 * best, 1)
    net._graphed = gb
    del logits, v, logp, ratio, loss
    net.zero_grad()
    g0, g1 = grads["plain"], grads["graph"]
    out["finite"] = bool(torch.isfinite(g1).all() and torch.isfinite(logps["graph"]).all())
    if out["finite"]:
        out["grad_cos"] = round(float(torch.nn.functional.cosine_similarity(g0, g1, dim=0)), 6)
        out["grad_diff"] = float(f"{float((g0 - g1).abs().max() / g0.abs().max().clamp_min(1e-30)):.3g}")
        out["logp_diff_max"] = float(f"{float((logps['plain'] - logps['graph']).abs().max()):.3g}")
    return out


def tile_lesson(logits, mask, best, target=None):
    """The search teacher's lesson (--teach): cross-entropy, among the legal tiles of the best
    tile's card, of the target (target [B, CELLS] weights over that card's tiles, each row adding
    up to 1; None: the best tile alone), and whether the network's own top tile for that card is
    the search's best. -> (ce [B], agree [B] bool)."""
    from rl.env import CELLS, PLAY_BASE
    slot = (best - PLAY_BASE) // CELLS
    idx = PLAY_BASE + slot[:, None] * CELLS + torch.arange(CELLS, device=best.device)
    lg = logits.float().gather(1, idx).masked_fill(~mask.gather(1, idx), -1e4)
    tgt = (best - PLAY_BASE - slot * CELLS)[:, None]
    lp = torch.log_softmax(lg, 1)
    ce = -lp.gather(1, tgt).squeeze(1) if target is None else -(target * lp).sum(1)
    return ce, lg.argmax(1) == tgt.squeeze(1)


def diff_se(se, dse, i: int, j: int) -> float:
    """The standard error of search candidate i's score minus candidate j's: from their paired
    copies' own differences (dse, rl/search.py: copy k of every candidate shares its dice and card
    guess, so luck common to both cancels), else as two independent means (se)."""
    if dse is not None:
        return dse[i][j]
    return math.sqrt(se[i] * se[i] + se[j] * se[j])


def pair_gain(label: dict, acc: list):
    """Measured only: for a search with paired copies, each candidate's standard error of the
    difference to the network's own pick (the first candidate, or the kind it picked) from the
    pairs, over the same as two independent means (below 1: pairing made the comparison sharper).
    Appended to acc."""
    dse, se = label.get("dse"), label.get("se")
    if not dse or not se:
        return
    cands = label["cands"]
    ref = cands.index(label["picked"]) if label.get("kind") == "choice" and label.get("picked") in cands else 0
    for i in range(len(cands)):
        un = math.sqrt(se[i] * se[i] + se[ref] * se[ref])
        if i != ref and math.isfinite(un) and un > 0 and math.isfinite(dse[i][ref]):
            acc.append(dse[i][ref] / un)


def lesson_target(label: dict, z: float):
    """What a search taught (--teach), as weights over its card's tiles: shared evenly by the
    candidates that beat the network's own top tile (its first candidate) by more than z standard
    errors of the difference; None when none did (the search couldn't tell its top tile was worse:
    nothing taught). With 4 copies a tile most searches' best wins by noise (2026-12-06 sample:
    best - top 0.02-0.08, the network's top tile won 3 of 9)."""
    from rl.env import CELLS, PLAY_BASE
    sc, se, cands = label["scores"], label.get("se") or [float("inf")] * len(label["cands"]), label["cands"]
    dse = label.get("dse")
    better = [c for i, (c, s) in enumerate(zip(cands, sc)) if s - sc[0] > z * diff_se(se, dse, i, 0)]
    if not better:
        return None
    w = np.zeros(CELLS, np.float32)
    for c in better:
        w[(c - PLAY_BASE) % CELLS] = 1.0 / len(better)
    return w


def pair_order(lp, scores, se, z: float, dse=None) -> tuple[int, int]:
    """Of a search's clear pairs of tiles (one scored more than z standard errors of the difference
    above the other), how many the network already orders the same way (higher log-odds lp for the
    better one). -> (same, pairs). Half of them at random; the search's own ranking, not just its top."""
    se = se or [float("inf")] * len(scores)
    same = n = 0
    for i in range(len(scores)):
        for j in range(len(scores)):
            den = diff_se(se, dse, i, j)
            if i != j and math.isfinite(den) and scores[i] - scores[j] > z * den:
                n += 1
                same += lp[i] > lp[j]
    return same, n


def _clear_pairs(label: dict, z: float, key):
    """A search's clear pairs - one candidate scored more than z standard errors of the difference
    above the other - as (key(better) [P], key(worse) [P], weights [P]): a pair counts more the
    bigger its gap, gap / z, up to 2. key(i): candidate i as the lesson names it. None when none."""
    sc = label["scores"]
    se, dse = label.get("se") or [float("inf")] * len(sc), label.get("dse")
    hi, lo, w = [], [], []
    for i in range(len(sc)):
        for j in range(len(sc)):
            den = diff_se(se, dse, i, j)
            if i != j and math.isfinite(den) and den > 0 and (g := (sc[i] - sc[j]) / den) > z:
                hi.append(key(i))
                lo.append(key(j))
                w.append(min(g, 2 * z) / z)
    if not hi:
        return None
    return np.array(hi, np.int64), np.array(lo, np.int64), np.array(w, np.float32)


def rank_pairs(label: dict, z: float):
    """A ranking lesson (--teach-mode rank) from one tile search: its clear pairs (_clear_pairs) as
    (better tiles [P], worse tiles [P] within the card, weights [P]), or None."""
    from rl.env import CELLS, PLAY_BASE
    cands = label["cands"]
    return _clear_pairs(label, z, lambda i: (cands[i] - PLAY_BASE) % CELLS)


def choice_pairs(label: dict, z: float):
    """The move-choice lesson (--teach-choice) from one move-choice search: its clear pairs
    (_clear_pairs) as (better kinds of move [P], worse kinds [P] - indices in rl.search.MOVE_GROUPS -,
    weights [P]), or None."""
    groups = label["groups"]
    return _clear_pairs(label, z, lambda i: groups[i])


def group_logodds(logits, mask):
    """Each kind of move's log-odds (rl.search.MOVE_GROUPS: the log-sum-exp of its legal moves'
    logits) [B, G], and whether it has a legal move [B, G]."""
    from rl.search import MOVE_GROUPS
    lg = logits.float().masked_fill(~mask, -1e4)
    out = torch.stack([torch.logsumexp(lg[:, lo:hi], 1) for _, lo, hi in MOVE_GROUPS], 1)
    ok = torch.stack([mask[:, lo:hi].any(1) for _, lo, hi in MOVE_GROUPS], 1)
    return out, ok


def choice_lesson(logits, mask, hi, lo, w, margin: float):
    """The move-choice lesson's loss [B]: as rank_lesson, over kinds of move (hi, lo [B, P] indices
    in MOVE_GROUPS, w [B, P] weights, 0 = padding): how far the better kind's log-odds (all its
    legal moves together) fall short of the worse one's plus the margin, weighted. Within a kind,
    its moves keep their odds relative to each other (which tile, which wait: not taught here)."""
    g, ok_g = group_logodds(logits, mask)
    ok = (w > 0) & ok_g.gather(1, hi) & ok_g.gather(1, lo)
    gap = g.gather(1, hi) - g.gather(1, lo)
    return torch.where(ok, w * torch.relu(margin - gap), torch.zeros_like(gap)).sum(1)


def rank_lesson(logits, mask, best, hi, lo, w, margin: float):
    """The ranking lesson's loss [B]: for each clear pair (hi, lo [B, P] tiles within the best tile's
    card, w [B, P] their weights, 0 = padding), how far the better tile's log-odds fall short of the
    worse one's plus the margin, weighted; 0 once it ranks the pair so (that pair then pushes nothing).
    Log-odds differences: the same whether or not the odds are renormalized, so only the pair's two
    tiles move."""
    from rl.env import CELLS, PLAY_BASE
    base = PLAY_BASE + ((best - PLAY_BASE) // CELLS)[:, None] * CELLS
    lg = logits.float()
    ok = (w > 0) & mask.gather(1, base + hi) & mask.gather(1, base + lo)
    gap = lg.gather(1, base + hi) - lg.gather(1, base + lo)
    return torch.where(ok, w * torch.relu(margin - gap), torch.zeros_like(gap)).sum(1)


def graded_target(label: dict, shrink: float, zmax: float):
    """A graded lesson (--teach-mode graded) from one search: each searched tile's gap to the
    network's own top tile (the first candidate) in standard errors of the difference, minus
    `shrink` toward 0 (gaps the copies can't tell from noise teach nothing), capped at zmax.
    -> (the candidates' tiles [K] within the card, z [K]) or None when no gap is past the noise."""
    from rl.env import CELLS, PLAY_BASE
    sc, cands = label["scores"], label["cands"]
    se, dse = label.get("se") or [float("inf")] * len(cands), label.get("dse")
    z = []
    for i, s in enumerate(sc):
        den = diff_se(se, dse, i, 0)
        g = (s - sc[0]) / den if math.isfinite(den) and den > 0 else 0.0
        z.append(math.copysign(min(max(abs(g) - shrink, 0.0), zmax - shrink), g))
    z[0] = 0.0
    if not any(z):
        return None
    return np.array([(c - PLAY_BASE) % CELLS for c in cands], np.int64), np.array(z, np.float32)


def graded_lesson(logits, mask, best, cells, z, ok, beta: float, anchor=None, has=None):
    """The graded lesson's loss [B]: among the searched tiles only (cells [B, K], ok [B, K] the real
    ones; odds renormalized over them, so tiles the search never tried are left alone), the KL from
    a target to the network's odds, the target being its own odds tilted by exp(beta * z) (a better
    scored tile gains, a worse one loses; at z = 0 nothing moves). Its own odds: now (a target that
    moves with it), or with anchor [B, K] (its log-odds for those tiles when the label came in) the
    rows has [B] marks, those - a fixed target, still once reached (--teach-anchor)."""
    from rl.env import CELLS, PLAY_BASE
    slot = (best - PLAY_BASE) // CELLS
    idx = PLAY_BASE + slot[:, None] * CELLS + cells
    ok = ok & mask.gather(1, idx)
    lg = logits.float().gather(1, idx).masked_fill(~ok, -1e4)
    lp = torch.log_softmax(lg, 1)
    base = lp.detach()
    if anchor is not None:
        base = torch.where(has[:, None], anchor.float(), base)
    lt = torch.log_softmax((base + beta * z).masked_fill(~ok, -1e4), 1)
    return torch.where(ok, lt.exp() * (lt - lp), torch.zeros_like(lp)).sum(1)


def graded_progress(logits, mask, best, cells, z, ok, beta: float, anchor, has):
    """How far fixed-target graded labels (--teach-anchor) have moved the network's odds along their
    own nudge -> (moved [B], nudge [B]). Over each label's searched tiles: the change in log-odds
    since it came in (anchor) projected on the nudge it asks for (beta * z), each tile weighted by its
    target share (a tile it nearly never picks can swing without mattering), both centered (moving
    all its tiles' log-odds together changes nothing). moved / nudge: 0 = not moved toward the target,
    1 = there; below 0 moved away from it, above 1 past it. Movement across the nudge isn't counted:
    the KL gap measured that too and read 265% and more (2026-12-06)."""
    from rl.env import CELLS, PLAY_BASE
    slot = (best - PLAY_BASE) // CELLS
    idx = PLAY_BASE + slot[:, None] * CELLS + cells
    ok = ok & mask.gather(1, idx) & has[:, None]
    lp = torch.log_softmax(logits.float().gather(1, idx).masked_fill(~ok, -1e4), 1)
    a0 = torch.log_softmax(anchor.float().masked_fill(~ok, -1e4), 1)
    lt = torch.log_softmax((a0 + beta * z).masked_fill(~ok, -1e4), 1)
    w = torch.where(ok, lt.exp(), torch.zeros_like(lt))
    d = torch.where(ok, lt - a0, torch.zeros_like(lt))
    m = torch.where(ok, lp - a0, torch.zeros_like(lt))
    tot = w.sum(1, keepdim=True).clamp_min(1e-9)
    d = d - (w * d).sum(1, keepdim=True) / tot
    m = m - (w * m).sum(1, keepdim=True) / tot
    return (w * m * d).sum(1), (w * d * d).sum(1)


def _z_gap(sc, se, ref: int, shrink: float, zmax: float, dse=None) -> list:
    """Each candidate's score gap to candidate ref in standard errors of the difference, minus
    `shrink` toward 0, capped at zmax (graded_target's rule); ref's own is 0."""
    z = []
    for i, s in enumerate(sc):
        den = diff_se(se, dse, i, ref)
        g = (s - sc[ref]) / den if math.isfinite(den) and den > 0 else 0.0
        z.append(math.copysign(min(max(abs(g) - shrink, 0.0), zmax - shrink), g))
    z[ref] = 0.0
    return z


def choice_graded_target(label: dict, shrink: float, zmax: float):
    """A graded move-choice lesson (--teach-choice-mode graded) from one move-choice search: as
    graded_target for tiles, over kinds of move, each searched kind's gap to the kind the network
    picked (its own choice; the first candidate when it isn't among them). -> (the candidates' kinds
    [K] - indices in rl.search.MOVE_GROUPS -, z [K]) or None when no gap is past the noise."""
    sc, cands = label["scores"], label["cands"]
    se = label.get("se") or [float("inf")] * len(cands)
    ref = cands.index(label["picked"]) if label.get("picked") in cands else 0
    z = _z_gap(sc, se, ref, shrink, zmax, label.get("dse"))
    if not any(z):
        return None
    return np.array(label["groups"], np.int64), np.array(z, np.float32)


def choice_graded_lesson(logits, mask, groups, z, ok, beta: float, anchor=None, has=None):
    """The graded move-choice lesson's loss [B]: graded_lesson over kinds of move instead of tiles
    (groups [B, K] indices in MOVE_GROUPS, ok [B, K] the real ones): each kind's log-odds is all its
    legal moves together (group_logodds), renormalized over the searched kinds; the KL from its own
    odds (or the fixed anchor [B, K] where has [B]) tilted by exp(beta * z). Within a kind, its moves
    keep their odds relative to each other (which tile, which wait: not taught here)."""
    g, ok_g = group_logodds(logits, mask)
    ok = ok & ok_g.gather(1, groups)
    lp = torch.log_softmax(g.gather(1, groups).masked_fill(~ok, -1e4), 1)
    base = lp.detach()
    if anchor is not None:
        base = torch.where(has[:, None], anchor.float(), base)
    lt = torch.log_softmax((base + beta * z).masked_fill(~ok, -1e4), 1)
    return torch.where(ok, lt.exp() * (lt - lp), torch.zeros_like(lp)).sum(1)


def choice_graded_progress(logits, mask, groups, z, ok, beta: float, anchor, has):
    """graded_progress over kinds of move: how far fixed-target graded move-choice labels have moved
    the network's odds along their own nudge -> (moved [B], nudge [B])."""
    g, ok_g = group_logodds(logits, mask)
    ok = ok & ok_g.gather(1, groups) & has[:, None]
    lp = torch.log_softmax(g.gather(1, groups).masked_fill(~ok, -1e4), 1)
    a0 = torch.log_softmax(anchor.float().masked_fill(~ok, -1e4), 1)
    lt = torch.log_softmax((a0 + beta * z).masked_fill(~ok, -1e4), 1)
    w = torch.where(ok, lt.exp(), torch.zeros_like(lt))
    d = torch.where(ok, lt - a0, torch.zeros_like(lt))
    m = torch.where(ok, lp - a0, torch.zeros_like(lt))
    tot = w.sum(1, keepdim=True).clamp_min(1e-9)
    d = d - (w * d).sum(1, keepdim=True) / tot
    m = m - (w * m).sum(1, keepdim=True) / tot
    return (w * m * d).sum(1), (w * d * d).sum(1)


def grad_by_part(net, parts: dict, scale: float = 1.0, add: dict | None = None) -> dict:
    """Measured only: each part of the loss's gradient on its own (a backward pass each, the graph
    kept for the real one after). -> {part: [size, share]}: size = its gradient's length over all
    weights, share = how much of the whole gradient's push (along the whole's direction) it makes -
    the shares add up to 1, and one above 1 means the others pull against it. scale: the --half
    loss scale, so small gradients don't round to 0 on the way back (divided out again). add: a minibatch learned in pieces
    hands the same dict in with each piece: the sizes are of everything added up so far, the whole learning step after the last
    (until 2026-12-28 run5 measured its first piece only, the quarter with the emptiest boards)."""
    ps = [p for p in net.parameters() if p.requires_grad]
    gs = {}
    for k, v in parts.items():
        if not torch.is_tensor(v) or not v.requires_grad:
            continue
        g = torch.autograd.grad(v * scale, ps, retain_graph=True, allow_unused=True)
        gs[k] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1).float()
                           for x, p in zip(g, ps)]) / scale
    if add is not None:
        for k, g in gs.items():
            add[k] = add[k] + g if k in add else g
        gs = add
    if not gs:
        return {}
    tot = sum(gs.values())
    t2 = float(tot.pow(2).sum())
    if not math.isfinite(t2) or t2 <= 0:
        return {"off": "overflow"}
    return {k: [round(float(g.norm()), 5), round(float((g * tot).sum()) / t2, 4)] for k, g in gs.items()}


def fuse_opt(opt):
    """After loading a saved state into a fused Adam (made with fused=True): load_state_dict puts the
    saved groups' settings back, so a state saved by the plain optimizer turned it plain again while
    it still took --half's skip decisions on the GPU (the run crashed on its first update,
    2026-12-06); and the fused one keeps each weight's step count on the GPU."""
    if not getattr(opt, "_step_supports_amp_scaling", False):
        return
    for g in opt.param_groups:
        g["fused"], g["foreach"] = True, None
    for p, st in opt.state.items():
        if torch.is_tensor(st.get("step")):
            st["step"] = st["step"].to(device=p.device, dtype=torch.float32)
        # (and each running average laid out in memory as its weight is: the fused step requires it,
        # and ppo_update turns the conv weights channels-last, so it is checked there each update)
        for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            v = st.get(k)
            if torch.is_tensor(v) and v.shape == p.shape and v.stride() != p.stride():
                st[k] = torch.empty_like(p).copy_(v)


def ppo_pg(logp, old_logp, ad, clip):
    """Each row's clipped PPO policy loss."""
    ratio = torch.exp(logp - old_logp)
    return -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad)


def win_split_parts(logp, old_logp, ad, act, probs, clip, n_rows: int) -> tuple[dict, dict]:
    """Measured only (2026-12-15, is the card play drowned out?): the win part of the loss (ppo_pg's
    mean over n_rows) cut into three whose gradients add up to its own: "waits" (waits, save-ups, the
    ability), and each card play's push cut into "card" (which card: its chance summed over its tiles)
    and "tile" (where, given that card). A clipped row pushes nothing, as in ppo_pg. -> (the parts, for
    grad_by_part; {"play_rows": share of rows that are plays, "play_adv": their share of |advantage|})"""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    ratio = torch.exp(logp - old_logp)
    active = (ratio * ad <= ratio.clamp(1 - clip, 1 + clip) * ad).detach()
    w = (-ad * ratio).detach() * active / n_rows
    play = act >= PLAY_BASE
    slot = ((act - PLAY_BASE).clamp_min(0) // CELLS).clamp(max=N_SLOTS - 1)
    p_card = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1).gather(1, slot[:, None])[:, 0]
    lp_card = torch.log(p_card.clamp_min(1e-12))
    parts = {"waits": (w * logp)[~play].sum(), "card": (w * lp_card)[play].sum(),
             "tile": (w * (logp - lp_card))[play].sum()}
    a_abs = ad.abs()
    info = {"play_rows": round(float(play.float().mean()), 4),
            "play_adv": round(float(a_abs[play].sum() / a_abs.sum().clamp_min(1e-12)), 4)}
    return parts, info


def mirror_cap(clip):
    """The most a mirrored move's push can grow to, x |advantage|: 1 + clip, the same for one that went
    badly as PPO's clip gives one that went well. (It was 3 for bad ones, 2026-12-13 14:10-14:40: bad
    rare weaker-lane moves then outpushed good ones and the lanes slid back toward its favorite.)"""
    return 1.0 + clip


def mirror_push(logp, old_logp, ad, clip):
    """(push from mirrored moves that went well, push from those that went badly): each row's gradient
    size on its own chance, ratio x |advantage| where its loss still has a gradient (measured only;
    tensors, so the learning passes never wait on the GPU for it)."""
    ratio = torch.exp((logp - old_logp).clamp(-20.0, 20.0))
    up = (ad > 0) & (ratio < 1 + clip)
    down = (ad < 0) & (ratio > 1 - clip) & (ratio < mirror_cap(clip))
    size = ratio * ad.abs()
    return (size * up).sum(), (size * down).sum()


def mirror_pg(logp, old_logp, ad, clip, weight=1.0, good=False, bad=1.0):
    """Each mirrored row's policy loss (--mirror). A mirrored card play is often one the AI finds very
    unlikely (Lane symmetry ~1.5%), so between the two passes its chance can grow many times over;
    with a bad outcome plain PPO's loss grows with it, unbounded: on 2026-12-13 it reached 7e23 and
    then inf (26420-26458), and those rows' gradients pushed it onto its favorite lane. So: the
    change in chance is capped (e^20) and a bad outcome's loss at mirror_cap(clip) x |advantage|
    (dual-clip PPO, at the same ceiling a good one has); a row that went worse than expected counts `bad` of a good one (--mirror-bad),
    nothing with good (--mirror-good)."""
    ratio = torch.exp((logp - old_logp).clamp(-20.0, 20.0))
    pg = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad)
    pg = torch.where(ad < 0, torch.minimum(pg, -mirror_cap(clip) * ad), pg)
    if good:
        pg = torch.where(ad > 0, pg, torch.zeros_like(pg))
    elif bad != 1.0:
        pg = torch.where(ad < 0, pg * bad, pg)
    return pg * weight


def save_atomic_text(path, text: str) -> None:
    """Write a small text file whole: a reader never sees half of it."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


_AHEAD_POOL = None


def ahead_pool():
    """The learning step's one read-ahead thread, kept for the whole run. Until 2026-12-18 each pass made
    its own pool: every new thread that runs a torch op leaves ~9 worker threads behind when it ends, so
    the trainer gained ~15 threads an update (1,900 after three hours), a suspect in updates slowing with
    uptime. Speed only: the same rows, gathered by the same code."""
    global _AHEAD_POOL
    if _AHEAD_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _AHEAD_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="read-ahead")
    return _AHEAD_POOL


class HostRows:
    """One observation part of a learning batch kept in normal memory (--batch-on-host): rows[idx]
    gives those rows on the device, so only a minibatch at a time sits on the GPU. (2026-12-14: twice
    the battles per update - --steps 3072 - would have put ~570 MB of observations on the 4 GB card,
    which had ~330 MB free beside the move server; spilled over, an update took ~4x as long.)"""

    def __init__(self, t, dev):
        self.t, self.dev = t, dev

    dtype = property(lambda self: self.t.dtype)
    shape = property(lambda self: self.t.shape)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.cpu()
        return self.t[idx].to(self.dev)


def some_rows(segs, n):
    """n positions of a batch, drawn at random (all of them when it has fewer): -> (obs, legal moves), as the move server
    is asked."""
    ends = np.cumsum([len(s["act"]) for s in segs])
    ix = np.sort(np.random.default_rng().choice(ends[-1], min(n, int(ends[-1])), replace=False))
    at = [(segs[j], int(i - (ends[j - 1] if j else 0))) for i in ix for j in [int(np.searchsorted(ends, i, side="right"))]]
    from rl.env import GRID_C, H, W
    # (run5's network doesn't read the board picture, so its batches leave it out: blank, for the move server's inputs)
    blank = np.zeros((GRID_C, H, W), np.float32)
    return ({k: np.stack([blank if k == "grid" and k not in s["obs"] else s["obs"][k][i] for s, i in at]) for k in OBS_KEYS},
            np.stack([np.unpackbits(s["mask"][i])[:N_ACTIONS] for s, i in at]).astype(bool))


def ppo_update(net, opt, segs, a, n_actions):
    """PPO epochs on the device the net is on (the whole batch is copied there once)."""
    from rl.model import masked_dist
    dev = next(net.parameters()).device
    t_lap = [time.perf_counter()]

    def lap() -> float:
        """Seconds since the last lap (the GPU's queued work finished first, so it counts where it was asked)."""
        if dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        t_lap[0], d = now, now - t_lap[0]
        return d
    # channels-last conv layout: about a quarter faster per minibatch on this CPU, same maths
    net.to(memory_format=torch.channels_last)
    fuse_opt(opt)                       # (a fused Adam's state laid out as the weights now are)
    # (--batch-on-host: the observations stay in normal memory, each minibatch copied over as it's
    # used - HostRows; 2 forces it off the GPU too, for the tests)
    host = int(getattr(a, "batch_on_host", 0) or 0)
    if host > 1 or (host and dev.type == "cuda"):
        obs = {k: HostRows(torch.as_tensor(np.concatenate([s["obs"][k] for s in segs])), dev) for k in OBS_KEYS}
    else:
        obs = {k: torch.as_tensor(np.concatenate([s["obs"][k] for s in segs]), device=dev) for k in OBS_KEYS}
    act = torch.as_tensor(np.concatenate([s["act"] for s in segs]), device=dev)
    old_logp = torch.as_tensor(np.concatenate([s["logp"] for s in segs]), device=dev).float()
    mask = torch.as_tensor(np.unpackbits(np.concatenate([s["mask"] for s in segs]), axis=1)[:, :n_actions].astype(bool),
                           device=dev)
    advs, rets = zip(*(gae(s["rew"], s["val"], s["done"], s["last_val"], s["t_ms"], s["t_end"], a.gamma, a.lam)
                       for s in segs))
    adv, ret = np.concatenate(advs), np.concatenate(rets)
    adv_sd = float(adv.std() + 1e-8)
    adv = (adv - adv.mean()) / adv_sd
    adv, ret = torch.as_tensor(adv, device=dev).float(), torch.as_tensor(ret, device=dev).float()
    val_roll = torch.as_tensor(np.concatenate([s["val"] for s in segs]), device=dev).float()   # (V(s) as played)
    n = len(act)
    # (--aux-damage: each decision's tower health lost in the next 30 s, NaN where unknown; its
    # prediction's first-pass error and the targets' spread, for the log: [sq error, n, sum, sum sq])
    dmg_on = getattr(a, "aux_damage", 0.0) > 0 and getattr(net, "dmg", None) is not None
    if dmg_on:
        dmg = torch.as_tensor(np.concatenate([s.get("dmg", np.full(len(s["act"]), np.nan, np.float32)) for s in segs]),
                              device=dev).float()
        d_sum = [0.0, 0, 0.0, 0.0]
    dealt_on = getattr(a, "aux_dealt", 0.0) > 0 and getattr(net, "dealt", None) is not None
    if dealt_on:                        # (--aux-dealt: the same for the opponent's towers)
        dealt = torch.as_tensor(np.concatenate([s.get("dealt", np.full(len(s["act"]), np.nan, np.float32)) for s in segs]),
                                device=dev).float()
        e_sum = [0.0, 0, 0.0, 0.0]
    # (--aux-next: each decision's answer for the opponent's next-play guess, -1 where none; its
    # first-pass numbers for the log: [cross-entropy sum, right, n], and the answers seen, to measure
    # it against always guessing the commonest)
    nxt_on = getattr(a, "aux_next", 0.0) > 0 and getattr(net, "nxt", None) is not None
    if nxt_on:
        nxt = torch.as_tensor(np.concatenate([s.get("nxt", np.full(len(s["act"]), -1, np.int16)) for s in segs]).astype(np.int64),
                              device=dev)
        x_sum = [0.0, 0.0, 0]
    # (--aux-where / --aux-when: each decision's answers, -1 where none, and their first-pass numbers
    # [cross-entropy sum, right, n] - learned and measured on the real rows only: a mirrored row's lane
    # would be the other one)
    ww = {}
    for key, out, w_ in (("where", "nwhere", getattr(a, "aux_where", 0.0)), ("when", "nwhen", getattr(a, "aux_when", 0.0))):
        if w_ > 0 and getattr(net, "nxt_" + key, None) is not None:
            ww[key] = (w_, torch.as_tensor(np.concatenate([s.get(out, np.full(len(s["act"]), -1, np.int8)) for s in segs])
                                           .astype(np.int64), device=dev), [0.0, 0.0, 0])
    # (the win prediction's first-pass error and its targets' spread, logged the same way as the
    # damage prediction's: [sq error, n, sum, sum sq])
    v_sum = [0.0, 0, 0.0, 0.0]
    # each decision's deck, for the per-deck learning numbers (decks[K]: none recorded)
    decks = sorted({x for s in segs for x in s.get("deck", ()) if x})
    K = len(decks)
    a._n_decks = K + 1                  # (card_term's deck count, known ahead)
    did = torch.as_tensor(np.concatenate([[decks.index(x) if x else K for x in s["deck"]] if s.get("deck")
                                           else np.full(len(s["act"]), K) for s in segs]).astype(np.int64), device=dev)
    sums_all = torch.zeros(5, K + 1, device=dev)     # entropy, choice entropy, value loss, policy loss, count
    sums_first = torch.zeros(3, K + 1, device=dev)   # (first pass) KL, clipped, count
    # the two learning numbers as shares (user 2026-12-09): how far the chance of each move it made
    # moved (first pass, beside the KL), and, on the later passes, the push each move got counted by
    # how much better or worse it went (|advantage|): the part that moved its chance the right way
    sums_more = torch.zeros(3, K + 1, device=dev)    # |ratio - 1| (first pass), right-way |adv|, all |adv|
    sums_place = torch.zeros(len(getattr(a, "places", None) or {}), 2, K + 1, device=dev)   # place_sums
    from rl.env import CELLS
    sums_calm = torch.zeros(2 + CELLS, device=dev)                                             # calm_tile_sums
    calm_ons = []                                                                              # calm_tile_term pushed
    ab_lows = []                                                                               # ability_term: decks under its floor
    sums_ab = torch.zeros(2, device=dev)                                                       # its chance to press, where it could
    # (first pass) each card's chance of being played by deck, on the decisions where it was in hand and
    # playable: [play chance, decisions] x (deck, card id), for the cards under the floor by deck
    n_ids = max(getattr(a, "card_names", None) or {0: None}) + 1
    sums_card = torch.zeros(2, (K + 1) * n_ids, device=dev)
    stats = []
    too_far = False
    # --half: the pass through the network in half precision (16-bit numbers; the losses stay in
    # full). Nothing may be learned from a signal that half precision got wrong (user 2026-12-07),
    # so it is compared with full precision before anything is learned, and any minibatch that
    # differs (a number gone wrong, or a learning signal that points elsewhere: HALF_COS) ends
    # half precision for the session:
    # - at a start's first update on a whole minibatch (its first rows). One that fails is saved
    #   with the network (a._half_dump: the run's half_check_fail.pt) and two more are compared
    #   (rows drawn at random), only to tell a single odd minibatch from a pass that is off
    #   everywhere: about 1 start in 50 met one (2 of run3's 95), the cause not found yet
    # - at every --half-audit'th update after it on HALF_AUDIT_ROWS rows drawn at random, once each
    #   way (logged as half_audit: the two signals' cosine)
    # A failed check: that update learns in full precision (nothing is learned from the half-precision
    # signal), and the next is back in half precision and checked the same way before it learns
    # (user 2026-12-14). A pass that is really off fails every check, so every update runs in full.
    # With --half-audit 0 nothing would check the next ones: a failed first check keeps full
    # precision for the session then.
    # Only the rows compared are known to match: checking every minibatch would cost what full
    # precision costs. --half 0 is the setting with nothing to check.
    half = (bool(getattr(a, "half", 0)) and (dev.type == "cuda" or a.half == 2)      # (2: off the GPU too, for the tests)
            and not getattr(a, "_half_off", False))
    scaler = getattr(a, "_scaler", None)

    def compare(idx, reps):
        ob = {k_: obs[k_][idx].float() if obs[k_].dtype == torch.float16 else obs[k_][idx] for k_ in OBS_KEYS}
        ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
        # (the comparison's full-precision passes with the core worked out again on the way back, as
        # full-precision learning does below: 2026-12-10 at 24266 an audit's comparison ran them with
        # the core kept, the peak went to 2.6 GB and the card spilled 1.6 GB into system memory;
        # the same numbers either way)
        was = net.core_checkpoint
        net.core_checkpoint = dev.type == "cuda"
        try:
            chk = half_check(net, scaler, ob, mask[idx], act[idx], old_logp[idx], adv[idx], ret[idx], a, reps)
        except Exception as e:                  # noqa: BLE001 (full precision still works)
            chk = {"finite": False, "error": f"{type(e).__name__}: {e}"[:200]}
        ok = bool(chk.get("finite")) and chk.get("grad_cos", 0.0) >= HALF_COS
        if chk.get("finite") and not ok:
            # (under HALF_COS: is half precision further from full than full precision is from itself
            # one learning step away? Not further: the tile head's own jump (a ReLU at 0), which full
            # precision takes too between minibatches - half stays on, logged as a kink. Further: it
            # really differs, and the learning step goes to full precision for the session)
            lrs = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
            try:
                chk["full_nudged"] = step_nudge_cos(net, ob, mask[idx], act[idx], old_logp[idx], adv[idx], ret[idx], a, lrs,
                                                    live=chk.get("live"))
            except Exception as e:              # noqa: BLE001 (then it stands as a failure)
                chk["full_nudged"] = f"{type(e).__name__}: {e}"[:120]
            ref = chk["full_nudged"]
            if isinstance(ref, list) and ref and chk["grad_cos"] >= min(ref) - KINK_MARGIN:
                ok = chk["kink"] = True
        chk.pop("live", None)                   # (a tensor: not for the log)
        net.core_checkpoint = was
        return ok, chk, ob

    def keep(chk, ob, idx, **more):
        dump = getattr(a, "_half_dump", None)
        if not dump:
            return
        try:
            torch.save({"net": {k_: v.detach().cpu() for k_, v in net.state_dict().items()},
                        "ob": {k_: v.cpu() for k_, v in ob.items()}, "m": mask[idx].cpu(), "act": act[idx].cpu(),
                        "old": old_logp[idx].cpu(), "adv": adv[idx].cpu(), "ret": ret[idx].cpu(),
                        "clip": a.clip, "vf": a.vf, "check": chk, **more}, dump)
            chk["saved"] = str(dump)
        except Exception as e:                  # noqa: BLE001 (the look at it is a nicety)
            chk["saved"] = f"not saved: {type(e).__name__}"
    if half and scaler is None:
        scaler = a._scaler = torch.amp.GradScaler(dev.type)
        a._half_updates = 0
        idx = torch.arange(min(n, a.minibatch), device=dev)
        ok, chk, ob = compare(idx, 3)
        if not ok:
            keep(chk, ob, idx, first_rows=True)
            chk["again"] = [compare(torch.randperm(n, device=dev)[:a.minibatch], 3)[1] for _ in range(2)]
            half = False
            a._half_off = int(getattr(a, "half_audit", 1) or 0) <= 0
        opt.zero_grad()
        a._half_check = chk
        print(f"half precision check: {chk}" + ("" if half else " -> staying in full precision"), flush=True)
    elif half:
        a._half_updates = getattr(a, "_half_updates", 0) + 1
        every = int(getattr(a, "half_audit", 1) or 0)
        if every > 0 and a._half_updates % every == 0:
            idx = torch.randperm(n, device=dev)[:min(a.minibatch, HALF_AUDIT_ROWS)]
            ok, chk, ob = compare(idx, 1)
            opt.zero_grad()
            a._half_audit = chk.get("grad_cos")
            if chk.get("kink"):                 # (logged with the update: half_check)
                chk["audit"] = True
                a._half_check = chk
                print(f"half precision audit: {chk} -> no further from full precision than full precision is "
                      "from itself one learning step away: staying in half", flush=True)
            if not ok:
                keep(chk, ob, idx, audit=True)
                chk["audit"] = True
                half, a._half_check = False, chk
                print(f"half precision audit: {chk} -> this update in full precision, half again from the next",
                      flush=True)
    # Learning in full precision on the GPU (after a failed half-precision check, or --half 0): the
    # attention core's in-between results are worked out again on the way back instead of kept
    # (ClashNet.core_checkpoint: the same numbers). Full precision keeps twice the bytes, and on
    # the 4 GB card that was more than it holds: 2026-12-10 at 24169 an audit failed, the learning
    # step's peak went 2.0 -> 2.4-2.6 GB, the card filled and ~2.3 GB spilled into system memory,
    # and learning took 76-108 s instead of 14. A 1,024-row full-precision pass keeps 1,267 MB for
    # the way back, 656 MB with the core recomputed (measured on that minibatch, CPU).
    # (--core-recompute: the same in half precision too. 2026-12-20: every learning step filled the 4 GB
    # card and spilled 500-880 MB into system memory beside the move server)
    net.core_checkpoint = dev.type == "cuda" and (not half or bool(getattr(a, "core_recompute", 0)))
    if dev.type == "cuda" and not half:
        # (and the memory the comparisons' passes left reserved handed back first: once the card
        # has spilled, blocks kept in system memory are used again update after update)
        torch.cuda.empty_cache()
    # --graph-learn: the network's body recorded for a full minibatch (rl.model.graph_body), once, and
    # checked against the plain pass (graph_check); a learning signal that differs and it is taken out
    if (half and dev.type == "cuda" and getattr(a, "graph_learn", 0) and n >= a.minibatch
            and getattr(net, "_graphed", None) is None and not getattr(a, "_graph_off", False)):
        idx = torch.arange(a.minibatch, device=dev)
        ob = {k: obs[k][idx].float() if obs[k].dtype == torch.float16 else obs[k][idx] for k in OBS_KEYS}
        ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
        try:
            # (the move server paused for the ~2 s of the recording: nothing else on the GPU meanwhile)
            with getattr(a, "_move_lock", None) or contextlib.nullcontext():
                chk = graph_check(net, scaler, ob, mask[idx], act[idx], old_logp[idx], adv[idx], ret[idx], a)
        except Exception as e:                  # noqa: BLE001 (the plain pass still works)
            chk = {"finite": False, "error": f"{type(e).__name__}: {e}"[:300]}
        opt.zero_grad()
        if not chk.get("finite") or chk.get("grad_cos", 0.0) < 0.9999:
            net._graphed, a._graph_off = None, True
        a._graph_check = chk
        print(f"recorded learning pass check: {chk}" + ("" if net._graphed is not None else " -> plain passes"),
              flush=True)
    # --teach: the kept labels (rl/teach.py), on the device; their lesson goes into each minibatch
    # (each label once per pass, spread over the pass's minibatches)
    teach_all = getattr(a, "_teach_rows", None) or []
    teach = [r for r in teach_all if r.get("kind", "tile") != "choice"]
    teach_on = bool(teach) and getattr(a, "teach_weight", 0.0) > 0
    teach_out = {}
    # --teach-choice: the move-choice labels, their ranking lesson on kinds of move (choice_lesson)
    chosen = [r for r in teach_all if r.get("kind") == "choice"]
    c_on = bool(chosen) and getattr(a, "teach_choice_weight", 0.0) > 0
    c_sum = [0.0, 0]
    if c_on:
        c_ob = {k: torch.as_tensor(np.stack([r["obs"][k] for r in chosen]), device=dev) for k in OBS_KEYS}
        c_mask = torch.as_tensor(np.unpackbits(np.stack([r["mask"] for r in chosen]), axis=1)[:, :n_actions].astype(bool),
                                 device=dev)
        c_float = lambda ix: {k: (v[ix].float() if v.dtype == torch.float16 else v[ix]) for k, v in c_ob.items()}  # noqa: E731
        c_graded = getattr(a, "teach_choice_mode", "rank") == "graded"
        if c_graded:
            # (--teach-choice-mode graded: as tiles' graded lessons, over kinds of move - same shrink, cap, beta)
            cp = [choice_graded_target(r, getattr(a, "teach_shrink", 1.0), getattr(a, "teach_zmax", 3.0)) for r in chosen]
        else:
            cp = [choice_pairs(r, getattr(a, "teach_pair_z", 3.0)) for r in chosen]
        c_learn = [i for i, p in enumerate(cp) if p is not None]
        c_fresh = [i for i, r in enumerate(chosen) if r.get("fresh")]
        if c_fresh:
            # (measured on the move-choice labels new this update, before any step: as for tiles)
            with torch.no_grad():
                ix = torch.as_tensor(c_fresh, device=dev)
                c_lg = net(c_float(ix), c_mask[ix])[0]
                g, _ = group_logodds(c_lg, c_mask[ix])
                # (as log-probabilities: the kind of move's share of the network's odds)
                g = (g - torch.logsumexp(c_lg.float().masked_fill(~c_mask[ix], -1e4), 1, keepdim=True)).cpu()
            pairs, c_n, c_quiet, c_gain = [0, 0], 0, 0, []
            for j, i in enumerate(c_fresh):
                r = chosen[i]
                lp = [float(g[j, x]) for x in r["groups"]]
                if c_graded and getattr(a, "teach_anchor", 0) and "anchor" not in r:
                    r["anchor"] = lp          # (its kinds' log-odds before learning: the fixed starting point)
                same, n_p = pair_order(lp, r["scores"], r.get("se"), getattr(a, "teach_z", 2.0), r.get("dse"))
                pair_gain(r, c_gain)
                pairs[0] += same
                pairs[1] += n_p
                if cp[i] is not None and not c_graded:
                    for h, l_ in zip(cp[i][0], cp[i][1]):
                        c_n += 1
                        c_quiet += float(g[j, h] - g[j, l_]) >= getattr(a, "teach_margin", 0.5)
                if getattr(a, "_teach_file", None):
                    with open(a._teach_file, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"kind": "choice", "version": r["version"], "cands": r["cands"],
                                             "groups": r["groups"], "scores": [round(x, 4) for x in r["scores"]],
                                             "se": [round(x, 4) if math.isfinite(x) else None for x in r.get("se", [])],
                                             "taught": cp[i] is not None, "best": r["best"], "picked": r["picked"],
                                             "seconds": r["seconds"], "lp": [round(x, 3) for x in lp],
                                             # (the cards in hand, by slot: which card each "card" candidate was -
                                             # user 2026-12-10, rarely played cards)
                                             "hand": [a._card_names[int(c)] if 0 < int(c) < len(a._card_names) else None
                                                      for c in r["obs"]["hand"][:4]] if getattr(a, "_card_names", None) else None}) + "\n")
            from rl.env import PLAY_BASE
            teach_out["teach_c_graded"] = round(float(np.mean([cp[i] is not None for i in c_fresh])), 4)
            # (logged only: how unlikely it found the search's best kind of move - its share of all its
            # odds - before learning from it, as teach_ce for tiles; falling = it picks up what the search finds)
            c_ce = [-float(g[j, r["groups"][r["cands"].index(r["best"])]])
                    for j, r in ((j, chosen[i]) for j, i in enumerate(c_fresh)) if r["best"] in r["cands"]]
            if c_ce:
                teach_out["teach_c_ce"] = round(float(np.mean(c_ce)), 4)
            if pairs[1]:
                teach_out["teach_c_pairs"], teach_out["teach_c_pairs_n"] = round(pairs[0] / pairs[1], 4), pairs[1]
            if c_gain:
                teach_out["teach_c_pair_se"] = round(float(np.median(c_gain)), 4)
            if c_n:
                teach_out["teach_c_quiet"] = round(c_quiet / c_n, 4)
            # (logged only: how often the search's best kind of move is a card play, and the network's pick;
            # watch for a lesson that makes it play too much - HastyCR's search at waits did)
            teach_out["teach_c_best_play"] = round(float(np.mean([chosen[i]["best"] >= PLAY_BASE for i in c_fresh])), 4)
            teach_out["teach_c_picked_play"] = round(float(np.mean([chosen[i]["picked"] >= PLAY_BASE for i in c_fresh])), 4)
            # (the ones aimed at low elixir apart: how often the search's best there is still a card play)
            low = [i for i in c_fresh if chosen[i].get("aim") == "low"]
            if low:
                teach_out["teach_c_low_best_play"] = round(float(np.mean([chosen[i]["best"] >= PLAY_BASE for i in low])), 4)
                teach_out["teach_c_low_n"] = len(low)
            teach_out["teach_c_moved"] = round(float(np.mean([chosen[i]["best"] != chosen[i]["picked"] for i in c_fresh])), 4)
            teach_out["teach_c_search_s"] = round(float(np.mean([chosen[i]["seconds"] for i in c_fresh])), 2)
            teach_out["teach_c_new"] = len(c_fresh)
        teach_out["teach_c_kept"], teach_out["teach_c_learn"] = len(chosen), len(c_learn)
        c_on = bool(c_learn)
        c_anc = None
        if c_on and c_graded:
            kk = max(len(cp[i][0]) for i in c_learn)
            cg = np.zeros((len(c_learn), kk), np.int64)
            cz = np.zeros((len(c_learn), kk), np.float32)
            cok = np.zeros((len(c_learn), kk), bool)
            anc = np.zeros((len(c_learn), kk), np.float32)
            has = np.zeros(len(c_learn), bool)
            for j, i in enumerate(c_learn):
                gs_, z_ = cp[i]
                cg[j, :len(gs_)], cz[j, :len(gs_)], cok[j, :len(gs_)] = gs_, z_, True
                v = chosen[i].get("anchor")
                if getattr(a, "teach_anchor", 0) and v is not None:
                    anc[j, :len(v)], has[j] = v, True
            c_tw = (torch.as_tensor(cg, device=dev), torch.as_tensor(cz, device=dev), torch.as_tensor(cok, device=dev))
            c_learn_t = torch.as_tensor(c_learn, device=dev, dtype=torch.long)
            if has.any():
                c_anc = (torch.as_tensor(anc, device=dev), torch.as_tensor(has, device=dev))
                # (logged: how much of their nudges the labels learned from in earlier updates have made)
                old = [j for j, i in enumerate(c_learn) if has[j] and not chosen[i].get("fresh")]
                if old:
                    ox = torch.as_tensor(old, device=dev)
                    with torch.no_grad():
                        oi = c_learn_t[ox]
                        moved, nudge = choice_graded_progress(net(c_float(oi), c_mask[oi])[0], c_mask[oi], c_tw[0][ox],
                                                              c_tw[1][ox], c_tw[2][ox], getattr(a, "teach_beta", 1.0),
                                                              c_anc[0][ox], c_anc[1][ox])
                    if float(nudge.sum()) > 1e-9:
                        teach_out["teach_c_done"] = round(float(moved.sum() / nudge.sum()), 4)
                        teach_out["teach_c_done_parts"] = [round(float(moved.sum()), 6), round(float(nudge.sum()), 6)]
        elif c_on:
            pp = max(len(cp[i][0]) for i in c_learn)
            ch_hi = np.zeros((len(c_learn), pp), np.int64)
            ch_lo = np.zeros((len(c_learn), pp), np.int64)
            ch_w = np.zeros((len(c_learn), pp), np.float32)              # (0: padding)
            for j, i in enumerate(c_learn):
                hi, lo, w = cp[i]
                ch_hi[j, :len(hi)], ch_lo[j, :len(hi)], ch_w[j, :len(hi)] = hi, lo, w
            c_tw = (torch.as_tensor(ch_hi, device=dev), torch.as_tensor(ch_lo, device=dev), torch.as_tensor(ch_w, device=dev))
            c_learn_t = torch.as_tensor(c_learn, device=dev, dtype=torch.long)
    if teach_on:
        t_ob = {k: torch.as_tensor(np.stack([r["obs"][k] for r in teach]), device=dev) for k in OBS_KEYS}
        t_mask = torch.as_tensor(np.unpackbits(np.stack([r["mask"] for r in teach]), axis=1)[:, :n_actions].astype(bool),
                                 device=dev)
        t_best = torch.as_tensor([r["best"] for r in teach], device=dev)
        fresh = [i for i, r in enumerate(teach) if r.get("fresh")]
        tw = [lesson_target(r, getattr(a, "teach_z", 2.0)) for r in teach]
        graded = getattr(a, "teach_mode", "sure") == "graded"
        ranked = getattr(a, "teach_mode", "sure") == "rank"
        if ranked:
            # (--teach-mode rank: each search's clear pairs - better tile above worse - until it ranks them so)
            rp = [rank_pairs(r, getattr(a, "teach_pair_z", 3.0)) for r in teach]
            learn = [i for i, p in enumerate(rp) if p is not None]
            t_tw = None
            if learn:
                pp = max(len(rp[i][0]) for i in learn)
                rk_hi = np.zeros((len(learn), pp), np.int64)
                rk_lo = np.zeros((len(learn), pp), np.int64)
                rk_w = np.zeros((len(learn), pp), np.float32)            # (0: padding)
                for j, i in enumerate(learn):
                    hi, lo, w = rp[i]
                    rk_hi[j, :len(hi)], rk_lo[j, :len(hi)], rk_w[j, :len(hi)] = hi, lo, w
                t_tw = (torch.as_tensor(rk_hi, device=dev), torch.as_tensor(rk_lo, device=dev),
                        torch.as_tensor(rk_w, device=dev))
        elif graded:
            # (--teach-mode graded: every search with a gap past the noise teaches, over its searched tiles)
            gz = [graded_target(r, getattr(a, "teach_shrink", 1.0), getattr(a, "teach_zmax", 3.0)) for r in teach]
            learn = [i for i, g in enumerate(gz) if g is not None]
            t_tw = None
            if learn:
                kk = max(len(gz[i][0]) for i in learn)
                cells = np.zeros((len(learn), kk), np.int64)
                zz = np.zeros((len(learn), kk), np.float32)
                ok = np.zeros((len(learn), kk), bool)
                for j, i in enumerate(learn):
                    c, z = gz[i]
                    cells[j, :len(c)], zz[j, :len(c)], ok[j, :len(c)] = c, z, True
                t_tw = (torch.as_tensor(cells, device=dev), torch.as_tensor(zz, device=dev),
                        torch.as_tensor(ok, device=dev))
        else:
            learn = [i for i, w in enumerate(tw) if w is not None]      # (the labels that teach)
            t_tw = torch.as_tensor(np.stack([tw[i] for i in learn]), device=dev) if learn else None
        t_learn = torch.as_tensor(learn, device=dev, dtype=torch.long)
        t_float = lambda ix: {k: (v[ix].float() if v.dtype == torch.float16 else v[ix]) for k, v in t_ob.items()}  # noqa: E731
        if fresh:
            # (measured on the labels new this update, before any step learns from them: how often
            # the network's top tile for the card is already the search's, and the lesson's loss)
            with torch.no_grad():
                ix = torch.as_tensor(fresh, device=dev)
                f_logits = net(t_float(ix), t_mask[ix])[0]
                ce, agree = tile_lesson(f_logits, t_mask[ix], t_best[ix])
                # each candidate's log-odds among the card's legal tiles, before learning from it: for
                # the pairs measure and the teach file (a look at the labels)
                from rl.env import CELLS, PLAY_BASE
                lps, pairs, t_gain = [], [0, 0], []
                for j, i in enumerate(fresh):
                    r = teach[i]
                    sl = (r["best"] - PLAY_BASE) // CELLS
                    blk = f_logits[j, PLAY_BASE + sl * CELLS:PLAY_BASE + (sl + 1) * CELLS].float()
                    blk = blk.masked_fill(~t_mask[ix[j], PLAY_BASE + sl * CELLS:PLAY_BASE + (sl + 1) * CELLS], -1e4)
                    lps.append((sl, torch.log_softmax(blk, 0).cpu()))
                    if getattr(a, "teach_anchor", 0) and "anchor" not in r:
                        # (--teach-anchor: its odds for the searched tiles now, before learning from them,
                        # kept with the label as its graded lesson's fixed starting point)
                        r["anchor"] = [float(lps[-1][1][c - PLAY_BASE - sl * CELLS]) for c in r["cands"]]
                    p_same, p_n = pair_order([float(lps[-1][1][c - PLAY_BASE - sl * CELLS]) for c in r["cands"]],
                                             r["scores"], r.get("se"), getattr(a, "teach_z", 2.0), r.get("dse"))
                    pair_gain(r, t_gain)
                    pairs[0] += p_same           # (not n or ok: n is the batch's size, used below)
                    pairs[1] += p_n
                if getattr(a, "_teach_file", None):
                    with open(a._teach_file, "a", encoding="utf-8") as fh:
                        for (sl, lp), i in zip(lps, fresh):
                            r = teach[i]
                            fh.write(json.dumps({"version": r["version"], "cands": r["cands"], "scores": [round(x, 4) for x in r["scores"]],
                                                 "se": [round(x, 4) if math.isfinite(x) else None for x in r.get("se", [])],
                                                 "taught": tw[i] is not None, "kinds": r.get("kinds"),
                                                 "best": r["best"], "picked": r["picked"], "seconds": r["seconds"],
                                                 "lp": [round(float(lp[c - PLAY_BASE - sl * CELLS]), 3) for c in r["cands"]],
                                                 "top": int(lp.argmax()) + PLAY_BASE + sl * CELLS}) + "\n")
            teach_out["teach_sure"] = round(float(np.mean([tw[i] is not None for i in fresh])), 4)
            # (--teach-tile-fall: the searches at its plays shortly before a tower fell, apart: how many,
            # and how often the search's best tile wasn't its own)
            fall = [i for i in fresh if teach[i].get("aim") == "fall"]
            if fall:
                teach_out["teach_fall_n"] = len(fall)
                teach_out["teach_fall_moved"] = round(float(np.mean([teach[i]["best"] != teach[i]["picked"] for i in fall])), 4)
            # (with random tiles tried besides its top K, --teach-search r: how often the search's best
            # was one of them)
            kb = [(teach[i].get("kinds") or [], teach[i]["cands"].index(teach[i]["best"])
                   if teach[i]["best"] in teach[i]["cands"] else -1) for i in fresh]
            wide = [(k, b) for k, b in kb if any(x != "top" for x in k)]
            if wide:
                teach_out["teach_outside"] = round(float(np.mean([0 <= b < len(k) and k[b] != "top" for k, b in wide])), 4)
            if graded:
                teach_out["teach_graded"] = round(float(np.mean([gz[i] is not None for i in fresh])), 4)
            if ranked:
                # (the share of searches that teach, as for graded lessons; and of their clear pairs, the
                # share it already ranks by the margin: those lessons push nothing)
                teach_out["teach_graded"] = round(float(np.mean([rp[i] is not None for i in fresh])), 4)
                rk_n = rk_quiet = 0
                for (sl, lp), i in zip(lps, fresh):
                    if rp[i] is not None:
                        for h, l_ in zip(rp[i][0], rp[i][1]):
                            rk_n += 1
                            rk_quiet += float(lp[h] - lp[l_]) >= getattr(a, "teach_margin", 0.5)
                if rk_n:
                    teach_out["teach_quiet"] = round(rk_quiet / rk_n, 4)
            if pairs[1]:
                teach_out["teach_pairs"], teach_out["teach_pairs_n"] = round(pairs[0] / pairs[1], 4), pairs[1]
            if t_gain:
                teach_out["teach_pair_se"] = round(float(np.median(t_gain)), 4)
            teach_out.update(teach_agree=round(float(agree.float().mean()), 4), teach_ce=round(float(ce.mean()), 4),
                             teach_moved=round(float(np.mean([r["best"] != r["picked"] for r in (teach[i] for i in fresh)])), 4),
                             teach_search_s=round(float(np.mean([r["seconds"] for r in (teach[i] for i in fresh)])), 2))
        teach_out["teach_kept"], teach_out["teach_learn"] = len(teach), len(learn)
        t_anc = None
        if graded and learn and getattr(a, "teach_anchor", 0):
            anc = np.zeros((len(learn), t_tw[0].shape[1]), np.float32)
            has = np.zeros(len(learn), bool)
            for j, i in enumerate(learn):
                v = teach[i].get("anchor")
                if v is not None:
                    anc[j, :len(v)], has[j] = v, True
            t_anc = (torch.as_tensor(anc, device=dev), torch.as_tensor(has, device=dev))
            # (logged: how much of their nudges the labels learned from in earlier updates have made,
            # added up over them - graded_progress; the labels new this update haven't moved yet)
            old = [j for j, i in enumerate(learn) if teach[i].get("anchor") is not None and not teach[i].get("fresh")]
            if old:
                ox = torch.as_tensor(old, device=dev)
                with torch.no_grad():
                    moved, nudge = graded_progress(net(t_float(t_learn[ox]), t_mask[t_learn[ox]])[0], t_mask[t_learn[ox]],
                                                   t_best[t_learn[ox]], t_tw[0][ox], t_tw[1][ox], t_tw[2][ox],
                                                   getattr(a, "teach_beta", 1.0), t_anc[0][ox], t_anc[1][ox])
                if float(nudge.sum()) > 1e-9:
                    teach_out["teach_done"] = round(float(moved.sum() / nudge.sum()), 4)
                    # (and its two sums: the viewer adds them over its window before dividing - an
                    # update with one or two old labels has a tiny nudge, and its share alone swung
                    # to -500% and pulled a 20-update average of shares under 0, 2026-12-10)
                    teach_out["teach_done_parts"] = [round(float(moved.sum()), 6), round(float(nudge.sum()), 6)]
        teach_on = bool(learn)
        teach_sum = [0.0, 0]
    t_prep = lap()                              # (the batch put together and copied to the device)
    # (measured only, 2026-12-04) which waits it took, with a card or ability to use and without
    # (wait_counts: every update), and how far the policy about to learn is from the one that
    # played these battles before any step is taken (gap_probe: every 2nd update)
    probe = {}
    try:
        probe.update(wait_counts(act, mask))
        past = a.__dict__.setdefault("_past_nets", collections.deque(maxlen=GAP_VERSIONS))
        a._gap_n = getattr(a, "_gap_n", -1) + 1
        # (every update for the first 6 after a start: the first batch has no update beside it, the
        # second has one but is played with the same weights)
        if (a._gap_n < 6 or a._gap_n % 2 == 0) and not getattr(a, "_gap_off", False):
            if past and getattr(a, "_gap_net", None) is None:
                # (the damage-taken prediction's last output is still attached to the last learning
                # step: a copy of the network can't be made while it is held, and that turned this
                # probe off from each start's second update, 22088-22350 - nothing reads it here)
                if getattr(net, "last_dmg", None) is not None:
                    net.last_dmg = None
                if getattr(net, "last_dealt", None) is not None:
                    net.last_dealt = None
                for k_ in ("last_next", "last_where", "last_when"):    # (--aux-next, -where, -when: the same)
                    if getattr(net, k_, None) is not None:
                        setattr(net, k_, None)
                a._gap_net = copy.deepcopy(net)         # (its own weights: see gap_probe)
            when = None
            if all("wall" in s for s in segs):
                when = torch.as_tensor(beside_update(np.concatenate([s["wall"] for s in segs]),
                                                     getattr(a, "_batch_times", None), getattr(a, "_upd_marks", None)),
                                       device=dev)
            t_dec = torch.as_tensor(np.concatenate([s["t_ms"] for s in segs]), device=dev)
            probe.update(gap_probe(net, past, obs, mask, act, old_logp, spare=getattr(a, "_gap_net", None),
                                   when=when, t_ms=t_dec))
        # (the weights this update starts from: the ones the battles are played with until it ends.
        # Kept in normal memory, copied into the probe's own network when compared: nothing of the
        # probe's stays on the 4 GB GPU between updates but that network)
        past.appendleft({k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()})
    except Exception as e:                      # noqa: BLE001 (a measurement must never stop training)
        a._gap_off = f"{type(e).__name__}: {e}"[:200]
        print(f"gap probe off ({a._gap_off})", file=sys.stderr, flush=True)
    if getattr(a, "_gap_off", False):
        probe["gap_off"] = str(a._gap_off)      # (in the log every update, and a problem line: never silently off)
    t_probe = lap()
    m_prep = time.time() - t_probe              # (beside_update's marks: this update's batch was on the GPU then)
    # --mirror: some decisions learned a second time mirrored left-right (rl/mirror.py), as extra rows
    # in the minibatches of both passes (same minibatch size, more minibatches). Each minibatch holds
    # its real rows first and its mirrored ones after, split where the CPU already knows (no waits on
    # the GPU: the first version's per-row masks stalled the GPU it shares with the battles, learning
    # 15 -> ~40 s, 2026-12-13). A mirrored row's chance before learning is its own on the first pass
    # (as the real rows' is about the network as it is), and its push counts --mirror-weight (1: as a
    # real one; user 2026-12-13 - weighting each by min(1, p(mirrored move) / p(real move)) left it at
    # ~35% and the lane numbers flat: the moves to learn counted least). That ratio is still measured
    # (mirror_w: the viewer's Lane symmetry). The value learns the same return for both (the game
    # is left-right symmetric). Measures (per-deck numbers, placements, predictions) stay on real rows.
    n_real, mir_on, mir_out = n, False, {}
    m_weight = float(getattr(a, "mirror_weight", 1.0))   # (each mirrored lesson's push against a real one's)
    m_good = bool(getattr(a, "mirror_good", False))
    m_bad = float(getattr(a, "mirror_bad", 1.0))         # (how much a mirrored move that went badly counts)
    m_ratio = bool(getattr(a, "mirror_ratio", False))    # (--mirror-ratio: each also by min(1, p(mirrored) / p(real)))
    m_sum = torch.zeros(3, device=dev)
    m_push = torch.zeros(2, device=dev)
    agree_w = float(getattr(a, "_agree_w", 0.0) or 0.0)       # (--agree, as ramped this update)
    agree_sum = [torch.zeros((), device=dev), 0]
    if agree_w > 0:
        from rl.mirror import mirror_mask as _ag_mask, mirror_obs as _ag_obs, slot_corner as _ag_corner
        from rl.env import PLAY_BASE as _ag_pb       # (own names: an import makes a name local to the whole function)
    m_gap = torch.zeros(7, device=dev)
    mir = float(getattr(a, "mirror", 0.0) or 0.0)
    if mir > 0 and getattr(a, "_mirror_corner", None) is not None and n:
        from rl.mirror import mirror_act, mirror_mask, mirror_obs, slot_corner
        from rl.env import ABILITY as _ab, PLAY_BASE as _pb   # (local names further down this function)
        rng_m = np.random.default_rng()
        act_np = act.long().cpu().numpy()

        def draw(pool_, share):
            k_ = len(pool_) if share >= 1 else int(round(len(pool_) * share))
            return rng_m.choice(pool_, k_, replace=False) if k_ < len(pool_) else pool_
        if getattr(a, "mirror_on", "plays") == "plays":
            key_ = (act_np >= _pb) | (act_np == _ab) | (act_np == _ab + 1)    # (tile plays and ability presses)
            pick_np = draw(np.flatnonzero(key_), mir)
            rest_ = float(getattr(a, "mirror_rest", 0.0) or 0.0)
            if rest_ > 0:
                pick_np = np.concatenate([pick_np, draw(np.flatnonzero(~key_), rest_)])
        else:
            pick_np = draw(np.arange(n), mir)
        k_m = len(pick_np)
        mpick = torch.as_tensor(np.sort(pick_np), device=dev)
        mcor = slot_corner(obs["hand"][mpick], obs["cycle"][mpick], a._mirror_corner.to(dev), a._mirror_id)
        mact, m_ok = mirror_act(act[mpick], mcor)
        mmask = mirror_mask(mask[mpick], mcor)
        m_ok = m_ok & mmask.gather(1, mact[:, None])[:, 0]     # (its mirror must be a legal move there)
        keep = m_ok.nonzero().flatten()                         # (one wait, here, before the passes)
        mpick, mact, mmask = mpick[keep], mact[keep], mmask[keep]
        n_m = len(mpick)
        if n_m:
            mir_on = True
            act = torch.cat([act, mact.to(act.dtype)])
            mask = torch.cat([mask, mmask])
            old_logp = torch.cat([old_logp, old_logp.new_zeros(n_m)])   # (filled on the first pass)
            real_lp = old_logp[mpick]                                   # (the real move's, when played)
            m_wt = torch.ones(n_m, device=dev)                          # (each mirrored row's weight)
            m_play = mact >= _pb            # (Lane symmetry counts card plays only: a mirrored wait or
                                            # ability press is the same move, so it scores ~100%)
            from rl.env import CELLS as _cells, W as _w
            m_right = (((mact - _pb).clamp(min=0) % _cells) % _w) >= _w // 2   # (mirrored play on its right half)
            adv, ret, did = torch.cat([adv, adv[mpick]]), torch.cat([ret, ret[mpick]]), torch.cat([did, did[mpick]])
            if dmg_on:
                dmg = torch.cat([dmg, dmg[mpick]])
            if dealt_on:
                dealt = torch.cat([dealt, dealt[mpick]])
            if nxt_on:
                nxt = torch.cat([nxt, nxt[mpick]])
            n = len(act)
        del mmask, mact
        mir_out = {"mirror_rows": int(n_m), "mirror_dropped": int(k_m - n_m)}
    per_pass = (n + a.minibatch - 1) // a.minibatch

    host_on = isinstance(obs[OBS_KEYS[0]], HostRows)
    ahead = [None]                          # (--batch-on-host: the minibatch being handed out, gathered ahead)

    def batches():
        """One pass's minibatches: (index tensor, how many of its rows are real); real rows first.
        --batch-on-host: each minibatch's real rows are gathered in normal memory by a helper thread
        two minibatches ahead, while the GPU learns from the current one (gathering each when it was
        needed made the learning step ~50% slower, 2026-12-14 restart check: 4.3-4.7 s for 2.2-2.9)."""
        perm_np = np.random.permutation(n)
        chunks = []
        for i in range(0, n, a.minibatch):
            ch = perm_np[i:i + a.minibatch]
            if mir_on:
                ch = np.concatenate([ch[ch < n_real], ch[ch >= n_real]])
                chunks.append((ch, int((ch < n_real).sum())))
            else:
                chunks.append((ch, len(ch)))
        if not host_on:
            for ch, n_r in chunks:
                yield torch.as_tensor(ch, device=dev), n_r
            return
        pin = dev.type == "cuda"

        def take(ch):
            ix = torch.from_numpy(np.ascontiguousarray(ch).astype(np.int64))
            out = {k: obs[k].t.index_select(0, ix) for k in OBS_KEYS}
            return {k: v.pin_memory() for k, v in out.items()} if pin else out
        ex = ahead_pool()
        futs = [ex.submit(take, ch[:n_r]) for ch, n_r in chunks[:2]]
        try:
            for j, (ch, n_r) in enumerate(chunks):
                if j + 2 < len(chunks):
                    futs.append(ex.submit(take, chunks[j + 2][0][:chunks[j + 2][1]]))
                ahead[0] = futs[j]
                yield torch.as_tensor(ch, device=dev), n_r
                futs[j] = None
        finally:
            # (a pass left early: its gathers still waiting are dropped, one already running is waited
            # for - the pool outlives the pass, so nothing may still be reading this batch afterwards)
            if ahead[0] is None or any(ahead[0] is f for f in futs):
                ahead[0] = None
            for f in futs:
                if f is not None and not f.cancel():
                    try:
                        f.result()
                    except Exception:
                        pass

    def gather(idx, n_r):
        """A minibatch's observations: its rows past n_r are mirrored copies of real rows (--mirror)."""
        if host_on and ahead[0] is not None:
            real = {k: v.to(dev, non_blocking=True) for k, v in ahead[0].result().items()}
            if n_r == len(idx):
                return real
            src = mpick[idx[n_r:] - n_real]
            mo = mirror_obs({k: obs[k][src] for k in OBS_KEYS})
            return {k: torch.cat([real[k], mo[k].to(real[k].dtype)]) for k in OBS_KEYS}
        if n_r == len(idx):
            return {k: obs[k][idx] for k in OBS_KEYS}
        src = mpick[idx[n_r:] - n_real]
        mo = mirror_obs({k: obs[k][src] for k in OBS_KEYS})
        return {k: torch.cat([obs[k][idx[:n_r]], mo[k].to(obs[k].dtype)]) for k in OBS_KEYS}
    # (measured only: each minibatch's gradient size before the clip - [sum, largest, clipped, count,
    # overflowed], first pass and later ones apart, left on the device - and on the first minibatch of
    # every a.measure_every-th update, the size of each part of the loss's gradient and its share of
    # the push. Added 2026-12-10 to find what makes runs of updates move the policy 3-5x further)
    g_sums = torch.zeros(2, 5, device=dev)
    every_g = max(1, getattr(a, "measure_every", 1))
    grad_parts_now = (getattr(a, "_measure_n", -1) + 1) % every_g == 0
    grad_parts = win_split = None
    for epoch in range(a.epochs):
        if too_far:
            break
        t_perm = torch.as_tensor(np.random.permutation(len(learn)), device=dev) if teach_on else None
        c_perm = torch.as_tensor(np.random.permutation(len(c_learn)), device=dev) if c_on else None
        for i_mb, (idx, n_r) in enumerate(batches()):
            i = i_mb * a.minibatch
            m_rows = len(idx)
            ob = {k: v.float() if v.dtype == torch.float16 else v for k, v in gather(idx, n_r).items()}
            ob["grid"] = ob["grid"].contiguous(memory_format=torch.channels_last)
            ag_first = False
            ag_can = mask[idx][:, _ag_pb:].any(1).nonzero()[:, 0] if agree_w > 0 and n_r == m_rows and i_mb == 0 else []
            if len(ag_can):
                # --agree, once an epoch: --agree-rows of this minibatch's decisions where a card can be
                # played, read as they are and mirrored (rl.mirror) in one small pass; both views pulled
                # toward their mean chances (agree_loss). Learned from here, before the minibatch's own
                # pass, so its memory is handed back first: the learning step's peak stays the same. (In
                # the minibatch's pass, 2026-12-14: learning 2-3x slower in training - the 4 GB card at
                # its edge, the move server beside it, spilled over.) Its gradient adds to the minibatch's
                ag_sel = ag_can[torch.randperm(len(ag_can), device=dev)[:a.agree_rows]]
                ob_a = {k: ob[k][ag_sel] for k in OBS_KEYS}
                ag_cor = _ag_corner(ob_a["hand"], ob_a["cycle"], net.card_corner.to(dev), net.mirror_card)
                ag_m = mask[idx][ag_sel]
                ag_mm = _ag_mask(ag_m, ag_cor)
                mo_a = _ag_obs(ob_a)
                both_a = {k: torch.cat([ob_a[k], mo_a[k].to(ob_a[k].dtype)]) for k in OBS_KEYS}
                both_a["grid"] = both_a["grid"].contiguous(memory_format=torch.channels_last)
                opt.zero_grad()
                with torch.autocast(dev.type, dtype=torch.float16, enabled=half):
                    lg_a, _ = net(both_a, torch.cat([ag_m, ag_mm]))
                for k_ in ("last_dmg", "last_dealt", "last_next", "last_where", "last_when"):
                    if getattr(net, k_, None) is not None:
                        setattr(net, k_, None)          # (not left on the network)
                n_ag = len(ag_sel)
                g_ag = agree_loss(lg_a[:n_ag], ag_m, lg_a[n_ag:], ag_mm, ag_cor)
                l_ag = agree_w * g_ag.mean()
                (scaler.scale(l_ag) if half else l_ag).backward()
                if epoch == 0:
                    agree_sum[0] = agree_sum[0] + g_ag.detach().sum()
                    agree_sum[1] += n_ag
                del lg_a, g_ag, l_ag, both_a, mo_a, ob_a
                ag_first = True
            # --teach: this minibatch's labels (each label once per pass) go through the network in
            # the same pass, as extra rows after the minibatch's own - a pass of their own for one
            # or two situations cost about as much as a whole minibatch's (2026-12-06: ~2,000
            # small GPU calls each, ~1-3 s an update)
            pick = t_perm[(i // a.minibatch)::per_pass] if teach_on else None
            cpick = c_perm[(i // a.minibatch)::per_pass] if c_on else None
            extra, n_tile = [], 0
            if pick is not None and len(pick):
                tix = t_learn[pick]
                extra.append((t_float(tix), t_mask[tix]))
                n_tile = len(tix)
            if cpick is not None and len(cpick):
                cix = c_learn_t[cpick]
                extra.append((c_float(cix), c_mask[cix]))
            if extra:
                f_ob = {k: torch.cat([ob[k]] + [e[0][k] for e in extra]) for k in OBS_KEYS}
                f_ob["grid"] = f_ob["grid"].contiguous(memory_format=torch.channels_last)
                f_mask = torch.cat([mask[idx]] + [e[1] for e in extra])
            else:
                f_ob, f_mask = ob, mask[idx]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=half):
                f_logits, f_v = net(f_ob, f_mask)
            logits, v = f_logits[:m_rows].float(), f_v[:m_rows].float()
            d = masked_dist(logits, mask[idx])
            logp = d.log_prob(act[idx])
            if n_r < m_rows:                    # (--mirror: this minibatch's mirrored rows, see above)
                mi = idx[n_r:] - n_real
                if epoch == 0:                  # (their chance before learning: this first pass's)
                    lm = logp[n_r:].detach()
                    old_logp[idx[n_r:]] = lm
                    m_wt[mi] = torch.exp(lm - real_lp[mi]).clamp(max=1.0)   # (measured: Lane symmetry)
            ad = adv[idx]
            ratio = torch.exp((logp - old_logp[idx]).clamp(max=20.0)).detach()   # (measures only)
            if n_r < m_rows:
                pg_each = torch.cat([ppo_pg(logp[:n_r], old_logp[idx[:n_r]], ad[:n_r], a.clip),
                                     mirror_pg(logp[n_r:], old_logp[idx[n_r:]], ad[n_r:], a.clip,
                                               m_weight * m_wt[mi] if m_ratio else m_weight, m_good, m_bad)])
            else:
                pg_each = ppo_pg(logp, old_logp[idx], ad, a.clip)
            if n_r < m_rows:                    # (push from mirrored moves that went well / badly)
                with torch.no_grad():
                    pu, pd = mirror_push(logp[n_r:].detach(), old_logp[idx[n_r:]], ad[n_r:], a.clip)
                m_push += torch.stack([pu, pd])
            if n_r < m_rows and epoch == 0:     # (measured only: each mirrored lesson judged against the
                with torch.no_grad():           # mirrored situation's own win estimate, V(s) - V(s'))
                    gap = (val_roll[mpick[mi]] - v[n_r:].detach()) / adv_sd
                    a2 = ad[n_r:] + gap
                    pl, rt = m_play[mi], m_right[mi]
                    m_gap += torch.stack([(gap * (pl & rt)).sum(), (pl & rt).float().sum(),
                                          (gap * (pl & ~rt)).sum(), (pl & ~rt).float().sum(),
                                          (a2 * pl).sum(), ((a2 > 0) & pl).float().sum(), pl.float().sum()])
            if n_r < m_rows and epoch == 0:     # (how the mirrored lessons split: went well / badly)
                m_sum += torch.stack([(ad[n_r:] > 0).float().sum(), ad[n_r:].sum(),
                                      ad.new_tensor(float(m_rows - n_r))])
            vl_each = 0.5 * (v - ret[idx]).pow(2)
            if epoch == 0:
                vt = ret[idx][:n_r]
                v_sum[0] = v_sum[0] + (v.detach()[:n_r] - vt).pow(2).sum()
                v_sum[1] += n_r
                v_sum[2] = v_sum[2] + vt.sum()
                v_sum[3] = v_sum[3] + vt.pow(2).sum()
            ent_each = d.entropy()                  # over all actions (logged)
            ch_each = choice_entropy(d.probs)
            # (the win estimate learns from the mirrored rows too: real rows only, 2026-12-13 26714-26800,
            # made it lose ground fast, exam 50% -> 37.5%, training wins vs the frozen AI 48% -> 33%)
            pg, vl, ent, ent_choice = pg_each.mean(), vl_each.mean(), ent_each.mean(), ch_each.mean()
            # The bonus for varied play counts only the choice (wait / ability / which card), not
            # the tile: over the flat action space a card has hundreds of tiles against 7 waits,
            # so the bonus rewarded playing cards as often as possible on scattered tiles, and with
            # almost no wins to learn from it took over (run2: 90 cheap cards a battle). And only
            # below a floor (see entropy_term)
            ent_loss, floor_on = entropy_term(ent_choice, a)
            card_loss, cards_low = card_term(d.probs, ob["hand"], mask[idx], a, did[idx])
            ab_loss, ab_low = ability_term(d.probs, mask[idx], a, ob["deck"])
            ab_lows.append(ab_low)
            save_loss, save_on = save_term(d.probs, mask[idx], a)
            bigf_loss, big_save_low, big_play_low = big_floor_term(d.probs, ob["hand"], mask[idx], a)
            xb_loss, xb_share = xbow_floor_term(d.probs, ob["hand"], mask[idx], a)
            # (measured only while its push is 0: then worked out on the first pass alone, ~11% of a
            # minibatch's time, 2026-12-05; its shares are averages, the same from 1 pass as from 3)
            if epoch == 0 or (getattr(a, "spell_aim_coef", 0.0) and a.spell_aim_floor):
                aim_loss, aims = spell_aim_term(d.probs, ob["grid"], ob["hand"], mask[idx], a)
            else:
                aim_loss, aims = d.probs.new_zeros(()), {}
            csave_loss = card_save_term(d.probs, ob["hand"], mask[idx], a)
            place_loss = place_floor_term(d.probs, ob["hand"], mask[idx], a, ob.get("scalars"))
            calm_loss, calm_on = calm_tile_term(d.probs, ob["hand"], mask[idx], ob["units"], net.card_kind, a)
            calm_ons.append(calm_on)
            loss = (pg + a.vf * vl + a.ent * ent_loss + a.card_coef * card_loss + a.save_coef * save_loss
                    + a.big_floor_coef * bigf_loss + a.xbow_coef * xb_loss + getattr(a, "spell_aim_coef", 0.0) * aim_loss
                    + getattr(a, "card_save_coef", 0.0) * csave_loss + getattr(a, "place_coef_now", 0.0) * place_loss
                    + getattr(a, "calm_tile_coef", 0.0) * calm_loss + getattr(a, "ability_coef", 0.0) * ab_loss)
            parts = None
            if grad_parts_now and grad_parts is None and epoch == 0:
                parts = {"win": pg, "value": a.vf * vl}
                parts["floors"] = loss - parts["win"] - parts["value"]
            if dmg_on and net.last_dmg is not None:
                pred, net.last_dmg = net.last_dmg[:m_rows], None    # (not left on the network: it can't be copied with it)
                d_loss, d_ok = aux_damage_loss(pred, dmg[idx])
                loss = loss + a.aux_damage * d_loss
                if parts is not None:
                    parts["damage"] = a.aux_damage * d_loss
                d_ok = d_ok.clone()
                d_ok[n_r:] = False                  # (measured on the real rows only: --mirror)
                if epoch == 0 and bool(d_ok.any()):
                    tg = dmg[idx][d_ok]
                    d_sum[0] = d_sum[0] + (pred[d_ok].detach().float() - tg).pow(2).sum()
                    d_sum[1] += int(d_ok.sum())
                    d_sum[2] = d_sum[2] + tg.sum()
                    d_sum[3] = d_sum[3] + tg.pow(2).sum()
            if dealt_on and net.last_dealt is not None:
                pred, net.last_dealt = net.last_dealt[:m_rows], None
                e_loss, e_ok = aux_damage_loss(pred, dealt[idx])
                loss = loss + a.aux_dealt * e_loss
                if parts is not None:
                    parts["dealt"] = a.aux_dealt * e_loss
                e_ok = e_ok.clone()
                e_ok[n_r:] = False                  # (measured on the real rows only: --mirror)
                if epoch == 0 and bool(e_ok.any()):
                    tg = dealt[idx][e_ok]
                    e_sum[0] = e_sum[0] + (pred[e_ok].detach().float() - tg).pow(2).sum()
                    e_sum[1] += int(e_ok.sum())
                    e_sum[2] = e_sum[2] + tg.sum()
                    e_sum[3] = e_sum[3] + tg.pow(2).sum()
            for key, (w_, tg_all, sm) in ww.items():
                lg = getattr(net, "last_" + key)
                setattr(net, "last_" + key, None)               # (not left on the network, as last_next)
                if lg is None:
                    continue
                lg, tg = lg[:n_r], tg_all[idx[:n_r]]
                w_loss, w_ok = aux_next_loss(lg, tg)
                loss = loss + w_ * w_loss
                if parts is not None:
                    parts["next_" + key] = w_ * w_loss
                if epoch == 0 and bool(w_ok.any()):
                    sm[0] = sm[0] + w_loss.detach() * int(w_ok.sum())
                    sm[1] = sm[1] + (lg[w_ok].detach().argmax(-1) == tg[w_ok]).sum()
                    sm[2] += int(w_ok.sum())
            if nxt_on and net.last_next is not None:
                g_lg, net.last_next = net.last_next[:m_rows], None  # (not left on the network: it can't be copied with it)
                x_loss, x_ok = aux_next_loss(g_lg, nxt[idx])
                loss = loss + a.aux_next * x_loss
                if parts is not None:
                    parts["next_play"] = a.aux_next * x_loss
                x_ok = x_ok.clone()
                x_ok[n_r:] = False                  # (measured on the real rows only: --mirror)
                if epoch == 0 and bool(x_ok.any()):
                    x_sum[0] = x_sum[0] + x_loss.detach() * int(x_ok.sum())
                    x_sum[1] = x_sum[1] + (g_lg[x_ok].detach().argmax(-1) == nxt[idx][x_ok]).sum()
                    x_sum[2] += int(x_ok.sum())
            if cpick is not None and len(cpick):
                if c_graded:
                    c_ce = choice_graded_lesson(f_logits[m_rows + n_tile:], c_mask[cix], c_tw[0][cpick], c_tw[1][cpick],
                                                c_tw[2][cpick], getattr(a, "teach_beta", 1.0),
                                                *((c_anc[0][cpick], c_anc[1][cpick]) if c_anc is not None else ()))
                else:
                    c_ce = choice_lesson(f_logits[m_rows + n_tile:], c_mask[cix], c_tw[0][cpick], c_tw[1][cpick],
                                         c_tw[2][cpick], getattr(a, "teach_margin", 0.5))
                loss = loss + a.teach_choice_weight * c_ce.sum() / a.minibatch
                if parts is not None:
                    parts["wait_play"] = a.teach_choice_weight * c_ce.sum() / a.minibatch
                c_sum[0] = c_sum[0] + c_ce.detach().sum()
                c_sum[1] += len(cix)
            if pick is not None and len(pick):
                t_rows = f_logits[m_rows:m_rows + n_tile]
                if ranked:
                    t_ce = rank_lesson(t_rows, t_mask[tix], t_best[tix], t_tw[0][pick], t_tw[1][pick],
                                       t_tw[2][pick], getattr(a, "teach_margin", 0.5))
                elif graded:
                    t_ce = graded_lesson(t_rows, t_mask[tix], t_best[tix], t_tw[0][pick], t_tw[1][pick],
                                         t_tw[2][pick], getattr(a, "teach_beta", 1.0),
                                         *((t_anc[0][pick], t_anc[1][pick]) if t_anc is not None else ()))
                else:
                    t_ce, _ = tile_lesson(t_rows, t_mask[tix], t_best[tix], t_tw[pick])
                loss = loss + a.teach_weight * t_ce.sum() / a.minibatch
                if parts is not None:
                    parts["tiles"] = a.teach_weight * t_ce.sum() / a.minibatch
                teach_sum[0] = teach_sum[0] + t_ce.detach().sum()      # (read once, at the end)
                teach_sum[1] += len(tix)
            if parts is not None:
                try:
                    grad_parts = grad_by_part(net, parts, scaler.get_scale() if half else 1.0)
                except Exception as e:      # noqa: BLE001 (a measurement must never stop training)
                    grad_parts = {"off": f"{type(e).__name__}: {e}"[:120]}
                try:                        # (the win part cut by decision: waits / which card / which tile)
                    w_parts, win_split = win_split_parts(logp[:n_r], old_logp[idx[:n_r]], ad[:n_r], act[idx][:n_r],
                                                         d.probs[:n_r], a.clip, m_rows)
                    win_split.update(grad_by_part(net, w_parts, scaler.get_scale() if half else 1.0))
                except Exception as e:      # noqa: BLE001
                    win_split = {"off": f"{type(e).__name__}: {e}"[:120]}
            if not ag_first:                    # (--agree went first: its gradient is kept, added to)
                opt.zero_grad()
            if half:
                # (the loss scaled up on the way back, so small gradients don't round to 0 in 16
                # bits, and scaled down again before the clip; a step with a number gone wrong in
                # it is skipped and the scale lowered)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                still_step(lambda: scaler.step(opt))     # (--still-boost)
                scaler.update()
            else:
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                still_step(opt.step)                     # (--still-boost)
            with torch.no_grad():
                fin = torch.isfinite(gnorm)
                gz = torch.where(fin, gnorm.float(), torch.zeros_like(gnorm, dtype=torch.float32))
                gs = g_sums[min(epoch, 1)]
                gs[0] += gz
                gs[1] = torch.maximum(gs[1], gz)
                gs[2] += (gz > 0.5).float()
                gs[3] += fin.float()
                gs[4] += (~fin).float()
            with torch.no_grad():
                # how far the playing policy is from the one being trained, and how much the clip bites
                kl_each = old_logp[idx] - logp
                clip_each = ((ratio - 1).abs() > a.clip).float()
                kl, clipped = kl_each.mean(), clip_each.mean()
                # the same by deck (added up on the device; read once at the end) - the real rows only
                # (--mirror: the measures are of the battles as played)
                if n_r < m_rows:
                    ri = slice(0, n_r)
                    pr_, ob_, mk_, dd_ = d.probs[ri], {k: v[ri] for k, v in ob.items()}, mask[idx][ri], did[idx][ri]
                    e_, c_, v_, p_, k_, cl_, ra_, ad_ = (ent_each[ri], ch_each[ri], vl_each[ri], pg_each[ri], kl_each[ri],
                                                         clip_each[ri], ratio[ri], ad[ri])
                else:
                    pr_, ob_, mk_, dd_ = d.probs, ob, mask[idx], did[idx]
                    e_, c_, v_, p_, k_, cl_, ra_, ad_ = ent_each, ch_each, vl_each, pg_each, kl_each, clip_each, ratio, ad
                one = torch.ones_like(ad_)
                sums_all.index_add_(1, dd_, torch.stack([e_, c_, v_, p_, one]))
                if epoch == 0:
                    sums_first.index_add_(1, dd_, torch.stack([k_, cl_, one]))
                    sums_more[0].index_add_(0, dd_, (ra_ - 1).abs())
                    if a.card_floor:
                        sums_card += card_sums(pr_, ob_["hand"], mk_, dd_, n_ids, (K + 1) * n_ids)
                    # (where it places cards, logged only: the first pass, each decision once)
                    sums_place += place_sums(pr_, ob_["hand"], mk_, a, ob_["scalars"], dd_, K + 1)
                    sums_calm += calm_tile_sums(pr_, ob_["hand"], mk_, ob_["units"], net.card_kind)
                    from rl.env import ABILITY, ABILITY2
                    can = mk_[:, ABILITY].float()
                    sums_ab += torch.stack([(pr_[:, ABILITY:ABILITY2 + 1].float().sum(1) * can).sum(), can.sum()])
                    places = card_chances(pr_, ob_["hand"], mk_, a)
                    places.update(aims)
                else:
                    places = {}
                    w = ad_.abs()
                    sums_more[1].index_add_(0, dd_, w * ((ra_ - 1) * ad_ > 0).float())
                    sums_more[2].index_add_(0, dd_, w)
            # (left on the device and read after the passes: reading each number back here made
            # the processor wait for the GPU ~10 times a minibatch, so neither ran while the other
            # did - 2026-12-06. Only the KL is read now, and only when it can stop the passes)
            stats.append((pg.detach(), vl.detach(), ent.detach(), kl, clipped, ent_choice.detach(), floor_on,
                          cards_low, save_on, big_save_low, big_play_low, xb_share, places))
            if epoch > 0 and a.target_kl and float(kl) > a.target_kl:
                too_far = True              # the policy has moved far enough from the one that played
                break
    t_learn = lap()                             # (the learning passes themselves)
    if mir_on:                                  # (--mirror: the measures below are of the real decisions)
        wl = m_wt[m_play].float() if bool(m_play.any()) else m_wt.float()
        mir_out["mirror_w"] = round(float(wl.mean()), 4)
        mir_out["mirror_w_full"] = round(float((wl >= 0.999).float().mean()), 4)
        ms = m_sum.tolist()
        if ms[2]:
            mir_out["mirror_good_share"] = round(ms[0] / ms[2], 4)   # (mirrored moves that went well)
            mir_out["mirror_adv"] = round(ms[1] / ms[2], 4)
        g = m_gap.tolist()
        if g[1]:
            mir_out["mirror_gap_right"] = round(g[0] / g[1], 4)   # (V(s) - V(s'), advantage units: plays mirrored onto its right)
        if g[3]:
            mir_out["mirror_gap_left"] = round(g[2] / g[3], 4)
        if g[6]:
            mir_out["mirror_adv2"] = round(g[4] / g[6], 4)        # (mirrored plays' outcome vs the mirrored situation)
            mir_out["mirror_adv2_good"] = round(g[5] / g[6], 4)
        mp = m_push.tolist()
        if sum(mp) > 0:
            mir_out["mirror_push_bad"] = round(mp[1] / sum(mp), 4)   # (share of mirrored push: bad)
        act, mask, old_logp, adv, ret, did = (x[:n_real] for x in (act, mask, old_logp, adv, ret, did))
        if dmg_on:
            dmg = dmg[:n_real]
        if dealt_on:
            dealt = dealt[:n_real]
        if nxt_on:
            nxt = nxt[:n_real]
        n = n_real
    a._upd_marks = (m_prep, time.time())        # (read by the next update's probe: beside_update)
    # the Layers numbers (measured only) every a.measure_every updates: ~2.6 s each time (2026-12-03),
    # and the viewer averages 20 of them anyway
    every = max(1, getattr(a, "measure_every", 1))
    a._measure_n = getattr(a, "_measure_n", -1) + 1
    if a._measure_n % every == 0:
        # (why this step takes 12-40 s in training when it takes ~2 s alone, 2026-12-10: each
        # part's time, the GPU waits, and how often the memory manager had to hand memory back
        # to the GPU and ask again - each such retry waits for every stream, the move server's too)
        cuda = dev.type == "cuda"
        if cuda:
            # the learning passes' spare memory handed back first: the measuring passes (512 rows,
            # every row, full precision) need blocks of other sizes, and with the learning's still
            # held the card's 4 GB overflowed into system memory (2026-12-10 9 PM: the trainer's
            # use swung 1.9 -> 3.9 GB with 0.5-2 GB spilled; measure_s 10-40 s since 4:13 PM, when
            # max_split_size_mb:128 stopped big blocks being split for other sizes)
            torch.cuda.empty_cache()
        keys = ("num_alloc_retries", "num_device_alloc", "num_device_free", "num_sync_all_streams", "num_ooms")
        ms0 = torch.cuda.memory_stats() if cuda else {}
        t_a = time.time()
        if cuda:
            torch.cuda.synchronize()
        t_b = t_c = time.time()
        oom = 0
        try:
            a._attn_effect = unit_attn_effect(net, obs, mask)
            if cuda:
                torch.cuda.synchronize()
            t_c = time.time()
            a._input_use = input_use(net, obs, mask, act=act)
            if cuda:
                torch.cuda.synchronize()
        except RuntimeError as e:
            # (2026-12-17 7:53 PM: a CUDA out-of-memory in this measuring pass ended training at 28874;
            # these numbers change nothing, so the update goes on without them)
            if not gpu_out_of_memory(e):
                raise
            oom = 1
            a._attn_effect = a._input_use = None
            if cuda:
                torch.cuda.empty_cache()
            print(f"measuring passes skipped this update: GPU out of memory ({str(e).splitlines()[0][:120]})", flush=True)
        t_d = time.time()
        ms1 = torch.cuda.memory_stats() if cuda else {}
        a._measure_parts = {"wait_gpu": round(t_b - t_a, 2), "attn": round(t_c - t_b, 2), "input_use": round(t_d - t_c, 2),
                            **{k: ms1.get(k, 0) - ms0.get(k, 0) for k in keys if k in ms1}, **({"oom": 1} if oom else {})}
    else:
        a._attn_effect = a._input_use = a._measure_parts = None
    # (logged: the update's parts; measure = the Layers numbers, which change nothing; probe = the
    # numbers above the passes; passes = how many times it went through the batch, of a.epochs:
    # fewer when the policy had moved past --target-kl from the one that played)
    a._times = {"prep_s": round(t_prep, 2), "learn_s": round(t_learn, 2), "measure_s": round(lap(), 2),
                **({"measure_parts": a._measure_parts} if getattr(a, "_measure_parts", None) else {}),
                "measure_every": every, "probe_s": round(t_probe, 2),
                "passes": round(len(stats) / max(1, per_pass), 2), "stopped_early": int(too_far), **probe}
    gl = g_sums.tolist()
    for j, nm in ((0, "grad0"), (1, "grad1")):
        if gl[j][3]:
            a._times[nm] = round(gl[j][0] / gl[j][3], 4)             # (average size before the clip)
            a._times[nm + "_max"] = round(gl[j][1], 4)
            a._times[nm + "_clipped"] = round(gl[j][2] / gl[j][3], 4)  # (share of minibatches over the 0.5 clip)
        if gl[j][4]:
            a._times[nm + "_overflow"] = int(gl[j][4])
    if grad_parts:
        a._times["grad_parts"] = grad_parts
    if win_split:
        a._times["win_split"] = win_split
    if teach_on:
        teach_out["teach_loss"] = round(float(teach_sum[0]) / max(1, teach_sum[1]), 4)       # (all passes, mean per label)
    if c_on and c_sum[1]:
        teach_out["teach_c_loss"] = round(float(c_sum[0]) / c_sum[1], 4)
    if dmg_on and d_sum[1]:
        # (--aux-damage, first pass: the prediction's typical miss in tower share, and the share of the
        # targets' spread it explains - 0: no better than always guessing the average, 1: exact)
        m_, n_ = float(d_sum[2]) / d_sum[1], d_sum[1]
        var = float(d_sum[3]) / n_ - m_ * m_
        teach_out["aux_dmg_err"] = round((float(d_sum[0]) / n_) ** 0.5, 4)
        teach_out["aux_dmg_r2"] = round(1 - float(d_sum[0]) / n_ / var, 4) if var > 0 else None
        teach_out["aux_dmg_n"] = round(n_ / n, 4)
    if dealt_on and e_sum[1]:           # (--aux-dealt: the same measures)
        m_, n_ = float(e_sum[2]) / e_sum[1], e_sum[1]
        var = float(e_sum[3]) / n_ - m_ * m_
        teach_out["aux_dealt_err"] = round((float(e_sum[0]) / n_) ** 0.5, 4)
        teach_out["aux_dealt_r2"] = round(1 - float(e_sum[0]) / n_ / var, 4) if var > 0 else None
        teach_out["aux_dealt_n"] = round(n_ / n, 4)
    if nxt_on and x_sum[2]:
        # (--aux-next, first pass: its cross-entropy, how often its likeliest guess was the answer, and
        # the same for always guessing the batch's commonest answer - mostly "none" while it looked 5 s ahead - to beat;
        # the share of decisions with an answer, and of those the share where the opponent played)
        have = nxt[nxt >= 0]
        teach_out["aux_next_ce"] = round(float(x_sum[0]) / x_sum[2], 4)
        teach_out["aux_next_acc"] = round(float(x_sum[1]) / x_sum[2], 4)
        teach_out["aux_next_base"] = round(float(torch.bincount(have).max()) / max(1, len(have)), 4)
        teach_out["aux_next_n"] = round(len(have) / n, 4)
        teach_out["aux_next_play"] = round(float((have > 0).float().mean()), 4)
    for key, (_, tg_all, sm) in ww.items():
        if sm[2]:
            # (--aux-where / --aux-when, first pass: as aux_next's - its cross-entropy, how often its likeliest
            # guess was right, and always guessing the commonest answer, to beat; the share with an answer)
            have = tg_all[tg_all >= 0]
            teach_out[f"aux_{key}_ce"] = round(float(sm[0]) / sm[2], 4)
            teach_out[f"aux_{key}_acc"] = round(float(sm[1]) / sm[2], 4)
            teach_out[f"aux_{key}_base"] = round(float(torch.bincount(have).max()) / max(1, len(have)), 4)
            teach_out[f"aux_{key}_n"] = round(len(have) / n, 4)
    if v_sum[1]:
        # (the win prediction, the same two numbers: its typical miss of the return it learns toward,
        # and the share of the returns' spread it explains - the damage prediction's way, user 2026-12-09)
        m_, n_ = float(v_sum[2]) / v_sum[1], v_sum[1]
        var = float(v_sum[3]) / n_ - m_ * m_
        teach_out["win_err"] = round((float(v_sum[0]) / n_) ** 0.5, 4)
        teach_out["win_r2"] = round(1 - float(v_sum[0]) / n_ / var, 4) if var > 0 else None
    a._times.update(teach_out)
    if agree_sum[1]:
        mir_out["agree_w"] = round(agree_w, 4)
        mir_out["agree_kl"] = round(float(agree_sum[0]) / agree_sum[1], 4)     # (first pass, before learning)
    a._times.update(mir_out)
    a._times.update(getattr(a, "_teach_stat", None) or {})
    a._teach_stat = None
    if getattr(a, "half", 0):
        # (logged: half precision in use this update, and the scale its gradients are worked out at -
        # it falls each time a step is skipped for a number gone wrong)
        a._times["half_on"] = int(half)
        if half:
            a._times["half_scale"] = scaler.get_scale()
        if getattr(a, "_half_check", None):
            a._times["half_check"], a._half_check = a._half_check, None
        if getattr(a, "_half_audit", None) is not None:              # (this update's audit: the two signals' cosine)
            a._times["half_audit"], a._half_audit = a._half_audit, None
        if getattr(a, "_graph_check", None):
            a._times["graph_check"], a._graph_check = a._graph_check, None
        a._times["graph_on"] = int(getattr(net, "_graphed", None) is not None)
    # (the minibatches' numbers, left on the device during the passes: read now, all done)
    stats = [tuple(float(x) for x in st[:12]) + (st[12],) for st in stats]
    calm_ons = [float(x) for x in calm_ons]
    # (the champion ability: its average chance of being pressed on the moves it could be, and the
    # decks under --ability-floor per minibatch; logged, the viewer's line under Ability presses)
    sab = sums_ab.cpu().numpy()
    a._ability = {"ability_chance": round(float(sab[0] / sab[1]), 5), "ability_n": int(sab[1])} if sab[1] else {}
    if a._ability and getattr(a, "ability_floor", 0.0):
        a._ability.update(ability_floor=a.ability_floor, ability_low=round(float(np.mean([float(x) for x in ab_lows])), 2))
    a._times.update(a._ability)
    # where it places some cards (PLACES): each averaged over the minibatches that had one
    pl = {}
    for st in stats:
        for k, v in st[12].items():
            if isinstance(v, tuple):                # (sum, count) left on the device: read now, once
                tot, cnt = (float(x) for x in v)
                if not cnt:
                    continue                        # (none this minibatch: as if not measured)
                v = tot / cnt
            pl.setdefault(k, []).append(v)
    stats = [st[:12] for st in stats]
    n_mb = min(len(stats), (n + a.minibatch - 1) // a.minibatch)
    first = np.mean(stats[:n_mb], axis=0)       # the first pass over the batch, before it has fit it
    mean = np.mean(stats, axis=0)
    # (the X-Bow share: -1 where no X-Bow could be aimed in range; averaged over the rest)
    xb = [st[11] for st in stats if st[11] >= 0]
    # per deck: {deck: {ent_choice, entropy, vf, pg (all passes), kl0, clip0 (first pass), n decisions}}
    sa, sf, sm = sums_all.cpu().numpy(), sums_first.cpu().numpy(), sums_more.cpu().numpy()
    # (move_change: first pass, the KL's; pg_right: none with one pass)
    a._times["move_change"] = round(float(sm[0].sum() / sf[2].sum()), 4) if sf[2].sum() else None
    a._times["pg_right"] = round(float(sm[1].sum() / sm[2].sum()), 4) if sm[2].sum() else None
    by_deck = {dk: {"ent_choice": round(float(sa[1, i] / sa[4, i]), 3), "entropy": round(float(sa[0, i] / sa[4, i]), 3),
                    "vf": round(float(sa[2, i] / sa[4, i]), 4), "pg": round(float(sa[3, i] / sa[4, i]), 4),
                    "kl0": round(float(sf[0, i] / sf[2, i]), 5) if sf[2, i] else None,
                    "clip0": round(float(sf[1, i] / sf[2, i]), 4) if sf[2, i] else None, "n": int(sf[2, i]),
                    "move_change": round(float(sm[0, i] / sf[2, i]), 4) if sf[2, i] else None,
                    "pg_right": round(float(sm[1, i] / sm[2, i]), 4) if sm[2, i] else None}
               for i, dk in enumerate(decks) if sa[4, i]}
    # where it places each PLACES card: over all decks (logged as before), and by deck (deck_places)
    sp = sums_place.cpu().numpy()
    plc = {k: float(np.mean(v)) for k, v in pl.items()}
    sc_ = sums_calm.cpu().numpy()
    if sc_[1] >= 5:                                         # (logged as calm_one_tile, calm_shared_tile)
        plc["calm_one_tile"] = float(sc_[0] / sc_[1])
        plc["calm_shared_tile"] = float(sc_[2:].max() / sc_[1])
    if getattr(a, "calm_tile_coef", 0.0) and calm_ons:      # (the share of minibatches it pushed on)
        plc["calm_push_on"] = float(np.mean(calm_ons))
        plc["calm_tile_cap"] = float(a.calm_tile_cap)        # (the viewer's dashed line)
    for j, name in enumerate(getattr(a, "places", None) or {}):
        if sp[j, 1].sum():
            plc[name] = float(sp[j, 0].sum() / sp[j, 1].sum())
        for i, dk in enumerate(decks):
            if sp[j, 1, i] >= 5 and dk in by_deck:
                by_deck[dk].setdefault("places", {})[name] = round(float(sp[j, 0, i] / sp[j, 1, i]), 4)
            # (and the sums behind it, [its odds there, the decisions it could play the card at], from 5
            # decisions down: the viewer adds them up over its window as Cards played does - until
            # 2026-12-12 it averaged each update's share, an update with 5 decisions as one with 500)
            if sp[j, 1, i] > 0 and dk in by_deck:
                by_deck[dk].setdefault("place_n", {})[name] = [round(float(sp[j, 0, i]), 3), round(float(sp[j, 1, i]), 3)]
    # each deck's cards under the card floor: the ones played less often than the floor on the
    # decisions where they were in hand and playable with that deck (20 decisions at least to judge)
    if a.card_floor and getattr(a, "card_names", None):
        sc = sums_card.cpu().numpy().reshape(2, K + 1, n_ids)
        for i, dk in enumerate(decks):
            if dk not in by_deck:
                continue
            low = sorted(a.card_names[c] for c in range(1, n_ids)
                         if c in a.card_names and sc[1, i, c] >= 20 and sc[0, i, c] / sc[1, i, c] < a.card_floor)
            by_deck[dk]["cards_low"] = len(low)
            if low:
                by_deck[dk]["cards_low_names"] = low
    return (mean[0], mean[1], mean[2], first[3], first[4], mean[5], mean[6], mean[7], mean[8], mean[9], mean[10],
            float(np.mean(xb)) if xb else -1.0, plc), n, by_deck


def sym_update(net, opt, segs, a, n_actions):
    """ppo_update for the symmetrical network (rl.symnet.SymNet, run5): the same PPO on the same batch - win part, win
    estimate, --clip, --target-kl, --half with its audit - without the old run's helpers and mirror lessons (the start
    refuses those), and with:
    - each minibatch learned in pieces of --micro decisions, one step for all of them: the same step, in less memory
    - --hold: a penalty for moving away from the human copy (a._hold_net, rl.learn), its strength set by how far it is
    - --ent with --ent-floor: varied choices pushed only while their entropy is below the floor (2026-12-25, as run3's)
    - --value-first: only the win estimate learns (a._value_first, set by the caller)
    - --aux-damage / --aux-dealt: guesses of the tower health lost in the next 30 s (a._side, rl.learn.SideGuess);
      --aux-next / --aux-where / --aux-when: of the opponent's next play
    Returns what ppo_update does; the numbers for the log go into a._times the same way."""
    from rl.env import CELLS
    from rl.learn import PARTS, STRENGTH_MAX, STRENGTH_MIN, SideGuess, choice_logs, hold_kl, next_strength, value_only
    from rl.model import card_kinds, masked_dist
    dev = next(net.parameters()).device
    cuda = dev.type == "cuda"
    t_lap = [time.perf_counter()]

    def lap() -> float:
        if cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        t_lap[0], d = now, now - t_lap[0]
        return d
    fuse_opt(opt)
    first_only = bool(getattr(a, "_value_first", False))
    value_only(net, first_only)
    # the observations stay in normal memory (--batch-on-host 0: on the device); the board picture isn't read by this network
    keys = [k for k in OBS_KEYS if k != "grid"]
    # (the trainer's batch is moved here, not copied: PC memory ran out and the run crashed, 2026-12-25. Nothing reads it after)
    get = dict.pop if getattr(a, "_own_batch", False) else dict.__getitem__
    raw = {k: np.concatenate([get(s["obs"], k) for s in segs]) for k in keys}
    used = net.rows_used(raw)                       # (how many of its rows each decision fills)
    on_host = cuda and int(getattr(a, "batch_on_host", 1) or 0)
    obs = {k: HostRows(torch.as_tensor(v), dev) if on_host else torch.as_tensor(v, device=dev) for k, v in raw.items()}
    act = torch.as_tensor(np.concatenate([s["act"] for s in segs]), device=dev).long()
    old_logp = torch.as_tensor(np.concatenate([s["logp"] for s in segs]), device=dev).float()
    mask = torch.as_tensor(np.unpackbits(np.concatenate([s["mask"] for s in segs]), axis=1)[:, :n_actions].astype(bool), device=dev)
    advs, rets = zip(*(gae(s["rew"], s["val"], s["done"], s["last_val"], s["t_ms"], s["t_end"], a.gamma, a.lam) for s in segs))
    adv, ret = np.concatenate(advs), np.concatenate(rets)
    adv = (adv - adv.mean()) / float(adv.std() + 1e-8)
    adv, ret = torch.as_tensor(adv, device=dev).float(), torch.as_tensor(ret, device=dev).float()
    n = len(act)
    side = getattr(a, "_side", None) if not first_only else None
    guess = {k: SideGuess.answers(k, segs, dev) for k in side.heads} if side is not None else {}
    obs["grid"] = torch.zeros(1, 1, 1, 1, device=dev).expand(n, 1, 1, 1)
    full = lambda v: v.float() if v.dtype == torch.float16 else v                # noqa: E731
    rows = lambda ix: {k: full(obs[k][ix]) for k in OBS_KEYS}                    # noqa: E731
    piece = int(getattr(a, "micro", 0) or 0) or a.minibatch
    decks = sorted({x for s in segs for x in s.get("deck", ()) if x})
    K = len(decks)
    at = {d: i for i, d in enumerate(decks)}
    did = torch.as_tensor(np.concatenate([[at.get(x, K) for x in s["deck"]] if s.get("deck") else np.full(len(s["act"]), K)
                                          for s in segs]).astype(np.int64), device=dev)
    if getattr(a, "_card_kind", None) is None:
        a._card_kind = card_kinds(net.card_emb.weight.shape[0] - 1).to(dev)

    # --- half precision, checked as in ppo_update: nothing is learned from a signal it got wrong
    half = bool(getattr(a, "half", 0)) and (cuda or a.half == 2) and not getattr(a, "_half_off", False)

    def compare(ix, reps):
        ob = rows(ix)
        x = (ob, mask[ix], act[ix], old_logp[ix], adv[ix], ret[ix], a)
        try:
            chk = half_check(net, a._scaler, *x, reps)
        except Exception as e:                      # noqa: BLE001 (full precision still works)
            chk = {"finite": False, "error": f"{type(e).__name__}: {e}"[:200]}
        ok = bool(chk.get("finite")) and chk.get("grad_cos", 0.0) >= HALF_COS
        if chk.get("finite") and not ok:            # (no further off than full precision is from itself a step away?)
            lrs = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
            try:
                chk["full_nudged"] = step_nudge_cos(net, *x, lrs, live=chk.get("live"))
            except Exception as e:                  # noqa: BLE001
                chk["full_nudged"] = f"{type(e).__name__}: {e}"[:120]
            near = chk["full_nudged"]
            if isinstance(near, list) and near and chk["grad_cos"] >= min(near) - KINK_MARGIN:
                ok = chk["kink"] = True
        chk.pop("live", None)
        opt.zero_grad()
        return ok, chk
    if half:
        first = getattr(a, "_scaler", None) is None
        if first:
            a._scaler, a._half_updates = torch.amp.GradScaler(dev.type), -1
        a._half_updates += 1
        every = int(getattr(a, "half_audit", 1) or 0)
        if first or every and a._half_updates % every == 0:
            # (half a piece: in full precision a whole one took 2.3 GB, twice what the learning itself needs, and with the
            # move server's 1.1 GB that filled the 4 GB card, 2026-12-25)
            half, chk = compare(torch.randperm(n, device=dev)[:min(n, max(1, piece // 2), HALF_AUDIT_ROWS)], 3 if first else 1)
            a._half_audit = chk.get("grad_cos")
            if first or not half or chk.get("kink"):
                a._half_check = chk
                print(f"half precision {'check' if first else 'audit'}: {chk}" + ("" if half else " -> this update in full precision"), flush=True)
            if not half and not every:
                a._half_off = True                  # (nothing would check the next ones)
    scaler = a._scaler if half else None
    amp = lambda: torch.autocast(dev.type, dtype=torch.float16, enabled=half)    # noqa: E731

    def read(chunks):
        """(indexes, observations on the device) of each chunk; the next ones are gathered by a helper thread meanwhile."""
        if not on_host:
            for ch in chunks:
                ix = torch.as_tensor(ch, device=dev)
                yield ix, {k: obs[k][ix] for k in keys}
            return

        def take(ch):
            ix = torch.from_numpy(ch.astype(np.int64))
            return {k: obs[k].t.index_select(0, ix).pin_memory() for k in keys}
        ex = ahead_pool()
        futs = [ex.submit(take, ch) for ch in chunks[:2]]
        try:
            for j, ch in enumerate(chunks):
                if j + 2 < len(chunks):
                    futs.append(ex.submit(take, chunks[j + 2]))
                yield torch.as_tensor(ch, device=dev), {k: v.to(dev, non_blocking=True) for k, v in futs[j].result().items()}
                futs[j] = None
        finally:                                    # (nothing may still read this batch once the pass is left)
            for f in futs:
                if f is not None and not f.cancel():
                    f.result()

    # --- the human copy's own chances on this batch, once (~2.4 KB a decision, on the device)
    hold_t = float(getattr(a, "hold", 0.0) or 0.0)
    hold_net = getattr(a, "_hold_net", None)
    hold = hold_t > 0 and hold_net is not None and not first_only
    ref = asked = None
    if hold:
        # (in the learning step's own pieces and precision, the shortest situations together, read ahead as there. ~5 s for
        # 25,000 decisions alone; ~4x that while the move server has the GPU busy, whatever the pieces' size, 2026-12-25)
        hold_net.trim, order = "always", np.argsort(used, kind="stable")
        share = float(getattr(a, "hold_share", 1.0))
        if share < 1.0:                             # (--hold-share: other random ones each update)
            has = np.zeros(n, bool)
            has[np.random.permutation(n)[:max(1, round(share * n))]] = True
            order, asked = order[has[order]], torch.as_tensor(has, device=dev)
        for ix, ob_all in read([order[i:i + a.minibatch] for i in range(0, len(order), a.minibatch)]):
            for i in range(0, len(ix), piece):
                j = ix[i:i + piece]
                with torch.no_grad(), amp():
                    logs = choice_logs(hold_net({k: full(v[i:i + piece]) for k, v in ob_all.items()}, mask[j])[0], act[j])
                if ref is None:
                    ref = [x.new_zeros(n, x.shape[1]) for x in logs]
                for to, x in zip(ref, logs):
                    to.index_copy_(0, j, x)
        strength = min(float(a._hold_strength), float(getattr(a, "hold_max", STRENGTH_MAX)))
    t_prep = lap()

    # --- measured only, as in ppo_update: the waits, and how far this network is from the one that played the batch
    probe = {}
    try:
        probe.update(wait_counts(act, mask))
        past = a.__dict__.setdefault("_past_nets", collections.deque(maxlen=GAP_VERSIONS))
        a._gap_n = getattr(a, "_gap_n", -1) + 1
        if (a._gap_n < 6 or a._gap_n % 2 == 0) and not getattr(a, "_gap_off", False):
            if past and getattr(a, "_gap_net", None) is None:
                a._gap_net = copy.deepcopy(net)
            when = None
            if all("wall" in s for s in segs):
                when = torch.as_tensor(beside_update(np.concatenate([s["wall"] for s in segs]), getattr(a, "_batch_times", None),
                                                     getattr(a, "_upd_marks", None)), device=dev)
            probe.update(gap_probe(net, past, obs, mask, act, old_logp, spare=getattr(a, "_gap_net", None), when=when,
                                   t_ms=torch.as_tensor(np.concatenate([s["t_ms"] for s in segs]), device=dev)))
        past.appendleft({k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()})
    except Exception as e:                          # noqa: BLE001 (a measurement must never stop training)
        a._gap_off = f"{type(e).__name__}: {e}"[:200]
        print(f"gap probe off ({a._gap_off})", file=sys.stderr, flush=True)
    if getattr(a, "_gap_off", False):
        probe["gap_off"] = str(a._gap_off)
    t_probe = lap()
    m_prep = time.time() - t_probe

    def minibatches():
        """One pass: (the decisions' indexes, their observations on the device). Within a minibatch the decisions stand by how
        many rows they fill, so a piece of short ones is short."""
        perm = np.random.permutation(n)
        chunks = [perm[i:i + a.minibatch] for i in range(0, n, a.minibatch)]
        return read([ch[np.argsort(used[ch], kind="stable")] for ch in chunks])

    zeros = lambda *s: torch.zeros(*s, device=dev)                               # noqa: E731
    sums_all, sums_first, sums_more = zeros(5, K + 1), zeros(3, K + 1), zeros(3, K + 1)
    sums_place = zeros(len(getattr(a, "places", None) or {}), 2, K + 1)
    sums_calm, sums_ab, v_sum = zeros(2 + CELLS), zeros(2), zeros(4)
    # (the first pass: [squared misses, decisions with a target, targets, their squares], or [cross-entropy, decisions, right, -])
    s_sum = {k: zeros(4) for k in guess}
    s_part = {"dmg": (a.aux_damage, "damage"), "dealt": (a.aux_dealt, "dealt"), "next": (a.aux_next, "next_play"),
              "where": (a.aux_where, "next_where"), "when": (a.aux_when, "next_when")} if guess else {}
    h_sum = zeros(2, 2, len(PARTS))                 # (the hold: [KL sum, decisions] by pass (first, later) and part)
    g_sums = zeros(2, 5)
    grad_parts_now = (getattr(a, "_measure_n", -1) + 1) % max(1, getattr(a, "measure_every", 1)) == 0
    grad_parts = win_split = None
    g_add, w_add = {}, {}                           # (the measured minibatch's gradients so far, piece by piece)
    # (the entropy floor: a minibatch is learned in pieces, so whether it is below goes by the minibatch before it, the
    # first one's by the last update. Well above the floor nothing is added: the step is exactly the one without it)
    floor = a.ent_floor if getattr(a, "ent", 0.0) > 0 and not first_only else None
    ent_last = getattr(a, "_ent_last", None)
    near = floor is not None and (ent_last is None or ent_last < floor + 0.2)
    below = torch.tensor(0.0 if ent_last is None or floor is None else float(ent_last < floor), device=dev)
    pushed = zeros(2)                               # (minibatches pushed, minibatches)
    stats, too_far = [], False
    for epoch in range(a.epochs):
        if too_far:
            break
        for ix, ob_all in minibatches():
            M = len(ix)
            weigh = grad_parts_now and grad_parts is None and epoch == 0 and not first_only
            opt.zero_grad()
            if side is not None:
                side.opt.zero_grad()
                g_count = {k: SideGuess.has(t[ix]).sum().clamp(min=1) for k, t in guess.items()}
            got = zeros(6)                          # (sums over the minibatch: pg, vl, ent, kl, clipped, choice entropy)
            if hold:
                ref_mb = [x[ix] for x in ref]
                m_ = mask[ix][:, PLAY_BASE:].any(1)
                on_ = torch.ones_like(m_) if asked is None else asked[ix]
                parts_n = torch.stack([on_.sum().float(), (m_ & on_).sum().float(),
                                       ((act[ix] >= PLAY_BASE) & on_).sum().float()]).clamp(min=1)
            for i in range(0, M, piece):
                j = ix[i:i + piece]
                mk, ac, ad = mask[j], act[j], adv[j]
                ob = {k: full(v[i:i + piece]) for k, v in ob_all.items()}
                summary = [] if side is not None else None
                net.keep_z = summary
                try:
                    with amp():
                        logits, v = net(ob, mk)
                finally:
                    net.keep_z = None               # (never left on the network: it couldn't be copied with it)
                logits, v = logits.float(), v.float()
                d = masked_dist(logits, mk)
                logp = d.log_prob(ac)
                ratio = torch.exp((logp - old_logp[j]).clamp(max=20.0)).detach()
                pg_each, vl_each = ppo_pg(logp, old_logp[j], ad, a.clip), 0.5 * (v - ret[j]).pow(2)
                vf = a.vf * vl_each.sum() / M
                win = pg_each.sum() / M
                h_loss = None
                if hold:
                    kl3, on3 = hold_kl([x[i:i + piece] for x in ref_mb], choice_logs(logits, ac), ac, mk,
                                       None if asked is None else asked[j])
                    h_loss = strength * (kl3.sum(0) / parts_n).sum()
                    h_sum[min(epoch, 1)] += torch.stack([kl3.detach().sum(0), on3.float().sum(0)])
                loss = vf if first_only else win + vf + (h_loss if hold else 0.0)
                s_parts = {}
                for k, t in guess.items():
                    p_, t_ = side.guess(k, *summary), t[j]
                    each = SideGuess.loss(p_, t_, g_count[k])
                    part = s_part[k][0] * each
                    s_parts[s_part[k][1]] = part
                    loss = loss + part
                    if epoch == 0:
                        with torch.no_grad():
                            ok = SideGuess.has(t_)
                            tk = t_[ok]
                            if k in SideGuess.CLASSES:
                                right = (p_[ok].argmax(1) == tk).sum().float()
                                s_sum[k] += torch.stack([each * g_count[k], ok.sum().float(), right, zeros(())])
                            else:
                                s_sum[k] += torch.stack([(p_[ok].float() - tk).pow(2).sum(), ok.sum().float(), tk.sum(), tk.pow(2).sum()])
                if near:
                    loss = loss - a.ent * below * choice_entropy(d.probs).sum() / M
                if weigh:
                    try:
                        sc = scaler.get_scale() if half else 1.0
                        grad_parts = grad_by_part(net, {"win": win, "value": vf, **({"hold": h_loss} if hold else {}), **s_parts}, sc, g_add)
                        w_parts, _ = win_split_parts(logp, old_logp[j], ad, ac, d.probs, a.clip, M)
                        win_split = grad_by_part(net, w_parts, sc, w_add)
                        if i + piece >= M:          # (the last piece: the whole step's)
                            pl, big = act[ix] >= PLAY_BASE, adv[ix].abs()
                            win_split.update(play_rows=round(float(pl.float().mean()), 4),
                                             play_adv=round(float(big[pl].sum() / big.sum().clamp_min(1e-12)), 4))
                    except Exception as e:          # noqa: BLE001
                        grad_parts, win_split, weigh = {"off": f"{type(e).__name__}: {e}"[:120]}, None, False
                (scaler.scale(loss) if half else loss).backward()
                with torch.no_grad():
                    pr, dd, one = d.probs, did[j], torch.ones_like(ad)
                    ent, ch = d.entropy(), choice_entropy(d.probs)
                    kl, cl = old_logp[j] - logp, ((ratio - 1).abs() > a.clip).float()
                    got += torch.stack([x.sum() for x in (pg_each, vl_each, ent, kl, cl, ch)])
                    sums_all.index_add_(1, dd, torch.stack([ent, ch, vl_each, pg_each, one]))
                    if epoch == 0:
                        sums_first.index_add_(1, dd, torch.stack([kl, cl, one]))
                        sums_more[0].index_add_(0, dd, (ratio - 1).abs())
                        vt = ret[j]
                        v_sum += torch.stack([(v - vt).pow(2).sum(), one.sum(), vt.sum(), vt.pow(2).sum()])
                        sums_place += place_sums(pr, ob["hand"], mk, a, ob["scalars"], dd, K + 1)
                        sums_calm += calm_tile_sums(pr, ob["hand"], mk, ob["units"], a._card_kind)
                        can = mk[:, ABILITY].float()
                        sums_ab += torch.stack([(pr[:, ABILITY:ABILITY2 + 1].float().sum(1) * can).sum(), can.sum()])
                    else:
                        sums_more[1].index_add_(0, dd, ad.abs() * ((ratio - 1) * ad > 0).float())
                        sums_more[2].index_add_(0, dd, ad.abs())
            learn = [p for p in net.parameters() if p.grad is not None]
            if half:
                scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(learn, 0.5)
            if half:
                scaler.step(opt)
                if side is not None:
                    scaler.step(side.opt)           # (skipped by itself where a number went wrong, as the network's)
                scaler.update()
            else:
                opt.step()
                if side is not None:
                    side.opt.step()
            with torch.no_grad():
                fin = torch.isfinite(gnorm)
                gz = torch.where(fin, gnorm.float(), zeros(()))
                gs = g_sums[min(epoch, 1)]
                gs[1] = torch.maximum(gs[1], gz)
                gs += torch.stack([gz, zeros(()), (gz > 0.5).float(), fin.float(), (~fin).float()])
            stats.append(got / M)
            if near:
                pushed += torch.stack([below, torch.ones_like(below)])
                below = (got[5] / M < floor).float()
            if epoch > 0 and a.target_kl and not first_only and float(got[3] / M) > a.target_kl:
                too_far = True
                break
    t_learn = lap()
    a._upd_marks = (m_prep, time.time())
    every = max(1, getattr(a, "measure_every", 1))
    a._measure_n = getattr(a, "_measure_n", -1) + 1
    a._attn_effect = a._input_use = None
    if a._measure_n % every == 0:
        if cuda:
            torch.cuda.empty_cache()                # (the learning passes' spare memory back first: see ppo_update)
        global MEASURE_PIECE
        MEASURE_PIECE = measure_piece(a)
        try:
            a._attn_effect = unit_attn_effect(net, obs, mask)
            a._input_use = input_use(net, obs, mask, act=act)
        except RuntimeError as e:
            if not gpu_out_of_memory(e):
                raise
            if cuda:
                torch.cuda.empty_cache()
            print(f"measuring passes skipped this update: GPU out of memory ({str(e).splitlines()[0][:120]})", flush=True)
    per_pass = (n + a.minibatch - 1) // a.minibatch
    a._times = {"prep_s": round(t_prep, 2), "learn_s": round(t_learn, 2), "measure_s": round(lap(), 2), "measure_every": every,
                **({"measure_piece": measure_piece(a)} if getattr(a, "measure_piece", 0) and a._measure_n % every == 0 else {}),
                "probe_s": round(t_probe, 2), "passes": round(len(stats) / max(1, per_pass), 2), "stopped_early": int(too_far), **probe}
    for (tot, top, over, cnt, bad), nm in zip(g_sums.tolist(), ("grad0", "grad1")):
        if cnt:
            a._times |= {nm: round(tot / cnt, 4), nm + "_max": round(top, 4), nm + "_clipped": round(over / cnt, 4)}
        if bad:
            a._times[nm + "_overflow"] = int(bad)
    if grad_parts:
        a._times["grad_parts"] = grad_parts
    if win_split:
        a._times["win_split"] = win_split
    sq, cnt, tot, tot2 = v_sum.tolist()
    var = tot2 / cnt - (tot / cnt) ** 2
    a._times |= {"win_err": round((sq / cnt) ** 0.5, 4), "win_r2": round(1 - sq / cnt / var, 4) if var > 0 else None}
    if first_only:
        a._times["value_first"] = 1
    for k, s_ in s_sum.items():                     # (measured as ppo_update's: the usual miss, the share of the ups and downs explained)
        (sq, cnt, tot, tot2), nm = s_.tolist(), "aux_" + k
        if cnt and k in SideGuess.CLASSES:          # (how often its likeliest guess was right, and always guessing the commonest answer)
            have = guess[k][guess[k] >= 0]
            a._times |= {nm + "_ce": round(sq / cnt, 4), nm + "_acc": round(tot / cnt, 4), nm + "_n": round(cnt / n, 4),
                         nm + "_base": round(float(torch.bincount(have).max()) / len(have), 4)}
            if k == "next":                         # (the share where the opponent played within NEXT_AHEAD_MS)
                a._times[nm + "_play"] = round(float((have > 0).float().mean()), 4)
        elif cnt:
            var = tot2 / cnt - (tot / cnt) ** 2
            a._times |= {nm + "_err": round((sq / cnt) ** 0.5, 4), nm + "_r2": round(1 - sq / cnt / var, 4) if var > 1e-9 else None,
                         nm + "_n": round(cnt / n, 4)}
    if hold_t > 0 and hold_net is not None:
        # (0: a fixed strength, nothing to aim at - the viewer draws no lines where it would change)
        a._times["hold_target"] = hold_t if float(getattr(a, "hold_max", STRENGTH_MAX)) > STRENGTH_MIN else 0.0
    if hold:
        # (measured on the first pass, before most of this update's own steps; the strength for the next one from all passes)
        first_kl = (h_sum[0, 0] / h_sum[0, 1].clamp(min=1)).tolist()
        all_kl = (h_sum.sum(0)[0] / h_sum.sum(0)[1].clamp(min=1)).tolist()
        a._times |= {f"hold_{p}": round(x, 5) for p, x in zip(PARTS, first_kl)}
        a._times["hold_far"] = round(max(first_kl), 5)           # (the furthest part: what the strength goes by)
        a._times["hold_strength"] = round(strength, 4)
        a._hold_strength = next_strength(strength, all_kl, hold_t, float(getattr(a, "hold_max", STRENGTH_MAX)))
    if getattr(a, "half", 0):
        a._times["half_on"] = int(half)
        if half:
            a._times["half_scale"] = scaler.get_scale()
        for k in ("_half_check", "_half_audit"):
            if getattr(a, k, None) is not None:
                a._times[k[1:]] = getattr(a, k)
                setattr(a, k, None)
    p_ab, n_ab = sums_ab.tolist()
    a._ability = {"ability_chance": round(p_ab / n_ab, 5), "ability_n": int(n_ab)} if n_ab else {}
    a._times.update(a._ability)
    # --- the numbers ppo_update hands back
    st = torch.stack(stats).cpu().numpy()
    first, mean = st[:min(len(st), per_pass)].mean(0).tolist(), st.mean(0).tolist()       # (plain numbers: the log's)
    sa, sf, sm = sums_all.cpu().numpy(), sums_first.cpu().numpy(), sums_more.cpu().numpy()
    a._times["move_change"] = round(float(sm[0].sum() / sf[2].sum()), 4)
    a._times["pg_right"] = round(float(sm[1].sum() / sm[2].sum()), 4) if sm[2].sum() else None
    by_deck = {dk: {"ent_choice": round(float(sa[1, i] / sa[4, i]), 3), "entropy": round(float(sa[0, i] / sa[4, i]), 3),
                    "vf": round(float(sa[2, i] / sa[4, i]), 4), "pg": round(float(sa[3, i] / sa[4, i]), 4),
                    "kl0": round(float(sf[0, i] / sf[2, i]), 5), "clip0": round(float(sf[1, i] / sf[2, i]), 4), "n": int(sf[2, i]),
                    "move_change": round(float(sm[0, i] / sf[2, i]), 4),
                    "pg_right": round(float(sm[1, i] / sm[2, i]), 4) if sm[2, i] else None}
               for i, dk in enumerate(decks) if sa[4, i]}
    plc, sc_, sp = {}, sums_calm.cpu().numpy(), sums_place.cpu().numpy()
    if sc_[1] >= 5:
        plc |= {"calm_one_tile": float(sc_[0] / sc_[1]), "calm_shared_tile": float(sc_[2:].max() / sc_[1])}
    for j, name in enumerate(getattr(a, "places", None) or {}):
        if sp[j, 1].sum():
            plc[name] = float(sp[j, 0].sum() / sp[j, 1].sum())
        for i, dk in enumerate(decks):
            if sp[j, 1, i] >= 5 and dk in by_deck:
                by_deck[dk].setdefault("places", {})[name] = round(float(sp[j, 0, i] / sp[j, 1, i]), 4)
            if sp[j, 1, i] > 0 and dk in by_deck:
                by_deck[dk].setdefault("place_n", {})[name] = [round(float(sp[j, 0, i]), 3), round(float(sp[j, 1, i]), 3)]
    a._ent_last = float(st[-1][5])
    floor_on = float(pushed[0] / pushed[1]) if near else 0.0
    return (mean[0], mean[1], mean[2], first[3], first[4], mean[5], floor_on, 0.0, 0.0, 0.0, 0.0, -1.0, plc), n, by_deck


# the cards counted by what was on their half when played (rl/env.py ROLE_CARDS): log key prefix
ROLE_KEYS = {"Pekka": "pekka", "MegaKnight": "mk", "ThreeMusketeers": "musk3"}


def card_sums(probs, hand, mask, did, n_ids: int, size: int):
    """[2, size]: each card's chance of being played added up, and its decisions, at (deck index x
    n_ids + card id) (did: each decision's deck index), over the decisions where it was in hand and
    playable (ready, affordable, with a legal tile)."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    share = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1)               # [B, 4]
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).any(-1)                # [B, 4]
    ids = torch.where(legal, hand[:, :N_SLOTS].long().clamp(0, n_ids - 1), torch.zeros_like(hand[:, :N_SLOTS].long()))
    at = (did[:, None] * n_ids + ids).flatten()
    out = share.new_zeros(2, size)
    out[0].index_add_(0, at, (share * legal).flatten())
    out[1].index_add_(0, at, legal.float().flatten())
    return out


def spell_kernels(vocab, device) -> dict:
    """{card id: (name, conv weight [1, 1, k, k], pad, ground only)}: for each spell
    (TwoPlayerEnv.SPELL_AREA), the tile offsets from where it is cast that its area reaches (a
    circle, or The Log's / Barbarian Barrel's strip rolling forward: up the rows in a player's own
    view), half a tile wider for the units' size. Convolved with where enemies are, it gives the
    tiles from which the spell would reach one. Ground only: the game's data says its area hits
    the ground and not the air (rl/card_stats.json a_gnd / a_air: Earthquake, The Log, Barbarian
    Barrel), so flying enemies are no target for it. (Until 2026-12-05 every spell counted them.)"""
    from rl.env import TwoPlayerEnv
    from rl.model import STATS_FILE
    stats = json.loads(STATS_FILE.read_text(encoding="utf-8"))["cards"]
    out = {}
    for card, area in TwoPlayerEnv.SPELL_AREA.items():
        if card not in vocab.card_id:
            continue
        if area[0] == "circle":
            rr = area[1] + 0.5
            R = int(math.floor(rr))
            offs = [(dr, dc) for dr in range(-R, R + 1) for dc in range(-R, R + 1) if dr * dr + dc * dc <= rr * rr]
        else:
            w, length = int(math.floor(area[1] + 0.5)), int(math.floor(area[2] + 0.5))
            R = max(w, length)
            offs = [(dr, dc) for dr in range(0, length + 1) for dc in range(-w, w + 1)]
        k = torch.zeros(1, 1, 2 * R + 1, 2 * R + 1, device=device)
        for dr, dc in offs:
            k[0, 0, R + dr, R + dc] = 1.0
        s = stats.get(card, {})
        out[vocab.card_id[card]] = (card, k, R, bool(s.get("a_gnd") and not s.get("a_air")))
    return out


def spell_aim_term(probs, grid, hand, mask, a):
    """The spell-aim floor as a loss term (multiplied by a.spell_aim_coef), and per spell the
    share logged: of the chance of casting that spell, how much goes to tiles from which its area
    reaches a target, averaged over the decisions where it could be cast and could reach one. A
    target: an enemy troop or building (grid channels 4-6, their HP), or an enemy tower (King
    included) only when it is low (channel 7, its HP: at most a.spell_aim_tower_hp). A healthy
    tower is neutral: chipping one is sometimes right (a win condition that won't get through), so
    tiles where all the spell would hit is a healthy tower are left out of the share altogether,
    neither aimed nor wasted. (Until run3 ~6380 they counted as missed, which pushed spells off
    towers and, through the tile scoring all cards share, Goblin Barrels too: on a tower 30% -> 8%
    within 3 updates of the floor coming back at 6230.) With no target in reach at all the
    decision is left out. Each spell
    below a.spell_aim_floor is pushed up in log terms; above it wins alone decide. run3 (update
    ~4740, measured where they land): The Log reached nothing on 44-54% of casts, Barbarian
    Barrel 59%, Rocket 66%; Tornado and Lightning ~15%."""
    zero = probs.new_zeros(())
    kernels = getattr(a, "spell_kernels", None) or {}
    if not kernels:
        return zero, {}
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    g = grid.float()
    ground = (g[:, 4:5] + g[:, 6:7]) > 0                                            # enemy ground troops / buildings
    troops = ground | (g[:, 5:6] > 0)                                               # ... and flying ones
    tower_hp = g[:, 7:8]                                                            # enemy towers, King included
    low_tower = (tower_hp > 0) & (tower_hp <= getattr(a, "spell_aim_tower_hp", 1000) / 1000.0)
    enemy = (troops | low_tower).float()                                            # [B, 1, H, W]
    enemy_ground = (ground | low_tower).float()                                     # (for ground-only spells)
    any_tower = (tower_hp > 0).float()
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    ids = hand[:, :N_SLOTS].long()
    loss, shares = zero, {}
    as_loss = bool(a.spell_aim_coef and a.spell_aim_floor)
    if not as_loss:
        # measured only (spell_aim_coef 0): no learning graph, and each spell's share kept on the
        # device as (sum, count), read once after the learning passes (ppo_update), not here -
        # reading back stalled the GPU queue every minibatch (2026-12-04 profile: ~8% of an update)
        with torch.no_grad():
            for cid, (name, k, R, gnd_only) in kernels.items():
                here = ids == cid
                reach = (torch.nn.functional.conv2d(enemy_ground if gnd_only else enemy, k, padding=R) > 0).flatten(1)
                on_tower = (torch.nn.functional.conv2d(any_tower, k, padding=R) > 0).flatten(1) & ~reach
                good = legal & reach[:, None, :]
                counted = legal & ~on_tower[:, None, :]
                at = here & good.any(-1)
                each = (tiles * good).sum(-1) / ((tiles * counted).sum(-1) + 1e-12)
                shares["aim_" + name] = ((each * at).sum(), at.sum())
        return loss, shares
    for cid, (name, k, R, gnd_only) in kernels.items():
        here = ids == cid                                                           # [B, 4]
        if not here.any():
            continue
        reach = (torch.nn.functional.conv2d(enemy_ground if gnd_only else enemy, k, padding=R) > 0).flatten(1)  # [B, CELLS]
        # tiles where all it would hit is a healthy tower: neutral, left out of the share
        # altogether (a chip on a tower is neither aimed nor wasted: wins decide those)
        on_tower = (torch.nn.functional.conv2d(any_tower, k, padding=R) > 0).flatten(1) & ~reach
        good = legal & reach[:, None, :]
        counted = legal & ~on_tower[:, None, :]
        at = here & good.any(-1)
        if not at.any():
            continue
        share = ((tiles * good).sum(-1) / ((tiles * counted).sum(-1) + 1e-12))[at].mean()
        shares["aim_" + name] = float(share.item())
        if a.spell_aim_coef and a.spell_aim_floor:
            loss = loss + torch.relu(math.log(a.spell_aim_floor) - torch.log(share + 1e-12))
    return loss, shares


# An X-Bow's (and a Mortar's) reach, centre to centre: its range (11.5 tiles) plus its own radius
# (0.6) plus the target tower's radius (game data). Checked on the real engine 2026-12-03: from
# (4500, 12500), 13.04 tiles from the left princess tower's centre, it hits; from (5500, 12500),
# 13.15, it doesn't. (Until run3 ~14100 the 0.6 was left out, so the centre spots just before the
# river, which reach a princess tower, weren't counted as in range.)
XBOW_RANGE = 11500 + 600


def xbow_tiles(device):
    """(CELLS,) bool: the tiles, in a player's own view, from which an X-Bow reaches an enemy tower:
    within XBOW_RANGE plus the tower's radius (princess 1, king 1.4) of a tower's centre. On the
    own half that is the rows before the river in each lane, the two in the middle included."""
    from rl.env import CELLS, TILE, W
    towers = [(3500, 25500, 1000), (14500, 25500, 1000), (9000, 29000, 1400)]
    out = []
    for c in range(CELLS):
        row, col = divmod(c, W)
        x, y = col * TILE + TILE // 2, row * TILE + TILE // 2
        out.append(any(math.hypot(x - tx, y - ty) <= XBOW_RANGE + r for tx, ty, r in towers))
    return torch.tensor(out, device=device)


# Where it places some cards, measured only (nothing pushes these: it should find out itself).
# name -> (card, tiles in its own view). By chance (every legal tile alike): Golem back ~26% and
# bridge ~22% (of 238 troop tiles), Hog Rider bridge ~22%, Goblin Barrel on a tower ~5% (of 576),
# X-Bow in range ~13% (30 of 232 building tiles, all towers standing). The tower ones count only
# the enemy towers still standing (an X-Bow in a fallen tower's lane reaches nothing; with one
# down, spots in the opened side that reach the king count)
PLACES = {
    "golem_back": ("Golem", "back"),          # behind the King Tower and right beside it (place_tiles)
    "golem_bridge": ("Golem", "bridge"),      # a bridge's 3 columns, the 3 rows before the river
    "hog_bridge": ("HogRider", "bridge_any"),     # (jumps the river: the whole width)
    "barrel_tower": ("GoblinBarrel", "tower"),    # on an enemy tower or within 2 tiles of it (as "near")
    "xbow_in_range": ("Xbow", "xbow"),        # within its reach (XBOW_RANGE) plus the tower's radius
    # stage 4's new decks (2026-11-30)
    "lava_corner": ("LavaHound", "corner"),   # a back corner: the 3x3 tiles in each (place_tiles)
    "lava_back": ("LavaHound", "back"),       # the back as the Golem's: behind and right beside the King Tower
    "lava_bridge": ("LavaHound", "bridge_any"),   # (flies: the whole width)
    "loon_bridge": ("Balloon", "bridge_any"),
    "miner_tower": ("Miner", "near"),         # within 2 tiles of an enemy tower, corners included
    "wb_bridge": ("Wallbreakers", "bridge"),
    "ram_bridge": ("BattleRam", "bridge"),
    "rg_bridge": ("RoyalGiant", "bridge"),
    # defensive buildings in the pulling spot: the middle of its own half (columns 6-11), 3-6 tiles
    # before the river (rows 9-12), where a building pulls a Hog Rider or a Golem off its lane
    # towards the King Tower so both towers can shoot it
    "cannon_pull": ("Cannon", "pull"),
    "tesla_pull": ("Tesla", "pull"),
    "inferno_pull": ("InfernoTower", "pull"),
    "tombstone_pull": ("Tombstone", "pull"),
    "bombtower_pull": ("BombTower", "pull"),
    # stage 5's new decks (2026-12-02)
    "gy_tower": ("Graveyard", "close"),       # within 3 tiles of an enemy tower's centre (its 5-tile
                                              # circle then covers the tower)
    "mortar_in_range": ("Mortar", "xbow"),    # its reach, the X-Bow's (same range and size)
    "giant_bridge": ("Giant", "bridge"),
    "ggiant_bridge": ("GoblinGiant", "bridge"),
    "egiant_bridge": ("ElectroGiant", "bridge"),
    "egolem_bridge": ("ElixirGolem", "bridge"),
    "hogs_bridge": ("RoyalHogs", "bridge_any"),
    "musk_back": ("ThreeMusketeers", "back"), # (split behind its towers, the slow push)
    "drill_tower": ("GoblinDrill", "near"),
    "skelbarrel_bridge": ("SkeletonBalloon", "bridge_any"),
    "cage_pull": ("GoblinCage", "pull"),
    "collector_back": ("Elixir Collector", "pump"),   # (at least 1 row behind the Princess Towers: place_tiles)
}
# defensive buildings whose plays are counted by what was on its half then (TwoPlayerEnv.
# building_summary): logged <name>_answer, the share played with an enemy troop or building there
BUILDINGS = {"cannon": "Cannon", "tesla": "Tesla", "inferno": "InfernoTower", "tombstone": "Tombstone",
             "bombtower": "BombTower", "cage": "GoblinCage"}
# the enemy towers in a player's own view, in the order of its observation's tower HP (scalars
# 8-10: king, the princess tower at x 3500, the one at x 14500): (x, y, on-tower radius, radius)
ENEMY_TOWERS = ((9000, 29000, 2000, 1400), (3500, 25500, 1500, 1000), (14500, 25500, 1500, 1000))
ENEMY_HP = slice(8, 11)


# How likely it is to go for some big cards, measured only: name -> card. Logged as
# <name>_save_chance (when it can't afford the card: the chance it picks "save up for it") and
# <name>_play_chance (when it can play it: the chance it plays it now, anywhere)
CHANCES = {"golem": "Golem", "xbow": "Xbow"}


def card_save_term(probs, hand, mask, a):
    """Save floors for chosen cards (--save-floors, e.g. Golem:0.06) as a loss term (multiplied by
    a.card_save_coef): for each, its chance of "save up for this card" averaged over the decisions
    where that save-up is offered (the card in hand, not affordable yet); below its floor it is
    pushed up in log terms, above it wins alone decide. run3 ~4910: with no floor, the chance of
    saving for the Golem slid from 8.5% to 5.7% and Golems per battle from 1.1 to 0.7."""
    zero = probs.new_zeros(())
    floors = getattr(a, "card_save_ids", None) or {}
    if not floors or not getattr(a, "card_save_coef", 0.0):
        return zero
    from rl.env import N_SLOTS, SAVE_BASE
    ok = mask[:, SAVE_BASE:SAVE_BASE + N_SLOTS]
    p = probs[:, SAVE_BASE:SAVE_BASE + N_SLOTS]
    loss = zero
    for cid, floor in floors.items():
        at = (hand[:, :N_SLOTS].long() == cid) & ok
        rows = at.any(-1)
        if rows.any():
            mean = (p * at).sum(-1)[rows].mean()
            loss = loss + torch.relu(math.log(floor) - torch.log(mean + 1e-12))
    return loss


def card_chances(probs, hand, mask, a) -> dict:
    """{name_save_chance, name_play_chance} for CHANCES, each averaged over the decisions where
    that choice was open (missing: none this minibatch)."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE, SAVE_BASE
    out = {}
    ids = getattr(a, "chance_ids", None) or {}
    if not ids:
        return out
    save_ok = mask[:, SAVE_BASE:SAVE_BASE + N_SLOTS]                                  # [B, 4]
    play_ok = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).any(-1)                 # [B, 4]
    p_save = probs[:, SAVE_BASE:SAVE_BASE + N_SLOTS]
    p_play = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1)
    for name, cid in ids.items():
        here = hand[:, :N_SLOTS].long() == cid
        for kind, ok, p in (("save", save_ok, p_save), ("play", play_ok, p_play)):
            at = here & ok
            rows = at.any(-1)
            # (sum, count) kept on the device, read once after the learning passes (ppo_update)
            out[f"{name}_{kind}_chance"] = (((p * at).sum(-1) * rows).sum(), rows.sum())
    return out


def place_tiles(kind: str, device):
    """A PLACES tile set in a player's own view (row 0 = its back row): (CELLS,) bool, or for
    the tower ones (3, CELLS), one row per enemy tower (ENEMY_TOWERS order)."""
    from rl.env import CELLS, TILE, W
    rows_cols = [divmod(c, W) for c in range(CELLS)]
    # the back (user 2026-12-03): the 6 back-row tiles behind the King Tower, and in the 2 rows in
    # front of them only the tiles right beside the King Tower (columns 6 and 11). (Until run3 ~14130
    # the 5 back rows, all columns; for a few updates before that the 7 back rows.)
    if kind == "back":
        return torch.tensor([(r == 0 and 6 <= c <= 11) or (1 <= r <= 2 and c in (6, 11)) for r, c in rows_cols],
                            device=device)
    # an Elixir Collector's back (user 2026-12-04; was "back", the Golem's, until run3 15800): a
    # Collector is 3x3, so any tile at least 1 row farther back than the Princess Towers' center row
    # (row 6): rows 0-5, all columns
    if kind == "pump":
        return torch.tensor([r <= 5 for r, _ in rows_cols], device=device)
    # a back corner (user 2026-12-03): the 3x3 tiles in each back corner, rows 1-3 (row 0 is played
    # only behind the King Tower), columns 0-2 / 15-17. (Until run3 ~14200 the 5 back rows, columns
    # 0-4 / 13-17.)
    if kind == "corner":
        return torch.tensor([1 <= r <= 3 and (c <= 2 or c >= 15) for r, c in rows_cols], device=device)
    # the bridge (user 2026-12-03): each bridge's 3 tiles across (columns 2-4 and 13-15: Knights
    # walking over on the real engine cross at x 2.3-4.8 and 13.2-15.7) in the 3 rows before the
    # river. (Until run3 ~14130 those 3 rows across the whole width, the middle included.)
    if kind == "bridge":
        return torch.tensor([12 <= r <= 14 and (2 <= c <= 4 or 13 <= c <= 15) for r, c in rows_cols], device=device)
    # for a troop that jumps the river (JumpEnabled in the game data: Hog Rider, Royal Hogs, Ram
    # Rider, Prince, Dark Prince) or flies over it: the 3 rows before the river across the whole
    # width, since it crosses anywhere (user 2026-12-03)
    if kind == "bridge_any":
        return torch.tensor([12 <= r <= 14 for r, _ in rows_cols], device=device)
    if kind == "pull":
        return torch.tensor([9 <= r <= 12 and 6 <= c <= 11 for r, c in rows_cols], device=device)
    if kind in ("tower", "near"):
        # on or beside a tower, one area for both (user 2026-12-03): the tower's square (on: half
        # its side) and 2 tiles around it, corners included. (Until run3 ~14100 circles: 1.5 / 2
        # tiles from the centre for "tower", the edge + 1 tile for "near"; then for a few updates
        # the square alone / the square + 1 tile.) A princess tower's reaches 3 rows above and below it
        # (user 2026-12-03, from run3 ~14400; was 2 like its sides and the King Tower's)
        side, upd = 2000, lambda tx: 2000 if tx == 9000 else 3000
        return torch.tensor([[abs(c * TILE + TILE // 2 - tx) <= on + side and abs(r * TILE + TILE // 2 - ty) <= on + upd(tx)
                              for r, c in rows_cols] for tx, ty, on, rad in ENEMY_TOWERS], device=device)
    reach = ((lambda on, rad: 3000) if kind == "close"
             else (lambda on, rad: XBOW_RANGE + rad))                                    # (an X-Bow's reach)
    return torch.tensor([[math.hypot(c * TILE + TILE // 2 - tx, r * TILE + TILE // 2 - ty) <= reach(on, rad)
                          for r, c in rows_cols] for tx, ty, on, rad in ENEMY_TOWERS], device=device)


def place_shares(probs, hand, mask, a, scalars=None) -> dict:
    """{name: share} for PLACES: of the chance of playing that card, how much goes to its tiles,
    averaged over the decisions where it could be played there (missing: none this minibatch).
    The tower sets count only the enemy towers standing at that decision (scalars: their HP)."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    out = {}
    places = getattr(a, "places", None) or {}
    if not places:
        return out
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    total = tiles.sum(-1) + 1e-12
    for name, (card_id, where) in places.items():
        if where.dim() == 2:                                   # per enemy tower: those still standing
            if scalars is None:
                continue
            standing = (scalars[:, ENEMY_HP] > 0).float()      # [B, 3]
            where = (standing @ where.float()) > 0             # [B, CELLS]
            good = legal & where[:, None, :]
        else:
            good = legal & where
        at = (hand[:, :N_SLOTS].long() == card_id) & good.any(-1)
        if at.any():
            out[name] = float(((tiles * good).sum(-1) / total)[at].mean().item())
    return out


def place_matrix(places: dict, device):
    """For place_sums: the PLACES tile sets as one (CELLS, Q) matrix, and per name its card id and
    its column (a tower set: the first of 8 columns, one per pattern of standing enemy towers -
    bit t set: tower t still up - each the union of those towers' tiles, as place_shares counts)."""
    cols, info = [], []
    for card_id, where in places.values():
        if where.dim() == 2:
            info.append((card_id, len(cols), True))
            for pat in range(8):
                on = [t for t in range(where.shape[0]) if pat >> t & 1]
                cols.append(where[on].any(0) if on else torch.zeros_like(where[0]))
        else:
            info.append((card_id, len(cols), False))
            cols.append(where)
    return torch.stack(cols, 1).float().to(device), info


def place_sums(probs, hand, mask, a, scalars, did, k1: int):
    """place_shares by deck, added up on the device (no reading back per minibatch): [len(a.places),
    2, k1] - for each PLACES name, each deck's summed share (as place_shares measures one decision)
    and its count of decisions. `did`: each decision's deck index (k1 - 1: none). All names at once
    through place_matrix (2026-12-04: one name at a time was ~10% of an update; same numbers up
    to rounding)."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    places = getattr(a, "places", None) or {}
    out = probs.new_zeros(len(places), 2, k1)
    if not places:
        return out
    key = (id(places), probs.device)
    if getattr(a, "_place_mat_key", None) != key:
        a._place_mat, a._place_info = place_matrix(places, probs.device)
        a._place_mat_key = key
    M, info = a._place_mat, a._place_info
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    total = tiles.sum(-1) + 1e-12                                              # [B, 4]
    lf = legal.to(M.dtype)
    got = (tiles * lf) @ M                                                     # [B, 4, Q]: chance on each set
    can = (lf @ M) > 0                                                         # [B, 4, Q]: a legal tile in it
    B = probs.shape[0]
    col = torch.tensor([c for _, c, _ in info], device=probs.device)          # [P]
    tower = torch.tensor([t for _, _, t in info], device=probs.device)
    if scalars is not None:
        bits = (scalars[:, ENEMY_HP] > 0).long()                               # [B, 3]
        pat = (bits * torch.tensor([1, 2, 4], device=probs.device)).sum(-1)    # [B]
    else:
        pat = torch.zeros(B, dtype=torch.long, device=probs.device)
    cols = col[None, :] + tower[None, :].long() * pat[:, None]                 # [B, P]
    idx = cols[:, None, :].expand(B, N_SLOTS, -1)
    g, c = got.gather(2, idx), can.gather(2, idx)                              # [B, 4, P]
    ids = torch.tensor([cid for cid, _, _ in info], device=probs.device)
    at = (hand[:, :N_SLOTS].long()[:, :, None] == ids) & c                     # [B, 4, P]
    if scalars is None:
        at = at & ~tower.bool()                                                # (tower sets: not measured)
    share = (g / total[:, :, None] * at).sum(1)                                # [B, P] (a card in two slots: twice)
    cnt = at.sum(1).to(share.dtype)
    out[:, 0].index_add_(1, did, share.T.contiguous())
    out[:, 1].index_add_(1, did, cnt.T.contiguous())
    return out


def place_sums_slow(probs, hand, mask, a, scalars, did, k1: int):
    """place_sums one name at a time (until 2026-12-04): kept to check place_sums against."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    places = getattr(a, "places", None) or {}
    out = probs.new_zeros(len(places), 2, k1)
    if not places:
        return out
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    total = tiles.sum(-1) + 1e-12
    standing = (scalars[:, ENEMY_HP] > 0).float() if scalars is not None else None
    for i, (card_id, where) in enumerate(places.values()):
        if where.dim() == 2:                                   # per enemy tower: those still standing
            if standing is None:
                continue
            good = legal & ((standing @ where.float()) > 0)[:, None, :]
        else:
            good = legal & where
        at = (hand[:, :N_SLOTS].long() == card_id) & good.any(-1)              # [B, 4]
        share = ((tiles * good).sum(-1) / total * at).sum(-1)                  # [B] (a card in two slots: twice)
        cnt = at.sum(-1).to(share.dtype)
        out[i, 0].index_add_(0, did, share)
        out[i, 1].index_add_(0, did, cnt)
    return out


def calm_slots(probs, hand, mask, units, card_kind):
    """The troop cards that could be played on an empty board (no troop, building or spell of either
    side, towers aside): [B, 4] which hand slots, and each slot's placement over the tiles as shares
    of 1 [B, 4, CELLS]."""
    import torch
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    from rl.model import KINDS
    present, tower = units[..., 9] > 0, units[..., 7] > 0
    empty = ~(present & ~tower).any(-1)                                         # [B]
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    troop = card_kind[hand[:, :N_SLOTS].long()] == KINDS.index("troop")         # [B, 4]
    at = troop & legal.any(-1) & empty[:, None] & (hand[:, :N_SLOTS] > 0)
    return at, tiles / (tiles.sum(-1, keepdim=True) + 1e-12)


def calm_tile_sums(probs, hand, mask, units, card_kind):
    """Measured (user 2026-12-03), for those empty-board troop cards (calm_slots): the share on each
    one's own top tile, summed (logged as calm_one_tile: 1 = every such card on a single tile of its
    own; spread evenly over the own half, ~0), their count, then their shares summed tile by tile
    (calm_shared_tile: the most crowded tile's share of them all, which calm_tile_term caps):
    [2 + CELLS] on the device."""
    import torch
    at, q = calm_slots(probs, hand, mask, units, card_kind)
    w = at.to(q.dtype)
    top = q.max(-1).values
    return torch.cat([torch.stack([(top * w).sum(), w.sum()]), (q * w[..., None]).sum((0, 1))])


def calm_tile_term(probs, hand, mask, units, card_kind, a):
    """The empty-board tile push as a loss term (multiplied by a.calm_tile_coef), and whether it
    pushed (0 or 1). User 2026-12-03: troops played on an empty board had collapsed onto one tile
    beside the King Tower (row 2 col 6, left lane only: 28 of 31 troop cards, ~88% of their
    placement); some troops belonging on one spot is fine, every troop on the same one is not.
    So it judges the tiles all those troop cards share, not each card: their placements pooled over
    the minibatch, and the most crowded tile's share pushed down, in log terms, while it is above
    a.calm_tile_cap. The tile only, never whether to play or which card. The push takes that
    tile's share away in proportion, so each card moves toward its own next-likeliest tiles, and a
    card that wins where it was gets pulled back by the wins; each card may still sit on one tile
    of its own. Fewer than 20 such cards in the minibatch: not judged."""
    import torch
    zero = probs.new_zeros(())
    if not getattr(a, "calm_tile_coef", 0.0):
        return zero, 0.0
    at, q = calm_slots(probs, hand, mask, units, card_kind)
    w = at.to(q.dtype)
    n = w.sum()
    # (fewer than 20: the push times 0, worked out anyway - deciding it here read the GPU back)
    shared = (q * w[..., None]).sum((0, 1)) / n.clamp(min=1)                     # [CELLS]
    gap = torch.relu(torch.log(shared.max() + 1e-12) - math.log(a.calm_tile_cap)) * (n >= 20)
    return gap, (gap > 0).float()


def place_floor_term(probs, hand, mask, a, scalars):
    """Temporary placement floors (--place-floors, e.g. barrel_tower:0.3) as a loss term, multiplied
    by a.place_coef_now (the main loop sets it each update: --place-floor-coef until
    --place-floor-until, then fading to 0 over --place-floor-fade updates): for each PLACES name,
    its share (as place_shares measures it) below its floor is pushed up in log terms; above it,
    wins alone decide. run3: Goblin Barrels on a tower 30% (~6200) -> 5% after the spell-aim floor
    came back at 6230 (healthy towers counted as misses then, and the tile scoring is shared by
    all cards); user: a temporary push back to how it was."""
    zero = probs.new_zeros(())
    floors = getattr(a, "place_floor_ids", None) or {}
    if not floors or not getattr(a, "place_coef_now", 0.0) or scalars is None:
        return zero
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    total = tiles.sum(-1) + 1e-12
    loss = zero
    for name, floor in floors.items():
        card_id, where = a.places[name]
        if where.dim() == 2:                                   # per enemy tower: those still standing
            standing = (scalars[:, ENEMY_HP] > 0).float()
            where = (standing @ where.float()) > 0
            good = legal & where[:, None, :]
        else:
            good = legal & where
        at = (hand[:, :N_SLOTS].long() == card_id) & good.any(-1)
        if at.any():
            share = ((tiles * good).sum(-1) / total)[at].mean()
            loss = loss + torch.relu(math.log(floor) - torch.log(share + 1e-12))
    return loss


def xbow_floor_term(probs, hand, mask, a):
    """The X-Bow placement floor as a loss term (multiplied by a.xbow_coef), and the share
    (logged, -1 when there was none to measure): of the chance of playing an X-Bow, how much goes
    to tiles where it reaches an enemy tower (xbow_tiles), averaged over the decisions where an
    X-Bow could be played on such a tile. Below a.xbow_floor it is pushed up in log terms, above
    it wins alone decide where. run3 played X-Bows but none in range of a tower (mid-field, at
    the back), so it never saw one work."""
    zero = probs.new_zeros(())
    if not a.big_floor_coef or not a.xbow_coef or not a.xbow_floor or a.xbow_id is None:
        return zero, -1.0
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)                         # [B, 4, CELLS]
    good = legal & a.xbow_tile_mask                                                  # in-range legal tiles
    where = (hand[:, :N_SLOTS].long() == a.xbow_id) & good.any(-1)                   # [B, 4]
    if not where.any():
        return zero, -1.0
    tiles = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS)
    share = (tiles * good).sum(-1) / (tiles.sum(-1) + 1e-12)                         # [B, 4]
    mean = share[where].mean()
    gap = torch.relu(math.log(a.xbow_floor) - torch.log(mean + 1e-12))
    return gap, float(mean.item())


def big_floor_term(probs, hand, mask, a):
    """The big-card floors as a loss term (multiplied by a.big_floor_coef), and how many big
    cards were below each: (loss, below the save floor, below the play floor).

    Big cards cost a.big_card_cost (5) or more (Golem, X-Bow, Rocket, Lightning, Inferno Tower...).
    For each one in the minibatch, averaged over the decisions where it was in hand:
      * save floor: while it can't be paid for and saving up for it is offered, the chance of
        "save up for this card" is at least a.big_save_floor;
      * play floor: while it can be played, the chance of playing it is at least a.big_play_floor.
    Below a floor it is pushed up in log terms; above, wins alone decide. run3 never played a
    Golem and rarely an X-Bow: the general save floor mostly brought saves to 9, the card floor's
    0.5% hardly ever tried an 8-elixir card once it could, and a reward for their damage had
    nothing to reward. These make it try them until the results say whether they are worth it."""
    zero = probs.new_zeros(())
    if not a.big_floor_coef or a.card_cost is None:
        return zero, 0.0, 0.0
    from rl.env import CELLS, N_SLOTS, PLAY_BASE, SAVE_BASE
    ids = hand[:, :N_SLOTS].long()
    big = a.card_cost[ids] >= a.big_card_cost                                        # [B, 4]
    playable = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).any(-1)                # [B, 4]
    saveable = mask[:, SAVE_BASE:SAVE_BASE + N_SLOTS]                                 # [B, 4]
    play = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1)
    save = probs[:, SAVE_BASE:SAVE_BASE + N_SLOTS]
    total, below = zero, []
    for share, where, floor in ((save, big & saveable, a.big_save_floor), (play, big & playable, a.big_play_floor)):
        if not floor or not where.any():
            below.append(0.0)
            continue
        cid = torch.where(where, ids, torch.zeros_like(ids)).flatten()
        n = int(cid.max().item()) + 1
        tot = share.new_zeros(n).index_add(0, cid, (share * where).flatten())
        cnt = share.new_zeros(n).index_add(0, cid, where.float().flatten())
        # judged from a single decision on: an 8-elixir Golem is playable on only a few decisions a
        # minibatch, so a minimum of 10 (as the card floor has) meant its play floor never applied
        judged = cnt[1:] >= 1                                                     # (id 0: not counted)
        if not judged.any():
            below.append(0.0)
            continue
        mean = tot[1:][judged] / cnt[1:][judged]
        gap = torch.relu(math.log(floor) - torch.log(mean + 1e-12))
        total = total + gap.sum()
        below.append(float((gap > 0).sum().item()))
    return total, below[0], below[1]


def save_term(probs, mask, a):
    """The save floor as a loss term (multiplied by a.save_coef), and whether it pushed (0 or 1).

    On decisions where a card in hand can't be played now (not enough elixir, mostly) and a
    save-up is offered: the AI's chance of saving up, averaged over the minibatch. Below
    a.save_floor it is pushed up (in log terms, like the card floor); above it wins alone decide.
    The card floor can't do this: it only counts a card while it is playable, and an AI that
    spends at ~3 elixir never has 8 for a Golem, so the Golem was never counted (run3: 0 Golems
    in stage 1.5). And left alone the save-ups died out (14 -> 4 a battle in ~110 updates):
    early saves weren't followed by a good play, so it never found out what saving is for."""
    if not a.save_coef or not a.save_floor:
        return probs.new_zeros(()), 0.0
    from rl.env import CELLS, N_SLOTS, PLAY_BASE, SAVE_BASE
    stuck = (~mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).any(-1)).any(-1)       # a card it can't play now
    can_save = mask[:, SAVE_BASE:PLAY_BASE].any(-1)
    on = stuck & can_save
    if int(on.sum().item()) < 20:                                                   # too few to judge
        return probs.new_zeros(()), 0.0
    share = probs[on][:, SAVE_BASE:PLAY_BASE].sum(-1).mean()
    gap = torch.relu(math.log(a.save_floor) - torch.log(share + 1e-12))
    return gap, float(gap.item() > 0)


def card_term(probs, hand, mask, a, did=None):
    """The card floor as a loss term (multiplied by a.card_coef), and how many cards were below it.

    For each card in the minibatch - with did (each decision's deck index) and a.card_floor_by_deck,
    each card of each deck (user 2026-12-02: a card one deck neglects was not pushed while the other
    decks with it played it enough) - its average chance of being played on the decisions where it
    was in hand and playable (ready, affordable, with a legal tile). A card below a.card_floor gets
    pushed up, in log terms (a card at 0.05% is as far below 1% as 1% is below 20%), until it is
    back at the floor; above it nothing happens and wins alone decide how often it is played. It
    keeps a card the AI went off early (its first random Fireballs wasted elixir, so it stopped
    trying them) in play now and then, so it can still find out what the card is good for. Cards
    seen on fewer than 20 decisions in the minibatch aren't judged (by deck: a.card_floor_min, 10:
    a minibatch has ~50 decisions a deck with 20 decks)."""
    if not a.card_coef or not a.card_floor:
        return probs.new_zeros(()), 0.0
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    share = probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1)               # [B, 4] chance per slot
    legal = mask[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).any(-1)                # [B, 4] playable now
    ids = torch.where(legal, hand[:, :N_SLOTS].long(), torch.zeros_like(hand[:, :N_SLOTS].long()))
    # (sizes known ahead where they can be: every card id / every deck index, so nothing is read
    # back from the GPU - each read stalled the minibatch's queue, 2026-12-06)
    cost = getattr(a, "card_cost", None)
    n = len(cost) if cost is not None else int(ids.max().item()) + 1
    by_deck = did is not None and getattr(a, "card_floor_by_deck", 0)
    if by_deck:                                     # (deck, card) as one index: deck x n + card
        k = getattr(a, "_n_decks", None) or int(did.max().item()) + 1
        ids = torch.where(legal, did[:, None] * n + ids, torch.zeros_like(ids))
    else:
        k = 1
    ids = ids.flatten()
    tot = share.new_zeros(k * n).index_add(0, ids, (share * legal).flatten())
    cnt = share.new_zeros(k * n).index_add(0, ids, legal.float().flatten())
    real = torch.arange(k * n, device=ids.device) % n != 0                         # (card id 0: no card / not playable)
    judged = real & (cnt >= (getattr(a, "card_floor_min", 10) if by_deck else 20))
    # (the cards not judged count 0: the same sum as over the judged ones alone)
    mean = tot / cnt.clamp(min=1)
    gap = torch.relu(math.log(a.card_floor) - torch.log(mean + 1e-12)) * judged
    return gap.sum(), (gap > 0).sum().float()


def ability_term(probs, mask, a, deck):
    """The champion ability floor as a loss term (multiplied by a.ability_coef), and how many
    champions were below it - the card floor's way (card_term, by card across decks) for the
    ability button, which no card floor covers (user 2026-12-12: it pressed on ~0.03% of the moves
    it could, ~1 press in 10 updates, too few to learn when pressing wins). Per champion (the one
    in the deck: ob["deck"], a list has at most one), over every deck holding it, its average
    chance of pressing on the moves where the button could be pressed; under a.ability_floor it
    is pushed up in log terms until back at the floor, above it wins alone decide. A champion with
    fewer than a.ability_min such moves in the minibatch isn't judged (3: a minibatch holds ~30
    pressable moves over ~5 champions; the card floor's 10 left most never judged). The chances
    are the net's own, not sampled presses, so a few moves are already a fair average. Training
    only: it is a loss term."""
    if not getattr(a, "ability_coef", 0.0) or not getattr(a, "ability_floor", 0.0):
        return probs.new_zeros(()), 0.0
    import torch
    from rl.env import ABILITY, ABILITY2
    lut = a.champ_lut                                   # card id -> champion index, -1 for the rest
    k = int(a.n_champs)
    ci = lut[deck.long()].max(1).values                 # (the deck's champion, -1 for none)
    can = mask[:, ABILITY] & (ci >= 0)
    ci = ci.clamp(min=0)
    p = probs[:, ABILITY:ABILITY2 + 1].float().sum(1) * can
    tot = p.new_zeros(k).index_add(0, ci, p)
    cnt = p.new_zeros(k).index_add(0, ci, can.float())
    judged = cnt >= getattr(a, "ability_min", 3)
    gap = torch.relu(math.log(a.ability_floor) - torch.log(tot / cnt.clamp(min=1) + 1e-12)) * judged
    return gap.sum(), (gap > 0).sum().float()


def entropy_term(ent_choice, a):
    """The exploration bonus as a loss term (multiplied by a.ent), and whether it pushed (0 or 1).

    With a floor (a.ent_floor, the default) it only pushes while the minibatch's average choice
    entropy is below the floor: it keeps the AI from narrowing into one habit (always wait, or
    always the same card) and does nothing above it, where wins alone shape the play. A constant
    bonus (a.ent_floor None) pulled toward an even spread over 7 waits and 4 cards, i.e. a card on
    ~4 decisions in 11: run2 (0.01, all actions) and run3 (0.005, choice only) both drifted into
    playing more and more cards whenever wins were scarce."""
    if a.ent_floor is None:
        return -ent_choice, 1.0
    gap = a.ent_floor - ent_choice
    return torch.relu(gap), (gap > 0).float()      # (left on the device: read after the passes)


def choice_entropy(probs):
    """Entropy of the choice alone: each wait, the ability, or one of the 4 hand cards (a card's
    share is the sum over its tiles). probs: [B, N_ACTIONS] from the masked distribution."""
    from rl.env import CELLS, N_SLOTS, PLAY_BASE
    p = torch.cat([probs[:, :PLAY_BASE], probs[:, PLAY_BASE:].reshape(-1, N_SLOTS, CELLS).sum(-1)], 1)
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


# ----------------------------------------------------------------------------- main
def keep_awake() -> bool:
    """Ask Windows not to sleep while this process runs (SetThreadExecutionState with
    ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED, from the main thread, which lives as
    long as the run): released by itself when training stops. The screen stays on too: on a
    Modern Standby laptop (S0 low power idle) standby begins when the screen turns off, whatever
    the system-required request (run3 2026-12-01: the screen went off at 4:24 pm, training froze
    ~4:52-5:07). Changes no power settings; a closed lid or the power button still sleeps.
    (run3 2026-11-28: the PC slept and the run stalled.) True when Windows took it."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                                                                   | ES_DISPLAY_REQUIRED))
    except Exception:                       # noqa: BLE001 (only a convenience)
        return False


def drift_watchers(run: Path) -> list:
    """The process ids of tools/drift_watch.py processes watching `run` (any run when its --run is
    missing: the default is runs/run3)."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            c = p.info["cmdline"] or []
            if "python" not in (p.info["name"] or "").lower() or not any(x.endswith("drift_watch.py") for x in c):
                continue
            r = c[c.index("--run") + 1] if "--run" in c[:-1] else "runs/run3"
            if Path(r).name == run.name:
                out.append(p.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            continue
    return out


def start_drift_watch(run: Path) -> str:
    """Start tools/drift_watch.py for this run unless one is running: the viewer's "change between
    snapshots" graphs come from it. Until 2026-12-11 it was started by hand in a terminal tab and
    stopped with that tab (the graphs went empty from 24550 until noticed at ~24880, and before); now
    training starts it, detached from any window so closing a tab doesn't end it, its output in
    runs/<run>/drift_watch.log. It catches up on every snapshot it missed. -> what was done."""
    if drift_watchers(run):
        return "already running"
    try:
        import subprocess
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(run / "drift_watch.log", "a", encoding="utf-8") as log:
            subprocess.Popen([sys.executable, "-I", str(ROOT / "tools" / "drift_watch.py"), "--run", str(run)],
                             cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=flags, close_fds=True)
        return "started"
    except Exception as e:                  # noqa: BLE001 (only the drift graphs depend on it)
        return f"not started ({type(e).__name__}: {e})"


def save_atomic(obj, path: Path):
    """Write a checkpoint so a reader (or a run killed mid-write) never sees half a file: to a
    temporary file first, then moved over the old one."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                 # Windows: someone (viewer, exam) has the old file open
            time.sleep(0.25)
    os.replace(tmp, path)


STAGE_SNAP = re.compile(r"\((snap_\d+\.pt): ([\d.]+)%")


def wait_while(on, thread, stop_sleep=0.5) -> float:
    """Training stands still while `on` (a threading.Event) is set, as long as the thread that clears it lives -> for how many seconds."""
    t = time.time()
    if not on.is_set():
        return 0.0
    while on.is_set() and thread is not None and thread.is_alive():
        time.sleep(stop_sleep)                  # (Ctrl-C gets through)
    return time.time() - t


def swap_due(run: Path, it: int, swapped: int, seen: list):
    """--avg-match-every: (the averaged copy training should go on from at update `it`, what proved it), or None. Looked at when a
    match has landed since the last look (seen: [avg_match.jsonl's size then]); swapped: the update of the last swap, 0: none."""
    from rl.averaged import MATCH_LOG, judge, newest
    from rl.lineage import gaps_in
    f = run / MATCH_LOG
    if not f.exists() or f.stat().st_size == seen[0]:
        return None
    seen[0] = f.stat().st_size
    gaps = gaps_in(log_lines(run / "log.jsonl"))
    j = judge(run, gaps, swapped)
    p = newest(run, gaps, it) if j["better"] else None
    return (p, j) if p is not None else None


def log_lines(path: Path):
    """A log's lines one at a time, not the whole file in memory (run3's log.jsonl was 770 MB on
    2026-12-08, and a start read it whole ~10 times: ~1.5 GB each). Nothing when it doesn't exist."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for ln in f:
            yield ln.rstrip("\r\n")


def log_tail(path: Path, n: int) -> list:
    """A log's last `n` lines, read from its end."""
    if not path.exists():
        return []
    with path.open("rb") as f:
        pos = f.seek(0, 2)
        data = b""
        while pos > 0 and data.count(b"\n") <= n:
            step = min(1 << 20, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
    return [x.decode("utf-8", "replace") for x in data.splitlines()[-n:]]


def keep_milestones(run: Path) -> list:
    """Copy every snapshot that passed a stage to runs/snapshots/<run>_stage<N>_passed_<snap>.pt,
    with a line in runs/snapshots/index.jsonl. Kept for good, out of the way: the league and the
    exam only look at a run's own folder. Read from the run's log (its 'passed' notes), so a pass
    is kept even if the run stopped before it got to copy it; already kept ones are skipped.
    Returns the files it wrote."""
    log = run / "log.jsonl"
    if not log.exists():
        return []
    out_dir = run.parent / "snapshots"
    made = []
    for ln in log_lines(log):
        if '"passed"' not in ln:
            continue
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        m = STAGE_SNAP.search(str(row.get("note", "")))
        if "passed" not in row or not m or not (run / m.group(1)).exists():
            continue
        snap = m.group(1)
        dest = out_dir / f"{run.name}_stage{row['passed']}_passed_{snap.replace('_', '')}"
        if dest.exists():
            continue
        out_dir.mkdir(exist_ok=True)
        from rl.averaged import file_of
        avg, avg_to = file_of(run / snap), dest.with_name(dest.stem + "_averaged.pt")
        if avg.exists():                            # (what played the exam: stage_opponent)
            shutil.copy2(avg, avg_to)
        shutil.copy2(run / snap, dest)
        with (out_dir / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"file": dest.name, **({"averaged": avg_to.name} if avg.exists() else {}),
                                "run": run.name, "passed": row["passed"], "snapshot": snap,
                                "score": float(m.group(2)) / 100, "at_update": row.get("at_update"),
                                "passed_at": row.get("time"), "kept": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        made.append(dest)
    return made


def prune_snapshots(run: Path, every: int, last: int, keep=()) -> list:
    """Delete the run's older snapshots: kept are every `every`-th update's (snap_000500, ...), the
    newest `last` (the league and the exams of the last while), the names in `keep` (the stage's best
    exam, a --roll-back), and any with a half-done exam. Returns the names deleted."""
    snaps = sorted(run.glob("snap_*.pt"))
    # (a half-done stage exam's or RoyaleFish yardstick's snapshot)
    busy = {"_".join(f.name.split("_")[:2]) + ".pt" for d in ("exam_partial", "exam_partial_rf")
            for f in ((run / d).glob("snap_*.jsonl") if (run / d).exists() else [])}
    gone = []
    for s in (snaps[:-last] if last > 0 else snaps):
        m = re.match(r"snap_0*(\d+)\.pt$", s.name)
        if not m or int(m.group(1)) % every == 0 or s.name in keep or s.name in busy:
            continue
        try:
            s.unlink()
            gone.append(s.name)
        except OSError:
            pass                                     # (in use: tried again next time)
    return gone




def bot_check(window, labels: list) -> tuple:
    """-> (score, battles): training battles against the heuristic bot (`window`: per-update
    {"mine vs theirs": [wins, battles]}), each pairing's win rate counted equally (as a balanced exam
    scores), or (None, battles) while one of the AI's decks (`labels`) has none. A pairing with none
    is left out: with 20 decks (400 pairings) a fifth of the battles gives ~5 a pairing in 250
    updates and a few always had none (stage 3's rule, every pairing, would never have passed)."""
    tot: dict = {}
    for ps in window:
        for k, (w, n) in ps.items():
            t = tot.setdefault(k, [0.0, 0])
            t[0] += w
            t[1] += n
    keys = [k for k in ([f"{x} vs {y}" for x in labels for y in labels] or list(tot)) if tot.get(k, [0, 0])[1]]
    n = sum(t[1] for t in tot.values())
    if not keys or any(not any(k.startswith(x + " vs ") for k in keys) for x in labels):
        return None, n
    return sum(tot[k][0] / tot[k][1] for k in keys) / len(keys), n

STAGE_SETS = ("with-1.5", "with-3", "with-4", "with-5", "with-6", "with-7", "with-8")


def expand_stages(spec: str) -> str:
    """A --stages shorthand ("run5", "with-5", "with-6"...) as the full curriculum; any other spec as it is."""
    if spec == "run5-2":
        # (stage 2, user 2026-12-26: the same decks and mark against the AI that passed stage 1. A name of its own: "winner@1" is
        # refused until that stage is passed, so a new run starts with "run5")
        from rl.decks import FAMILIES
        return expand_stages("run5") + ",2=winner@1:0.65;families:" + "|".join(FAMILIES)
    if spec == "run5":
        # (run5's own stages count from 1 again, user 2026-12-25; the viewer keeps each run's apart. The first: all the
        # deck families against the AI taught on human games it started from; its mark is
        # that AI's exam score to average (65% as run3's stage 3; 60% until 2026-12-26, user), with --matchup-mirror 0
        # --deck-pass 0: no mark for each deck)
        from rl.decks import FAMILIES
        return "1=human:0.65;families:" + "|".join(FAMILIES)
    if spec not in STAGE_SETS:
        return spec
    four = "Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0"
    # stage 4: 4 more archetypes, learnt against the bot first as stage 2 did (user 2026-11-30: stage 3's
    # self-play had levelled off at ~58-62% against its stage 2 self, moved on by hand)
    # (2026-11-30: Miner Poison Control swapped for WB Miner Poison at 8732; at the next start Golem Beatdown,
    # LavaLoon and Royal Giant Fisherman took the game's Classic Decks lists and WB Miner Poison its Knight
    # version - see rl/decks.py)
    # (2026-12-02: WB Miner Poison renamed Miner WB with its pre-evolution list; era_spec gives its
    # older names back for older snapshots)
    eight = four + "|LavaLoon|Miner WB|PEKKA Bridge Spam|Royal Giant Fisherman"
    # stage 5: all 20 archetypes against the bot (user 2026-12-02: straight to 20, then self-play;
    # stage 4 moved on from by hand with PEKKA Bridge Spam stuck ~69% against its 80% line)
    from rl.decks import ARCHETYPES
    twenty = "|".join(ARCHETYPES)
    # stage 6: self-play on the 20 decks, against itself as it passed stage 5 frozen, as stage 3 was
    # on 4 (user 2026-12-04; started from that winner, snap_016550: the 114 updates after it drifted
    # into waiting more and lost 46.6% to it head to head)
    # stage 7: the deck families (27 families, 102 lists: one of a family's lists each battle),
    # against itself as it passed stage 6 frozen - which plays the 20 archetypes it knows - the
    # bot, RoyaleFish held back, and its snapshots (user 2026-12-07)
    from rl.decks import FAMILIES
    families = "|".join(FAMILIES)
    upto = STAGE_SETS.index(spec)
    return ("0.5=random@0.2:0.95,1=heuristic:0.95,"
            f"1.5=heuristic:0.9;mirror:{four},"
            f"2=heuristic:0.9;archetypes:{four}"
            + (f",3=winner@2:0.7;archetypes:{four}" if upto >= 1 else "")
            + (f",4=heuristic:0.9;archetypes:{eight}" if upto >= 2 else "")
            + (f",5=heuristic:0.9;archetypes:{twenty}" if upto >= 3 else "")
            + (f",6=winner@5:0.7;archetypes:{twenty}" if upto >= 4 else "")
            + (f",7=winner@6:0.7;families:{families}" if upto >= 5 else "")
            # stage 8: the families again, now with the champions in their lists, against itself as it
            # passed stage 7 frozen (called by hand at snap 25450; it trained on the families, so it
            # plays every list: the exam is 1458 games, every family against every family),
            # --flip random, exams at split 0.1 (user 2026-12-12)
            + (f",8=winner@7:0.7;families:{families}" if upto >= 6 else ""))


def stage_winner(run: Path, stage: str) -> Path:
    """The kept copy of the snapshot of `run` that passed `stage` (keep_milestones), for an opponent
    spec "winner@2": a stage's fixed opponent, the AI as it was when it passed stage 2."""
    index = run.parent / "snapshots" / "index.jsonl"
    rows = [json.loads(ln) for ln in index.read_text(encoding="utf-8").splitlines() if ln.strip()]         if index.exists() else []
    for r in reversed(rows):
        if r.get("run") == run.name and str(r.get("passed")) == stage and (index.parent / r["file"]).exists():
            return index.parent / r["file"]
    raise SystemExit(f"winner@{stage}: no kept snapshot of {run.name} that passed stage {stage} in {index}")


def stage_opponent(run: Path, stage: str) -> Path:
    """Who a "winner@2" stage plays: the averaged copy of the snapshot that passed stage 2, the AI that played that exam
    (rl.averaged), or the snapshot itself when it has none. The next stage's training starts from the snapshot either way."""
    w = stage_winner(run, stage)
    avg = w.with_name(w.stem + "_averaged.pt")
    return avg if avg.exists() else w


def stage_left(moved_on, cur: dict, start: int, names: list, passed_at: dict, entered: int):
    """(the stage a start leaves, the first update its pass may be from) for --stage-start-roll-back,
    or (None, 0) when this start doesn't begin a stage. Moved on by hand (after a hand pass,
    watch/hand_pass.py) or by a pass found in the log at this start: that stage, since the run
    entered it (`entered`, trainer.pt's stage_since). Already moved on by a pass just before the run
    stopped (--stop-on-pass): the stage before, its pass logged at the last update (passed_at)."""
    if isinstance(moved_on, tuple) and moved_on[0] == "by hand":
        return moved_on[1], entered
    if isinstance(moved_on, str):
        return moved_on, entered
    if moved_on is None and cur["since"] == start and cur["stage"] > 0:
        prev = names[cur["stage"] - 1]
        if passed_at.get(prev, -10) >= start - 2:
            return prev, 0
    return None, 0


def stage_start_snapshot(run: Path, left: str, entered: int) -> Path | None:
    """The AI a new stage starts from (--stage-start-roll-back, user 2026-12-13): the kept copy of the
    snapshot that passed the stage just left (by the trainer or by hand), when that pass is from the
    run's time in that stage (its update >= `entered`). None when there is none: moved on without a
    pass, or back to a stage whose earlier pass is history. (Stage 8 began at 25684 from the network
    as trained on to then, not from the winner 25450: its first exam against 25450 was 47.7%.)"""
    try:
        w = stage_winner(run, left)
    except SystemExit:
        return None
    m = re.search(r"snap_?(\d+)", w.name)
    return w if m and int(m.group(1)) >= entered else None


# Pushes, extra shares and opponents made for run3, which learned to play from nothing. All off unless
# named (user 2026-12-24: the new run starts from human play; several of these were on by default, so
# leaving them out of a command left them on). (name, whether these settings turn it on)
HELPERS = (
    ("ent", lambda a: a.ent > 0), ("card-floor", lambda a: a.card_floor > 0), ("ability-floor", lambda a: a.ability_floor > 0),
    ("calm-tile", lambda a: a.calm_tile_coef > 0), ("save-floor", lambda a: a.save_floor > 0),
    ("save-floors", lambda a: bool(a.save_floors)), ("big-floors", lambda a: a.big_floor_coef > 0),
    ("place-floors", lambda a: bool(a.place_floors)), ("xbow-floor", lambda a: a.xbow_floor > 0),
    ("spell-aim", lambda a: a.spell_aim_coef > 0), ("big-damage", lambda a: a.big_damage > 0),
    ("tower-damage", lambda a: a.tower_damage != 0), ("deck-focus", lambda a: a.deck_focus > 0),
    ("pair-shares", lambda a: a.pair_min_share > 0), ("list-focus", lambda a: a.list_focus > 0),
    ("snapshot-focus", lambda a: a.snapshot_focus > 0), ("new-layer-boost", lambda a: a.new_layer_boost != 1),
    ("still-boost", lambda a: bool(a.still_boost)), ("mirror", lambda a: a.mirror > 0), ("sym", lambda a: a.sym > 0),
    ("canon", lambda a: a.canon > 0), ("agree", lambda a: a.agree > 0), ("teach", lambda a: a.teach > 0),
    ("real-starts", lambda a: a.real_start_share > 0), ("loss-starts", lambda a: a.loss_start_share > 0),
    ("bot-guard", lambda a: a.bot_guard > 0),
    ("bot", lambda a: bool(re.search(r"\b(heuristic|random)\b", f"{a.opponents};{a.stage_opponents}"))),
    ("royalefish", lambda a: "royalefish" in f"{a.opponents};{a.stage_opponents}"),
    ("others", lambda a: any(k in f"{a.opponents};{a.stage_opponents}" for k in OTHERS)))


def helpers_on(a) -> list:
    """The HELPERS these settings turn on that --allow-helpers doesn't name."""
    ok = {x.strip() for x in a.allow_helpers.split(",") if x.strip()}
    unknown = ok - {n for n, _ in HELPERS} - {"all"}
    if unknown:
        raise SystemExit(f"--allow-helpers: no such helper: {sorted(unknown)} (they are: {', '.join(n for n, _ in HELPERS)})")
    return [] if "all" in ok else [n for n, on in HELPERS if on(a) and n not in ok]


def bot_stage(a, opponent) -> bool:
    """Whether a stage's own opponent is a bot nobody allowed (the 'stage' share of the battles plays it)."""
    ok = {x.strip() for x in a.allow_helpers.split(",")}
    return str(opponent).startswith(("heuristic", "random")) and not ok & {"all", "bot"}


def sym_refuses(a) -> list:
    """What these settings ask for that the symmetrical network's learning step (sym_update) doesn't do: refused at the
    start, or a setting would be on in the log and do nothing."""
    ask = {"--ent-floor none": a.ent > 0 and a.ent_floor is None, "--card-floor": a.card_floor > 0, "--ability-floor": a.ability_floor > 0,
           "--calm-tile-coef": a.calm_tile_coef > 0, "--save-floor": a.save_floor > 0, "--save-floors": bool(a.save_floors),
           "--big-floor-coef": a.big_floor_coef > 0, "--place-floors": bool(a.place_floors), "--xbow-floor": a.xbow_floor > 0,
           "--spell-aim-coef": a.spell_aim_coef > 0, "--new-layer-boost": a.new_layer_boost != 1, "--still-boost": bool(a.still_boost),
           "--mirror": a.mirror > 0, "--sym": bool(a.sym), "--canon": bool(a.canon), "--agree": a.agree > 0, "--teach": a.teach > 0,
           "--core": bool(a.core), "--graph-learn": bool(a.graph_learn)}
    return [k for k, on in ask.items() if on]


def make_parser():
    global torch
    import torch as _torch
    torch = _torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-helpers", default="",
                    help="the old run's helpers (HELPERS) this run may use, name,... or 'all'; training refuses to start with "
                         "one on that isn't named here")
    ap.add_argument("--name", default="selfplay")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    ap.add_argument("--steps", type=int, default=1536,
                    help="decision rounds per worker per iteration, over all its battles (1024 x 14 workers gives "
                         "~9,000 decisions and a few dozen finished battles per update: with only the result "
                         "rewarded, a small batch holds too few results to learn from)")
    ap.add_argument("--batch-on-host", type=int, default=1,
                    help="keep each update's observations in normal memory and copy one minibatch at a time to "
                         "the GPU (1, the default; 0: the whole batch on the GPU, as until 2026-12-14 - it no longer "
                         "fits beside the move server once --steps is doubled)")
    ap.add_argument("--saved-on-cpu", type=int, default=0,
                    help="answer the training opponents that are saved AIs (snapshots, the frozen one) with this "
                         "many CPU threads instead of the GPU, which is the limit (0, the default: on the GPU; "
                         "exams always on the GPU)")
    ap.add_argument("--envs-per-worker", type=int, default=2,
                    help="battles each worker plays side by side (each is one backend process)")
    ap.add_argument("--max-engines", type=int, default=36,
                    help="refuse to start more backend processes than this (workers x envs-per-worker). Each takes "
                         "~140-165 MB in WSL (7.7 GB by default); 224 at once exhausted it and hung WSL (2026-11-26)")
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="Adam step. At 3e-4 an update moved the policy by 3-7%% KL with 30-50%% of samples "
                         "clipped (measured); 1-2%% is the usual range")
    ap.add_argument("--target-kl", type=float, default=0.03,
                    help="after the first pass over a batch, stop the update once the policy is this far (KL) "
                         "from the one that played it (0 = never stop early)")
    ap.add_argument("--gamma", type=float, default=0.996,
                    help="discount per second of battle time. The only reward is the result at the end, so it has "
                         "to reach back over a whole battle: 0.996 halves every ~3 minutes (0.988 would leave 11%% "
                         "of a win at the first second of a 3-minute battle)")
    ap.add_argument("--lam", type=float, default=0.98,
                    help="GAE lambda per second of battle time: how far back a battle's real outcome reaches "
                         "before the win prediction stands in for it (0.98: 40 s later still counts 45%%). Was 0.81 "
                         "(~5 s) until run3 update ~1740, too short to link saving up (~15 s) and a Golem's walk "
                         "(~20-30 s) to what they bring, so it only learned short-term play; then 0.95 until ~2190. "
                         "The longer reach is noisier, hence --steps 1536 (was 1024; 2048 brought Windows to 31.4 "
                         "of its 31.9 GB commit limit) from then on"),
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--weights", default="",
                    help="the six predictions' weights on one scale, all named: win=0.0625,taken=0.01,dealt=0.01,next=0.15,"
                         "where=0.15,when=0.15 (those are --vf 0.5, --aux-damage 1, --aux-dealt 1 and the rest as they are). "
                         "Instead of those options, never beside them")
    ap.add_argument("--opp-real", action="store_true",
                    help="the win prediction also sees the opponent's real hand, next card and cycle (obs opp_real; "
                         "the move picker never does). Starts adding nothing and learns at the new-layer boost; "
                         "kept once a saved network has it")
    ap.add_argument("--aux-dealt", type=float, default=0.0,
                    help="weight of the damage-dealt prediction (user 2026-12-19): how much of the opponent's towers' "
                         "health it takes in the next 30 s, the damage-taken one's pair (0: off, no such output)")
    ap.add_argument("--aux-damage", type=float, default=0.0,
                    help="weight of the damage-taken prediction: beside the win prediction it learns how much of its "
                         "own towers' health it loses in the next 30 s (0: off, the network has no such output)")
    ap.add_argument("--mirror", type=float, default=0.0,
                    help="mirror training (user 2026-12-13): this share of each update's decisions is also learned "
                         "as if its side's view were flipped left-right (rl/mirror.py: board, units, shots, plays, "
                         "towers, legal tiles and the tile played, all mirrored), so a lesson on one lane teaches the "
                         "other too. Each mirrored decision's push is weighted by how likely the network as it is now "
                         "finds the mirrored move against the real one (capped at 1: off-policy, as V-trace). 0 = off")
    ap.add_argument("--mirror-on", default="plays", choices=("all", "plays"),
                    help="which decisions --mirror draws from: 'all', or 'plays' - only its card plays on a tile, where "
                         "the lane is chosen, and its champion ability presses (~26 of ~180 decisions a battle: about a "
                         "seventh of the learning cost; user 2026-12-13)")
    ap.add_argument("--mirror-weight", type=float, default=1.0,
                    help="how much each mirrored lesson counts against a real one (user 2026-12-13: full). Until "
                         "then each was weighted by min(1, p(mirrored move) / p(real move)) - ~0.35 on average, so "
                         "the moves it rarely makes on its weaker side, the ones to learn, counted least")
    ap.add_argument("--mirror-ratio", action=argparse.BooleanOptionalAction, default=False,
                    help="each mirrored lesson also weighted by min(1, p(mirrored move) / p(real move)), the "
                         "viewer's Lane symmetry (~5%% for card plays): the weighting of 26340-26393. At full weight "
                         "training wins fell from ~50%% to 30-40%% within 45-60 updates, five times (2026-12-13)")
    ap.add_argument("--mirror-good", action=argparse.BooleanOptionalAction, default=False,
                    help="mirror only the moves that went better than expected (advantage > 0): a mirrored lesson "
                         "then only ever says 'this worked on one lane, so its mirror works on the other'. At full "
                         "weight the mirrored bad moves - nearly all on its weaker side, as 89%% of its plays are on "
                         "its favorite - pushed it further onto its favorite lane (user 2026-12-13)")
    ap.add_argument("--mirror-bad", type=float, default=1.0,
                    help="how much a mirrored move that went worse than expected counts against one that went "
                         "well (under the 1.2x cap): 1 = the same, 0 = as --mirror-good. Good ones alone spread "
                         "its plays over both lanes, left-lane defense 98%% -> 83%% (2026-12-13)")
    ap.add_argument("--mirror-rest", type=float, default=0.1,
                    help="with --mirror-on plays: this share of the other decisions (waits, save-ups) also mirrored - "
                         "their timing can depend on which lane is pushed (user 2026-12-13). 0 = none")
    ap.add_argument("--aux-next", type=float, default=0.0,
                    help="weight of the opponent's next-play guess: from the decision vector the move picker reads, "
                         "it learns which card the opponent plays in the next 10 s, or none (0: off, the network has "
                         "no such output; the answers are recorded either way)")
    ap.add_argument("--sym", type=int, default=0,
                    help="1: the left-right symmetric network - each decision also read with its view flipped "
                         "left-right and each move's score averaged with its mirror move's (rl.model "
                         "ClashNet.symmetric), so it can't favor a lane for its own sake; about twice the "
                         "network's work per decision")
    ap.add_argument("--canon", type=int, default=0,
                    help="1: the one-pass symmetric network - each decision read in one of its two left-right "
                         "orientations, picked by a fixed rule that always picks the other one for the mirrored "
                         "decision, and the answer turned back (ClashNet.canonical): exactly symmetric like --sym "
                         "at about the cost of one pass. On at once; frozen opponents saved before it play as they did")
    ap.add_argument("--sym-ramp", type=int, default=100,
                    help="--sym: over this many updates from its first, its moves blend from the own view's "
                         "to the symmetric ones (at once, run3's network played half as many cards)")
    ap.add_argument("--agree", type=float, default=0.0,
                    help="weight of the agreement lesson: decisions where a card can be played also read with the "
                         "view mirrored left-right, both views' chances pulled toward their mean (agree_loss), so a "
                         "lane isn't favored for its own sake; no game outcome is reused (0: off)")
    ap.add_argument("--agree-rows", type=int, default=256,
                    help="--agree: decisions read again mirrored, from the first minibatch of each epoch")
    ap.add_argument("--agree-ramp", type=int, default=100,
                    help="--agree: its weight rises from 0 at its first update to the full --agree over this many")
    ap.add_argument("--aux-where", type=float, default=0.0,
                    help="weight of the guess where the opponent's next play goes (lane and depth: WHERE_N areas, "
                         "settle_where_when), from the same decision vector (0: off, no such output)")
    ap.add_argument("--aux-when", type=float, default=0.0,
                    help="weight of the guess how soon the opponent plays next (WHEN_EDGES_MS bins), the same way")
    ap.add_argument("--ent", type=float, default=0.0,
                    help="strength of the bonus for varied choices (wait / which card, not the tile), which only "
                         "pushes below --ent-floor (see entropy_term). 0 = off")
    ap.add_argument("--ent-floor", default="0.4", type=lambda s: None if s.lower() in ("none", "off") else float(s),
                    help="the bonus only pushes while choice entropy is below this: 0.4 is a bit under a fresh "
                         "network's (~0.42-0.47, it mostly waits), so it only acts once the AI is more one-track "
                         "than when it started. 'none' = a constant bonus, as in run2 (0.01, all actions) and "
                         "run3 (0.005, the choice), which both drifted into playing more and more cards (run3: "
                         "84%% -> 49%% against the random bot in ~120 updates)")
    ap.add_argument("--card-floor", type=float, default=0.0,
                    help="the smallest chance, on a decision where a card is in hand and playable, of playing it "
                         "(averaged per card over a minibatch); a card below is pushed back up (see card_term), "
                         "above it wins alone decide. Against cards the AI went off early and stopped trying "
                         "(run3: Fireball 0.1, Cannon 0.4, Golem 0.5 a battle). Off by default (0); 0.01 = 1%%")
    ap.add_argument("--card-coef", type=float, default=0.01, help="strength of the card floor's push")
    ap.add_argument("--ability-floor", type=float, default=0.0,
                    help="the smallest average chance, per champion over every deck holding it, of pressing its ability on the moves "
                         "it can (ability_term); under it pushed back up, above it wins alone decide. Training only. "
                         "Off by default (0); 0.02 = 2%%")
    ap.add_argument("--ability-coef", type=float, default=0.01, help="strength of the ability floor's push")
    ap.add_argument("--ability-min", type=int, default=3,
                    help="pressable moves a champion needs in a minibatch to be judged by the ability floor")
    ap.add_argument("--calm-tile-cap", type=float, default=0.5,
                    help="troops played on an empty board: the most any one tile may hold of them all, pooled "
                         "over the minibatch's troop cards (calm_shared_tile); above it that tile is pushed down "
                         "(see calm_tile_term). Each card may still keep a tile of its own (user 2026-12-03)")
    ap.add_argument("--calm-tile-coef", type=float, default=0.0, help="strength of that push (0 = off)")
    ap.add_argument("--card-floor-by-deck", type=int, default=1,
                    help="1: the card floor judges each card of each deck on that deck's decisions (a card one deck "
                         "neglects is pushed up there; user 2026-12-02); 0: each card over all decks' decisions "
                         "together, as until then")
    ap.add_argument("--card-floor-min", type=int, default=10,
                    help="by deck: a deck's card is judged on a minibatch where it was in hand and playable at "
                         "least this many times (~50 decisions a deck in a minibatch of 1024 with 20 decks)")
    ap.add_argument("--save-floor", type=float, default=0.0,
                    help="the smallest chance of saving up on a decision where a card in hand can't be played "
                         "yet (see save_term); below it pushed back up, above it wins alone decide. 0 = off (the "
                         "default since run3 update ~4510: it hadn't acted in 150 updates)")
    ap.add_argument("--save-coef", type=float, default=0.01, help="strength of the save floor's push")
    ap.add_argument("--big-card-cost", type=int, default=5, help="what counts as a big card for the floors below")
    ap.add_argument("--big-save-floor", type=float, default=0.05,
                    help="while a big card in hand can't be paid for, the smallest chance of saving up for it "
                         "(see big_floor_term). 0 = off")
    ap.add_argument("--big-play-floor", type=float, default=0.10,
                    help="while a big card in hand can be played, the smallest chance of playing it. 0 = off")
    ap.add_argument("--big-floor-coef", type=float, default=0.0,
                    help="strength of the big-card floors' push, e.g. 0.01 (0 = off: the default since run3 update "
                         "~4510, when Golem and X-Bow were played far above the floors on their own)")
    ap.add_argument("--deck-pass", type=float, default=0.8,
                    help="in a stage with several decks, an exam passes only if each deck also scores at least this "
                         "(its battles' share of the exam); the overall pass mark stays the stage's. 0 = overall only. "
                         "(A stage where each side draws its own deck uses --matchup-mirror instead)")
    ap.add_argument("--matchup-mirror", type=float, default=0.85,
                    help="in a stage where each side draws its own deck (stage 2), pass marks that allow for the "
                         "matchup (see matchup_targets): the mark for a mirror pairing; every pairing's mark is its "
                         "odds between equal players shifted by the same skill edge (Golem vs Hog ~78%%, Hog vs "
                         "Golem ~90%%), each deck needs its pairings' average less --deck-margin, the exam overall "
                         "the average of all (~85%%). Also the marks the deck shares are measured from. 0 = off "
                         "(the stage's own mark and --deck-pass)")
    ap.add_argument("--place-floors", default="",
                    help="temporary placement floors, PLACES_NAME:FLOOR,... (see place_floor_term). '' = none. (run3 "
                         "6479-~6530: barrel_tower:0.3; Barrels on a tower went 5%% -> 45-59%% within ~40 updates, "
                         "well over the floor, so it was switched off early, user OK)")
    ap.add_argument("--place-floor-coef", type=float, default=0.02, help="their push while on")
    ap.add_argument("--place-floor-until", type=int, default=6750, help="full push until this update...")
    ap.add_argument("--place-floor-fade", type=int, default=200, help="...then fading to 0 over this many updates")
    ap.add_argument("--pair-min-share", type=float, default=0.0,
                    help="with --matchup-mirror: training battles are drawn by pairing (AI's deck, opponent's deck), "
                         "each at least this share, the rest by how far the pairing's recent results against the "
                         "stage's bot are below its own mark (see pair_shares). 0 = by the AI's deck only. (Was 0.02 "
                         "until ~6450)")
    ap.add_argument("--pair-max-share", type=float, default=0.15, help="no pairing gets more than this share")
    ap.add_argument("--pair-teach", type=int, default=1,
                    help="1: a pairing's weight is also times p(1-p), p its recent win rate: the pairings it wins "
                         "sometimes teach most (wins-only rewards), ones it almost never or always wins little. 0 = by "
                         "the gap alone")
    ap.add_argument("--pair-teach-floor", type=float, default=0.3333,
                    help="with --pair-teach: a pairing's p counts as at least this share of its mark, so a pairing "
                         "far below a high mark (winnable, not learned yet) keeps a share while one with a low mark "
                         "stays low. 0 = off, as until update ~9500 (user OK 2026-12-01)")
    ap.add_argument("--pair-focus", type=float, default=2.0,
                    help="the pairing shares' weight is the gap below the mark to this power (1: in proportion, as "
                         "until update ~9500, when it was --deck-focus; 2: the furthest behind pull harder)")
    ap.add_argument("--new-layer-boost", type=float, default=1.0,
                    help="a layer added to the trained network switched off (rl.model.ADDED_LAYERS) learns at this "
                         "many times --lr for --new-layer-boost-for updates from when it went in, then back to 1x over "
                         "--new-layer-taper updates (layer_boost). 1 = off. (User OK 2026-12-01 for the units on "
                         "tiles, 2026-12-02 for every added layer)")
    ap.add_argument("--new-layer-boost-for", type=int, default=1000)
    ap.add_argument("--still-boost", default="",
                    help="'<old.pt>,<new.pt>': the weights equal in both saved networks (none of the updates between "
                         "them moved them) learn like a new layer (--new-layer-boost, -for, -taper) from the start that "
                         "adds this; worked out once and kept in trainer.pt (still_weights). Stage 8 (user 2026-12-12): "
                         "the champion button, the ability inputs and the champions' rows had never learned in stage 7")
    ap.add_argument("--new-layer-taper", type=int, default=300)
    ap.add_argument("--pair-window", type=int, default=100,
                    help="the updates whose battles against the bot score each pairing (~1 battle per pairing per update)")
    ap.add_argument("--list-focus", type=float, default=0.0,
                    help="a \"families\" stage: inside each family, draw the AI's own list by how often it loses "
                         "(over the last --pair-window updates' whole battles), to the power of this; 0 = every list "
                         "of a family alike (as until 2026-12-08). The family's own share is not changed (list_shares)")
    ap.add_argument("--snapshot-focus", type=float, default=0.0,
                    help="the 'snapshot' share of battles: draw the past snapshot by how often the AI loses to it "
                         "(over the last --pair-window updates), to the power of this, from the league and the "
                         "stage's kept older snapshots; 0 = the last 20 alike (as until 2026-12-11)")
    ap.add_argument("--snapshot-prior", type=float, default=10.0,
                    help="--snapshot-focus: each snapshot's results blended with this many battles at 50%%")
    ap.add_argument("--snapshot-min", type=float, default=0.5,
                    help="--snapshot-focus: each snapshot keeps at least this much of its even share")
    ap.add_argument("--list-prior", type=float, default=30.0,
                    help="--list-focus: each list's results blended with this many battles' worth of its family's")
    ap.add_argument("--list-min", type=float, default=0.5,
                    help="--list-focus: each list keeps at least this much of its even share inside its family")
    ap.add_argument("--list-min-battles", type=int, default=15,
                    help="--list-focus: a family's lists are weighted once each has this many battles in the window")
    ap.add_argument("--pair-prior", type=float, default=15.0,
                    help="pairing shares: each pairing's results in the window blended with this many battles' worth of "
                         "its deck's (the AI's deck against every opponent) average gap below the marks, so a pairing with "
                         "few battles leans on its deck (with 400 pairings in stage 5, ~15 battles each in the window). 0 = "
                         "its own battles only, shares waiting until every pairing has --pair-min-battles (as until "
                         "2026-12-02)")
    ap.add_argument("--pair-min-battles", type=int, default=30,
                    help="pairing shares start once every deck (with --pair-prior 0: every pairing) has this many "
                         "battles in the window (until then: "
                         "the deck shares)")
    ap.add_argument("--matchup-source", default="self", choices=("self", "guides"),
                    help="the odds the matchup marks start from: 'self' - as the AI plays the decks against itself "
                         "this stage (self_odds; user OK ~6540, when its Hog deck had lost 49/49 to its own Golem "
                         "deck while the guides favour Hog), 'guides' - community guides (rl.decks.MATCHUP_ODDS)")
    ap.add_argument("--bot-mirror-weight", type=float, default=0.5,
                    help="with --matchup-mirror: the marks against each of the bot's decks allow for how well the "
                         "bot plays it, measured by the AI's mirror results against it (bot_edges): its skill edge "
                         "comes down this share of the way from the mirror's to the measured one, never up. 0 = off "
                         "(one edge for every deck, as until update ~11000; user OK 2026-12-01)")
    ap.add_argument("--bot-mirror-min", type=int, default=1,
                    help="with --bot-mirror-weight: mirror battles a deck needs in the pairing window for its "
                         "allowance (30 until 2026-12-02, the pairings' --pair-min-battles: with 20 decks never "
                         "reached, so stage 5's marks never allowed for the bot; user OK)")
    ap.add_argument("--bot-mirror-prior", type=float, default=10,
                    help="with --bot-mirror-weight: a deck's mirror results start from the assumed edge "
                         "(--matchup-mirror) worth this many battles, so few battles move its allowance little "
                         "(0: from an even 1 of 2, as before 2026-12-02)")
    ap.add_argument("--matchup-prior", type=float, default=20,
                    help="with --matchup-source self: the guides' odds count as this many battles of a pairing, so "
                         "one with few battles against itself stays near them")
    ap.add_argument("--deck-margin", type=float, default=0.04,
                    help="with --matchup-mirror: how far under its own mark a deck may score (in one of the last "
                         "--deck-pass-exams exams) for a stage to pass. 0.08 until update ~9600; with three tries a "
                         "deck 10 points under its goal cleared 8 points 79%% of the time, 4 points 43%%")
    ap.add_argument("--overall-margin", type=float, default=0.015,
                    help="a stage passes when the overall scores of its last --deck-pass-exams exams average at "
                         "least the stage's mark less this (until update ~9600: the newest exam alone at the full "
                         "mark, which an AI exactly at every goal reached about half the time; user OK 2026-12-01)")
    ap.add_argument("--deck-pass-exams", type=int, default=3,
                    help="a stage passes when the overall scores of this stage's last N exams average its mark (see "
                         "--overall-margin) and each deck reached its own "
                         "mark in at least one of them, the newest included (1: all in the same "
                         "exam, as until update ~9400). With 8 decks an AI truly at every goal had all eight above "
                         "their marks in one exam about half the time (simulated 2026-12-01: passes 38%% -> 53%% of "
                         "exams at goal, 2%% -> 3%% four points under; user OK)")
    ap.add_argument("--stage-opponents", default="",
                    help="league mixes for chosen stages, NAME=kind:weight,...;NAME=... (as --opponents, which the "
                         "other stages keep). Stages 3 and 6 (self-play): 20%% the stage before's winner frozen "
                         "('stage'), 20%% the heuristic bot (so what beats it isn't forgotten), 50%% itself, 10%% its "
                         "recent snapshots. Stage 7 (the deck families): 45%% itself, 20%% the stage 6 winner frozen, 15%% "
                         "the bot, 10%% RoyaleFish held back (with --royalefish; else itself), 10%% its snapshots")
    ap.add_argument("--bot-guard", type=float, default=0.0,
                    help="in a stage whose opponent is a frozen AI (stages 3, 6), an exam passes only while the AI "
                         "also still beats the heuristic bot this often in its training battles (the last --pair-window "
                         "updates, each pairing that had any counted equally, as the exam scores; logged as vs_bot). "
                         "0 = off")
    ap.add_argument("--save-floors", default="",      # run3 4928-5104: Golem:0.06; off once idle (8.7%, ~1 Golem/battle)
                    help="save floors for chosen cards, CARD:FLOOR,... (see card_save_term): the smallest chance of "
                         "saving up for that card when it is in hand and not affordable. '' = none")
    ap.add_argument("--card-save-coef", type=float, default=0.01, help="strength of the --save-floors push (0 = off)")
    ap.add_argument("--spell-aim-floor", type=float, default=0.8,
                    help="for each spell, the smallest share of its chance of being cast that goes to tiles where it "
                         "reaches an enemy unit or tower (see spell_aim_term). 0 = off. (Started at 0.5 at run3 "
                         "update ~4780: only Rocket was below it; The Log sat at ~51%% and still reached nothing "
                         "on half its casts. A tower is always reachable from somewhere, so the floor covers "
                         "every decision a spell can be cast)")
    ap.add_argument("--spell-aim-coef", type=float, default=0.0,
                    help="strength of the spell-aim floor's push (0 = off; the shares are logged either way). run3 "
                         "from ~4780 to after the snap_5100 exam: 0.01; off from ~5159 (Fireball/Rocket/Lightning/"
                         "Tornado at 97-98%% then), but without it they slid to 53-67%% by ~6170 and Barbarian Barrel "
                         "to 51%%: on again (user OK) from 6230 to ~6590: off again - it moved every card's placement "
                         "forward through the shared tile scoring (Golem at the back 35%% -> 2%%) and the exams fell "
                         "76%% -> 61%% (user OK, with a roll back to snap_6200)")
    ap.add_argument("--spell-aim-tower-hp", type=float, default=1000,
                    help="for the spell-aim floor, an enemy tower counts as a target only at this much HP or less "
                         "(about a third of a princess tower); otherwise only enemy troops and buildings do"),
    ap.add_argument("--deck-focus", type=float, default=0.0,
                    help="in a stage with several decks, give the decks furthest below --deck-pass (on recent "
                         "exams) more of the training battles: by the gap raised to this power (1: in proportion "
                         "to the gap; 2: twice as far behind, four times the share - run3 ~4261-4380 had 2, "
                         "Golem 61%% / X-Bow 19%%, and X-Bow stalled). 0 = every deck alike. Exams stay even")
    ap.add_argument("--deck-share-mark", type=float, default=0.0,
                    help="with --deck-focus, the score a deck's gap is measured from: 0 = the stage's overall pass "
                         "mark (90%% in stage 1.5). (Until run3 update ~5050 it was the 80%% each-deck mark: a deck "
                         "near 80%% got almost nothing extra although the decks must average 90%%, and X-Bow, cut from "
                         "~33%% to 14%% of the battles, slid from 80%% to ~60%% in training)")
    ap.add_argument("--deck-min-share", type=float, default=0.1,
                    help="with --deck-focus, the smallest share of training battles any deck gets")
    ap.add_argument("--deck-exams", type=int, default=3,
                    help="with --deck-focus, how many recent exams a deck's score is averaged over")
    ap.add_argument("--xbow-floor", type=float, default=0.0,
                    help="when it plays an X-Bow, the smallest share of that choice on tiles where it reaches an "
                         "enemy tower (see xbow_floor_term). 0 = off (the default since run3 update ~3650: with "
                         "the tile position features it found the spots itself, 84%% in range)")
    ap.add_argument("--xbow-coef", type=float, default=0.05,
                    help="strength of the X-Bow placement floor's push (0 = off). 0.01 (the other floors') "
                         "left run3 flat at 15-20%% in range for 90 updates against the win signal")
    ap.add_argument("--big-damage", type=float, default=0.0,
                    help="a temporary reward for tower damage done by the learner's cards costing 5+: their units "
                         "(Golem and its Golemites, X-Bow, Balloon...) and spells (Rocket, Lightning...; see "
                         "RewardConfig.big_damage), in fractions of the "
                         "enemy's total tower HP: 1.0 = a whole tower side's HP is worth a win. Starts at "
                         "--big-from and fades linearly to 0 over --big-fade updates. 0 = off. Bends the "
                         "wins-only reward for that stretch, so the AI gets a reason to try its big cards "
                         "(run3 never played a Golem: even with 8 elixir and the Golem in hand it spent elsewhere)")
    ap.add_argument("--big-from", type=int, default=0, help="the update the big-card damage reward starts at")
    ap.add_argument("--big-fade", type=int, default=400, help="updates over which it fades to 0")
    ap.add_argument("--teach", type=int, default=0,
                    help="search teachers (rl/teach.py): this many processes beside training run the tile search on "
                         "situations taken from the training battles (learner card plays), and the network learns "
                         "the tiles each search found clearly better (--teach-weight). The battles stay the network's own. "
                         "0: off")
    ap.add_argument("--teach-search", default="k8,c4,h180",
                    help="the teachers' search settings (rl/search.py SearchConfig: k tiles, c copies each, h ticks, "
                         "r random tiles tried besides the top k; "
                         "the exam's +search defaults, measured +6.6 points vs frozen 17900)")
    ap.add_argument("--teach-weight", type=float, default=20.0,
                    help="the weight of the tile lesson: each label counts as this many of the minibatch's "
                         "decisions (its cross-entropy among the card's legal tiles, summed, over the minibatch "
                         "size). Until 19350 (2026-12-06) a label weighed a tenth of a whole minibatch (~100): "
                         "tile choices moved 2-3x faster than normal on ~1 label an update")
    ap.add_argument("--teach-z", type=float, default=2.0,
                    help="a search teaches only the tiles that beat the network's own top tile by more than this "
                         "many standard errors (over the copies); else it teaches nothing")
    ap.add_argument("--teach-mode", choices=("sure", "graded", "rank"), default="sure",
                    help="sure: a search teaches only the tiles past --teach-z (cross-entropy over all the card's "
                         "legal tiles). graded: every search teaches over the tiles it tried only - each tile's "
                         "odds tilted by its gap to the network's top tile in standard errors (less --teach-shrink, "
                         "capped at --teach-zmax, times --teach-beta); tiles it never tried are left alone. "
                         "rank: each clear pair a search found (--teach-pair-z) asks that the better tile's log-odds "
                         "lead the worse one's by --teach-margin, and stops pushing once they do")
    ap.add_argument("--teach-pair-z", type=float, default=3.0,
                    help="ranking lessons (--teach-mode rank): a pair of tiles teaches when one scored more than this "
                         "many standard errors of the difference above the other; bigger gaps count more (gap / this, "
                         "up to 2), and a pair stops teaching once the better tile's log-odds lead by --teach-margin")
    ap.add_argument("--teach-margin", type=float, default=0.5, help="ranking lessons: the log-odds lead a pair asks for")
    ap.add_argument("--teach-beta", type=float, default=1.0, help="graded lessons: how far one standard error tilts the odds")
    ap.add_argument("--teach-shrink", type=float, default=1.0,
                    help="graded lessons: standard errors taken off each gap first (smaller gaps teach nothing)")
    ap.add_argument("--teach-zmax", type=float, default=3.0, help="graded lessons: the largest gap counted, in standard errors")
    ap.add_argument("--teach-anchor", type=int, default=0,
                    help="graded lessons: 1 = the target is the network's odds when the label came in, tilted once "
                         "(fixed: once its odds get there the label pushes nothing more); 0 = its odds at each step "
                         "tilted again (the target moves with it, so a label pushes the same amount every step it is kept)")
    ap.add_argument("--teach-choice", type=float, default=0.0,
                    help="the share of the teachers' searches that are move-choice searches (rl/search.py "
                         "ChoiceSearch: at any decision, wait vs ability vs save up vs each card in hand, each "
                         "as the network's own top move of that kind), taught as a ranking of those kinds "
                         "(--teach-choice-weight, --teach-pair-z, --teach-margin). 0: off")
    ap.add_argument("--teach-choice-own", type=int, default=0,
                    help="the last this many teachers (of --teach) run only move-choice searches and the rest "
                         "only tile searches, so the move-choice searches take no time from the tile ones "
                         "(--teach-choice is then not used). 0: every teacher mixes them by --teach-choice")
    ap.add_argument("--teach-choice-search", default="c4,h300",
                    help="the move-choice searches' settings (c copies each, h ticks: longer than the tile "
                         "search's, as spending elixir now shows its cost later)")
    ap.add_argument("--teach-tile-fall", type=float, default=0.0,
                    help="of the tile searches, the share aimed at one of its card plays in the 15 s before one of "
                         "its towers fell or it lost (rl/teach.py FALL_BEFORE; not its last 1 s): the moment is "
                         "rebuilt by replay in the teacher (rebuild_moment), skipped when the replay differs")
    ap.add_argument("--teach-choice-low", type=float, default=0.0,
                    help="of the move-choice searches, the share aimed at decisions where it plays a card that "
                         "leaves it 3 elixir or less (rl/teach.py LOW_LEFT, where it overspends); the rest at "
                         "any decision where a card or the ability could be used")
    ap.add_argument("--teach-choice-weight", type=float, default=0.5,
                    help="the weight of the move-choice lesson (as --teach-weight)")
    ap.add_argument("--teach-choice-mode", choices=("rank", "graded"), default="rank",
                    help="the move-choice lesson: rank (clear pairs, better kind above worse by a margin) or graded "
                         "(as --teach-mode graded for tiles: every searched kind of move nudged by its gap to the "
                         "network's own pick, with --teach-shrink, --teach-zmax, --teach-beta and --teach-anchor)")
    ap.add_argument("--teach-keep", type=int, default=4,
                    help="labels are learned from in the updates of this many batches after they came in "
                         "(each pass of an update uses each once)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--micro", type=int, default=256,
                    help="the symmetrical network: a minibatch is learned in pieces of this many decisions, one step for all "
                         "of them (the same step, in less GPU memory)")
    ap.add_argument("--start-from", default="",
                    help="a new run's first weights: a saved AI (watch/human_teach.py's, or a snapshot). Copied to the run's "
                         "human_copy.pt, which --hold and a stage against 'human' use. Nothing once the run has a trainer.pt")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="how far the AI may move from the human copy it started from (rl/learn.py): the average KL of its "
                         "choices the hold aims at, 0 = no hold. Its strength doubles or halves after each update to keep there")
    ap.add_argument("--hold-max", type=float, default=3.0,
                    help="--hold's strength never goes above this; 0.03 (its lowest): it stays fixed there, however far the AI moves")
    ap.add_argument("--hold-to", choices=("human", "recent"), default="human",
                    help="whom --hold pulls towards: the human copy, or this run's own recent self (its newest averaged copy, "
                         "exchanged at every snapshot); the distance measured is then the one from there")
    ap.add_argument("--hold-share", type=float, default=1.0,
                    help="ask the human copy about this share of each batch's decisions, other random ones each update: the "
                         "hold and the distance go by those (its pass over all of them takes ~a fifth of an update)")
    ap.add_argument("--value-first", type=int, default=0,
                    help="a new run's first this many updates teach only the win estimate; its moves stay as they are")
    ap.add_argument("--human-share", type=float, default=0.0,
                    help="this share of the training battles is between decks people play (rl/human_decks.json, as often as "
                         "they do; 1 in 20 kept out for --held-exam-every), the rest between the stage's own decks")
    ap.add_argument("--both-sides", type=int, default=0,
                    help="1: learn from both sides of the battles against itself (the other side's moves are worked out anyway)")
    ap.add_argument("--skip-forced", type=int, default=0,
                    help="1: a moment with only one possible move (nothing to play or press) isn't asked of the network or learned "
                         "from; what comes in meanwhile counts for the decision before")
    ap.add_argument("--exam-decks", default="",
                    help="the stage exams' decks, when not the stage's own: 'human:all' = the decks people play, drawn about as "
                         "often as they do, each two drawn played twice with the players changing places (user 2026-12-27: 75%% of "
                         "run5's training is on them and its exam had none). The stage passes on these")
    ap.add_argument("--exam-from", type=int, default=0,
                    help="no stage exam for a snapshot saved before this update (so a change of --exam-decks doesn't send every "
                         "older one of the stage back for another)")
    ap.add_argument("--held-exam-every", type=int, default=0,
                    help="a snapshot saved at a multiple of this many updates also plays the human copy on the decks people "
                         "play that training never uses (held_exam.jsonl; 0: never)")
    ap.add_argument("--held-exam-games", type=int, default=400)
    ap.add_argument("--avg-match-every", type=int, default=0,
                    help="every this many updates the averaged copy of the snapshot plays the snapshot itself while training waits; "
                         "when that proves it better, training goes on from the newest averaged copy "
                         "(rl/averaged.py; avg_match.jsonl; 0: never)")
    ap.add_argument("--avg-match-games", type=int, default=1200)
    ap.add_argument("--dump-rows", type=int, default=0,
                    help="measuring only: save this many randomly picked decisions of each rollout piece every update "
                         "(what the AI saw, its move, the battle's result) to --dump-dir, for tools/ceiling_test.py; 0: off")
    ap.add_argument("--dump-dir", default="", help="where --dump-rows saves (a folder outside runs/, e.g. experiments/...)")
    ap.add_argument("--dump-max-gb", type=float, default=8.0, help="--dump-rows stops saving once its folder holds this much")
    ap.add_argument("--measure-piece", type=int, default=0,
                    help="the Layers numbers (--measure-every) from passes over this many rows at a time, which need less of the "
                         "graphics card's memory at once; the numbers are the same. 0: all 512 at once; -N: N at a time on every "
                         "other measured update, to compare their times (logged: measure_piece, measure_s)")
    ap.add_argument("--measure-every", type=int, default=2,
                    help="measure how much the AI uses each input (the viewer's Layers) every this many updates "
                         "(1: every update; each time ~2.6 s, 2026-12-03)")
    ap.add_argument("--graph-learn", type=int, default=0,
                    help="1: with --half on the GPU, the learning pass through the network's body is recorded once "
                         "(a CUDA graph) and replayed for every full minibatch: its ~1,000 GPU jobs go as one, so "
                         "the busy CPU slows it less. Same maths; checked at the first update against the plain "
                         "pass (logged as graph_check), plain passes if it differs. ~0.5 GB more GPU memory. Off "
                         "by default: run3 18574-18636 it gave no real gain (13.02 -> 12.95 s a step; the GPU, not "
                         "the CPU, paced it), but -22%% in a test with the CPU the limit. 0: plain passes")
    ap.add_argument("--half", type=int, default=0,
                    help="1: the learning step's pass through the network in half precision (16-bit numbers on the "
                         "GPU, about half the work; the losses, the weights and everything that plays stay in full "
                         "precision). Checked at the first update against full precision on one minibatch (logged "
                         "as half_check) and on a few rows at later updates (--half-audit): if a number goes wrong "
                         "or the learning signal differs on any of them, it stays in full for the session")
    ap.add_argument("--half-audit", type=int, default=1,
                    help="--half: every this many updates, rows drawn at random go through the network in full and "
                         "in half precision before anything is learned (logged as half_audit, the cosine between "
                         "the two learning signals); one that differs: that update learns in full precision, the next "
                         "in half again. 0 = only the check at the first update (one that fails: full precision for "
                         "the session)")
    ap.add_argument("--free-gpu-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="hand PyTorch's spare GPU memory back after each update (logged as gpu_cache_mb): on Windows "
                         "the driver reserves system memory for GPU memory, so a full cache grew pagefile.sys")
    ap.add_argument("--core-recompute", type=int, default=0,
                    help="1: while learning in half precision too, the attention core's in-between results are "
                         "worked out again on the way back instead of kept (as full-precision learning always "
                         "does): the same numbers, less GPU memory, a little more work. 0: kept")
    ap.add_argument("--slot-budget-mb", type=int, default=0,
                    help="the GPU memory the move server's saved-opponent networks may hold (rl.infer.PolicyServer."
                         "SLOT_BUDGET_MB, 900: 6 networks of ~150 MB at the 2026-12-20 start); fewer are kept "
                         "loaded with less, the rest answered through the spare network. 0: as it is")
    ap.add_argument("--gpu-cap-mb", type=int, default=0,
                    help="a hard cap on the GPU memory PyTorch may hold (0 = none: a cap too low stops training - "
                         "3072 did at the 23782 start, the move server's recorded graphs hold ~1 GB more than "
                         "gpu_peak_mb shows). Always on the GPU: blocks over 128 MB never split, and spare blocks "
                         "handed back once 80%% of the card is held - its spare blocks grew past ~3.4 GB of the "
                         "4 GB card in long runs and spilled into system memory: updates ~2x slower until a restart "
                         "(21700, 22400, 23700)")
    ap.add_argument("--snapshot-every", type=int, default=50,
                    help="iterations between saved versions (snap_*.pt, ~5 MB each; they join the league, the last "
                         "20 are played against). 50 iterations is about 7 minutes")
    ap.add_argument("--snapshot-keep-every", type=int, default=500,
                    help="older snapshots are deleted except every this many updates' (snap_000500, ...), the stage's "
                         "best exam and a --roll-back one (0 = keep all; added 2026-12-03, run3 had 194, 1.4 GB)")
    ap.add_argument("--snapshot-keep-last", type=int, default=20,
                    help="the newest this many snapshots are always kept (the league, exams still to do)")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="iterations between in-run checks against the heuristic (0 = off: the log already has "
                         "win_vs_heuristic from the league's battles, and tools/exam.py scores snapshots on fixed "
                         "battles without holding training up)")
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--stall-timeout", type=float, default=900,
                    help="seconds a worker may take for its part of a batch before it is replaced (a worker whose "
                         "process dies is replaced at once)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                    help="where the PPO update runs and the moves are picked for all workers")
    ap.add_argument("--tf32", action="store_true",
                    help="let the GPU use TF32 for convolutions and matmuls: ~30%% faster update, results drift "
                         "slightly from the CPU's (off: same results as the CPU up to rounding)")
    ap.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=None,
                    help="collect the next batch while the update runs (default: on when the update is on the GPU). "
                         "Each batch is then played by the policy from one update earlier; PPO's ratio clipping covers that")
    ap.add_argument("--decks", default="mirror:Hog 2.6 Cycle",
                    help="curriculum deck stage (rl.decks.DeckStage): 'mirror:Hog 2.6 Cycle' (stage 1), "
                         "'archetypes:A|B|C|D' then 'archetypes' (stage 2), 'pool' (stage 3)")
    ap.add_argument("--stages", default="0.5=random@0.2:0.95,1=heuristic:0.95,"
                                        "2=heuristic:0.9;archetypes:Hog 2.6 Cycle|Classic Log Bait|Golem Beatdown|X-Bow 3.0",
                    help="the curriculum, name=opponent:pass score[;decks], in order (decks: a --decks spec for that "
                         "stage's battles and exam; default --decks), or 'with-1.5': the default plus stage 1.5 "
                         "before stage 2: mirror battles of the 4 archetypes (each battle draws one, both sides "
                         "play it), so 90%% measures play, not which deck is stronger. (First tried: the AI on Hog "
                         "2.6 against the bot's 4 decks, but the bot's own Hog 2.6 beat its Golem 0/12, Log Bait "
                         "and X-Bow 2/12 each, so 90%% there was out of reach.) Stage 2: each side draws one of the 4 archetypes, "
                         "passing at 90%% since some matchups favour the bot's deck. In each stage the league's 'stage' share "
                         "plays that opponent and the exam tests every snapshot against it; once a snapshot saved in "
                         "the stage scores at least the pass score, training moves on to the next stage (saved in "
                         "trainer.pt). Stage 0.5: a random bot playing a random card on 20%% of its decisions, so there "
                         "are wins to learn from (measured: a new AI wins ~60%% against it, 95%% against the 5%% one "
                         "'random', 0%% against the heuristic); stage 1: the heuristic")
    ap.add_argument("--stage-start-roll-back", action=argparse.BooleanOptionalAction, default=True,
                    help="when a stage begins (passed, or moved on by hand after a hand pass), the network goes back "
                         "to the kept snapshot that passed the stage left, with fresh optimizer history: the new stage "
                         "starts from the AI it plays as its frozen opponent, not from the updates trained after that "
                         "snapshot (user 2026-12-13)")
    ap.add_argument("--roll-back", default="",
                    help="on resuming, once: load this snapshot's network (fresh optimizer history), keeping the update "
                         "count, stage and logs; trainer.pt keeps which, so later restarts need not repeat it. (run3 "
                         "~6590: back to snap_006200.pt - from 6230 the spell-aim floor had moved every card's "
                         "placement forward through the shared tile scoring, Golem at the back 35%% -> 2%%, and the "
                         "stage 2 exams fell 76%% -> 61%%; user OK)")
    ap.add_argument("--roll-back-anew", default="",
                    help="with --roll-back, once: side predictions that start at 0 there (dmg, dealt, next, where, when; commas), "
                         "instead of going on as they were with the network left behind")
    ap.add_argument("--stop-after-pass", default="",
                    help="stop training once this stage (by name, e.g. 5) is passed: after its winner is kept "
                         "(runs/snapshots) and the next stage's start is saved, so resuming begins that stage")
    ap.add_argument("--stop-on-pass", action=argparse.BooleanOptionalAction, default=True,
                    help="stop training whenever a stage is passed (after its winner is kept and the next stage's start "
                         "saved), so each new stage begins only when started by hand (user 2026-12-07)")
    ap.add_argument("--flip", default="", choices=("", "off", "turn", "random"),
                    help="each side's left-right view (rl.env FLIP) in this run's battles and exams: 'random' = red "
                         "turned 180 degrees as in the game and each side flipped again at random each battle "
                         "(stage 8 on, user 2026-12-10); default: CRFLIP, else 'off' (the view to stage 7)")
    ap.add_argument("--read-dir", default="", choices=("", "off", "margin", "empty", "mix", "never"),
                    help="when the one-pass symmetric network (--canon) may turn the way it reads the board during a "
                         "battle (rl.env READ_DIR), in this run's battles and exams; 'off' = worked out afresh at every "
                         "decision, as to update 30695; default: CRREAD, else 'margin'")
    ap.add_argument("--exam-pick", default="auto",
                    help="how both sides pick their moves in the stage exams: 'auto' = split0.1 from stage 8 on (as the "
                         "AI plays for real: card and tile sharpened, when to act as trained; user 2026-12-12), sampled "
                         "as in training before; or a pick (t1, split0.1, t0.3, greedy)")
    ap.add_argument("--move-to", default="",
                    help="on resuming, move to this stage now (by name, e.g. 2) without passing the one the run is "
                         "in; logged as a note. Saved in trainer.pt, so later restarts need not repeat it. (run3 "
                         "2026-11-29: 1.5 -> 2 at ~82%% on the mirror exams; a stage 2 exam of snap_5800 scored 72%%)")
    ap.add_argument("--opponents", default="stage:0.7,self:0.2,snapshot:0.1",
                    help="league mix, kind:weight (stage = the current stage's opponent; self, snapshot, heuristic, random). "
                         "Was stage:0.5,self:0.3,snapshot:0.2 until run3 update ~1740: with 4 decks each got ~2 bot "
                         "battles an update, and most old snapshots were from the Hog-only stages")
    ap.add_argument("--tower-damage", type=float, default=0.0,
                    help="reward per share of enemy tower HP removed (minus own lost); 0 = only the result counts "
                         "(win +1, loss -1, draw -0.5), so trading tower HP for a win is never penalised")
    ap.add_argument("--core", action="store_true",
                    help="add the attention core (rl.model.Core: the decision, every unit, every card and the newest plays "
                         "looking at each other through 2 attention layers, a third since 2026-12-13: core3), switched off at first like every added layer. "
                         "A run whose saved network has one keeps it without this. Costs GPU time and memory: see Core")
    ap.add_argument("--real-starts", default="",
                    help="a file of recorded battles (tools/real_starts.py) to start battles from; used with --real-start-share")
    ap.add_argument("--real-start-share", type=float, default=0.0,
                    help="this share of its battles against itself begin part way through a recorded battle with the same "
                         "two decks, where there is one (the record's opening is played again, then both sides are the "
                         "AI). 0 = off. Measured only in their share (real_starts): win rates, pairing scores and "
                         "battle numbers count whole battles")
    ap.add_argument("--loss-start-share", type=float, default=0.0,
                    help="this share of its battles against the frozen AI begin again from one of its recent losses to "
                         "it (each worker keeps its last 60 whole ones): the same seed, decks and sides, both sides' plays "
                         "replayed to shortly before its first tower fell (--loss-start-back), then it tries again. 0 = off. "
                         "Measured only in their share (loss_starts), like --real-start-share")
    ap.add_argument("--rf-half", type=int, default=0,
                    help="1 = RoyaleFish's moves from a half-precision copy of its network, checked (rl/royalefish.py "
                         "RFServer: every 25th round compared with full precision, odds that move by more than 0.05 or a "
                         "number that is not finite turn it off for good; rf_half_gap logged). Measured 2026-12-07: "
                         "no faster at its batch sizes beside training, so off by default")
    ap.add_argument("--others-threads", type=int, default=2,
                    help="with golemsmash in the opponent mix: the processor threads its network answers on")
    ap.add_argument("--royalefish", "--real-start-rf", dest="real_start_rf", default="",
                    help="a RoyaleFish model (../RoyaleFish/models/<name>.pt, rl/royalefish.py). With 'royalefish' in "
                         "the opponent mix (--opponents / --stage-opponents, e.g. royalefish:0.1) it is an opponent in "
                         "whole battles, on any list of the deck families (rl.royalefish.rf_plays: another deck drawn for it "
                         "is swapped for one of them). With --real-starts: in battles begun from a "
                         "RoyaleFish record RoyaleFish plays on with its own side and the AI takes the side "
                         "it played, from shortly before the AI's first tower fell (--loss-start-back; a record with none "
                         "down: anywhere, as without this). Either way RoyaleFish waits out a share of its plays, each for "
                         "6 s x that share (rf_handicap), moved so the AI wins 35-65%% (of the whole battles when it "
                         "plays those, else of the replayed ones)")
    ap.add_argument("--rf-exam-every", type=int, default=0,
                    help="every this many updates the snapshot saved then plays RoyaleFish (--royalefish) at full "
                         "strength, between the stage's exams: every pairing of the decks it knows once a side "
                         "(--rf-exam-games). Measured only (rf_exam.jsonl, the viewer's 'Score vs full-strength "
                         "RoyaleFish'): a yardstick from outside the run, where exams against its own frozen copy can "
                         "rise without it. 0 = off")
    ap.add_argument("--rf-exam-games", type=int, default=338,
                    help="the yardstick match's battles (338 = the 13 x 13 pairings of RoyaleFish's decks, once a side)")
    ap.add_argument("--loss-start-back", default="200,400",
                    help="--loss-start-share hands over between these many ticks before its first tower fell (20 a "
                         "second: 200,400 = 10-20 s) at first, then moved 5 s earlier while it wins under 35%% of these, later "
                         "over 65%% (loss_back; losses to RoyaleFish by their own: loss_back_rf); a loss with no tower down, anywhere from 10 s in to 80%% of it")
    ap.add_argument("--watch", action=argparse.BooleanOptionalAction, default=True,
                    help="save one worker's battles to runs/<name>/live/ for: python -I tools/viewer.py --run runs/<name>")
    ap.add_argument("--exam-workers", type=int, default=2,
                    help="battles at a time for the exam: every saved snapshot plays the fixed 200 battles against "
                         "the current stage's opponent (rl/exam.py, results in runs/<name>/exam.jsonl), newest first, "
                         "on this run's GPU network server (0 = off, and the stages then never move on)")
    ap.add_argument("--exam-games", type=int, default=200)
    ap.add_argument("--smoke", action="store_true", help="2 workers, 2 tiny iterations")
    return ap


def main(argv=None):
    ap = make_parser()
    a = ap.parse_args(argv)
    if a.weights:                                   # (turned into the settings it stands for: those are logged and compared)
        from rl.learn import read_weights
        try:
            to = read_weights(a.weights)
        except ValueError as e:
            ap.error(str(e))
        twice = [k for k in to if getattr(a, k) != ap.get_default(k)]
        if twice:
            ap.error(f"--weights beside {', '.join(twice)}: one or the other")
        vars(a).update(to)
    del a.weights
    if helpers_on(a):
        ap.error(f"the old run's helpers are on: {', '.join(helpers_on(a))}. Turn them off, or name the ones meant in --allow-helpers")
    if a.flip:
        # (before any battle process starts: they read it as they load rl.env)
        import rl.env
        os.environ["CRFLIP"] = rl.env.FLIP = a.flip
    if a.read_dir:                      # (likewise)
        import rl.env
        os.environ["CRREAD"] = rl.env.READ_DIR = a.read_dir
    # the settings as given (before the run adds its own working values to `a`), logged at start
    settings = {k: v for k, v in vars(a).items() if v is None or isinstance(v, (str, int, float, bool))}
    if str(a.device).startswith("cuda") and torch.cuda.is_available():
        # (before anything is put on the GPU: big blocks unsplit, so a small long-lived tensor can't
        # pin a big block; spare blocks handed back once 80% of the cap is held; the cap itself)
        conf = "max_split_size_mb:128,garbage_collection_threshold:0.8"
        if hasattr(torch._C, "_accelerator_setAllocatorSettings"):
            torch._C._accelerator_setAllocatorSettings(conf)
        else:
            torch.cuda.memory._set_allocator_settings(conf)
        if a.gpu_cap_mb:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_cap_mb * 2**20 / total), 0)
    if not a.smoke and keep_awake():
        print("keeping the PC and its screen awake while training runs (released when it stops)", flush=True)
    if a.smoke:
        a.workers, a.steps, a.iterations, a.minibatch, a.eval_every, a.eval_games, a.snapshot_every = 2, 64, 2, 64, 2, 2, 1
        a.envs_per_worker = min(a.envs_per_worker, 4)
        a.exam_workers = 0
    engines = a.workers * a.envs_per_worker + a.exam_workers
    if engines > a.max_engines:
        ap.error(f"{a.workers} workers x {a.envs_per_worker} battles + {a.exam_workers} exam battles = {engines} backend "
                 f"processes, more than --max-engines {a.max_engines}")

    # (no argument checks in torch.distributions in this process: each check read the GPU back, a
    # stall on every learning minibatch; the logits are finite and the moves legal by construction)
    torch.distributions.Distribution.set_default_validate_args(False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = a.tf32
    if a.overlap is None:
        a.overlap = a.device != "cpu"           # a CPU update would fight the workers for the cores
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    if not a.smoke and (run / "drift_states.npz").exists():
        print(f"drift watch (the viewer's change-between-snapshots graphs): {start_drift_watch(run)}", flush=True)
    from rl.cards import CardTable
    vocab = Vocab(CardTable())
    # each card id's elixir cost, for the big-card floors (id 0 = no card)
    _table = CardTable()
    a.card_cost = torch.tensor([0] + [max(0, _table.cost(c)) for c in vocab.cards[1:]], device=a.device)
    a.xbow_id = vocab.card_id.get("Xbow")                    # (the X-Bow placement floor)
    a._card_names = list(vocab.cards)                        # (card id -> name: the search rows' hands)
    a.xbow_tile_mask = xbow_tiles(a.device)
    # where it places some cards (logged): {name: (card id, tiles)}
    a.places = {name: (vocab.card_id[card], place_tiles(kind, a.device)) for name, (card, kind) in PLACES.items()
                if card in vocab.card_id}
    a.chance_ids = {name: vocab.card_id[card] for name, card in CHANCES.items() if card in vocab.card_id}
    a.card_names = {i: card for card, i in vocab.card_id.items()}     # (for the cards under the floor by deck)
    if a.mirror > 0:                    # (--mirror: which cards the game places on a tile's corner)
        from rl.engine import MIRROR
        from rl.mirror import corner_table
        a._mirror_corner, a._mirror_id = corner_table(vocab, CardTable()), vocab.card_id.get(MIRROR, 0)
    _champion_in(())                                                  # (fills _CHAMPS: the champions' internal names)
    _cids = [vocab.card_id[c] for c in _CHAMPS if c in vocab.card_id]
    a.champ_lut = torch.full((len(vocab.cards),), -1, dtype=torch.long, device=a.device)   # (the ability floor)
    a.champ_lut[torch.tensor(_cids, dtype=torch.long, device=a.device)] = torch.arange(len(_cids), device=a.device)
    a.n_champs = len(_cids)
    a.n_card_ids = len(vocab.cards)
    a._half_dump = run / "half_check_fail.pt"                      # (a minibatch that fails --half's check is saved here)
    a.spell_kernels = spell_kernels(vocab, a.device)          # (the spell-aim floor, and its logged shares)
    a.card_save_ids = {vocab.card_id[c]: float(f) for c, f in (kv.split(":") for kv in a.save_floors.split(",") if kv)
                       if c in vocab.card_id}                   # (--save-floors)
    a.place_floor_ids = {n: float(f) for n, f in (kv.split(":") for kv in a.place_floors.split(",") if kv)
                         if n in a.places}                       # (--place-floors)
    a.place_coef_now = 0.0
    # the attention core (--core): built in before the optimizer's groups are made, so it learns; a
    # run whose saved network has one keeps it (its own move server and exams build it the same way)
    from rl.nets import is_sym, net_for, weights
    resume = (run / "trainer.pt").exists() and not a.smoke
    first = torch.load(run / "trainer.pt" if resume else a.start_from, map_location="cpu", weights_only=False) if resume or a.start_from else None
    saved_keys = set(weights(first)) if first is not None else set()
    sym_net = first is not None and is_sym(first)       # (rl.symnet.SymNet: run5 on)
    human = run / "human_copy.pt"
    if sym_net:
        if sym_refuses(a):
            ap.error(f"the symmetrical network has no {', '.join(sym_refuses(a))}: leave them out")
        if not resume and a.start_from:
            save_atomic({"net": net_for(first).state_dict(), "from": str(a.start_from)}, human)
    elif a.hold > 0 or a.value_first > 0 or a.start_from:
        ap.error("--hold, --value-first and --start-from are for the symmetrical network (rl/symnet.py)")
    if (a.hold > 0 or a.held_exam_every > 0) and not human.exists():
        ap.error(f"--hold and --held-exam-every need the human copy, {human}: the run began without --start-from")
    make_net = (lambda: net_for(first)) if sym_net else (lambda: _make_net(vocab))      # (every network of this run's kind)
    if a.core or any(k.startswith("core.") for k in saved_keys):
        from rl.model import ClashNet
        ClashNet.use_core = True
    # the shared slot scorer (rl.model.SlotScore): a run whose saved network has one (tools/slot_distill.py
    # put it in) keeps it, and every network of its move server gets one (older ones: off, same moves)
    if any(k.startswith("slots.") for k in saved_keys):
        from rl.model import ClashNet
        ClashNet.use_slots = True
    if not sym_net and a.opp_real or any(k.startswith("opp_real.") for k in saved_keys):
        from rl.model import ClashNet
        ClashNet.use_opp_real = True    # (the win prediction sees the opponent's real cards: rl.model.OppReal)
    if a.aux_damage > 0 and not sym_net:    # (--aux-damage: the damage-taken prediction built in before the optimizer's groups)
        from rl.model import ClashNet
        ClashNet.use_dmg = True
    if getattr(a, "aux_dealt", 0.0) > 0 and not sym_net:    # (--aux-dealt: the damage-dealt prediction, the same way)
        from rl.model import ClashNet
        ClashNet.use_dealt = True
    if a.aux_next > 0 and not sym_net:  # (--aux-next: the opponent's next-play guess, the same way)
        from rl.model import ClashNet
        ClashNet.use_next = True
    if a.sym:                           # (--sym: the left-right symmetric network, every network of the move server)
        from rl.model import ClashNet
        ClashNet.symmetric = True
    if a.canon:                         # (--canon: the one-pass symmetric network, every network of the move server;
        from rl.model import ClashNet   # each one's canon_on picks its answer: frozen opponents answer as before)
        ClashNet.canonical = True
    if (a.aux_where > 0 or a.aux_when > 0) and not sym_net:     # (--aux-where / --aux-when: where and when it comes, the same way)
        from rl.model import ClashNet
        ClashNet.use_where, ClashNet.use_when = a.aux_where > 0, a.aux_when > 0
    net = make_net().to(a.device)
    learn = sym_update if sym_net else ppo_update
    a._own_batch = True                         # (each batch is learned once and dropped: sym_update may take it apart)
    a._hold_net = a._side = None
    sides = {"dmg": (a.aux_damage, 1), "dealt": (a.aux_dealt, 1), "next": (a.aux_next, len(net.card_emb.weight) if sym_net else 0),
             "where": (a.aux_where, WHERE_N), "when": (a.aux_when, WHEN_N)}
    if sym_net and any(w > 0 for w, _ in sides.values()):       # (beside the network, not in it: rl.learn.SideGuess)
        from rl.learn import SideGuess
        a._side = SideGuess(net.d, {k: k_n for k, (w, k_n) in sides.items() if w > 0}, {"next": NEXT_AHEAD_MS} if a.aux_next > 0 else None).to(a.device)
        a._side.resume(first.get("side") if resume else None)
    if a.roll_back_anew and not (a.roll_back and a._side is not None and set(a.roll_back_anew.split(",")) <= set(a._side.heads)):
        ap.error(f"--roll-back-anew {a.roll_back_anew}: needs --roll-back and side predictions that are on")
    if a.hold > 0:
        from rl.learn import STRENGTH_MIN
        a._hold_net = net_for(torch.load(human, map_location="cpu", weights_only=False)).to(a.device).requires_grad_(False)
        a._hold_strength = STRENGTH_MIN
        if a.hold_to == "recent":
            from rl.averaged import into_newest
            from rl.lineage import gaps_in
            to = into_newest(a._hold_net, run, gaps_in(log_lines(run / "log.jsonl")), first["iteration"] + 1 if resume else 0)
            if to is None:
                ap.error("--hold-to recent: this run has no averaged copy of a snapshot yet")
            print(f"the pull goes towards its own recent self: {to.name}", flush=True)
    # parameter groups: the network, then each layer that can be added switched off (ADDED_LAYERS),
    # which learns faster for a while after it goes in (layer_boost)
    from rl.model import ADDED_LAYERS
    added = [n for n in ADDED_LAYERS if getattr(net, n, None) is not None] if not sym_net else []
    in_added = {id(p) for n in added for p in getattr(net, n).parameters()}
    # (fused on the GPU: one call for every weight, and with --half its skip of a step with a number
    # gone wrong is decided on the GPU, where the plain one read it back every minibatch; same maths)
    opt = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in in_added]}] +
                           [{"params": list(getattr(net, n).parameters())} for n in added], lr=a.lr,
                           fused=str(a.device).startswith("cuda"))
    layer_born = {}                     # {added layer: the update it went in at}
    still = [None]                      # (--still-boost: still_weights' answer, kept in trainer.pt)

    def boost_now(n, it):
        return layer_boost(it, layer_born.get(n), a.new_layer_boost, a.new_layer_boost_for, a.new_layer_taper)

    def set_lrs(it):
        """The rest at --lr, each added layer at --lr times its boost now (layer_boost)."""
        opt.param_groups[0]["lr"] = a.lr
        for n, g in zip(added, opt.param_groups[1:]):
            g["lr"] = a.lr * boost_now(n, it)
    start = 0
    # the curriculum: [(name, opponent, pass score, decks)]; cur: the stage now and the first update in it
    stages = []
    winner_of: dict = {}                # stage index -> the stage whose winner it plays ("winner@5": "5")
    a.stages = expand_stages(a.stages)
    for item in a.stages.split(","):
        name, rest = item.split("=", 1)
        rest, _, decks = rest.partition(";")
        opp, score = rest.rsplit(":", 1)
        decks = decks.strip() or a.decks
        if opp.strip() == "human":                  # (the AI this run started from, kept as it was)
            opp = str(human)
        if opp.strip().startswith("winner@"):
            winner_of[len(stages)] = opp.strip().split("@", 1)[1]
            opp = str(stage_opponent(run, winner_of[len(stages)]))
        DeckStage.parse(decks, CardTable())         # (fails early on a bad deck spec)
        stages.append((name.strip(), opp.strip(), float(score), decks))
    cur = {"stage": 0, "since": 0}
    moved_on = None
    roll_note = [None]                  # (--roll-back done at this start: logged as a note below)
    roll_from = [None]                  # (and the update its snapshot is from)
    rolled_back = None
    moved_to = None                     # (the last --move-to done: one is done once, as --roll-back)
    ckpt = run / "trainer.pt"

    def sym_as_asked(it=None):
        """--sym on or off as this start asks, whatever the loaded weights were saved with (their sym_on);
        on, at update `it` the blend sym_on rises from 0 at its first update to 1 after --sym-ramp
        (layer_born["sym"]: kept with the run). Without `it`: the loaded blend kept."""
        if sym_net:
            return                          # (symmetrical by its layers: nothing to switch)
        net.canonical = bool(a.canon)       # (--canon: on or off at once, whatever the weights were saved with)
        net.canon_on.fill_(1.0 if a.canon else 0.0)
        net.symmetric = bool(a.sym)
        if not a.sym:
            net.sym_on.fill_(0.0)
        elif it is not None:
            born = layer_born.setdefault("sym", it)
            net.sym_on.fill_(min(1.0, max(0.0, (it - born + 1) / max(1, a.sym_ramp))))

    from rl.model import ability_save_missing, form_id_pairs

    def roll_back_to(path, at: int):
        """The network as a saved snapshot had it, with fresh optimizer history (--roll-back, and a
        stage's start: --stage-start-roll-back); the update count, stage and logs carry on. The
        snapshot's update (from its name), or None."""
        snap = torch.load(path, map_location="cpu", weights_only=False)
        # through a fresh network: a layer the snapshot is from before then starts switched off,
        # as when it was first added. Loaded straight into `net` it kept what it had learned
        # since (trainer.pt's, loaded above), beside a network it never trained with (run3
        # 2026-12-02: the play history, added at 12390, on the roll back to snap_012250)
        snap_sd = weights(snap)
        if sym_net:                             # (one layout, nothing added on the way)
            net.load_state_dict(net_for(snap).state_dict())
            opt.state.clear()
            set_lrs(at)
            snap_at = re.search(r"snap_?(\d+)", Path(path).name)
            return int(snap_at.group(1)) if snap_at else None
        fresh = _make_net(vocab)
        fresh.load_state_dict(snap_sd)
        if ability_save_missing(snap_sd):       # (a snapshot from before the ability's save-up: started as at its first start)
            fresh.start_ability_save()
        if float(fresh.form_ids) == 0:          # (and from before the forms' ids were copied: copied as at that start)
            fresh.copy_form_ids(form_id_pairs(vocab))
        net.load_state_dict(fresh.state_dict())
        net.added_layers = list(fresh.added_layers)
        opt.state.clear()
        # an added layer the snapshot has: its faster-learning stretch carries on from where it
        # was at the snapshot (the update count is not rolled back, so it would lose the rolled
        # back updates of it otherwise: card_tile had 444 of its 1000 left at 12250)
        # (a kept copy is named ..._snapNNNNNN.pt, a run's own snap_NNNNNN.pt)
        snap_at = re.search(r"snap_?(\d+)", Path(path).name)
        for n in list(layer_born):
            if snap_at and n not in net.added_layers:
                layer_born[n] += max(0, at - int(snap_at.group(1)))
        for n in net.added_layers:
            layer_born[n] = at                      # (the snapshot is from before it: in afresh)
        set_lrs(at)
        sym_as_asked(at)
        return int(snap_at.group(1)) if snap_at else None

    from rl.averaged import REACH
    swapped_at = [0]                    # (--avg-match-every: the update training last went on from an averaged copy; in trainer.pt)
    match_seen = [None]                 # (avg_match.jsonl's size when it was last judged)

    value_until = [a.value_first]       # (--value-first: the first update that teaches the moves too; kept in trainer.pt)
    stage_roll = [None]                 # (--stage-start-roll-back done at this start / due in the run: the snapshot)
    if ckpt.exists() and not a.smoke:
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])          # (adds the save-up rows to a network from before them)
        forms_copied = False
        if sym_net:
            pass                                # (nothing was ever added to it on the way)
        elif ability_save_missing(st["net"]):
            # the ability's save-up, new with this start: tried now and then from the first update
            # (a saved opponent from before it never chooses it: rl.model.upgrade_state_dict)
            net.start_ability_save()
            print("new move, an ability's save-up: switched on for the network in training", flush=True)
        if not sym_net and float(net.form_ids) == 0:
            # the evo / hero forms' learned ids from their base form's, once (saved opponents keep theirs)
            n_forms = net.copy_form_ids(form_id_pairs(vocab))
            forms_copied = True                 # (their momentum dropped once the optimizer's history is in: below)
            print(f"evo / hero forms: {n_forms} learned unit ids copied from their base form's", flush=True)
        # when each added layer went in (saved since run3 ~11720; before: the units on tiles at
        # ~10000, boosted to 11000, and the cards' tile maps at 11694); one this load adds: now
        layer_born.update(st["layer_born"] if "layer_born" in st else
                          {n: b for n, b in (("unit_tiles", 10000), ("card_tile", 11694))
                           if any(k.startswith(n + ".") for k in st["net"])})
        for n in getattr(net, "added_layers", []):
            layer_born[n] = st["iteration"] + 1
        value_until[0] = st.get("value_until", 0)
        if a.hold > 0 and st.get("hold_strength"):
            a._hold_strength = float(st["hold_strength"])
        so, layout = st["opt"], st.get("opt_layout")
        if not sym_net and "cells.0.0.weight" not in st["net"]:
            # saved before the tile pickers per kind (run3 ~11650): the parameters' layout changed,
            # so their running averages can't be matched up - the optimizer starts fresh
            print("network layout changed (tile pickers per kind): the optimizer's history starts fresh", flush=True)
            so, layout = opt.state_dict(), opt_layout(opt, net)
        opt.load_state_dict(regroup_opt_state(so, layout or old_opt_layout(so, net), opt, net))
        fuse_opt(opt)                   # (a state saved by the plain optimizer: fused again)
        set_lrs(st["iteration"] + 1)    # (the saved state carries the old rates: --lr given now wins)
        # the tile head's first layer got the position features' inputs (the last columns): no
        # history for those either
        for name, p in net.named_parameters():
            for k, v in list(opt.state.get(p, {}).items()):
                if sym_net:                     # (inputs added since it was saved: no history for them, where they are read)
                    if torch.is_tensor(v) and v.dim() == 2 and v.shape != p.shape:
                        opt.state[p][k] = net.widen(name, v, st["net"]["unit_num.0.weight"].shape[1])
                    continue
                # (and a card / unit numbers layer saved when the data had fewer columns: 2 dimensions)
                if (torch.is_tensor(v) and v.dim() in (2, 4) and v.shape != p.shape and v.shape[0] == p.shape[0]
                        and v.shape[1] < p.shape[1]):
                    pad = v.new_zeros((v.shape[0], p.shape[1] - v.shape[1]) + tuple(v.shape[2:]))
                    opt.state[p][k] = torch.cat([v, pad], 1)
                # (and the trunk saved with the side input, one column more: that column's history dropped)
                elif (torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == p.shape[0] and v.shape[1] == p.shape[1] + 1
                      and not sym_net and p is net.trunk[0].weight):
                    opt.state[p][k] = v[:, :p.shape[1]].contiguous()
        if not sym_net:
            fit_save_rows(opt, net)
        if forms_copied:
            fresh_rows(opt, net.unit_emb.weight, [f for f, _ in form_id_pairs(vocab)])
        start = st["iteration"] + 1
        still[0] = st.get("still")
        rolled_back = st.get("rolled_back")
        swapped_at[0] = int(st.get("swapped_at") or 0)
        if a.roll_back and a.roll_back != rolled_back:
            # the network as a saved snapshot had it (once: trainer.pt keeps which), with fresh
            # optimizer history; the update count, stage and logs carry on
            roll_from[0] = roll_back_to(a.roll_back, start)
            if a.hold > 0:                      # (the hold's strength was for the network left behind: it finds its own again)
                from rl.learn import STRENGTH_MIN
                a._hold_strength = STRENGTH_MIN
            if a.roll_back_anew:
                a._side.start_anew([k for k in a.roll_back_anew.split(",") if k])
                print(f"rolled back: {a.roll_back_anew} guesses start at 0", flush=True)
            rolled_back = a.roll_back
            roll_note[0] = a.roll_back
        cur = {"stage": min(st.get("stage", 0), len(stages) - 1), "since": st.get("stage_since", 0)}
        names = [s[0] for s in stages]
        if st.get("stage_name") in names:           # by name: a stage added before it doesn't shift it
            cur["stage"] = names.index(st["stage_name"])
        elif st.get("stage_name") is not None or "stage" in st:
            # saved by position only (or under a name no longer in the list): the stage at that
            # position, from now on, if it isn't the one the log was last in
            last = None
            for ln in log_lines(run / "log.jsonl"):
                if '"it"' in ln:
                    try:
                        last = json.loads(ln).get("stage", last)
                    except ValueError:
                        pass
            if last is not None and last != names[cur["stage"]]:
                moved_on = ("switch", last)
                cur["since"] = start
        print(f"resumed from iteration {start}")
        for f in keep_milestones(run):              # stage passes not kept yet (e.g. from before this existed)
            print(f"  kept {f}", flush=True)
        # a stage the log says was passed while it was the last one (a stage added since): on to the next.
        # Only a pass since the run last entered the stage counts (2026-12-04: a stage gone back to by
        # hand, --move-to, is passed again before the run moves on - its earlier pass is history)
        passed, passed_at = set(), {}
        for ln in log_lines(run / "log.jsonl"):
            if '"passed"' not in ln:
                continue
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if row.get("passed") is not None and row.get("at_update") is not None:
                passed_at[row["passed"]] = row["at_update"]     # (the latest pass of each stage)
            if row.get("passed") is not None and (row.get("at_update") is None or row["at_update"] >= cur["since"]):
                passed.add(row["passed"])
        while stages[cur["stage"]][0] in passed and cur["stage"] + 1 < len(stages):
            moved_on = stages[cur["stage"]][0]
            cur = {"stage": cur["stage"] + 1, "since": start}
        moved_to = st.get("moved_to")
        if a.move_to and a.move_to != moved_to:     # (done once: the same --move-to again does nothing)
            if a.move_to not in names:
                raise SystemExit(f"--move-to {a.move_to}: no such stage (stages: {', '.join(names)})")
            if names[cur["stage"]] != a.move_to:
                moved_on = ("by hand", names[cur["stage"]])
                cur = {"stage": names.index(a.move_to), "since": start}
            moved_to = a.move_to
        # a stage's first start (user 2026-12-13): from the AI that passed the stage left, not from
        # the updates trained after it. Left by hand (after a hand pass, watch/hand_pass.py) or
        # passed in the log at this start: that stage's pass from its own time; passed in the run
        # just before it stopped (--stop-on-pass: the stage was already moved on, starting now)
        left, entered = stage_left(moved_on, cur, start, names, passed_at, st.get("stage_since", 0))
        if left is not None and a.stage_start_roll_back and not roll_note[0]:
            w = stage_start_snapshot(run, left, entered)
            if w is not None:
                roll_from[0] = roll_back_to(w, start)
                stage_roll[0] = str(w)
            else:
                print(f"stage start: no kept snapshot passed stage {left} in this run's time in it, so the "
                      f"network carries on as trained", flush=True)
    league = sorted(str(p) for p in run.glob("snap_*.pt"))[-20:]      # as while running: the last 20

    per_stage = dict(part.split("=", 1) for part in a.stage_opponents.split(";") if part.strip())

    # the mix in words, as given for the current stage (logged with each update)
    mix_text = lambda: per_stage.get(stages[cur["stage"]][0], a.opponents)   # noqa: E731

    def mix_for(k):
        """The league mix in stage k (--stage-opponents, else --opponents): 'stage' stands for that
        stage's opponent."""
        m = {}
        for kv in per_stage.get(stages[k][0], a.opponents).split(","):
            kind, w = kv.split(":")
            kind = stages[k][1] if kind.strip() == "stage" else kind.strip()
            m[kind] = m.get(kind, 0.0) + float(w)
        return m

    mix = mix_for(cur["stage"])
    if bot_stage(a, stages[cur["stage"]][1]):
        raise SystemExit(f"stage {stages[cur['stage']][0]} is against a bot ({stages[cur['stage']][1]}): name 'bot' in --allow-helpers if that is meant")
    print(f"stage {stages[cur['stage']][0]}: against {opp_text(stages[cur['stage']][1])} until a snapshot's exam "
          f"reaches {stages[cur['stage']][2]:.0%}; decks {stages[cur['stage']][3]}", flush=True)
    reward_kw = {"tower_damage": a.tower_damage}
    stage = DeckStage.parse(a.decks, CardTable())  # (also fails early on a bad --decks)
    if a.exam_decks:
        DeckStage.parse(a.exam_decks, CardTable())
    decks_now = lambda: stages[cur["stage"]][3]   # noqa: E731 (the current stage's decks)
    # a stage against a frozen AI (stage 3): its pass score is the mark for an even pairing (the
    # matchup marks' mirror), its exam balanced (each pairing alike), and --bot-guard applies
    frozen_now = lambda: stages[cur["stage"]][1].endswith(".pt")   # noqa: E731
    # (and one from before the deck families plays the 20 archetypes' main lists only: rl.exam.is_frozen)
    mains_now = lambda: frozen_now() and not knows_families(stages[cur["stage"]][1])   # noqa: E731

    # what the stage's exams are played on and pass it by: its own decks, unless --exam-decks says others
    exam_decks_now = lambda: a.exam_decks or decks_now()   # noqa: E731

    def balanced_now():
        """Whether this stage's exam gives every pairing the same games: in a stage where each side
        draws its own deck, when the exam's games split evenly over the pairings and sides (192 with
        4 decks, 384 with 8; stage 2's 200 drew them by seed, as before)."""
        spec = exam_decks_now()
        if spec.startswith("human"):
            return a.exam_games % 2 == 0            # (each two decks played twice, the players changing places)
        if not spec.startswith(OWN_DECKS):
            return False
        n = len([x for x in spec.partition(":")[2].split("|") if x.strip()])
        if spec.startswith("families:") and mains_now():
            # (a frozen AI from before the families plays the 20 archetypes among them: families x those)
            from rl.decks import ARCHETYPES
            m = sum(1 for x in spec.partition(":")[2].split("|") if x.strip() in ARCHETYPES) or n
            return a.exam_games % (2 * n * m) == 0
        return a.exam_games % (2 * n * n) == 0

    def big_weight(it):
        """The big-card damage reward's weight at update `it`: 0 before --big-from, then
        --big-damage fading linearly to 0 over --big-fade updates."""
        if not a.big_damage or it < a.big_from:
            return 0.0
        return max(0.0, a.big_damage * (1 - (it - a.big_from) / max(1, a.big_fade)))

    def place_coef(it):
        """The temporary placement floors' push at update `it` (--place-floors): --place-floor-coef
        until --place-floor-until, then fading linearly to 0 over --place-floor-fade updates."""
        if not a.place_floor_ids or not a.place_floor_coef:
            return 0.0
        if it < a.place_floor_until:
            return a.place_floor_coef
        return max(0.0, a.place_floor_coef * (1 - (it - a.place_floor_until) / max(1, a.place_floor_fade)))
    # battles finished in this run so far, restarts included (for the viewer's battle numbers)
    battles_done = [0]
    if (run / "log.jsonl").exists() and not a.smoke:
        for ln in log_lines(run / "log.jsonl"):
            if '"episodes"' not in ln:
                continue
            try:
                battles_done[0] += json.loads(ln).get("episodes", 0) or 0
            except ValueError:
                pass
    log = (run / "log.jsonl").open("a", encoding="utf-8")
    # this start's settings and CHANGES, before its first update (the viewer marks what differs
    # from the start before)
    log.write(json.dumps({"start": start, "settings": settings, "changes": CHANGES}) + "\n")
    # (and on their own, for tools that need one setting without reading the whole log: how many
    # updates between snapshots, for the next exam's time - tools/restart_at_snapshot.py, the viewer)
    save_atomic_text(run / "settings_now.json", json.dumps({"start": start, **settings}, default=str))
    log.flush()
    n_actions = N_ACTIONS

    print(f"{a.workers} workers x {a.envs_per_worker} battles, update on {a.device}{' (TF32)' if a.tf32 else ''}"
          f"{', collecting during updates' if a.overlap else ''}", flush=True)
    print("exploration bonus: " + ("off" if not a.ent else f"{a.ent} on the choice, always" if a.ent_floor is None
                                   else f"{a.ent}, only while choice entropy is below {a.ent_floor}"), flush=True)
    print(f"credit horizon (lam) {a.lam}; battles {mix_text()}; card floor {a.card_floor or 'off'}; "
          f"save floor {a.save_floor or 'off'}", flush=True)
    if a.big_floor_coef:
        print(f"big-card floors ({a.big_card_cost}+ elixir): save up for one at least {a.big_save_floor:.0%}, "
              f"play one once affordable at least {a.big_play_floor:.0%}; " +
              (f"X-Bows aimed in range of a tower at least {a.xbow_floor:.0%} (push {a.xbow_coef})"
               if a.xbow_floor and a.xbow_coef else "X-Bow placement floor off"), flush=True)
    if a.big_damage:
        print(f"big-card damage reward {a.big_damage} from update {a.big_from}, fading to 0 by "
              f"{a.big_from + a.big_fade}", flush=True)
    cpu_state = lambda: {k: v.detach().cpu() for k, v in net.state_dict().items()}     # noqa: E731
    eval_env = TwoPlayerEnv(seed=a.seed) if a.eval_every else None
    latest = run / "latest.pt"

    def problem(what):
        row = {"problem": what, "time": time.strftime("%H:%M:%S")}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    def note(what, **extra):
        row = {"note": what, "time": time.strftime("%H:%M:%S"), **extra}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()

    if roll_note[0]:
        note(f"network rolled back to {Path(roll_note[0]).name} by hand (fresh optimizer history); the update "
             f"count and stage carry on", rolled_back=Path(roll_note[0]).name, at_update=start,
             **({"from_update": roll_from[0]} if roll_from[0] is not None else {}))
    if stage_roll[0]:
        note(f"stage {stages[cur['stage']][0]} starts from {Path(stage_roll[0]).name}, the AI that passed the stage "
             f"before (fresh optimizer history); the update count carries on", rolled_back=Path(stage_roll[0]).name,
             at_update=start, stage_start=True,
             **({"from_update": roll_from[0]} if roll_from[0] is not None else {}))
        stage_roll[0] = None
    if moved_on is not None:
        nxt = stages[cur["stage"]]
        why = (f"moved on by hand from stage {moved_on[1]} (not passed)" if isinstance(moved_on, tuple)
               and moved_on[0] == "by hand"
               else f"the stage list changed (the run was in stage {moved_on[1]})" if isinstance(moved_on, tuple)
               else f"stage {moved_on} was passed before this stage was added")
        note(f"{why}; stage {nxt[0]} begins: against {opp_text(nxt[1])} until an exam reaches {nxt[2]:.0%}, "
             f"decks {nxt[3]}", stage=nxt[0], at_update=start)

    def stage_exams(upto: int, opp: str, decks: str, every_line: bool = False) -> dict:
        """{snapshot number: (overall score, {deck: score})} of this stage's exams so far (exam.jsonl: snapshots saved
        in this stage, up to number `upto`, against its opponent on the lists trained with now), without the
        snapshots a roll back dropped (user 2026-12-28); with them too when `every_line`."""
        from rl.decks import now_spec
        from rl.lineage import dropped, gaps_in
        f, out, gaps = run / "exam.jsonl", {}, [] if every_line else gaps_in(log_lines(run / "log.jsonl"))
        for ln in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            m = re.search(r"snap_0*(\d+)", str(e.get("player", "")))
            if (m and e.get("opponent") == opp and e.get("decks") in (decks, now_spec(decks)) and e.get("by_matchup")
                    and cur["since"] <= int(m.group(1)) - 1 and int(m.group(1)) <= upto
                    and not dropped(int(m.group(1)), gaps)):
                out[int(m.group(1))] = (e["score"], deck_scores(e["by_matchup"]))
        return out

    def check_stage(it):
        """Move on to the next stage once an exam of a snapshot from this stage passes: the stage's
        last --deck-pass-exams exams up to that snapshot average its mark (less --overall-margin)
        and, with several decks, each deck reached its own mark (less --deck-margin; so a strong
        deck can't carry a weak one) in one of them."""
        nonlocal mix
        while exam_results:
            res = exam_results.pop(0)
            name, opp, need, decks = stages[cur["stage"]]
            on = exam_decks_now()
            tg = targets_now()
            if tg:
                need = tg[2]                          # (the matchup marks: see --matchup-mirror)
            m = re.search(r"snap_0*(\d+)", str(res["player"]))
            # (only an exam on the lists trained with now: one of an older snapshot, on the lists
            # of its time - rl.decks.era_spec - doesn't pass the stage: now_spec is the lists now)
            from rl.decks import now_spec
            if (res["opponent"] != opp or res.get("decks", on) not in (on, now_spec(on)) or not m
                    or int(m.group(1)) - 1 < cur["since"]):
                continue
            if frozen_now() and a.bot_guard:
                vb, _ = vs_bot_now()
                if vb is None or vb < a.bot_guard:      # (still beating the bot: see --bot-guard)
                    continue
            weakest = deck_scores(res.get("by_matchup"))
            hist = {**stage_exams(int(m.group(1)), opp, on), int(m.group(1)): (res["score"], weakest)}
            last_n = [hist[k] for k in sorted(hist)[-max(1, a.deck_pass_exams):]]
            if not overall_met([s for s, _ in last_n], need, a.overall_margin):
                continue
            recent = [d for _, d in last_n]
            if tg:
                if not decks_met(recent, {d: t - a.deck_margin for d, t in tg[1].items()}):
                    continue
            elif a.deck_pass and len(weakest) > 1 and not decks_met(recent, {d: a.deck_pass for d in weakest}):
                continue
            if cur["stage"] + 1 < len(stages):
                cur["stage"] += 1
                cur["since"] = it + 1
                mix = mix_for(cur["stage"])
                pair_window.clear()                 # (the pairing scores start over with the stage)
                list_window.clear()
                bot_window.clear()
                if len(carried(cur["stage"])) == 1:     # (else the matchups as it plays them carry on)
                    self_totals.clear()
                self_version[0] += 1
                nxt = stages[cur["stage"]]
                note(f"stage {name} passed ({Path(res['player']).name}: {res['score']:.1%} against {opp_text(opp)}); "
                     f"stage {nxt[0]} begins: against {opp_text(nxt[1])} until an exam reaches {nxt[2]:.0%}"
                     + (f", decks {nxt[3]}" if nxt[3] != decks else ""),
                     stage=nxt[0], passed=name, at_update=it)
            elif not cur.get("done"):
                cur["done"] = True
                note(f"stage {name} passed ({Path(res['player']).name}: {res['score']:.1%} against {opp_text(opp)}): "
                     f"the last stage. Training goes on until stopped", passed=name, at_update=it)
            else:
                continue
            for f in keep_milestones(run):          # a copy of the AI that passed, kept for good
                print(f"  kept {f}", flush=True)
            if a.stop_on_pass or (a.stop_after_pass and name == a.stop_after_pass):
                stop_now[0] = name                  # (--stop-on-pass, on by default since 2026-12-07 (user):
                                                    # the loop ends after this update; --stop-after-pass: only that stage)
            elif a.stage_start_roll_back and stages[cur["stage"]][0] != name:
                # (training on into the next stage: it starts from the AI that passed, at the next update;
                # when stopping, the next start does it)
                w = stage_start_snapshot(run, name, 0)
                if w is not None:
                    stage_roll[0] = str(w)
            # a stage that plays this one's winner ("winner@5") plays the AI that just passed (its newest
            # kept copy), not the one it was looked up as at the start (2026-12-04: stage 5 passed again)
            for k, of in winner_of.items():
                if of == name:
                    new = str(stage_opponent(run, of))
                    if new != stages[k][1]:
                        stages[k] = (stages[k][0], new, stages[k][2], stages[k][3])
                        if k == cur["stage"]:
                            mix = mix_for(k)
                        note(f"stage {stages[k][0]} now plays {opp_text(new)}")

    from rl.infer import PolicyServer, raise_priority, worker_environment
    worker_environment()                # before the workers start: they inherit it
    raise_priority()                    # this process picks every battle's moves: don't let it queue
    teach_ctx = mp.get_context("spawn")
    # (--teach: teachers with nothing to do, counted; the situations handed to them)
    teach_want, teach_q = (teach_ctx.Value("i", 0), teach_ctx.Queue()) if a.teach > 0 else (None, None)
    # (--teach-choice: teachers free for a move-choice search, counted apart)
    own_choice = min(int(getattr(a, "teach_choice_own", 0) or 0), a.teach)
    teach_want_choice = teach_ctx.Value("i", 0) if a.teach > 0 and (a.teach_choice > 0 or own_choice) else None
    # (--teach-choice-low: of those, the ones aimed at plays leaving little elixir, counted apart)
    teach_want_low = teach_ctx.Value("i", 0) if teach_want_choice is not None and a.teach_choice_low > 0 else None
    # (--teach-tile-fall: teachers free for a tile search before one of its towers fell)
    teach_want_fall = teach_ctx.Value("i", 0) if a.teach > 0 and a.teach_tile_fall > 0 else None
    # (RoyaleFish plays here: whole battles when a stage's opponent mix has it, and / or the battles
    # begun from its records)
    rf_whole = any("royalefish" in m for m in [a.opponents] + list(per_stage.values()))
    if rf_whole and not a.real_start_rf:
        raise SystemExit("'royalefish' in the opponent mix needs its model: --royalefish <RoyaleFish/models/name.pt>")
    rf_on = bool(a.real_start_rf and (rf_whole or (a.real_starts and a.real_start_share > 0)))
    rf_extra = None
    if rf_on:                           # --real-start-rf: RoyaleFish's tables for the workers (plain lists)
        from rl.royalefish import build_tables, rf_dir_of, stun_buffs
        rf_extra = (build_tables(rf_dir_of(a.real_start_rf)), stun_buffs())
    from rl.others import Networks, kinds_in
    other_kinds = kinds_in(a.opponents, a.stage_opponents)      # (other people's AIs: their networks, in a program of their own)
    others = Networks(other_kinds, a.device, gs_threads=a.others_threads) if other_kinds else None
    pool = Workers(a.workers, (a.seed, reward_kw, a.envs_per_worker, a.decks,
                               str(run / "live") if a.watch else None,
                               (a.real_starts, a.real_start_share, a.loss_start_share,
                                tuple(int(x) for x in a.loss_start_back.split(",")), rf_extra),
                               (teach_want, teach_q, teach_want_choice, teach_want_low, teach_want_fall) if a.teach > 0 else None,
                               others.doors if others else None), a.stall_timeout, problem,
                   rf=rf_on)
    exam_pipes: list = []               # the exam's workers' pipes, served alongside the training workers'
    teachers: list = []                 # --teach: {"proc", "out" (its labels), "iconn" (its move requests)}
    sym_as_asked()                      # (after every load above)
    if a.saved_on_cpu > 0:
        # (each CPU pass on 2 threads: torch's default, every core, from each of the CPU threads at once
        # would crowd the battles and the learning step's own thread)
        torch.set_num_threads(2)
    if getattr(a, "slot_budget_mb", 0) > 0:
        PolicyServer.SLOT_BUDGET_MB = a.slot_budget_mb
    server = PolicyServer(lambda: pool.infer_connections() + exam_pipes + [t["iconn"] for t in teachers],
                          make_net, device=a.device, cpu_saved=a.saved_on_cpu, check_half=True)
    half_rows = [None]                  # some positions of the newest batch, to compare half precision on (HALF_AUDIT_ROWS)
    server.start()
    rf_server, rf_served, rf_half_said = None, [0], [False]
    # (--real-start-rf: RoyaleFish's handicap [share of its plays waited out, the update it last
    # moved], from RF_HC_START or where the last start left it; its recent scores against it)
    rf_hc = [RF_HC_START, -10 ** 9]
    rf_seen: collections.deque = collections.deque(maxlen=RF_SEEN)
    if rf_on and (run / "log.jsonl").exists():
        for ln in reversed(log_tail(run / "log.jsonl", 400)):
            if '"rf_handicap"' in ln:
                rf_hc[0] = json.loads(ln)["rf_handicap"]
                break
    # (--loss-start-share: where its replayed losses hand over [ticks before its first tower fell,
    # window width, the update it last moved], from --loss-start-back or where the last start left
    # it; its recent scores in them - losses to the frozen copy, and to RoyaleFish apart: loss_back_rf,
    # first from where the shared one was)
    lb0 = tuple(int(x) for x in a.loss_start_back.split(","))
    loss_on = a.loss_start_share > 0
    loss_back = [lb0[0], lb0[1] - lb0[0], -10 ** 9]
    loss_back_rf = [lb0[0], lb0[1] - lb0[0], -10 ** 9]
    loss_seen: collections.deque = collections.deque(maxlen=RF_SEEN)
    loss_seen_rf: collections.deque = collections.deque(maxlen=RF_SEEN)
    if loss_on and (run / "log.jsonl").exists():
        got = {}
        for ln in reversed(log_tail(run / "log.jsonl", 400)):
            for k in ("loss_back", "loss_back_rf"):
                if k not in got and f'"{k}"' in ln:
                    got[k] = json.loads(ln)[k]
            if len(got) == 2:
                break
        loss_back[0] = got.get("loss_back", loss_back[0])
        loss_back_rf[0] = got.get("loss_back_rf", loss_back[0])
    if rf_on:                           # RoyaleFish's moves, answered on the GPU beside the move server
        from rl.royalefish import RFServer
        rf_server = RFServer(pool.rf_connections, a.real_start_rf, a.device, half=bool(a.rf_half))
        rf_server.start()
        print(f"RoyaleFish {Path(a.real_start_rf).stem} plays "
              + " and ".join(x for x in ("whole battles as an opponent" if rf_whole else "",
                                         "on in battles begun from its records"
                                         if a.real_starts and a.real_start_share > 0 else "") if x), flush=True)

    def start_teacher(tid):
        from rl.teach import teacher_main
        # (--teach-choice-own N: the last N teachers search only move choices, the rest only tiles)
        c_share = (1.0 if tid >= a.teach - own_choice else 0.0) if own_choice else a.teach_choice
        out_r, out_w = teach_ctx.Pipe(duplex=False)
        iparent, ichild = teach_ctx.Pipe()
        pr = teach_ctx.Process(target=teacher_main, args=(tid, teach_want, teach_q, out_w, ichild, a.teach_search,
                                                          a.seed, c_share, a.teach_choice_search,
                                                          teach_want_choice, a.teach_choice_low, teach_want_low,
                                                          a.teach_tile_fall, teach_want_fall), daemon=True)
        pr.start()
        out_w.close()
        ichild.close()
        return {"tid": tid, "proc": pr, "out": out_r, "iconn": iparent}

    teachers.extend(start_teacher(i) for i in range(a.teach))
    a._teach_file = run / "teach_labels.jsonl"     # (each search: candidates, scores, the network's odds)
    teach_labels: collections.deque = collections.deque()      # (the update it came in by, label)
    # what the teachers send, taken off their pipes as it comes by a thread of its own: a label (~60 KB)
    # is more than a pipe holds, and read once an update it kept each teacher waiting in its send -
    # one search per teacher per update, idle the rest (until 19350, 2026-12-06)
    teach_inbox: collections.deque = collections.deque()
    teach_stop = threading.Event()

    def teach_reader():
        from multiprocessing.connection import wait
        while not teach_stop.is_set():
            conns = [t["out"] for t in teachers]
            try:
                ready = wait(conns, timeout=1.0)
            except (OSError, ValueError):          # (a pipe closed while waiting: a teacher replaced)
                teach_stop.wait(0.5)
                continue
            for c in ready:
                try:
                    teach_inbox.append(c.recv())
                except (EOFError, OSError, ValueError):
                    teach_stop.wait(0.5)           # (its teacher ended: replaced at the next update)

    if teachers:
        threading.Thread(target=teach_reader, daemon=True).start()
    a._move_lock = server.lock          # (held while the learning pass is recorded: --graph-learn)
    exam_stop = threading.Event()
    exam_thread = None
    match_on = threading.Event()        # (--avg-match-every: the averaged AI's match is being played, training waits)
    exam_results: list = []             # exam results not looked at yet by the stage check
    stop_now = [None]                   # (--stop-after-pass: the stage just passed, the loop then ends)
    gap_alarm = collections.deque(maxlen=3)     # (the last probes' unexplained share, see the loop's end)
    gap_alarm_on = [False, False]               # (the alarm is showing; the probe-is-off line was written)
    if a.exam_workers > 0:
        from rl.exam import watch_run

        def report(res):
            print(json.dumps({"exam": Path(res["player"]).name, "vs": res["opponent"], "won": res["wins"],
                              "of": res["games"], "score": res["score"], "ci95": res["ci95"]}), flush=True)
            exam_results.append(res)

        def rf_yardstick():
            # --rf-exam-every: a snapshot against full-strength RoyaleFish, on the stage's decks it
            # knows, whenever no stage exam is waiting (one match a call; rl.exam.yardstick)
            if not (a.rf_exam_every > 0 and a.real_start_rf):
                return False
            from rl.exam import yardstick
            from rl.royalefish import RF_DECKS
            names = "|".join(x.strip() for x in decks_now().partition(":")[2].split("|") if x.strip() in RF_DECKS)
            if not names:
                return False
            return yardstick(run, exam_pipes, exam_stop, "royalefish:" + a.real_start_rf, f"vs:{names}/{names}",
                             a.rf_exam_games, a.exam_workers, a.rf_exam_every, first=cur["since"])

        def held_exam():
            # --held-exam-every: a snapshot against the human copy on the decks people play that training never uses
            if not a.held_exam_every:
                return False
            from rl.exam import HELD_LOG, yardstick
            return yardstick(run, exam_pipes, exam_stop, str(human), "human:held", a.held_exam_games, a.exam_workers,
                             a.held_exam_every, log=HELD_LOG, pick=exam_pick_now())

        def avg_match():
            # --avg-match-every: the averaged copy against its own snapshot, on every deck people play (rl.averaged.judge)
            if not a.avg_match_every:
                return False
            from rl.averaged import MATCH_LOG
            from rl.exam import yardstick
            # (as soon as its snapshot is saved, before that one's exam, the whole match at once with training waiting: wait_while)
            try:
                return yardstick(run, exam_pipes, exam_stop, "", "human:all", a.avg_match_games, a.exam_workers, a.avg_match_every,
                                 first=swapped_at[0] + REACH if swapped_at[0] else 0, chunk=a.avg_match_games, log=MATCH_LOG,
                                 pick=exam_pick_now(), against_itself=True, begun=match_on.set)
            finally:
                match_on.clear()

        def exam_pick_now():
            # --exam-pick: "auto" = as the AI plays for real from run3's stage 8 on, sampled before; run5's stages
            # count from 1 again and always play as for real
            if a.exam_pick != "auto":
                return "" if a.exam_pick in ("t1", "sample") else a.exam_pick
            if sym_net:
                return "split0.1"
            try:
                return "split0.1" if float(stages[cur["stage"]][0]) >= 8 else ""
            except ValueError:
                return ""

        def exam_loop():
            # the run's snapshots, scored as they appear against the current stage's opponent (only
            # snapshots saved in this stage); a failure is logged and tried again later
            while not exam_stop.is_set():
                try:
                    watch_run(run, exam_pipes, exam_stop, exam_decks_now, a.exam_games, a.exam_workers, report=report,
                              opponent=lambda: stages[cur["stage"]][1], since=lambda: max(cur["since"], a.exam_from - 1),
                              balanced=balanced_now, between=lambda: rf_yardstick() or held_exam(), pick=exam_pick_now, ahead=avg_match)
                except Exception as e:          # noqa: BLE001
                    # Ctrl+C reaches the exam's battle programs too: when training is stopping, a
                    # battle that died with it isn't a problem
                    if exam_stop.wait(5):
                        break
                    problem(f"exam: {type(e).__name__}: {e}; trying again in a minute")
                    exam_stop.wait(60)

        exam_thread = threading.Thread(target=exam_loop, daemon=True)
        exam_thread.start()

    weights_cache = {"size": -1, "spec": None, "w": None}

    def even_shares():
        """Each deck's share while none is weighted (no exam in this stage yet), for a stage with
        several decks and --deck-focus on; else None."""
        spec = decks_now()
        if not a.deck_focus or "|" not in spec:
            return None
        labels = [s.strip() for s in spec.partition(":")[2].split("|") if s.strip()]
        return {d: round(1 / len(labels), 3) for d in labels}

    # the AI's battles against itself in this stage, by pairing ("mine vs theirs": [wins,
    # battles]; logged per update as pair_self): the matchups' odds as it plays them
    # (--matchup-source self); filled from the log on a resume
    self_totals: dict = {}
    self_version = [0]

    def add_self(ps):
        for k, (w, n) in ps.items():
            t = self_totals.setdefault(k, [0.0, 0])
            t[0] += w
            t[1] += n
        self_version[0] += 1
    # (only from the last roll back on: the battles before it were played by a network no longer
    # in use; run3: 6289-6620's, by the one the spell-aim floor had pushed forward)
    # a run of stages against frozen AIs with the same decks (3, 4...) measures the same matchups:
    # the next one starts from the battles of the ones before (since the last roll back) instead of
    # from the guides' odds
    def carried(k):
        """The stages whose battles against itself measure stage k's matchups too: from the first stage
        against a frozen AI (stage 3) on, all of them (a pairing they share is the same matchup; one
        only stage k has starts from the guides' odds)."""
        first = next((i for i, st in enumerate(stages) if st[1].endswith(".pt")), None)
        if first is None or k < first:
            return {stages[k][0]}
        return {stages[i][0] for i in range(first, k + 1)}
    carry = carried(cur["stage"])
    self_from = cur["since"] if len(carry) == 1 else 0
    # (a roll back that logged the update its snapshot is from - since 2026-12-04, the one to the stage 5
    # winner - drops only the battles between that snapshot and the roll back: the line it went back to
    # played the ones before. Older ones dropped every battle before them)
    self_gaps: list = []
    if (run / "log.jsonl").exists() and not a.smoke:
        for ln in log_lines(run / "log.jsonl"):
            if '"rolled_back"' in ln and '"note"' in ln:
                try:
                    rb = json.loads(ln)
                except ValueError:
                    continue
                if rb.get("from_update") is not None:
                    self_gaps.append((int(rb["from_update"]), int(rb.get("at_update", 0))))
                else:
                    self_from = max(self_from, int(rb.get("at_update", 0)))
        if roll_note[0]:
            if roll_from[0] is not None:
                self_gaps.append((roll_from[0], start))
            else:
                self_from = max(self_from, start)
        # a pairing counts its battles only from the last change to either deck's list (rl.decks.
        # DECK_CHANGES: the battles before were played with other cards; user 2026-12-01)
        from rl.decks import changes_in
        changed_at: dict = {}
        for u, before, renames in changes_in(run.name):
            for lb in list(before) + list(renames.values()):
                lb = renames.get(lb, lb)
                changed_at[lb] = max(changed_at.get(lb, 0), u)
        for ln in log_lines(run / "log.jsonl"):
            if '"pair_self"' not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if (r.get("it", -1) >= self_from and r.get("stage") in carry
                    and not any(g0 <= r["it"] < g1 for g0, g1 in self_gaps)):
                add_self({k: v for k, v in r["pair_self"].items()
                          if r["it"] >= max(changed_at.get(x, 0) for x in k.split(" vs "))})
    draws_cache: dict = {}
    targets_state = {"key": None, "val": None}

    def bot_mirrors(labels) -> dict:
        """{deck: (wins, battles)} in the mirror against the stage's bot over the pairing window
        (pair_window), for decks with at least --bot-mirror-min there (bot_edges). Until
        2026-12-02 that was --pair-min-battles (30): with 20 decks (400 pairings) no mirror got 30
        battles in the window (8-26), so the allowance never switched on in stage 5 and every
        deck's mark assumed the 85% edge against every bot deck; --bot-mirror-prior now keeps a
        deck with few battles near that instead."""
        out = {}
        for d in labels:
            w = sum(ps.get(f"{d} vs {d}", [0, 0])[0] for ps in pair_window)
            n = sum(ps.get(f"{d} vs {d}", [0, 0])[1] for ps in pair_window)
            if n >= a.bot_mirror_min:
                out[d] = (round(w, 1), n)
        return out

    def targets_now():
        """The current stage's matchup pass marks (matchup_targets), or None: from the odds the AI
        plays against itself (self_odds, --matchup-source self) or the guides'; recomputed when
        new battles against itself come in."""
        spec = decks_now()
        if not a.matchup_mirror or not spec.startswith(OWN_DECKS):
            return None
        even = balanced_now()
        mirror = stages[cur["stage"]][2] if frozen_now() else a.matchup_mirror     # (against a frozen AI: the stage's mark)
        if (spec, even) not in draws_cache:
            draws_cache[(spec, even)] = exam_draws(spec, a.exam_games, CardTable(), even, mains_now())
        labels = [s.strip() for s in spec.partition(":")[2].split("|") if s.strip()]
        mirrors = bot_mirrors(labels) if a.bot_mirror_weight and not frozen_now() else {}
        key = (spec, cur["stage"], self_version[0] if a.matchup_source == "self" else -1,
               tuple(sorted(mirrors.items())))
        if targets_state["key"] != key:
            odds = self_odds(self_totals, labels, a.matchup_prior) if a.matchup_source == "self" else None
            edges = bot_edges(mirrors, mirror, a.bot_mirror_weight, a.bot_mirror_prior) if mirrors else None
            targets_state.update(key=key, val=matchup_targets(spec, mirror, a.exam_games, None, odds,
                                                             draws_cache[(spec, even)], edges))
        return targets_state["val"]

    from rl.decks import now_spec

    def weights_now():
        """How often each of the current stage's decks is drawn in training battles (--deck-focus):
        from its recent exams, the further below --deck-pass a deck is, the more it plays. None
        (all alike) without several decks or exams. Re-read when exam.jsonl grows."""
        spec = decks_now()
        if not a.deck_focus or "|" not in spec:
            return None
        f = run / "exam.jsonl"
        size = f.stat().st_size if f.exists() else 0
        if size == weights_cache["size"] and now_spec(spec) == weights_cache["spec"]:
            return weights_cache["w"]
        rows = []
        for ln in f.read_text(encoding="utf-8").splitlines() if size else []:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            m = re.search(r"snap_0*(\d+)", str(e.get("player", "")))
            if (m and e.get("decks") in (spec, now_spec(spec)) and e.get("by_matchup")
                    and int(m.group(1)) - 1 >= cur["since"]):
                rows.append((int(m.group(1)), e["by_matchup"]))
        # (by the snapshot's number only: a snapshot with two exam records - examined again - made a plain
        # sort compare the results themselves and ended the trainer, 2026-12-17; the later record stays later)
        rows.sort(key=lambda r: r[0])
        labels = [s.strip() for s in spec.partition(":")[2].split("|") if s.strip()]
        tg = targets_now()
        w = deck_weights([deck_scores(b) for _, b in rows[-a.deck_exams:]], labels,
                         a.deck_share_mark or (tg[1] if tg else stages[cur["stage"]][2]), a.deck_min_share, a.deck_focus)
        weights_cache.update(size=size, spec=now_spec(spec), w=w)
        return w

    # the last --pair-window updates' battles against the stage's bot, by pairing ("mine vs
    # theirs": [wins, battles]), for the pairing shares; filled from the log on a resume
    from collections import deque
    pair_window: deque = deque(maxlen=max(1, a.pair_window))
    # (a pairing's battles count only from the last change to either deck's list: rl.decks.DECK_CHANGES)
    from rl.decks import changes_in
    list_from: dict = {}
    for u, before, renames in changes_in(run.name):
        for lb in list(before) + list(renames.values()):
            lb = renames.get(lb, lb)
            list_from[lb] = max(list_from.get(lb, 0), u)
    if (run / "log.jsonl").exists() and not a.smoke:
        for ln in log_lines(run / "log.jsonl"):
            if '"pair_stats"' not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("it", -1) >= cur["since"] and r.get("stage") == stages[cur["stage"]][0]:
                pair_window.append({k: v for k, v in r["pair_stats"].items()
                                    if r["it"] >= max(list_from.get(x, 0) for x in k.split(" vs "))})

    # in a "families" stage: the last --pair-window updates' whole battles by the AI's list
    # ({list: [score, battles]}, logged as list_all), for --list-focus
    list_window: deque = deque(maxlen=max(1, a.pair_window))
    # (and against past snapshots: {snapshot file: [score, battles]} an update, logged as snap_all, for --snapshot-focus)
    snap_window: deque = deque(maxlen=max(1, a.pair_window))
    if not a.smoke:
        for ln in log_lines(run / "log.jsonl"):
            if '"list_all"' not in ln and '"snap_all"' not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("it", -1) >= cur["since"] and r.get("stage") == stages[cur["stage"]][0]:
                if "list_all" in r:
                    list_window.append(r["list_all"])
                if "snap_all" in r:
                    snap_window.append(r["snap_all"])

    # in a stage against a frozen AI: the last --pair-window updates' battles against the heuristic
    # bot, by pairing (logged as pair_bot), for --bot-guard
    bot_window: deque = deque(maxlen=max(1, a.pair_window))
    if (run / "log.jsonl").exists() and not a.smoke:
        for ln in log_lines(run / "log.jsonl"):
            if '"pair_bot"' not in ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("it", -1) >= cur["since"] and r.get("stage") == stages[cur["stage"]][0]:
                bot_window.append(r["pair_bot"])

    def vs_bot_now():
        """-> (score, battles): bot_check over the last --pair-window updates' battles against the bot."""
        return bot_check(bot_window, [x.strip() for x in decks_now().partition(":")[2].split("|") if x.strip()])

    def pair_weights_now():
        """How often each pairing (AI's deck, opponent's deck) is drawn in training battles, by how
        far its recent results against the stage's bot (the last --pair-window updates) are below
        its own mark (matchup_targets): --pair-min-share each, the rest by the gap (to the power
        --pair-focus). A pairing's results are blended with --pair-prior battles' worth of its deck's
        average gap (the AI's deck against every opponent), so one with few battles leans on its
        deck (stage 5: 400 pairings, ~15 battles each in the window; until 2026-12-02 the shares
        waited for every pairing to have --pair-min-battles and never started). None until every deck
        has --pair-min-battles (--pair-prior 0: every pairing), without matchup marks, or when every
        pairing is at its mark: the deck shares (weights_now) apply then."""
        tg = targets_now()
        if not tg or not a.pair_min_share:
            return None
        tot = {}
        for ps in pair_window:
            for k, (w, n) in ps.items():
                t = tot.setdefault(k, [0.0, 0])
                t[0] += w
                t[1] += n
        keys = [f"{x} vs {y}" for x, y in tg[0]]
        pairs = blend_pairs({k: (*tot.get(k, (0.0, 0)), tg[0][tuple(k.split(" vs "))]) for k in keys},
                            a.pair_prior, a.pair_min_battles)
        if pairs is None:
            return None
        # (the min and max shares are for 16 pairings; with more, scaled so the mins don't take it all)
        f = 16 / len(keys)
        return pair_shares(pairs,
                           a.pair_min_share * min(1.0, f), a.pair_max_share * min(1.0, f), a.pair_focus, a.pair_teach,
                           a.pair_teach_floor)

    # the pairing tables (pair_marks, pair_weights: 540 pairings each in stage 7, ~47 KB of a ~90 KB
    # row) are logged in full every TABLE_EVERY updates, and when one appears or goes (null); only the
    # viewer reads them, the newest only, and carries them on between (2026-12-08: ~26 marks and ~120
    # shares of 540 moved an update)
    TABLE_EVERY, tables_said = 10, {}

    def table(key, it, value) -> dict:
        """{key: value} for this update's log row when it's due, {key: None} the update it goes, else {}."""
        had, has = tables_said.get(key), bool(value)
        tables_said[key] = has
        if has and (it % TABLE_EVERY == 0 or not had):
            return {key: value}
        return {key: None} if had and not has else {}

    def snap_pool() -> list:
        """The past snapshots to draw from: the league (the last 20) and, with --snapshot-focus, the
        stage's kept older ones (every --snapshot-keep-every since the stage began)."""
        out = {Path(x).name: str(x) for x in league}
        if a.snapshot_focus:
            for f in run.glob("snap_*.pt"):
                m = re.search(r"snap_0*(\d+)", f.name)
                if m and int(m.group(1)) > cur["since"]:
                    out.setdefault(f.name, str(f))
        return [out[k] for k in sorted(out)]

    def snap_weights_now():
        """--snapshot-focus: {snapshot path: share} (snap_shares over snap_window); None when off."""
        if not a.snapshot_focus:
            return None
        paths = snap_pool()
        tot = {}
        for d in snap_window:
            for n, (sc, b) in d.items():
                t = tot.setdefault(n, [0.0, 0])
                t[0] += sc
                t[1] += b
        sh = snap_shares(tot, [Path(x).name for x in paths], a.snapshot_focus, a.snapshot_prior, a.snapshot_min)
        return {x: sh[Path(x).name] for x in paths} if sh else None

    def snap_table_now():
        """For the log: {snapshot: [share, win rate against it, battles]} over the window."""
        sw = snap_weights_now()
        if not sw:
            return None
        tot = {}
        for d in snap_window:
            for n, (sc, b) in d.items():
                t = tot.setdefault(n, [0.0, 0])
                t[0] += sc
                t[1] += b
        return {Path(x).name: [v, round(tot[Path(x).name][0] / tot[Path(x).name][1], 4) if tot.get(Path(x).name, [0, 0])[1] else None,
                               tot.get(Path(x).name, [0, 0])[1]] for x, v in sw.items()}

    def list_weights_now():
        """--list-focus: {list: its share inside its family} (list_shares over list_window) for the
        stage's families; None when off, not a "families" stage, or no family has the battles yet."""
        spec = decks_now()
        if not a.list_focus or not spec.startswith("families"):
            return None
        from rl.decks import FAMILIES
        labels = [x.strip() for x in spec.partition(":")[2].split("|") if x.strip()] or list(FAMILIES)
        tot = {}
        for ls in list_window:
            for n, (s, b) in ls.items():
                t = tot.setdefault(n, [0.0, 0])
                t[0] += s
                t[1] += b
        return list_shares(tot, {f: list(FAMILIES[f]) for f in labels if f in FAMILIES}, a.list_focus,
                           a.list_prior, a.list_min, a.list_min_battles)

    def deck_shares_now():
        """Each deck's share of training battles as drawn now: its pairings' shares added up when
        pairings are weighted, else weights_now(), else even (for the viewer's deck picker)."""
        pw = pair_weights_now()
        if pw:
            out = {}
            for k, v in pw.items():
                d = k.split(" vs ")[0]
                out[d] = out.get(d, 0.0) + v
            # (rounded once added up: 540 pairings at 0.0003 each rounded on the way added up to 0)
            return {d: round(v, 4) for d, v in out.items()}
        return weights_now() or even_shares()

    def collect(it):
        # the batch is played by a copy of the weights as they are now ("play"); latest.pt is the
        # same, for the viewer and the exam
        server.set_net("play", net.state_dict())
        if half_rows[0] is not None:        # (before the first batch there are none: that one is picked in full precision)
            server.check_half(*half_rows[0])
        save_atomic(cpu_state(), latest)
        pool.submit((it, league, mix, a.steps, battles_done[0], decks_now(), big_weight(it), weights_now(),
                     pair_weights_now(), rf_hc[0] if rf_on else None,
                     (loss_back[0], loss_back[0] + loss_back[1]) if loss_on else None, cur["since"],
                     (loss_back_rf[0], loss_back_rf[0] + loss_back_rf[1]) if loss_on else None,
                     list_weights_now(), snap_weights_now(), a.human_share,
                     tuple(k for k in OBS_KEYS if k != "grid") if sym_net else OBS_KEYS, (a.both_sides, a.skip_forced)))
        return True

    def batch(pending, it):
        """The workers' batch for iteration `it` (a worker that dies, fails or goes silent is
        restarted and plays its part again: see Workers)."""
        if not pending:
            collect(it)
        return pool.gather()

    # --still-boost: worked out once, at the start that adds it, then kept (added layers still on
    # their own boost or waiting for their input are left to it)
    if still[0] is None and a.still_boost:
        old_p, new_p = [x.strip() for x in a.still_boost.split(",")]
        still[0] = still_weights(net, old_p, new_p, born=start,
                                 skip=[n for n in added if boost_now(n, start) > 1 or layer_born.get(n, -1) >= start])
        print(f"--still-boost: {sum(len(v) for v in still[0]['idx'].values())} weights that never moved between "
              f"{Path(old_p).name} and {Path(new_p).name} learn at {a.new_layer_boost:g}x from {start}", flush=True)
    if still[0]:
        named = dict(net.named_parameters())
        _STILL["w"] = [(named[n], still_places(named[n], ix)) for n, ix in still[0]["idx"].items() if n in named]

    room = memory.Room()                        # (memory kept free for the learning step: rl/room.py)
    try:
        pending = collect(start) if a.overlap else None
        room.hold()
        t_prev = time.time()
        t1_prev = None                          # when the batch before was in (and this one handed out: overlap)
        srv_prev: dict = {}                     # the move server's counters at the last update (rl/infer.py timing)
        srv_served = 0                          # and the moves it had answered then
        for it in range(start, start + a.iterations):
            waited = wait_while(match_on, exam_thread)
            if waited:                          # (the pause is no part of the update's time, nor of what ran beside its battles)
                t_prev, t1_prev = t_prev + waited, None
            t0 = time.time()
            if stage_roll[0]:                   # (a stage passed while training on: see --stage-start-roll-back)
                frm = roll_back_to(stage_roll[0], it)
                note(f"stage {stages[cur['stage']][0]} starts from {Path(stage_roll[0]).name}, the AI that passed the "
                     f"stage before (fresh optimizer history)", rolled_back=Path(stage_roll[0]).name, at_update=it,
                     stage_start=True, **({"from_update": frm} if frm is not None else {}))
                stage_roll[0] = None
                if pending:                     # (the batch already out was played by the network before: dropped)
                    pool.gather()
                    pending = None
            due = swap_due(run, it, swapped_at[0], match_seen) if a.avg_match_every else None
            if due:                             # (proven better: training goes on from it. The optimizer keeps its history: the
                p, j = due                      # weights move less than between two snapshots a few hundred updates apart)
                net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
                swapped_at[0] = it
                note(f"training goes on from {p.name}, the average of its last snapshots: {j['score']:.1%} of {j['battles']} battles "
                     f"against the snapshots themselves ({j['need']:.1%} is a proof)", swapped_in=p.name, at_update=it)
                if pending:
                    pool.gather()
                    pending = None
            res = batch(pending, it)
            segs = [sg for r in res for sg in r[0]]
            eps = [e for r in res for e in r[1]]
            crashed = sum(r[2] for r in res)
            worker_time = time_shares([r[3] if len(r) > 3 else None for r in res])
            forced_n = sum((r[3] or {}).get("forced", 0) for r in res if len(r) > 3)
            battles_done[0] += len(eps)
            if segs and server.checking:
                half_rows[0] = some_rows(segs, HALF_AUDIT_ROWS)
            t1 = time.time()
            # (measured only: what ran beside this batch while it was played, see beside_update)
            a._batch_times, t1_prev = ((t1_prev, t_prev, t0) if t1_prev and a.overlap else None), t1
            srv_mid =(server.served, dict(getattr(server, "timing", None) or {}))     # (logged below)
            pending = None
            if a.overlap and it + 1 < start + a.iterations:
                pending = collect(it + 1)       # the next batch plays with the weights from before this update
            if not segs:                        # (only if every worker's battles broke)
                continue
            a._value_first = it < value_until[0]
            a.place_coef_now = place_coef(it)       # (the temporary placement floors' push now)
            # a layer for a feature not in play yet (evolutions, tower troops, mixed levels: its input
            # all 0 in every battle) can't learn: its boost waits, starting from the first update whose
            # battles have the input
            wait_for_input(layer_born, it, {n: any(bool(np.any(sg["obs"][k])) for sg in segs if k in sg["obs"])
                                            for n, k in WAITING_LAYERS.items() if layer_born.get(n, -1) >= it})
            set_lrs(it)                             # (the added layers' boosts, tapering: layer_boost)
            sym_as_asked(it)                        # (--sym: the blend, rising over --sym-ramp)
            if a.agree > 0:                         # (--agree: its weight, rising over --agree-ramp)
                born = layer_born.setdefault("agree", it)
                a._agree_w = a.agree * min(1.0, max(0.0, (it - born + 1) / max(1, a.agree_ramp)))
            else:
                a._agree_w = 0.0
            _STILL["x"] = (layer_boost(it, still[0]["born"], a.new_layer_boost, a.new_layer_boost_for, a.new_layer_taper)
                           if still[0] else 1.0)        # (--still-boost)
            if teachers:
                # --teach: the labels in since the last update, kept for --teach-keep updates
                tstat = {"teach_new": 0, "teach_none": 0, "teach_fail": 0}
                while teach_inbox:
                    kind, x = teach_inbox.popleft()
                    if kind == "label":
                        x["fresh"] = True
                        teach_labels.append((it, x))
                        tstat["teach_new"] += 1
                    elif kind == "none":
                        tstat["teach_none"] += 1
                        tstat["teach_none_why"] = x
                        if "replay" in str(x):          # (--teach-tile-fall: a moment the replay didn't rebuild)
                            tstat["teach_fall_off"] = tstat.get("teach_fall_off", 0) + 1
                    else:
                        tstat["teach_fail"] += 1
                        tstat["teach_why"] = x
                for k, t in enumerate(teachers):
                    if not t["proc"].is_alive():
                        problem(f"search teacher {t['tid']} ended; restarted")
                        try:
                            t["out"].close()
                            t["iconn"].close()
                        except Exception:       # noqa: BLE001
                            pass
                        teachers[k] = start_teacher(t["tid"])
                while teach_labels and teach_labels[0][0] <= it - a.teach_keep:
                    teach_labels.popleft()
                a._teach_rows = [x for _, x in teach_labels]
                a._teach_stat = tstat
                hand = [r[3]["teach"] for r in res if len(r) > 3 and "teach" in r[3]]
                tstat["teach_sent"] = sum(h[0] for h in hand)
                tstat["teach_offer_fail"] = sum(h[1] for h in hand)
                tstat["teach_offer_ms"] = round(1000 * sum(h[2] for h in hand) / max(1, sum(h[0] for h in hand)), 1)
            try:
                save_batch(run, segs, it, net, getattr(a, "_side", None))
            except Exception as e:      # noqa: BLE001 (measuring only: never in training's way)
                print(f"save_batch: update {it} skipped: {e!r}", file=sys.stderr, flush=True)
            if getattr(a, "dump_rows", 0):
                try:                            # (measuring only: a sample of this update's decisions, saved)
                    dump_rows(segs, it, a)
                except Exception as e:          # noqa: BLE001
                    print(f"dump-rows: update {it} skipped: {e!r}", file=sys.stderr, flush=True)
            room.drop()
            (pg, vl, ent, kl0, clip0, ent_choice, floor_on, cards_low, save_on, big_save_low, big_play_low, xb_share, places), n, deck_learn = \
                learn(net, opt, segs, a, n_actions)
            segs = res = None                   # (or it stays in memory until the next batch is in)
            pc_free = memory.free_gb()          # (at its fullest: the learning step's memory isn't handed back yet)
            if pc_free is not None and pc_free < memory.LOW_GB:
                print(f"LOW MEMORY: the PC has only {pc_free} GB left to give; at zero the run crashes. Close programs.", flush=True)
            for _, x in teach_labels:
                x["fresh"] = False
            gpu_cache = None
            if a.free_gpu_cache and torch.cuda.is_available():
                # the update's spare GPU memory handed back: on Windows the driver backs GPU memory
                # with reserved system memory, so a full GPU cache grew pagefile.sys (2026-12-03)
                torch.cuda.empty_cache()
                gpu_cache = round(torch.cuda.memory_reserved() / 2**20)
                # what the cache left after empty_cache holds (2026-12-05: it stuck at 3.2 GB of the 4 GB
                # card from 18971 and the measured updates slowed ~50%): gpu_live_mb, tensors alive now
                # (the rest of gpu_cache_mb is blocks held by them: fragmentation); gpu_peak_mb, the most
                # in use at once since the last update's line (everything on the GPU: this update, the
                # move server, exams)
                gpu_live = round(torch.cuda.memory_allocated() / 2**20)
                gpu_peak = round(torch.cuda.max_memory_allocated() / 2**20)
                torch.cuda.reset_peak_memory_stats()
            if not room.hold():
                print("LOW MEMORY: no room for the next learning step, even with a bigger page file. Close programs.", flush=True)
            t2 = time.time()
            row = {"it": it, "steps": n, "sps": round(n / (t2 - (t_prev if a.overlap else t0))),
                   "wait_s": round(t1 - t0, 2), "update_s": round(t2 - t1, 2), "pc_free_gb": pc_free,
                   **({"gpu_cache_mb": gpu_cache, "gpu_live_mb": gpu_live, "gpu_peak_mb": gpu_peak}
                      if gpu_cache is not None else {}),
                   "pg": round(pg, 4), "vf": round(vl, 4), "entropy": round(ent, 3),
                   "ent_choice": round(ent_choice, 3), "floor_on": round(floor_on, 3),
                   **({"save_floor": a.save_floor, "save_on": round(save_on, 3)} if a.save_floor and a.save_coef else {}),
                   "lam": a.lam, "opponents": mix_text(), "save_kind": "card+bank9", "steps_per_worker": a.steps,
                   "net": "symmetrical" if sym_net else "unit-attn",              # the network's layout (the viewer marks a change)
                   **({"big_w": round(big_weight(it), 4)} if a.big_damage else {}),
                   **({"big_floors": f"save {a.big_save_floor} play {a.big_play_floor}",
                       "big_save_low": round(big_save_low, 2), "big_play_low": round(big_play_low, 2)}
                      if a.big_floor_coef else {}),
                   **({"xbow_floor": a.xbow_floor, "xbow_coef": a.xbow_coef}
                      if a.big_floor_coef and a.xbow_floor and xb_share >= 0 else {}),
                   **{k: round(v, 3) for k, v in places.items()},
                   # how much the unit attention changes its choices (unit_attn_effect; measured only)
                   **({"attn_moved": round(a._attn_effect[0], 5), "attn_top": round(a._attn_effect[1], 4)}
                      if getattr(a, "_attn_effect", None) else {}),
                   # how much it depends on each part of what it sees (input_use; measured only)
                   **(getattr(a, "_input_use", None) or {}),
                   **({"cards_low": round(cards_low, 2), "card_floor": a.card_floor} if a.card_floor and a.card_coef else {}),
                   "kl0": round(kl0, 5), "clip0": round(clip0, 4), "episodes": len(eps),
                   # the units on tiles' learning rate as a multiple of the rest's, and its schedule
                   **({"layer_lr_x": {n: round(boost_now(n, it), 3) for n in added if n in layer_born},
                       "layer_boost_until": {n: layer_born[n] + a.new_layer_boost_for for n in added if n in layer_born},
                       "layer_boost_taper": a.new_layer_taper,
                       # (layers whose boost waits for their input: WAITING_LAYERS)
                       "layer_waiting": [n for n in WAITING_LAYERS if layer_born.get(n) == it + 1]} if layer_born else {}),
                   # (--still-boost: its learning rate as a multiple, until when, and how many weights)
                   **({"still_lr_x": round(_STILL["x"], 3), "still_until": still[0]["born"] + a.new_layer_boost_for,
                       "still_n": sum(len(v) for v in still[0]["idx"].values())} if still[0] else {}),
                   "stage": stages[cur["stage"]][0],
                   # the settings the viewer draws: the entropy floor (None: no floor) and the
                   # exam score this stage needs to pass
                   "ent_floor": a.ent_floor if a.ent else None,
                   # (what this stage's last pass_over exams must average: its mark less --overall-margin)
                   "pass_at": round((targets_now()[2] if targets_now() else stages[cur["stage"]][2])
                                    - a.overall_margin, 4),
                   "pass_over": max(1, a.deck_pass_exams),
                   # the score each deck also needs, in a stage with several decks (with matchup
                   # marks: {deck: its own}, and each deck's own mark before the margin)
                   **({"pass_each": {d: round(t - a.deck_margin, 4) for d, t in targets_now()[1].items()},
                       "deck_marks": {d: round(t, 4) for d, t in targets_now()[1].items()}} if targets_now()
                      else {"pass_each": a.deck_pass} if a.deck_pass and "|" in stages[cur["stage"]][3] else {}),
                   # how often each deck was drawn for training battles (--deck-focus)
                   # (even until the stage's first exam: logged too, so the viewer shows them;
                   # with pairing shares, each deck's pairings added up)
                   **({"deck_weights": deck_shares_now()} if deck_shares_now() else {}),
                   **table("pair_weights", it, pair_weights_now()),
                   # (--list-focus: each list's share inside its family as drawn for the AI's deck)
                   **table("list_weights", it, list_weights_now()),
                   # (--snapshot-focus: each past snapshot's share, the AI's win rate against it, battles)
                   **table("snap_weights", it, snap_table_now()),
                   # the AI's mirror results against the bot by deck, that its marks allow for (bot_edges)
                   **({"bot_mirror": {d: round(w / n, 4) for d, (w, n) in bot_mirrors(list(targets_now()[1])).items()},
                       "bot_mirror_weight": a.bot_mirror_weight}
                      if a.bot_mirror_weight and targets_now() and not frozen_now() else {})}
            if deck_learn:
                row["deck_learn"] = deck_learn      # the learning numbers above, by deck (ppo_update)
            # where the time goes (measured only): the update's parts, what came between the last
            # update and this batch's wait (saving, logging, starting an exam), the workers' time by
            # part, and the move server: the share of the time it was busy, its GPU time per round
            # and the requests it answered per round
            row.update(getattr(a, "_times", None) or {})
            if row.get("half_check") and not row.get("half_on"):
                # (--half refused, at this start's check or at a later update's audit)
                # (logged with the update as half_check; not a problem box: user 2026-12-07)
                print(f"half precision {'audit' if row['half_check'].get('audit') else 'check'} failed "
                      f"({row['half_check']}): this update learned in full precision"
                      + (" (and every update until the next start: --half-audit 0)" if getattr(a, "_half_off", False)
                         else ", half precision again from the next"), flush=True)
            row["after_s"] = round(t0 - t_prev, 2)
            if worker_time:
                row["worker_time"] = worker_time
            if forced_n:
                row["forced"] = forced_n        # (--skip-forced: moments with one possible move, not asked or learned from)
            checks = server.half_checks()
            if checks:                          # (moves in half precision against full: rl/infer.py check_half)
                mine = [c["moved"] for c in checks if c["key"] == "play" and c.get("moved") is not None]
                if mine:
                    row["half_moves"] = mine[-1]
                row["half_moves_most"] = max((c.get("most") or 0.0) for c in checks)
                if any(not c["ok"] for c in checks):
                    row["half_moves_failed"] = [c for c in checks if not c["ok"]]
            srv_now = dict(getattr(server, "timing", None) or {})
            if srv_now.get("rounds", 0) > srv_prev.get("rounds", 0) and t2 > t_prev:
                srv_d = {k: srv_now[k] - srv_prev.get(k, 0) for k in srv_now}
                row["srv_busy"] = round((srv_d["read"] + srv_d["answer"] + srv_d["send"]) / (t2 - t_prev), 4)
                row["srv_round_ms"] = round(1000 * srv_d["answer"] / srv_d["rounds"], 2)
                row["srv_reqs"] = round(srv_d["requests"] / srv_d["rounds"], 2)
                # (every counter of the server over this update: seconds and counts, see rl/infer.py timing)
                row["srv_parts"] = {k: round(v, 3) for k, v in srv_d.items()}
                # the same split in two: between learning steps (from the last update's end to this
                # batch being in) and while this learning step ran - moves answered a second, and
                # the GPU time of a round
                for srv_ph, (srv_n0, srv_c0), (srv_n1, srv_c1), srv_secs in (
                        ("wait", (srv_served, srv_prev), srv_mid, t1 - t_prev),
                        ("learn", srv_mid, (server.served, srv_now), t2 - t1)):
                    srv_rounds = srv_c1.get("rounds", 0) - srv_c0.get("rounds", 0)
                    if srv_secs > 0.5 and srv_rounds > 0 and srv_prev:
                        row[f"srv_moves_{srv_ph}"] = round((srv_n1 - srv_n0) / srv_secs)
                        row[f"srv_ms_{srv_ph}"] = round(1000 * (srv_c1["answer"] - srv_c0.get("answer", 0)) / srv_rounds, 2)
            srv_prev, srv_served = srv_now, server.served
            t_prev = t2
            if math.isfinite(pg) and abs(pg) > 1.0:
                # (it is ~0.01: from 26420 on 2026-12-13 a few mirrored rows took it to 705, then 7e23,
                # steering every update while update size and clipped share - real rows - looked fine)
                problem(f"policy loss {pg:.3g} at update {it} (it is ~0.01): a few rows are steering the updates")
            if not all(math.isfinite(x) for x in (pg, vl, ent)):
                raise SystemExit(f"stopped at iteration {it}: the update produced a non-number (loss {pg}, {vl}); "
                                 f"trainer.pt still holds iteration {it - 1}")
            # the battles begun part way (--real-starts, --loss-start-share): their shares logged, and
            # nothing else measured from them - the win rates, pairing scores (the pass marks and
            # pairing shares follow them) and battle numbers count whole battles only
            if others is not None:              # (other people's AIs: [looks, looks a pass, ms a pass] this update; and their battles that broke)
                row["others"] = others.how()
                row["others_broke"] = sum(1 for e in eps if e.get("broke"))
                eps = [e for e in eps if not e.get("broke")]
            if rf_server is not None:           # (--real-start-rf: RoyaleFish's decisions this update)
                row["rf_moves"], rf_served[0] = rf_server.served - rf_served[0], rf_server.served
                if rf_server.audits:            # (--rf-half: the largest odds change of this update's checks)
                    row["rf_half_gap"] = round(max(rf_server.audits), 5)
                    rf_server.audits.clear()
                if rf_server.half_off and not rf_half_said[0]:
                    rf_half_said[0] = True
                    print(f"RoyaleFish half precision turned off: {rf_server.half_off}", flush=True)
                    row["rf_half_off"] = rf_server.half_off
            if any(e.get("start_tick") for e in eps):
                row["real_starts"] = round(sum(1 for e in eps if e.get("start_tick") and not e.get("loss_start")) / len(eps), 4)
                row["loss_starts"] = round(sum(1 for e in eps if e.get("start_tick") and e.get("loss_start")) / len(eps), 4)
                # how they turned out, as [score, battles] (a draw half; the viewer adds updates up):
                # from its losses to the frozen copy, its own score; from a RoyaleFish record, the
                # score of RoyaleFish's side now that the AI plays it, and in the record
                ls = [e for e in eps if e.get("start_tick") and e.get("loss_start")]
                loss_seen.extend(e["won"] + 0.5 * e["draw"] for e in ls if e.get("opp") != "royalefish")
                loss_seen_rf.extend(e["won"] + 0.5 * e["draw"] for e in ls if e.get("opp") == "royalefish")
                # (its losses to the frozen copy and to RoyaleFish apart: loss_start_won, loss_start_rf_won)
                for key, part in (("loss_start_won", [e for e in ls if e.get("opp") != "royalefish"]),
                                  ("loss_start_rf_won", [e for e in ls if e.get("opp") == "royalefish"])):
                    if part:
                        row[key] = [round(sum(e["won"] + 0.5 * e["draw"] for e in part), 1), len(part)]
                if any(e.get("opp") == "royalefish" for e in ls):
                    row["loss_starts_rf"] = round(sum(1 for e in ls if e.get("opp") == "royalefish") / len(eps), 4)
                rf = [e for e in eps if e.get("start_tick") and e.get("rf_now") is not None]
                if rf:
                    row["rf_side_won"] = [round(sum(e["rf_now"] for e in rf), 1), len(rf)]
                rr = [e for e in rf if e.get("rf_rec") is not None]
                if rr:
                    row["rf_side_rec"] = [round(sum(e["rf_rec"] for e in rr), 1), len(rr)]
                if rf_server is not None and rf and "royalefish" not in mix:
                    rf_seen.extend(1.0 - e["rf_now"] for e in rf)      # (its own score against RoyaleFish)
                eps = [e for e in eps if not e.get("start_tick")]
            if rf_server is not None and "royalefish" in mix:
                # (whole battles against RoyaleFish: these set its handicap, not the replayed ones)
                rf_seen.extend(e["won"] + 0.5 * e["draw"] for e in eps if e["opp"] == "royalefish")
            if rf_server is not None:
                # keep RoyaleFish's battles winnable: a bigger handicap while it wins under
                # RF_WIN_LOW of its last RF_SEEN, smaller again over RF_WIN_HIGH (one step at most
                # every RF_STEP_EVERY updates; the count starts again after a step)
                rf_step = 0.0
                if len(rf_seen) >= RF_SEEN and it - rf_hc[1] >= RF_STEP_EVERY:
                    won = sum(rf_seen) / len(rf_seen)
                    if won < RF_WIN_LOW and rf_hc[0] < RF_HC_MAX:
                        rf_step = RF_HC_STEP
                    elif won > RF_WIN_HIGH and rf_hc[0] > 0:
                        rf_step = -RF_HC_STEP
                if rf_step:
                    rf_hc[0] = round(min(RF_HC_MAX, max(0.0, rf_hc[0] + rf_step)), 4)
                    rf_hc[1] = it
                    rf_seen.clear()
                row["rf_handicap"] = rf_hc[0]
                row["rf_band"] = [RF_WIN_LOW, RF_WIN_HIGH]     # (the viewer's note reads it)
            if loss_on:
                # keep its replayed losses open: hand over earlier while it wins under RF_WIN_LOW
                # of its last RF_SEEN, later over RF_WIN_HIGH (as the handicap above), losses to the
                # frozen copy and to RoyaleFish each by their own results
                for key, lb, seen in (("loss_back", loss_back, loss_seen), ("loss_back_rf", loss_back_rf, loss_seen_rf)):
                    lb[0] = step_loss_back(lb, seen, it)
                    row[key] = lb[0]
                    row[key + "_to"] = lb[0] + lb[1]
                row["loss_band"] = [RF_WIN_LOW, RF_WIN_HIGH]
            if eps:
                row["ep_return"] = round(float(np.mean([e["ret"] for e in eps])), 3)
                for kind in {opp_kind(k) for k in mix}:      # (random@0.2 is logged as random, a .pt as frozen)
                    ks = [e for e in eps if e["opp"] == kind]
                    if ks:
                        row[f"win_vs_{kind}"] = round(float(np.mean([e["won"] + 0.5 * e["draw"] for e in ks])), 3)
                # health: battle length, cards the learner played per battle, draws, and plays the
                # backend refused (should stay 0: anything else means the action mask is off)
                row["ep_s"] = round(float(np.mean([e["ticks"] for e in eps])) * 0.05, 1)
                row["plays"] = round(float(np.mean([e["plays"] for e in eps])), 1)
                row["saves"] = round(float(np.mean([e.get("saves", 0) for e in eps])), 1)
                row["waits"] = round(float(np.mean([e.get("waits", 0) for e in eps])), 1)
                row["big_plays"] = round(float(np.mean([e.get("big_plays", 0) for e in eps])), 2)
                row["big_dmg"] = round(float(np.mean([e.get("big", 0.0) for e in eps])), 4)
                # the same by the learner's deck, so the viewer can show one deck: {deck: {opponent:
                # [wins (a draw counts half), battles, reward summed]}} (the viewer adds them up over
                # updates; one update has only a few battles per deck)
                per = {}
                for e in eps:
                    if e.get("deck"):
                        w = per.setdefault(e["deck"], {}).setdefault(e["opp"], [0.0, 0, 0.0])
                        w[0] += e["won"] + 0.5 * e["draw"]
                        w[1] += 1
                        w[2] = round(w[2] + e["ret"], 3)
                if per:
                    row["deck_stats"] = per
                # by pairing, only the battles against the stage's bot: {"mine vs theirs": [wins
                # (a draw counts half), battles]} (the pairing shares' scores)
                bot = opp_kind(stages[cur["stage"]][1])
                pairs = {}
                for e in eps:
                    if e.get("deck") and e.get("opp_deck") and e["opp"] == bot:
                        p = pairs.setdefault(f"{e['deck']} vs {e['opp_deck']}", [0.0, 0])
                        p[0] += e["won"] + 0.5 * e["draw"]
                        p[1] += 1
                # its defensive buildings, all its battles: the share played with an enemy on its
                # half (an answer) rather than ahead of time (BUILDINGS)
                for name, card in BUILDINGS.items():
                    n = sum((e.get("buildings") or {}).get(card, [0, 0])[0] for e in eps)
                    if n:
                        row[f"{name}_answer"] = round(sum((e.get("buildings") or {}).get(card, [0, 0])[1]
                                                          for e in eps) / n, 4)
                # its troop and building plays by lane, all its battles: the share on its left as the
                # game shows the board from its seat, and as its own (maybe flipped) view showed it
                ln = [sum((e.get("lanes") or [0, 0, 0, 0])[i] for e in eps) for i in range(4)]
                if ln[0] + ln[1]:
                    row["lane_left"] = round(ln[0] / (ln[0] + ln[1]), 4)
                    row["lane_view_left"] = round(ln[2] / (ln[2] + ln[3]), 4)
                # its plays while enemy troops were on its half, by the lane the push came down (as its
                # view showed it): the share that went to that lane (user 2026-12-12: on its less-used
                # right lane, only ~47% did); summed so the viewer pools them over updates
                ld = [sum((e.get("lane_def") or [0, 0, 0, 0])[i] for e in eps) for i in range(4)]
                if ld[0] + ld[2]:
                    row["lane_def"] = ld
                    if ld[2]:
                        row["lane_def_right"] = round(ld[3] / ld[2], 4)
                    if ld[0]:
                        row["lane_def_left"] = round(ld[1] / ld[0], 4)
                # its champion's ability, in its battles with a champion in its list: presses and
                # the moves it could have pressed at, per battle (user 2026-12-12)
                # (any deck with one: only our own lists' until 2026-12-25, real players' decks left out)
                # (and heroes' too since then: every deck with an ability)
                champ = [e for e in eps if e.get("abil") or e.get("champ")]
                if champ:
                    row["ability_presses"] = round(sum(e.get("presses", 0) for e in champ) / len(champ), 3)
                    row["ability_offered"] = round(sum(e.get("offered", 0) for e in champ) / len(champ), 2)
                    row["ability_saves"] = round(sum(e.get("ab_saves", 0) for e in champ) / len(champ), 3)
                    row["champ_battles"] = len(champ)
                # the same by deck: {deck: {name: [plays, answers]}} (counts: the viewer pools them
                # over its window, a deck plays only a few of each in an update)
                ans = {}
                for e in eps:
                    for name, card in BUILDINGS.items():
                        b = (e.get("buildings") or {}).get(card)
                        if b and b[0] and e.get("deck"):
                            x = ans.setdefault(e["deck"], {}).setdefault(name, [0, 0])
                            x[0] += b[0]
                            x[1] += b[1]
                if ans:
                    row["deck_answers"] = ans
                # its P.E.K.K.As (and from 2026-12-02 Mega Knights, Three Musketeers), all its battles:
                # the share placed on an enemy troop on its half (a defence) and the share played with
                # none there (the start of a push)
                # enemy towers a spell in its hand could end (measured only): how many, the share it
                # ended with that spell, the share that fell to something else (the rest stood)
                fin = [sum((e.get("finish") or [0, 0, 0])[i] for e in eps) for i in range(3)]
                if fin[0]:
                    row["finish_n"] = round(fin[0] / len(eps), 4)      # (a battle)
                    row["finish_spell"] = round(fin[1] / fin[0], 4)
                    row["finish_other"] = round(fin[2] / fin[0], 4)
                for card, key in ROLE_KEYS.items():
                    pk = [sum((e.get("roles") or {}).get(card, [0, 0, 0])[i] for e in eps) for i in range(3)]
                    if pk[0]:
                        row[key + "_n"] = pk[0]
                        row[key + "_defend"] = round(pk[2] / pk[0], 4)
                        row[key + "_calm"] = round(1 - pk[1] / pk[0], 4)
                # the same by deck family ({family: {card: [played, with an enemy on its half, on an
                # attacker]}}): a card several families hold (P.E.K.K.A: 4) gets each family's own line
                droles = {}
                for e in eps:
                    for card in ROLE_KEYS:
                        x = (e.get("roles") or {}).get(card)
                        if x and x[0] and e.get("deck"):
                            t = droles.setdefault(e["deck"], {}).setdefault(card, [0, 0, 0])
                            for i in range(3):
                                t[i] += x[i]
                if droles:
                    row["deck_roles"] = droles
                if pairs:
                    row["pair_stats"] = pairs
                    pair_window.append(pairs)
                # a "families" stage, measured only: each list's own [score, battles] against the
                # stage's frozen AI, against the bot, and in all its whole battles (list_all: every
                # list of a family meets the same mix, and ~6x the battles - the viewer's list graphs)
                for kind, key in (("frozen", "list_frozen"), ("heuristic", "list_bot"), (None, "list_all")):
                    ls_ = {}
                    for e in eps:
                        if e.get("list") and (kind is None or e["opp"] == kind):
                            t = ls_.setdefault(e["list"], [0.0, 0])
                            t[0] += e["won"] + 0.5 * e["draw"]
                            t[1] += 1
                    if ls_:
                        row[key] = ls_
                        if key == "list_all":
                            list_window.append(ls_)
                # real players' decks by kind: {kind: [score, battles]} (measured only; the viewer puts the kinds together
                # into types, tools/deck_types.py. Rows up to run5's restart after 525 hold types: "human_kinds")
                from rl.deck_names import count_rules
                hr = count_rules(eps)
                if hr:
                    row["human_rules"] = hr
                # against past snapshots: each one's [score, battles] (snap_all; --snapshot-focus)
                sa = {}
                for e in eps:
                    if e.get("snap"):
                        t = sa.setdefault(e["snap"], [0.0, 0])
                        t[0] += e["won"] + 0.5 * e["draw"]
                        t[1] += 1
                if sa:
                    row["snap_all"] = sa
                    snap_window.append(sa)
                if frozen_now():                    # against a frozen AI: the bot battles too (--bot-guard)
                    vb = {}
                    for e in eps:
                        if e.get("deck") and e.get("opp_deck") and e["opp"] == "heuristic":
                            p = vb.setdefault(f"{e['deck']} vs {e['opp_deck']}", [0.0, 0])
                            p[0] += e["won"] + 0.5 * e["draw"]
                            p[1] += 1
                    if vb:
                        row["pair_bot"] = vb
                        bot_window.append(vb)
                    score, _ = vs_bot_now()
                    if score is not None:
                        row["vs_bot"] = round(score, 4)
                # the same against itself (both sides the AI now: the matchups as it plays both
                # decks; measured only)
                own = {}
                for e in eps:
                    if e.get("deck") and e.get("opp_deck") and e["opp"] == "self":
                        p = own.setdefault(f"{e['deck']} vs {e['opp_deck']}", [0.0, 0])
                        p[0] += e["won"] + 0.5 * e["draw"]
                        p[1] += 1
                if own:
                    row["pair_self"] = own
                    add_self(own)                   # (the matchup marks follow: --matchup-source self)
                tg_now = targets_now()
                # (each pairing's mark now: the viewer draws them)
                row.update(table("pair_marks", it, {f"{x} vs {y}": round(m, 4) for (x, y), m in tg_now[0].items()}
                                                   if tg_now else None))
                # per deck, summed over its battles (the viewer divides): battles, seconds, cards
                # played, save-ups, big cards played, big-card damage, draws, refused plays
                bat = {}
                for e in eps:
                    if e.get("deck"):
                        b = bat.setdefault(e["deck"], {"n": 0, "ep_s": 0.0, "plays": 0, "saves": 0, "waits": 0, "big_plays": 0,
                                                       "big_dmg": 0.0, "draws": 0, "refused": 0})
                        b["n"] += 1
                        b["ep_s"] = round(b["ep_s"] + e["ticks"] * 0.05, 1)
                        b["plays"] += e["plays"]
                        b["saves"] += e.get("saves", 0)
                        b["waits"] += e.get("waits", 0)
                        b["big_plays"] += e.get("big_plays", 0)
                        b["big_dmg"] = round(b["big_dmg"] + e.get("big", 0.0), 5)
                        b["draws"] += int(e["draw"])
                        b["refused"] += e["refused"]
                        cs = b.setdefault("cards", {})
                        for c, k in (e.get("cards") or {}).items():
                            cs[c] = cs.get(c, 0) + k
                        # (and in how many of its battles the deck held each card: from 2026-12-25)
                        hd = b.setdefault("held", {})
                        for c in e.get("cards") or {}:
                            hd[c] = hd.get(c, 0) + 1
                        # its champion's ability: {champion: [battles with it in the list, presses,
                        # moves it could press at]} (the viewer's Champions section; user 2026-12-12)
                        if e.get("champ"):
                            # (and, 4th, its save-ups for the ability's elixir: from 2026-12-20)
                            ch = b.setdefault("champ", {}).setdefault(e["champ"], [0, 0, 0, 0])
                            ch[0] += 1
                            # (its own button's: until 2026-12-25 a hero's presses in the same deck counted too)
                            ch[1] += (e.get("abil") or {}).get(e["champ"], e.get("presses", 0))
                            ch[2] += e.get("offered", 0)
                            ch[3] += e.get("ab_saves", 0)
                        # every champion and hero: {champion or "hero:card": [battles with it in the deck, presses]}, and
                        # [battles with any, presses] (from 2026-12-25)
                        if e.get("abil"):
                            ab = b.setdefault("abil", {})
                            for c, k in e["abil"].items():
                                x = ab.setdefault(c, [0, 0])
                                x[0] += 1
                                x[1] += k
                            x = b.setdefault("abil_any", [0, 0])
                            x[0] += 1
                            x[1] += sum(e["abil"].values())
                        sp = b.setdefault("spells", {})
                        for c, counts in (e.get("spells") or {}).items():
                            to = sp.setdefault(c, {})
                            for k, v in counts.items():
                                to[k] = to.get(k, 0) + v
                        ex = e.get("enemy_xbows")
                        if ex and ex[0]:
                            b["enemy_xbows"] = [x + y for x, y in zip(b.get("enemy_xbows", [0, 0.0, 0]), ex)]
                        for nm, xs in (e.get("siege") or {}).items():
                            sg = b.setdefault("siege", {})
                            sg[nm] = [round(x + y, 5) for x, y in zip(sg.get(nm, [0, 0, 0, 0.0, 0]), xs)]
                        add_end(b, e)
                        fi = e.get("finish")
                        if fi and fi[0]:
                            b["finish"] = [x + y for x, y in zip(b.get("finish", [0, 0, 0]), fi)]
                        bs = b.setdefault("big_saves", {})
                        for c, counts in (e.get("big_saves") or {}).items():
                            to = bs.setdefault(c, {})
                            for k, v in counts.items():
                                to[k] = to.get(k, 0) + v
                if bat:
                    row["deck_battles"] = bat
                    # X-Bows / Mortars played with one of its own standing, and of those placed in
                    # front of it (rl/env.py siege): [count, out of], all decks (the viewer adds up)
                    for nm, k in (("Xbow", "xbow"), ("Mortar", "mortar")):
                        sg = [b["siege"][nm] for b in bat.values() if nm in b.get("siege", {}) and len(b["siege"][nm]) > 4]
                        if sg:
                            row[f"{k}_with_own"] = [sum(s[1] for s in sg), sum(s[0] for s in sg)]
                            row[f"{k}_in_front"] = [sum(s[4] for s in sg), sum(s[1] for s in sg)]
                row["draws"] = sum(e["draw"] for e in eps)
                row["refused"] = sum(e["refused"] for e in eps)
            if crashed:
                row["crashed"] = crashed
            if (it + 1) % a.snapshot_every == 0:
                snap = run / f"snap_{it + 1:06d}.pt"
                if not a.smoke:                     # (first: the exam starts as soon as it sees the snapshot)
                    from rl.averaged import make as make_averaged
                    from rl.lineage import gaps_in
                    try:
                        gaps = gaps_in(log_lines(run / "log.jsonl"))
                        make_averaged(run, cpu_state(), it + 1, gaps, make_net, save_atomic)
                        if a.hold > 0 and a.hold_to == "recent":        # (its recent self moves along with it)
                            from rl.averaged import into_newest
                            into_newest(a._hold_net, run, gaps, it + 1)
                    except Exception as e:          # noqa: BLE001 (training goes on; this exam plays the plain snapshot)
                        problem(f"no averaged copy of snapshot {it + 1}: {type(e).__name__}: {e}")
                save_atomic(cpu_state(), snap)
                if not a.smoke and (run / "drift_states.npz").exists():
                    # (and again at each snapshot, not only at the start: a watcher that died since is
                    # started again; one whose code changed restarts itself - tools/drift_watch.py)
                    dw = start_drift_watch(run)
                    if dw != "already running":
                        print(f"drift watch: {dw}", flush=True)
                league = (league + [str(snap)])[-20:]
                if a.snapshot_keep_every:
                    _, s_opp, _, s_decks = stages[cur["stage"]]
                    ex = stage_exams(it + 1, s_opp, s_decks, every_line=True)    # (the best one's file stays, dropped or not)
                    keep = {Path(a.roll_back).name} if a.roll_back else set()
                    if ex:
                        keep.add(f"snap_{max(ex, key=lambda k: ex[k][0]):06d}.pt")
                    gone = prune_snapshots(run, a.snapshot_keep_every, max(a.snapshot_keep_last, len(league)), keep)
                    if gone:
                        print(f"deleted {len(gone)} older snapshots ({gone[0]} .. {gone[-1]})", flush=True)
            if a.eval_every and (it + 1) % a.eval_every == 0:
                from rl.agents import evaluate
                from rl.model import TorchAgent
                eval_net = make_net()
                eval_net.load_state_dict(cpu_state())
                res = evaluate(TorchAgent(eval_net, greedy=False), HeuristicAgent(seed=it), games=a.eval_games, seed=10_000 + it,
                               env=eval_env, stage=stage)
                row["eval_vs_heuristic"] = res["win_rate"]
            check_stage(it)
            save_atomic({"net": cpu_state(), "opt": opt.state_dict(), "opt_layout": opt_layout(opt, net),
                         "layer_born": layer_born, "still": still[0], "iteration": it, "value_until": value_until[0],
                         "hold_strength": a._hold_strength if a.hold > 0 else None,
                         "side": a._side.saved() if a._side is not None else None,
                         "stage": cur["stage"], "stage_name": stages[cur["stage"]][0], "stage_since": cur["since"],
                         "rolled_back": rolled_back, "moved_to": moved_to, "swapped_at": swapped_at[0]}, ckpt)
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            # moves the learning step can't explain by any recent weights (gap_probe): ~0 when the move
            # server answers right; 4-7% while it gave wrong odds (run3 15996-17675). 3 probes in a row
            # over 2%: a problem line (the viewer shows it), once until it is back under
            if (getattr(a, "_times", None) or {}).get("gap_off") and not gap_alarm_on[1]:
                gap_alarm_on[1] = True
                problem(f"the check that the moves played match the weights (gap probe) is off since update {it}: "
                        f"{a._times['gap_off']}")
            ux = (getattr(a, "_times", None) or {}).get("gap_unexpl")
            if ux is not None:
                gap_alarm.append(ux)
                if len(gap_alarm) >= 3 and min(list(gap_alarm)[-3:]) > 0.02:
                    if not gap_alarm_on[0]:
                        gap_alarm_on[0] = True
                        problem(f"{min(list(gap_alarm)[-3:]):.1%}+ of the moves played match no recent weights "
                                f"(3 probes in a row, update {it}): the move server and the learning step disagree")
                elif ux < 0.01:
                    gap_alarm_on[0] = False
            if stop_now[0]:
                nxt_name = stages[cur["stage"]][0]
                note(f"training stopped: stage {stop_now[0]} passed; resuming "
                     + (f"begins stage {nxt_name}" if nxt_name != stop_now[0] else f"trains stage {nxt_name} on (the last stage)"),
                     at_update=it, stopped_after_pass=stop_now[0])     # (the viewer's banner reads it)
                break
    except KeyboardInterrupt:
        print("stopped by the user; resume with the same command", flush=True)
    finally:
        exam_stop.set()                         # its battles are called off (scored again next time)
        if exam_thread is not None:
            exam_thread.join(15)
        teach_stop.set()
        for _ in teachers:
            teach_q.put(None)
        for t in teachers:
            t["proc"].join(5)
            if t["proc"].is_alive():
                t["proc"].kill()
        server.stop()
        if rf_server is not None:
            rf_server.stop()
        pool.close()                            # the workers' backend processes end with them
        if others is not None:
            others.stop()
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit) as e:
        # (the error also into watch/logs/last_crash.txt: a start that dies in a terminal tab full of the
        # trainer's own output lost its traceback on 2026-12-12, and restart_at_snapshot.py points here;
        # a stop with a reason - SystemExit("stopped at ...: a non-number") - too, since 2026-12-13)
        if isinstance(e, SystemExit) and e.code in (None, 0):
            raise
        import traceback
        try:
            (ROOT / "watch" / "logs").mkdir(parents=True, exist_ok=True)
            with open(ROOT / "watch" / "logs" / "last_crash.txt", "w", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %I:%M:%S %p')}  {' '.join(sys.argv)}\n\n{traceback.format_exc()}")
        except OSError:
            pass
        raise
