# rl: training against the battle backend

| File | What |
|---|---|
| [engine.py](engine.py) | `EngineBattle`: one battle in the external backend program (see its docstring for the protocol and how to configure it). Tracks plays still on their way (their slot and elixir count as spent). |
| [env.py](env.py) | `ClashEnv` (Gymnasium, single agent vs an opponent callable) and `TwoPlayerEnv` (both sides act). Observations, action masks and rewards are computed here in Python from the backend's state. |
| [agents.py](agents.py) | `RandomAgent` and the rule-based `HeuristicAgent`, `play_match`, `evaluate` (win rate, alternating sides). |
| [decks.py](decks.py), [cards.py](cards.py), [cards.json](cards.json) | the playable cards, deck validation, and the deck pool (archetypes, decks fetched by `tools/fetch_decks.py`, random decks). |
| [model.py](model.py) | `ClashNet` policy/value network (factorised policy: action type, then a tile map per hand card) and `TorchAgent`. |
| [exam.py](exam.py) | the fixed exam: the same 200 battles every time, scored with a 95% interval (`tools/exam.py`). |
| [replay.py](replay.py) | battle frames for the viewer, and saving a training run's battles (`--watch`). |
| [placement.json](placement.json) | where cards can go, measured on the backend by `tools/probe_placement.py`. |

## Observations and actions

* **Observation (dict), from the acting player's side** (the board is mirrored for team 1):
  `grid` (10 x 32 x 18 tiles: own/enemy HP of ground, air, building and tower units, plus unit
  counts), `units` (64 x 25 per-unit features: position, HP, kind, state, attack clock and load,
  target offset, movement, and flags for spells in flight, spell areas and units underground),
  `unit_ids` (a hashed id per unit name), `hand` (4 hand cards + the
  next one), `cycle` (3: its own cycle after the next card, from the cards it played last; unknown
  until it has played that many), `opp` (8: the opponent cards seen so far, see below), `scalars` (32: elixir, clock,
  crowns, tower HP, hand costs and readiness, unit counts, the opponent's counted elixir, and
  per hand slot the ticks until a play it scheduled goes out).
* **Hidden as in the game:** an enemy travelling underground (Miner, Goblin Drill) shows where it
  is (its trail) and how it moves, not its target or HP. Its path is not a straight line: the
  engine routes it by the bridge on its side first (measured: up to ~4 tiles off the straight
  line), so many targets share the first half of the trail. Spells in flight from the king
  tower (Arrows, Fireball, Goblin Barrel, Rocket, Snowball) fly in a straight line at a constant
  speed and show their position, movement and landing spot, as their effect does in the game.
  A mirrored Miner or Goblin Drill shows where it will come up, as its effect does in the game.
  Spell areas (Poison, Freeze, Tornado, Graveyard, ...) show where they are. The player is woken
  when one of these is played and again when it hits or surfaces.
* **What it knows about the opponent** is what a player who counts would know, worked out from
  the cards the opponent plays (`OpponentView`), never read from their side of the battle:
  their last four plays in order (those are at the back of their cycle; the oldest of them is
  the next one back into their hand), the other cards seen so far (in their hand), and an elixir
  count (both start equal, both gain at the rate the player sees for itself, each play costs
  what the card costs; an Elixir Collector of theirs gives them +1 318 ticks after it lands, every
  300 after that and once more when it's gone; each piece of the player's own Elixir Golem that
  dies gives them 1 or 0.5, see `ELIXIR_ON_DEATH`). Cards they haven't played yet, including the
  starting hand, are unknown.
* **Actions (11,528, discrete):**

  | Action | What |
  |---|---|
  | `0..6` | wait 1, 2, 3, 5, 10, 20 or 40 ticks (`WAITS`), then decide again; something happening ends it sooner |
  | `7` | ability (not used yet, always masked) |
  | `8 + (slot*576 + row*18 + col)*5 + d` | play a hand slot on a tile, now or in 1, 2, 3 or 5 ticks (`DELAYS[d]`); decides again on the next tick |

  `wait_action(ticks)` and `play_action(slot, col, row, delay)` build the indices (`WAIT` is the
  usual 10-tick wait, what the rule-based bots use), and `tile_mask(mask, slot)` reads the tiles
  a slot may go on. Every tick can still be reached: a later decision by waiting again, a play
  at 4 or 6+ ticks by a short wait and a delayed play together.

  A play scheduled for later takes its hand slot and its elixir at once and goes out on its
  tick, so a play can be timed to the tick without the player having to act on that tick. If it can't be paid for then (the player spent the elixir meanwhile) it
  goes out on the first tick it can, for up to 40 ticks; if its tile is no longer allowed it is
  dropped (`env.dropped`). The player sees, per hand slot, how long until its scheduled play
  goes out.

  Every wait ends early when something happens the player may want to answer: a card played by
  either side, a new enemy unit, an enemy crossing onto its half, damage to one of its towers,
  one of its units dying, a card in its hand becoming affordable, full elixir, or the first tick
  plays are taken (tick 90; earlier plays are dropped, so the mask doesn't offer them).
  `wake_on_events=False` turns that off. Each player has its own next decision tick; a step runs
  to the earliest one and `info["acting"]` says who decides.
  `action_masks()` marks the legal ones, as the backend checks them (measured, and tested:
  masked plays are never refused):
  * **Where** (`placement.json`): troops on the own half except under the king tower and the two
    river-bank corners, the back row behind the king, and the bridge ends; with an enemy princess
    tower down, that side's pocket (the bridge, then five rows past the river). Buildings: the
    own-half tiles without the back row and bridges. Spells anywhere. Miner and Goblin Drill
    anywhere the backend doesn't refuse. Tesla and Goblin Drill land on a tile corner (played at
    a tile's centre they end up on a different corner for the two sides), so they are played at
    the tile's lower-left corner in the player's view, the same for both sides, and need all four
    tiles there. Plays snap to tile centres (anything from 11.5 to 12.49 lands at 11.5), so the
    back row has exactly the 7 spots behind the king. Tiles where the backend would only move the card
    elsewhere (a troop asked for on the enemy side lands on the own front row) are left out.
    The top player's map is its own: the king's tiles are one row further up in its view.
  * **Elixir**: a play's cost counts as spent from the moment it is sent (the bar drops ~21 ticks
    later, when it lands) and is held back once more for 62 ticks after it was sent, as the
    backend does; a refused play (`EngineBattle.refused`) frees its card at once.
  * **Mirror** plays as its player's last card (one more elixir): that card's tiles, corner
    placement and travel; it isn't offered before a card has been played.
  * **When**: not before tick 90, and not once the backend stops taking plays: a king tower
    down, after tick 3600 with unequal crowns, or after tick 6000 (the end of overtime; the
    tiebreak follows).
* **Rewards** (`RewardConfig`): +1 win / −1 loss / −0.5 draw (for both sides) at the end. Equal
  crowns are decided by the lowest tower's HP, so a draw is a stalemate where both lowest towers
  are level, usually untouched; the penalty pushes both players away from it. That is all by
  default: losing tower HP to win is fine. Optional shaping terms (off): tower damage (enemy tower
  HP fraction removed minus own lost), crowns, time spent at full elixir.

## Training

`python -I examples/train_selfplay.py --smoke` checks the whole loop; a real run uses more
workers and iterations (`--help`). Each environment keeps one backend process.

* **Discount:** `--gamma` and `--lam` are per second of battle time (decisions are unevenly
  spaced: a wait of 2 s is discounted like eight 0.25 s steps). `--gamma` 0.996 halves every
  ~3 minutes, so the result at the end reaches back over the whole battle.
* **Batch and step:** 14 workers x 2 battles, `--steps 1024` rounds each: ~9,000 decisions and a
  dozen or two finished battles per update, about 9 s. `--lr 1e-4`; an update stops early once
  the policy is `--target-kl` (0.03) away from the one that played the batch.
* **The log** (`runs/<name>/log.jsonl`, one line per update) has, besides the losses:
  `win_vs_heuristic` / `win_vs_self` / `win_vs_snapshot` from the league's battles, `ep_s`
  (battle length), `plays` (cards the learner played per battle), `refused` (plays the backend
  refused: should stay 0, anything else means the action mask is off), `dropped` (scheduled
  plays that could not go out), `crashed` (battles whose
  backend died: dropped, not counted) and `problem` lines when a worker was replaced.
* **Stopping and failures:** Ctrl+C (or a kill, or a power cut) loses at most one update:
  `trainer.pt` is written whole after every update and the same command resumes. A backend that
  dies ends that battle without a result and is replaced; a worker that dies, fails or stays
  silent for `--stall-timeout` seconds is replaced and plays its part again.
* **Curriculum:** `--decks` picks the stage: `mirror:Hog 2.6 Cycle` (default), then
  `archetypes:A|B|C|D`, `archetypes`, `pool`. `--opponents` sets the league mix (default
  `heuristic:0.5,self:0.3,snapshot:0.2`), `--tower-damage` an optional shaping weight (default 0: wins only).
* **Exam:** `python -I tools/exam.py runs/<name>/latest.pt` (200 fixed games vs the heuristic),
  or `--watch runs/<name>` to score snapshots as they appear, newest first (appends to
  `runs/<name>/exam.jsonl`). A snapshot is saved every `--snapshot-every` (50) updates.
* **Speed:** with the backend's `wake` command a wait is one round trip instead of one per tick
  (`fast_wake`, on by default; decisions identical to the tick-by-tick path).

## Watching battles

`python -I tools/viewer.py` plays battles on the backend and shows them at
http://localhost:8765: board, units with HP and targets, projectiles and spell areas, elixir,
hands and the cards played, under the names players know. Battles are recorded tick by tick as
fast as the backend goes and played back smoothly at the speed you pick (0.25x to 32x), with a
timeline, pause / step, and a list of the last 30 battles. `--p0` / `--p1` take `heuristic`,
`random` or a saved policy (`runs/<name>/latest.pt`, reloaded every battle); `--deck0` /
`--deck1` pick archetypes.

`python -I tools/viewer.py --run runs/<name>` shows the battles a training run is playing (one
worker saves its battles to `runs/<name>/live/` unless `--no-watch`), by default at "training
pace": as fast as training played them.
