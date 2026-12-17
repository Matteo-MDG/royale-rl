# royale-rl

Reinforcement learning for Clash Royale battles, trained directly on the game's own battle
engine.

The engine runs locally through a small private harness that is not part of this repository:
the code here talks to it over a plain line protocol (described at the top of `rl/engine.py`)
and never relies on how the engine works inside. Because every battle is the real one, the
rules the AI plays by are the game's: where cards can go, when elixir is spent, how spells
fly and troops dig.

## How training works

* **Self-play with a league.** Worker processes each play a couple of battles side by side.
  The learner plays against itself, earlier saved versions of itself, a rule-based heuristic
  bot and a random bot (`--opponents`, default 50% heuristic, 30% self, 20% saved versions).
* **Learning.** PPO with a masked policy. Only the result is rewarded: +1 win, -1 loss, -0.5
  draw (equal crowns are decided by the lowest tower's HP, so a draw is a stalemate); losing
  tower HP on the way to a win costs nothing. The discount runs on battle time, not on the
  number of decisions.
* **Curriculum.** One deck first (`--decks "mirror:Hog 2.6 Cycle"`) until it beats the
  heuristic, then a few archetypes, all 20, and finally real decks (`--decks pool`).
* **Checking progress.** Saved versions join the league; `tools/exam.py` scores any of them on
  the same 200 battles every time, with a 95% interval.

## What the AI sees and does

* **Sees:** the board from its own side (units with position, HP, state, target and movement;
  its towers and the enemy's), its hand, next card and elixir, and what a player who counts
  would know about the opponent: the cards they have played and an elixir estimate, never
  their hand. A spell flying from the king tower shows where it is and where it will land (as
  its effect does in the game). A Miner or Goblin Drill underground shows only its trail: not its
  target or HP (the engine routes it by a bridge, so many targets share the same path). It is
  told when these are played and again when they hit or surface.
* **Decides:** to wait 1, 2, 3, 5, 10, 20 or 40 ticks (cut short when something happens: a
  card played, an enemy crossing, tower damage, a card becoming affordable...), or to play one
  of its 4 cards on a tile now (a play on a later tick is a wait and then a play). Only plays the game allows are offered, by the game's own
  checks run in the battle backend: a tile is offered when the game's drop check (the one the
  client uses to place a card's ghost) leaves the drop where it was aimed, which covers every
  card's rules (own half up to the front row, towers, buildings already down, a building's whole
  footprint, the pocket once a princess tower falls, the Log on its own half, Miner anywhere), and
  a card only when the game's own elixir check says it can be paid for.

## Layout

| Path | What |
|---|---|
| `rl/engine.py` | client for the battle engine (line protocol over stdin/stdout); one process plays many battles |
| `rl/env.py` | Gymnasium environments: `ClashEnv` (one learner vs an opponent) and `TwoPlayerEnv` (self-play); observations, action masks, rewards |
| `rl/placement.json` | where cards can go, measured on the engine (`tools/probe_placement.py`) |
| `rl/agents.py` | baseline agents (`RandomAgent`, `HeuristicAgent`), `play_match`, `evaluate` |
| `rl/decks.py`, `rl/cards.py`, `rl/cards.json` | card list, deck validation, deck pool and curriculum stages |
| `rl/model.py` | the policy/value network (PyTorch): picks an action type, then a tile per card |
| `rl/exam.py`, `tools/exam.py` | the fixed 200-battle exam |
| `rl/replay.py`, `tools/viewer.py` | the battle viewer |
| `examples/train_selfplay.py` | multi-process self-play PPO with a league of opponents |
| `tools/fetch_decks.py` | collect real decks from the official API into `data/decks/` |
| `tests/` | unit tests; the engine tests skip when no engine is configured |

More detail on observations, actions and rewards is in [rl/README.md](rl/README.md).

## Setup

1. `pip install gymnasium numpy torch`
2. Point the code at the engine harness, with an environment variable
   `ROYALE_BATTLE_CMD="..."` or a file `rl/backend_local.json` (ignored by git):
   ```json
   {"cmd": ["path/to/harness", "arg"]}
   ```
3. `python -m pytest -q tests`
4. `python -I examples/train_selfplay.py --smoke`, then a real run, for example
   `python -I examples/train_selfplay.py --name run1 --iterations 2000`.

Each battle is one engine process (~150 MB). The trainer defaults to 14 workers x 2 battles and
refuses more than `--max-engines` (36) so they fit in memory.

## Watching

* `python -I tools/viewer.py --run runs/run1` shows the battles a training run is playing at
  http://localhost:8765: the board, units, projectiles and spell areas, elixir, hands and the
  cards played, with a timeline and a list of recent battles. A match recorded with
  `tools/search_test.py --record` is shown the same way (`--run <out>/viewer/<arm>`).
