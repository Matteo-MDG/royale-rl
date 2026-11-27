# rl: training against the battle backend

| File | What |
|---|---|
| [engine.py](engine.py) | `EngineBattle`: one battle in the external backend program (see its docstring for the protocol and how to configure it). Tracks plays still on their way (their slot and elixir count as spent). |
| [env.py](env.py) | `ClashEnv` (Gymnasium, single agent vs an opponent callable) and `TwoPlayerEnv` (both sides act). Observations, action masks and rewards are computed here in Python from the backend's state. |
| [agents.py](agents.py) | `RandomAgent` and the rule-based `HeuristicAgent`, `play_match`, `evaluate` (win rate, alternating sides). |
| [decks.py](decks.py), [cards.py](cards.py), [cards.json](cards.json) | the playable cards, deck validation, and the deck pool (archetypes, decks fetched by `tools/fetch_decks.py`, random decks). |
| [model.py](model.py) | `ClashNet` policy/value network and `TorchAgent`. |

## Observations and actions

* **Observation (dict), from the acting player's side** (the board is mirrored for team 1):
  `grid` (10 x 32 x 18 tiles: own/enemy HP of ground, air, building and tower units, plus unit
  counts), `units` (64 x 22 per-unit features: position, HP, kind, state, attack clock and load,
  target offset, movement), `unit_ids` (a hashed id per unit name), `hand` (4 hand cards + the
  next one), `opp` (8: the opponent cards seen so far, see below), `scalars` (28: elixir, clock,
  crowns, tower HP, hand costs and readiness, unit counts, the opponent's counted elixir, wait
  time left).
* **What it knows about the opponent** is what a player who counts would know, worked out from
  the cards the opponent plays (`OpponentView`), never read from their side of the battle:
  their last four plays in order (those are at the back of their cycle; the oldest of them is
  the next one back into their hand), the other cards seen so far (in their hand), and an elixir
  count (both start equal, both gain at the rate the player sees for itself, each play costs
  what the card costs; an Elixir Collector of theirs gives them +1 318 ticks after it lands, every
  300 after that and once more when it's gone; each piece of the player's own Elixir Golem that
  dies gives them 1 or 0.5, see `ELIXIR_ON_DEATH`). Cards they haven't played yet, including the
  starting hand, are unknown.
* **Actions (2323, discrete):**

  | Action | What |
  |---|---|
  | `0` | wait until something happens (at most `heartbeat` ticks, default 10 = 0.5 s) |
  | `1` | ability (not used yet, always masked) |
  | `2 + slot*576 + row*18 + col` | play a hand slot on a tile; decides again on the next tick |
  | `WAIT_BASE + i` | wait exactly `WAITS[i]` ticks (1 to 10, 12, 15, 20, 25, 30 or 40), for timing a play |
  | `RESUME` | carry on with a timed wait that an event cut short (the rest is in the observation) |

  Every wait ends early when something happens the player may want to answer: a card played by
  either side, a new enemy unit, an enemy crossing onto its half, damage to one of its towers,
  one of its units dying, a card in its hand becoming affordable, full elixir, or the first tick
  plays are taken (tick 90; earlier plays are dropped, so the mask doesn't offer them).
  `wake_on_events=False` turns that off. Each player has its own next decision tick; a step runs
  to the earliest one and `info["acting"]` says who decides.
  `action_masks()` marks the legal ones: affordable, not already on its way, on the own half
  (or a pocket once an enemy princess tower is down) for troops and buildings, anywhere for
  spells. The backend still has the last word on a play.
* **Rewards** (`RewardConfig`): win / loss / draw at the end, plus tower damage (enemy tower HP
  fraction removed minus own lost), optional crown and full-elixir terms.

## Training

`python -I examples/train_selfplay.py --smoke` checks the whole loop; a real run uses more
workers and iterations (`--help`). Each environment keeps one backend process.
