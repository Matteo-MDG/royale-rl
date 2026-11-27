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
  counts), `units` (64 x 10 per-unit features), `unit_ids` (a hashed id per unit name), `hand`
  (4 hand cards + the next one), `scalars` (26: elixir, clock, crowns, tower HP, hand costs and
  readiness, unit counts). The opponent's hand and elixir are not observed.
* **Actions (2306, discrete):** `0` wait, `1` ability (not used yet, always masked), or
  `2 + slot*576 + row*18 + col` to play a hand slot on a tile. `action_masks()` marks the legal
  ones: affordable, not already on its way, on the own half (or a pocket once an enemy princess
  tower is down) for troops and buildings, anywhere for spells. The backend still has the last
  word on a play.
* **Rewards** (`RewardConfig`): win / loss / draw at the end, plus tower damage (enemy tower HP
  fraction removed minus own lost), optional crown and full-elixir terms.

## Training

`python -I examples/train_selfplay.py --smoke` checks the whole loop; a real run uses more
workers and iterations (`--help`). Each environment keeps one backend process.
