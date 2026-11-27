# royale-rl (engine-training branch)

Reinforcement-learning code for Clash Royale battles, trained against an external battle backend.

This branch contains only the training side: environments, baseline agents, decks and a self-play
PPO trainer. The battle itself runs in a separate program that you configure locally; nothing
about that program is part of this repository.

## Layout

| Path | What |
|---|---|
| `rl/engine.py` | client for the battle backend (a line protocol over stdin/stdout) |
| `rl/env.py` | Gymnasium environments: `ClashEnv` (one learner vs an opponent) and `TwoPlayerEnv` (self-play) |
| `rl/agents.py` | baseline agents (`RandomAgent`, `HeuristicAgent`), `play_match`, `evaluate` |
| `rl/decks.py`, `rl/cards.py`, `rl/cards.json` | card list, deck validation and the deck pool (archetypes, fetched decks, random) |
| `rl/model.py` | the policy/value network (PyTorch) |
| `examples/train_selfplay.py` | multi-process self-play PPO with a league of opponents |
| `tools/fetch_decks.py` | collect real decks from the official API into `data/decks/` |
| `tests/` | unit tests; the backend tests skip when no backend is configured |

## Setup

1. `pip install gymnasium numpy torch`
2. Point the code at your battle backend, either with an environment variable
   `ROYALE_BATTLE_CMD="..."` or a file `rl/backend_local.json` (ignored by git):
   ```json
   {"cmd": ["path/to/backend", "arg"]}
   ```
   The protocol it has to speak is described at the top of `rl/engine.py`.
3. `python -m pytest -q tests`
4. `python -I examples/train_selfplay.py --smoke`, then a real run with more workers and iterations.
