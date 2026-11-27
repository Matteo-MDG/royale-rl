"""A fixed exam for a policy: the same battles every time, so scores are comparable.

Game g uses seed BASE_SEED + g for the battle and the deck draw, and the examined player
takes the bottom side on even games and the top side on odd ones. With 200 games a 50% score
has a 95% interval of about +-7 points (the old 20-game check: +-22).

Players are given as specs: "heuristic", "random", or the path of a saved policy (.pt).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
from collections import defaultdict

BASE_SEED = 1_000_003
_X = {}


def load_agent(spec: str, cards, seed: int):
    from .agents import HeuristicAgent, RandomAgent
    if spec == "heuristic":
        return HeuristicAgent(seed=seed)
    if spec == "random":
        return RandomAgent(seed=seed)
    import torch
    from .env import Vocab
    from .model import ClashNet, TorchAgent
    vocab = Vocab(cards)
    net = ClashNet(len(vocab.units), len(vocab.cards))
    st = torch.load(spec, map_location="cpu", weights_only=False)
    net.load_state_dict(st["net"] if isinstance(st, dict) and "net" in st else st)
    net.eval()
    return TorchAgent(net, greedy=False)


def _init(player, opponent, decks):
    import torch
    torch.set_num_threads(1)
    from .cards import CardTable
    from .decks import DeckStage
    from .env import TwoPlayerEnv
    cards = CardTable()
    _X.update(cards=cards, env=TwoPlayerEnv(cards), stage=DeckStage.parse(decks, cards),
              player=player, opponent=opponent, agents={})


def _agent(spec, seed, role):
    # one agent per side, even when both sides are the same kind (rule-based agents keep state)
    a = _X["agents"].get((spec, role))
    if a is None:
        a = _X["agents"][(spec, role)] = load_agent(spec, _X["cards"], seed)
    if hasattr(a, "seed"):
        a.seed(seed)
    return a


def _game(g: int) -> dict:
    from .agents import play_match
    seed = BASE_SEED + g
    me = _agent(_X["player"], seed, "player")
    op = _agent(_X["opponent"], seed + 7, "opponent")
    decks = _X["stage"].sample(random.Random(seed))
    side = g % 2
    env = _X["env"]
    for attempt in range(3):                    # a battle whose backend died is played again
        w, _ = play_match(*((me, op) if side == 0 else (op, me)), env=env, decks=decks, seed=seed)
        if not env.battle.crashed:
            break
    else:
        raise RuntimeError(f"exam game {g}: the battle backend died 3 times")
    labels = [d.label or d.source for d in env.decks]
    return {"game": g, "side": side, "won": w == side, "lost": w == 1 - side, "draw": w is None,
            "deck": labels[side], "opp_deck": labels[1 - side], "crowns": env.battle.crowns() if env.battle else None}


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def exam(player: str, opponent: str = "heuristic", decks: str = "mirror:Hog 2.6 Cycle", games: int = 200,
         workers: int = 4) -> dict:
    """Score `player` against `opponent` over the fixed games. Draws count half."""
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(player, opponent, decks)) as pool:
        rows = pool.map(_game, range(games), chunksize=1)
    wins = sum(r["won"] for r in rows)
    losses = sum(r["lost"] for r in rows)
    draws = games - wins - losses
    score = (wins + 0.5 * draws) / games
    lo, hi = wilson(wins + 0.5 * draws, games)
    by_deck = defaultdict(lambda: [0.0, 0])
    for r in rows:
        k = f"{r['deck']} vs {r['opp_deck']}"
        by_deck[k][0] += r["won"] + 0.5 * r["draw"]
        by_deck[k][1] += 1
    return {"player": player, "opponent": opponent, "decks": decks, "games": games, "wins": wins, "losses": losses,
            "draws": draws, "score": round(score, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "by_matchup": {k: round(v[0] / v[1], 3) for k, v in sorted(by_deck.items())}}
