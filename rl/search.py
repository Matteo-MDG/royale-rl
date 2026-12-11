"""Tile search (OFF by default; user 2026-12-05): before a play the network chose, try its top
tiles for that card in copies of the battle and play the tile that did best.

For each of the network's K most likely tiles for the chosen card, `copies` copies of the battle
are split off where it stands (EngineBattle.fork: a fork of the engine itself) and the card is
played there. In every copy both sides then keep playing for `horizon` ticks, their moves sampled
from the same network (the opponent's real policy is unknown to the searcher), and the copy is
scored by the network's own win prediction (value head) for the searching side where it ends - a
copy that reaches the battle's end scores its result (win +1, loss -1, draw -0.5, as the
reward). A tile's score is the mean of its copies; the best one is played.

The copies know only what the searching side could know (the user's design, 2026-12-05):
  * the opponent's cards sent but not landed yet are dropped in every copy (the card stays in
    its hand, its elixir unspent): the searching side can't know them;
  * the opponent's cards it hasn't played yet are guesses, new in every copy (guess_cards): cards
    of a training deck that holds every card it has played ("decks"; the user: "all" cards once
    deck variants come), and where they sit in its cycle is shuffled. What it has played stays,
    and so does the order the searching side can work out: the last 4 cards played are the
    queue, oldest first (a played card goes to the back), the other 4 the hand;
  * every copy rolls its own dice (the battle's random numbers start from a fresh seed), so a
    tile can't win on the one future that really comes;
  * the copies are paired (user 2026-12-10; "u1" goes back to unpaired): copy j of every candidate
    starts from the same dice and the same guess of the opponent's cards, and draws its moves
    from the same shared draws (rl.model.draw_table: one row per copy, player and tick), so the
    candidates are compared on the same futures and luck common to them cancels in their
    difference. Where two copies' battles still look alike their players pick the same moves;
    the futures part only where the candidates made them differ. Each pair of candidates'
    standard error of the difference comes from those paired differences (dse).

Only plays are searched, never a wait (HastyCR: searching at waits made it play too much, 93% ->
62%), and only a share of them (each copy needs the network's moves for both sides, and network
moves pace training already). Settings are first guesses, unverified: K 8 (HastyCR's), 4 copies a
tile, a 9 s horizon (HastyCR: 4 s scored 89.2%, 8 s 94.6%), a quarter of the plays.

As a teacher (distillation, a later decision for the user): with keep_rows, each search keeps the
situation and the tile chosen (rows), for training the network to place there by itself. Nothing
trains on them unless the user asks.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

from .env import ABILITY, CELLS, DRAW_ROWS, N_SLOTS, PLAY_BASE, SAVE_BASE

# the kinds of move a move-choice search compares (ChoiceSearch): (name, first action, end)
MOVE_GROUPS = (("wait", 0, ABILITY), ("ability", ABILITY, ABILITY + 1), ("save", SAVE_BASE, PLAY_BASE)) + tuple(
    (f"card{s}", PLAY_BASE + s * CELLS, PLAY_BASE + (s + 1) * CELLS) for s in range(N_SLOTS))


def move_group(action: int) -> int:
    """The index in MOVE_GROUPS of the kind of move `action` is."""
    for g, (_, lo, hi) in enumerate(MOVE_GROUPS):
        if lo <= action < hi:
            return g
    raise ValueError(f"no move group for action {action}")


def legal_groups(mask) -> list[int]:
    """The MOVE_GROUPS with a legal move in `mask`."""
    return [g for g, (_, lo, hi) in enumerate(MOVE_GROUPS) if bool(mask[lo:hi].any())]


def choice_worth_searching(mask) -> bool:
    """A decision a move-choice search is spent on: a card or the ability can be used now, besides
    waiting or saving up (2026-12-06 probe: 9 of 12 decisions had only wait vs save up - nothing
    affordable - and those told little apart)."""
    return bool(mask[ABILITY:ABILITY + 1].any() or mask[PLAY_BASE:].any()) and len(legal_groups(mask)) >= 2


@dataclass
class SearchConfig:
    k: int = 8                  # tiles tried: the network's K most likely for the card it chose
    copies: int = 4             # copies of the battle per tile (each with its own dice), averaged
    horizon: int = 180          # ticks each copy plays on (9 s)
    share: float = 0.25         # of the network's plays searched
    seed: int = 0
    # the opponent's unseen cards guessed from "decks" (training decks holding what it played) or
    # "all": any cards the training decks hold between them (guess_cards)
    guess: str = "decks"
    keep_rows: bool = False
    # random legal tiles of the card tried besides the top K (user 2026-12-06: the top K alone only
    # reorders tiles it already likes). Random, not chosen by a rule (no "spell the biggest group":
    # the user wants the AI to find out itself what works); scored like the rest.
    rand: int = 0
    # battle copies stepped at once (threads): each copy's engine answers while the others' are
    # worked out, instead of one round trip after another. 1: one at a time
    threads: int = 1
    # paired copies (see the top): copy j of every candidate shares its dice and card guess
    paired: bool = True

    @classmethod
    def parse(cls, text: str) -> "SearchConfig":
        """"k8,c4,h180,p0.25,gall,r2,u1" (any of them, in any order; "" = the defaults)."""
        cfg = cls()
        for item in filter(None, (text or "").split(",")):
            key, val = item[0], item[1:]
            if key == "k":
                cfg.k = int(val)
            elif key == "c":
                cfg.copies = int(val)
            elif key == "h":
                cfg.horizon = int(val)
            elif key == "p":
                cfg.share = float(val)
            elif key == "s":
                cfg.seed = int(val)
            elif key == "g" and val in ("decks", "all"):
                cfg.guess = val
            elif key == "r":
                cfg.rand = int(val)
            elif key == "t":
                cfg.threads = max(1, int(val))
            elif key == "u":
                cfg.paired = not int(val)
            else:
                raise ValueError(f"unknown search setting {item!r}: k<tiles>, c<copies>, h<ticks>, p<share>, s<seed>, "
                                 "gdecks / gall, r<random tiles>, t<threads>, u1 (unpaired copies)")
        return cfg


def guess_cards(deck: list[str], played: list[str], queue: list[int], rng: random.Random,
                decks: list[list[str]] = (), cards: list[str] = ()):
    """A player's cards as someone who saw only its plays could have them: -> (hand, queue, swaps)
    for EngineBattle.recard, or None when its record doesn't fit the cycle (left as it is).

    deck: its real cards in deck order; played: the cards it played, oldest first; queue: its
    real queue (deck indices, front first). Its last 4 plays are the back of the queue, oldest
    first (a played card goes to the back): known, kept. The other cards' places (the hand, and
    the front of the queue before it has played 4) are shuffled. Each card it hasn't played is
    swapped for a guess: the cards of one of `decks` holding every card it played (drawn), or of
    `cards` when none does (or no decks are given)."""
    if len(deck) != 8 or len(set(deck)) != 8 or len(queue) != 4 or any(c not in deck for c in played):
        return None
    pos = {c: i for i, c in enumerate(deck)}
    last = []
    for c in reversed(played):                      # (its last 4 plays: distinct, as the cycle makes them)
        if c not in last:
            last.insert(0, c)
            if len(last) == 4:
                break
    known = [pos[c] for c in last]
    if queue[4 - len(known):] != known:
        return None                                 # (a play its record missed: keep the real cards)
    rest = [i for i in range(8) if i not in known]
    rng.shuffle(rest)
    seen = set(played)
    unseen = [i for i in range(8) if deck[i] not in seen]
    fits = [d for d in decks if len(set(d)) == 8 and seen <= set(d)]
    pool = [c for c in (rng.choice(fits) if fits else cards) if c not in seen]
    if len(set(pool)) < len(unseen):
        return None
    guesses = rng.sample(sorted(set(pool)), len(unseen))
    swaps = {i: g for i, g in zip(unseen, guesses) if g != deck[i]}
    return rest[:4], rest[4:] + known, swaps


def move_draw(seed: int, team: int, tick: int) -> int:
    """The row of the shared move draws (rl.model.draw_table) a paired copy's player draws its move
    at `tick` from: the same for copy j of every candidate (seed: that copy's dice)."""
    return (hash((seed, team, tick)) & 0x7FFFFFFF) % DRAW_ROWS


def pair_se(a: dict, b: dict) -> float:
    """The standard error of the mean of a - b over the copies both have ({copy j: score}); inf
    with fewer than 2."""
    d = [a[j] - b[j] for j in a if j in b]
    if len(d) < 2:
        return float("inf")
    m = sum(d) / len(d)
    return (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5


def copy_env(env, battle):
    """A copy of a TwoPlayerEnv around `battle` (a fork of env.battle): its own state, the same
    card table and deck pool; no viewer recording."""
    memo = {id(env.cards): env.cards, id(env.pool): env.pool, id(env.battle): battle}
    new = copy.deepcopy(env, memo)
    new.max_run = new.on_run = None
    return new


class TileSearch:
    """Searches a player's plays (see the top). client / key: the policy server and network the
    player's moves come from (rl.infer.PolicyClient)."""

    def __init__(self, client, key: str, cfg: SearchConfig | None = None, decks=(), cards=()):
        """decks: the training decks (lists of card names) the opponent's unseen cards are guessed
        from; cards: every card, for cfg.guess "all" or when no deck fits (guess_cards)."""
        self.client, self.key = client, key
        self.cfg = cfg or SearchConfig()
        self.decks, self.cards = [list(d) for d in decks], list(cards)
        self.rng = random.Random(self.cfg.seed)
        self.rows: list[dict] = []
        # plays seen, searched, moved (the search played another tile), copies run, copies left
        # with the opponent's real cards (its record didn't fit the cycle), searches given up (no
        # copy could be made), seconds spent searching
        self.stats = {"plays": 0, "searched": 0, "moved": 0, "copies": 0, "real_cards": 0, "failed": 0,
                      "seconds": 0.0}

    def _guess(self, b, opp: int):
        """A guess of the opponent's cards in battle copy b as the searching side knows them
        (guess_cards), or None."""
        decks = self.decks if self.cfg.guess == "decks" else ()
        cards = self.cards
        if self.cfg.guess == "all" and self.decks:      # (the cards the stage's decks hold between them: no
            cards = sorted({c for d in self.decks for c in d})  # card the network never met in a battle)
        return guess_cards(list(b.decks[opp]), [c for _, c, _ in b.played[opp]], list(b.players[opp].queue),
                           self.rng, decks, cards)

    def _hide_cards(self, b, opp: int, g=False) -> bool:
        """In battle copy b, the opponent's cards as the searching side knows them: guess g (a
        paired copy's, shared), or a new guess (_guess)."""
        if g is False:
            g = self._guess(b, opp)
        if g is None:
            return False
        hand, queue, swaps = g
        b.recard(opp, list(hand), list(queue), dict(swaps))
        return True

    def seed(self, s: int):
        self.rng = random.Random(self.cfg.seed * 1_000_003 + s)

    def _ask(self, obs_list, mask_list, hows, draws=None) -> tuple[list[int], list[float]]:
        """The network's moves and values for many observations (hows: how each move is picked,
        rl.model.pick_moves). A request holds rl.infer.ROWS of them; they go out in every slot
        of the client at once (the server answers all of a round's requests in one pass), so a
        search's copies wait for the network about once per step instead of once per 4 copies.
        draws: each move's row of the shared move draws (paired copies), or None."""
        from .infer import ROWS
        slots = getattr(self.client, "slots", 0) + 1
        items = list(zip(obs_list, mask_list, hows, draws or [None] * len(obs_list)))
        reqs = [items[i:i + ROWS] for i in range(0, len(items), ROWS)]
        acts, vals = [], []
        for w in range(0, len(reqs), slots):
            wave = reqs[w:w + slots]
            for s, req in enumerate(wave):
                self.client.send([(self.key, [o], [m], h, [d]) for o, m, h, d in req], slot=s)
            for _ in wave:
                for a, _, v in self.client.recv():
                    acts.append(int(a[0]))
                    vals.append(float(v[0]))
        return acts, vals

    def choose(self, env, team: int, obs, mask, action: int) -> int:
        """The move to play: `action` (what the network picked), or for a searched play the
        best of its candidate tiles for the same card."""
        if action < PLAY_BASE:
            return action                           # never search a wait (or the ability, a save-up)
        self.stats["plays"] += 1
        if self.rng.random() >= self.cfg.share:
            return action
        t0 = time.perf_counter()
        slot = (action - PLAY_BASE) // CELLS
        # the candidates: the card's K most likely tiles (rank i: rl.model.pick_moves), and the
        # tile the network picked
        ranked, _ = self._ask([obs] * self.cfg.k, [mask] * self.cfg.k, [("rank", slot, i) for i in range(self.cfg.k)])
        cands = list(dict.fromkeys(ranked + [action]))
        cands = [a for a in cands if PLAY_BASE + slot * CELLS <= a < PLAY_BASE + (slot + 1) * CELLS and mask[a]]
        kinds = ["top"] * len(cands)                # (where each candidate came from, for the teacher's graphs)
        for a, kind in self._outside(env, team, mask, slot, cands):
            cands.append(a)
            kinds.append(kind)
        if len(cands) < 2:
            return action
        scores = self._score(env, team, cands)
        if scores is None:
            return action
        best = max(range(len(cands)), key=lambda i: (scores[i], cands[i] == action))
        choice = cands[best]
        self.stats["searched"] += 1
        self.stats["moved"] += choice != action
        self.stats["seconds"] += time.perf_counter() - t0
        if self.cfg.keep_rows:
            self.rows.append({"obs": obs, "mask": mask, "team": team, "tick": env.battle.tick, "picked": action,
                              "best": choice, "cands": cands, "kinds": kinds, "scores": scores,
                              "se": list(getattr(self, "last_se", [float("inf")] * len(cands))),
                              "dse": getattr(self, "last_dse", None)})
        return choice

    def _outside(self, env, team: int, mask, slot: int, cands: list[int]) -> list[tuple[int, str]]:
        """The tiles tried besides the network's top K (cfg.rand random legal tiles of the card;
        see SearchConfig): [(action, "random")], none already among `cands`."""
        if self.cfg.rand <= 0:
            return []
        lo = PLAY_BASE + slot * CELLS
        rest = [a for a in range(lo, lo + CELLS) if mask[a] and a not in set(cands)]
        return [(a, "random") for a in self.rng.sample(rest, min(self.cfg.rand, len(rest)))]

    def _score(self, env, team: int, cands: list[int]) -> list[float] | None:
        """Each candidate's mean value over its copies (see the top); None if no copy could be made."""
        cfg = self.cfg
        runs = []                                   # [candidate index, env copy, the next moves {team: action}, copy j]
        # paired (cfg.paired): copy j of every candidate gets dice seeds[j] and card guess guesses[j],
        # the guess made on the first candidate's copy j (all copies start alike)
        seeds = [self.rng.randrange(1, 2 ** 31) for _ in range(cfg.copies)] if cfg.paired else None
        guesses = {}
        try:
            for ci, a in enumerate(cands):
                for j in range(cfg.copies):
                    b = env.battle.fork(seed=seeds[j] if seeds else self.rng.randrange(1, 2 ** 31), hide=1 - team)
                    runs.append([ci, copy_env(env, b), {team: a}, j])
                    if seeds and j not in guesses:
                        guesses[j] = self._guess(b, 1 - team)
                    if not self._hide_cards(b, 1 - team, guesses[j] if seeds else False):
                        self.stats["real_cards"] += 1
        except RuntimeError:
            for r in runs:
                r[1].close()
            self.stats["failed"] += 1
            return None
        self.stats["copies"] += len(runs)
        end = env.battle.tick + cfg.horizon
        try:
            live = runs
            while live:
                # the moves of every copy's players deciding now (both sides), asked at once
                ask = [(r, t) for r in live for t in (0, 1) if t not in r[2] and r[1]._acting(t)]
                if ask:
                    draws = [move_draw(seeds[r[3]], t, r[1].battle.tick) for r, t in ask] if seeds else None
                    acts, _ = self._ask([r[1]._obs(t) for r, t in ask], [r[1]._mask(t) for r, t in ask], [False] * len(ask), draws)
                    for (r, t), a in zip(ask, acts):
                        r[2][t] = int(a)
                self._step_all(live)
                live = [r for r in live if not r[1].battle.over and r[1].battle.tick < end]
            # a copy's score: its result if the battle ended, else the network's value where it stopped
            # (a copy whose engine died counts for nothing)
            ok = [r for r in runs if not r[1].battle.crashed]
            going = [r for r in ok if not r[1].battle.over]
            vals = {}
            if going:
                _, v = self._ask([r[1]._obs(team) for r in going], [r[1]._mask(team) for r in going], [True] * len(going))
                vals = {id(r): float(x) for r, x in zip(going, v)}
            total, n = [0.0] * len(cands), [0] * len(cands)
            each = [[] for _ in cands]
            by = [{} for _ in cands]                # (copy j's score, per candidate: the pairs)
            rc = env.rcfg
            for r in ok:
                if id(r) in vals:
                    s = vals[id(r)]
                else:
                    w = r[1].battle.winner()
                    s = rc.draw if w in (None, -1) else rc.win if w == team else rc.loss
                total[r[0]] += s
                n[r[0]] += 1
                each[r[0]].append(s)
                by[r[0]][r[3]] = s
        finally:
            for r in runs:
                r[1].close()
        # (each candidate's standard error over its copies, for the teacher: rl/teach.py; inf with
        # fewer than 2 copies)
        self.last_se = [(sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5
                        if len(v) > 1 else float("inf") for v in each]
        # (each pair of candidates' standard error of the difference, from their paired copies' own
        # differences; None unpaired: the teacher then takes the two means as independent)
        self.last_dse = [[pair_se(by[i], by[k]) if i != k else 0.0 for k in range(len(cands))]
                         for i in range(len(cands))] if cfg.paired else None
        return [t / k if k else float("-inf") for t, k in zip(total, n)]

    def _step_all(self, live):
        """Every live copy one step on, with its players' moves (r[2]); no observations made (the
        next round asks for the deciding players' own). With cfg.threads > 1 the copies step at once:
        their engines' round trips overlap (the engine waits let go of Python's lock). Each copy is
        its own env, battle and engine connection, so the result is the same as one at a time."""
        def one(r):
            r[1].step([r[2].get(0, 0), r[2].get(1, 0)], observe=False)
            r[2] = {}
        if self.cfg.threads <= 1 or len(live) < 2:
            for r in live:
                one(r)
            return
        if getattr(self, "_pool", None) is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.cfg.threads, thread_name_prefix="search")
        for f in [self._pool.submit(one, r) for r in live]:
            f.result()

    def summary(self) -> dict:
        s = dict(self.stats)
        s["seconds"] = round(s["seconds"], 1)
        return s


class ChoiceSearch(TileSearch):
    """The move-choice search (a teacher option, OFF unless --teach-choice; user 2026-12-06: "a
    similar training style thing with wait vs saveup vs play card"): at any decision, not only a
    play, it compares the kinds of move the player has (MOVE_GROUPS: wait, ability, save up, each
    card in hand), each as the network's own most likely move of that kind (the move it picked
    for its own kind), in copies of the battle played on as TileSearch's are. Which tile or which
    wait is the network's; only which kind of move is searched. Its row's "groups" say which kind
    each candidate is. A longer horizon than the tile search's by default (h300, 15 s): the cost of
    spending elixir now shows only later (HastyCR: searching at waits with a short look ahead made
    it play too much). Never played in a battle, only taught."""

    def choose(self, env, team: int, obs, mask, action: int) -> int:
        groups = legal_groups(mask)
        self.stats["plays"] += 1
        if len(groups) < 2:
            return action
        t0 = time.perf_counter()
        tops, _ = self._ask([obs] * len(groups), [mask] * len(groups),
                            [("top", MOVE_GROUPS[g][1], MOVE_GROUPS[g][2]) for g in groups])
        mine = move_group(action)
        cands, gs = [], []
        for g, a in zip(groups, tops):
            a = action if g == mine else a
            if MOVE_GROUPS[g][1] <= a < MOVE_GROUPS[g][2] and mask[a]:
                cands.append(a)
                gs.append(g)
        if len(cands) < 2:
            return action
        scores = self._score(env, team, cands)
        if scores is None:
            return action
        best = max(range(len(cands)), key=lambda i: (scores[i], cands[i] == action))
        choice = cands[best]
        self.stats["searched"] += 1
        self.stats["moved"] += choice != action
        self.stats["seconds"] += time.perf_counter() - t0
        if self.cfg.keep_rows:
            self.rows.append({"obs": obs, "mask": mask, "team": team, "tick": env.battle.tick, "picked": action,
                              "best": choice, "cands": cands, "groups": gs, "kind": "choice",
                              "kinds": ["top"] * len(cands), "scores": scores,
                              "se": list(getattr(self, "last_se", [float("inf")] * len(cands))),
                              "dse": getattr(self, "last_dse", None)})
        return choice
