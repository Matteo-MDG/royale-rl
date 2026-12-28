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

from .env import ABILITY, ABILITY2, CELLS, DRAW_ROWS, N_SLOTS, PLAY_BASE, SAVE_BASE

# the kinds of move a move-choice search compares (ChoiceSearch): (name, first action, end)
MOVE_GROUPS = (("wait", 0, ABILITY), ("ability", ABILITY, ABILITY2 + 1), ("save", SAVE_BASE, PLAY_BASE)) + tuple(
    (f"card{s}", PLAY_BASE + s * CELLS, PLAY_BASE + (s + 1) * CELLS) for s in range(N_SLOTS))


# a paired search's copies made all at once (EngineBattle.fork_many); False: one by one (tests compare)
FORK_AT_ONCE = True
# A copy's decisions with one legal move are made without asking the network, and a copy with only such decisions
# doesn't wait for the others' answers (user 2026-12-27; TileSearch._asks, _play_out). The same moves either way
SKIP_ONE_MOVE = True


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
    return bool(mask[ABILITY:ABILITY2 + 1].any() or mask[PLAY_BASE:].any()) and len(legal_groups(mask)) >= 2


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
    # the noise check (user 2026-12-15; "z<n>", 0 = off, the old way: the best mean always wins): a
    # move the network wasn't leaning to - a random tile (TileSearch) or another kind of move
    # (ChoiceSearch) - replaces its pick only when its mean beats the pick's by more than z standard
    # errors of their difference. With 8-10 candidates on 4 copies each the top mean is often just
    # the luckiest (the teacher's labels, 2026-12-06: the best tile mostly won by noise)
    z: float = 0.0
    # copies stepped in lockstep (2026-12-15, "l1": the old way): every copy waits for all copies'
    # moves from the network, then all step. Default: two halves take turns, one half's copies
    # stepping while the other half's moves are on their way - each copy plays the same moves
    lockstep: bool = False
    # live timing (rl/exam.py "+live:...,w1", user 2026-12-16; set by the exam, not read from the
    # settings text): a searched WAIT counts from when its search began - the thinking time is taken
    # off it (trimmed_wait); with the search looking ahead from where the battle will be
    # (TileSearch.think) its copies play their wait candidates the same way
    trim_waits: bool = False
    # live timing "+live:...,e1" (user 2026-12-16; set by the exam): a search is thrown away when the
    # opponent plays a card while it thinks - the player decides anew on what it sees then. A search
    # looking ahead plays its copies the same way: a copy whose opponent played a card meanwhile goes
    # on with the network's own move in place of the candidate
    drop_on_play: bool = False
    # skipping the search when the network is sure (user 2026-12-16, "q<share>", 0 = off): how sure is
    # read from the requests the search makes anyway - the tile search: its own tile's share of the
    # card's top tiles' probability; the move-choice search: its own move's share of each kind's top
    # move's probability (0 when it picked a move that isn't its top one) - and at q or above the
    # network's move is played as it is, no copies made. Every search notes how sure the network was
    # and whether the search changed its move (TileSearch.sure), so a level can be picked from data
    sure: float = 0.0
    # how the copies pick each side's moves (user 2026-12-16, "m<T>" our side, "o<T>" the opponent; -1 =
    # sampled from the network's odds, the old way): split<T> as real play picks - the kind of move
    # sampled, the card and tile at temperature T (rl.model.pick_moves); paired copies keep their draws
    pick_me: float = -1.0
    pick_opp: float = -1.0
    log: bool = False           # ("L1") each search's features and gain kept in self.log (rl/search_gate.py)
    # the bare search (user 2026-12-21, "b1"): after the candidate nobody plays anything in the copies -
    # both sides only wait to the end, where the network's value scores the copy as usual. No network
    # moves are asked on the way (what makes a search slow), so a search costs its copies' engine time
    # and one value request. Its blind spot: the opponent never answers, and neither side follows up
    bare: bool = False
    gate: bool = False          # ("G1") skipped when the fitted gate guesses too little gain (ROYALE_SEARCH_GATE)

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
            elif key == "z":
                cfg.z = float(val)
            elif key == "l":
                cfg.lockstep = bool(int(val))
            elif key == "q":
                cfg.sure = float(val)
            elif key == "m":
                cfg.pick_me = float(val)
            elif key == "o":
                cfg.pick_opp = float(val)
            elif key == "L":
                cfg.log = bool(int(val))
            elif key == "b":
                cfg.bare = bool(int(val))
            elif key == "G":
                cfg.gate = bool(int(val))
            else:
                raise ValueError(f"unknown search setting {item!r}: k<tiles>, c<copies>, h<ticks>, p<share>, s<seed>, "
                                 "gdecks / gall, r<random tiles>, t<threads>, u1 (unpaired copies), z<noise check>, l1 (lockstep), "
                                 "q<skip when the network is this sure>, m<T> / o<T> (copies' picks at split T: ours / the opponent's), "
                                 "b1 (bare: nobody plays on in the copies)")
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


def thinking_wait(mask, left: int) -> int:
    """The wait played while a search is still "thinking" (live timing, rl/exam.py): the longest
    legal wait not past `left` ticks (the shortest if none fits)."""
    from .env import WAITS
    fits = [i for i, w in enumerate(WAITS) if mask[i] and w <= max(1, left)]
    return fits[-1] if fits else next(i for i in range(len(WAITS)) if mask[i])


def trimmed_wait(mask, move: int, gone: int):
    """The wait `move` with `gone` ticks of it already spent (a search's thinking time: live timing
    with "w1", rl/exam.py): the longest legal wait not past what is left of it (thinking_wait), or
    None when it is over already - the player decides again."""
    from .env import WAITS
    left = WAITS[move] - gone
    return thinking_wait(mask, left) if left > 0 else None


def env_copies(env, specs, blob: bytes | None = None) -> list:
    """Copies of a TwoPlayerEnv for the battle copies `specs` [(seed, hide), ...] (EngineBattle.fork's):
    each as copy_env(env, env.battle.fork(seed, hide)), all made at once - the engine host asked in
    one message, connected to together, and every copy's state unpacked from one packed env (blob:
    rl/teach.py pack_env of `env` as it stands, made here if not given) instead of deep-copied twice
    (2026-12-15: 5.6 ms a copy -> 1.0 ms). RuntimeError if a copy can't be made (none is kept)."""
    from .engine import attach_many
    from .env import Effects
    from .teach import pack_env, unpack_env
    specs = list(specs)
    ports = env.battle.fork_ports(specs)
    if blob is None:
        blob = pack_env(env)                    # (after fork_ports: it leaves the host's address for attach)
    shared = {"cards": env.cards, "pool": env.pool, "enc": env.enc, "fx": Effects.shared()}
    envs = [unpack_env(blob, shared) for _ in ports]
    attach_many([e.battle for e in envs], ports, [h for _, h in specs])
    return envs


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
        # helper processes this search shares its copies with (rl/search_pool.py: the work pipes of
        # helpers serving this worker)
        self.helpers: list = []
        # searching from where the battle will be (user 2026-12-15, live timing "+live:...,a1" in
        # rl/exam.py; all 0 = off, a candidate is played at once): a search's pick is only played
        # when its thinking is over, the battle going on meanwhile - so each copy first plays those
        # ticks on with this player waiting (as the live game does: thinking_wait), THEN plays its
        # candidate, if it is still legal there (else the network's own move), and looks ahead from
        # that. think: the ticks this search takes; lead: ticks already gone when it starts (a
        # search run before it at the same decision); follow (ChoiceSearch): the ticks a card pick
        # takes on top - the tile search that follows it
        self.think = self.lead = self.follow = 0
        # (one batch with a measured time, live "bN" - rl/exam.py: the batch's copies look ahead by it)
        self.batch_think = 0
        # plays seen, searched, moved (the search played another tile), copies run, copies left
        # with the opponent's real cards (its record didn't fit the cycle), searches given up (no
        # copy could be made), seconds spent searching
        # (stale: copies whose candidate was no longer legal when the thinking time was over)
        self.stats = {"plays": 0, "searched": 0, "moved": 0, "held": 0, "copies": 0, "real_cards": 0, "failed": 0,
                      "seconds": 0.0, "stale": 0, "one_move": 0}
        # (one_move: the copies' decisions with one legal move, made without the network: _asks)
        # how sure the network was at the searches (cfg.sure): n noted, skip(ped), and per tenth of
        # sureness (0-0.1 ... 0.9-1) cf<i> searches and cm<i> of those that changed the network's move
        self.sure = {"n": 0, "skip": 0, **{f"cf{i}": 0 for i in range(10)}, **{f"cm{i}": 0 for i in range(10)}}
        self.log = []               # ("L1") per search: features "f", sureness "c", moved "m", gain "g"
        self._feats = None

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
        acts, vals, lps = [], [], []
        for w in range(0, len(reqs), slots):
            wave = reqs[w:w + slots]
            for s, req in enumerate(wave):
                self.client.send([(self.key, [o], [m], h, [d]) for o, m, h, d in req], slot=s)
            for _ in wave:
                for a, lp, v in self.client.recv():
                    acts.append(int(a[0]))
                    vals.append(float(v[0]))
                    lps.append(float(lp[0]) if lp is not None and len(lp) else 0.0)
        self._last_lp = lps                         # (each move's log-probability: how sure, _sureness)
        return acts, vals

    def _how(self, t: int):
        """How a copy's player `t` picks its moves (cfg.pick_me / pick_opp; the searching side: self._me,
        set by _run_units): False = sampled from the network's odds, ("split", T) as real play picks."""
        v = self.cfg.pick_me if t == getattr(self, "_me", -1) else self.cfg.pick_opp
        return ("split", v) if v >= 0 else False

    def _sureness(self, acts: list[int], own: int, top: int | None = None) -> float | None:
        """How sure the network is of its move `own` against `acts` (the moves it was just asked
        for, _ask): own's share of their probability - 0 when own isn't `top` (its most likely move
        there, if given) or not among them. None when the answers held no probabilities."""
        import math
        lps = getattr(self, "_last_lp", None)
        if lps is None or len(lps) != len(acts):
            return None
        p = {}
        for a, lp in zip(acts, lps):
            p.setdefault(a, math.exp(lp))
        if own not in p or (top is not None and own != top):
            return 0.0
        tot = sum(p.values())
        return p[own] / tot if tot > 0 else None

    def _skip_sure(self, conf: float | None) -> bool:
        """The network is sure enough to play its move unsearched (cfg.sure)."""
        if self.cfg.sure > 0 and conf is not None and conf >= self.cfg.sure:
            self.sure["skip"] += 1
            return True
        return False

    def _gate_feats(self, env, team: int, action: int, conf, options: int):
        """The decision's features (rl/search_gate.py), worked out only when logged ("L1") or gated ("G1")."""
        self._feats = None
        if self.cfg.log or self.cfg.gate:
            from .search_gate import gate_features
            self._feats = gate_features(env, team, action, conf, options)
        return self._feats

    def _gate_skip(self, kind: str, feats) -> bool:
        """"G1": the gate guesses this search gains too little - the network's move is played unsearched."""
        if not self.cfg.gate or feats is None:
            return False
        if getattr(self, "_gate", None) is None:
            from .search_gate import SearchGate
            self._gate = SearchGate()
            if self._gate.check(self.key):          # (the guard: fit on another network - warned once)
                self.sure["gate_other_net"] = 1
        if self._gate.skip(kind, feats):
            self.sure["skip"] += 1
            self._feats = None
            return True
        return False

    def _note_sure(self, conf: float | None, moved: bool, gain: float | None = None):
        """A search done: how sure the network was, and whether its move was changed (self.sure); with
        "L1" its features and the win chance its pick adds over the network's move (self.log)."""
        if self.cfg.log and self._feats is not None:
            self.log.append({"f": [round(x, 4) for x in self._feats], "c": conf, "m": int(bool(moved)),
                             "g": None if gain is None else round(float(gain), 5)})
        self._feats = None
        if conf is None:
            return
        b = min(9, max(0, int(conf * 10)))
        self.sure["n"] += 1
        self.sure[f"cf{b}"] += 1
        self.sure[f"cm{b}"] += int(bool(moved))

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
        conf = self._sureness(ranked, action, ranked[0] if ranked else None)
        if self._skip_sure(conf):
            return action                           # (sure of its tile: played unsearched)
        if self._gate_skip("tile", self._gate_feats(env, team, action, conf, self.cfg.k)):
            return action                           # ("G1": too little to gain, the gate guesses)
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
        if self.cfg.z > 0 and kinds[best] == "random" and not self._clear(scores, best, cands.index(action)):
            # (a random tile not clearly better than the network's pick: the best of its own top tiles)
            self.stats["held"] += 1
            best = max((i for i in range(len(cands)) if kinds[i] != "random"), key=lambda i: (scores[i], cands[i] == action))
        choice = cands[best]
        self.stats["searched"] += 1
        self.stats["moved"] += choice != action
        self.stats["seconds"] += time.perf_counter() - t0
        self._note_sure(conf, choice != action, scores[best] - scores[cands.index(action)])
        if self.cfg.keep_rows:
            self.rows.append({"obs": obs, "mask": mask, "team": team, "tick": env.battle.tick, "picked": action,
                              "best": choice, "cands": cands, "kinds": kinds, "scores": scores,
                              "se": list(getattr(self, "last_se", [float("inf")] * len(cands))),
                              "dse": getattr(self, "last_dse", None)})
        return choice

    def _clear(self, scores, i: int, k: int) -> bool:
        """Candidate i beats candidate k by more than cfg.z standard errors of their difference (paired
        copies' own differences; unpaired: the two means taken as independent)."""
        dse = self.last_dse[i][k] if self.last_dse is not None else (self.last_se[i] ** 2 + self.last_se[k] ** 2) ** 0.5
        return scores[i] - scores[k] > self.cfg.z * dse

    def _outside(self, env, team: int, mask, slot: int, cands: list[int]) -> list[tuple[int, str]]:
        """The tiles tried besides the network's top K (cfg.rand random legal tiles of the card;
        see SearchConfig): [(action, "random")], none already among `cands`."""
        if self.cfg.rand <= 0:
            return []
        lo = PLAY_BASE + slot * CELLS
        rest = [a for a in range(lo, lo + CELLS) if mask[a] and a not in set(cands)]
        return [(a, "random") for a in self.rng.sample(rest, min(self.cfg.rand, len(rest)))]

    def _score(self, env, team: int, cands: list[int], horizons: list[int] | None = None,
               leads: list[int] | None = None) -> list[float] | None:
        """Each candidate's mean value over its copies (see the top); None if no copy could be made.
        `horizons`: each candidate's own look ahead in ticks (choose_together: the two searches'
        candidates in one batch); else cfg.horizon for all. `leads`: the ticks from now at which each
        candidate would be played (see __init__: think / lead; else lead + think for all); its look
        ahead counts from there. With helper processes (self.helpers;
        paired copies only) the copies are shared out between this process and them, each playing
        its share on at the same time (rl/search_pool.py): the same copies, the same scores."""
        cfg = self.cfg
        # paired (cfg.paired): copy j of every candidate gets dice seeds[j] and card guess guesses[j],
        # the guess made on the first candidate's copy j (all copies start alike)
        seeds = [self.rng.randrange(1, 2 ** 31) for _ in range(cfg.copies)] if cfg.paired else None
        leads = [max(0, int(d)) for d in leads] if leads else [max(0, self.lead + self.think)] * len(cands)
        ends = [env.battle.tick + leads[ci] + (horizons[ci] if horizons else cfg.horizon) for ci in range(len(cands))]
        units = [(ci, j) for ci in range(len(cands)) for j in range(cfg.copies)]
        guesses = {}
        helpers = list(self.helpers or []) if seeds else []
        if helpers:
            from .teach import pack_env
            # (the guesses up front, in the order the copies would make them: the same draws. A copy's
            # guess reads only what hiding leaves alone: its decks, plays and cycle)
            for j in range(cfg.copies):
                guesses[j] = self._guess(env.battle, 1 - team)
            parts = [units[i::len(helpers) + 1] for i in range(len(helpers) + 1)]
            try:
                ports = env.battle.fork_ports([(0, -1)] * len(helpers))     # (each helper's own copy to copy from)
            except RuntimeError:
                self.stats["failed"] += 1
                return None
            blob = pack_env(env)
            for h, port, part in zip(helpers, ports, parts[1:]):
                h.send(("copies", port, blob, team, list(cands), part, seeds, guesses, ends, cfg, self.key, leads))
            replies = []
            try:
                got = self._run_units(env, team, cands, parts[0], seeds, guesses, ends, blob, leads)
            finally:
                # (every helper's answer is read, whatever happened here: the pipes stay in step)
                replies = [h.recv() for h in helpers]
            for kind, res, *more in replies:
                if kind != "copies":
                    raise RuntimeError(f"a search helper failed: {res}")
                for key, n in more[0].items():
                    self.stats[key] += n
                if got is not None:
                    got = None if res is None else got | res
        else:
            got = self._run_units(env, team, cands, units, seeds, guesses, ends, None, leads)
        if got is None:
            self.stats["failed"] += 1
            return None
        total, n = [0.0] * len(cands), [0] * len(cands)
        each = [[] for _ in cands]
        by = [{} for _ in cands]                    # (copy j's score, per candidate: the pairs)
        for (ci, j), s in sorted(got.items()):
            total[ci] += s
            n[ci] += 1
            each[ci].append(s)
            by[ci][j] = s
        # (each candidate's standard error over its copies, for the teacher: rl/teach.py; inf with
        # fewer than 2 copies)
        self.last_se = [(sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5
                        if len(v) > 1 else float("inf") for v in each]
        # (each pair of candidates' standard error of the difference, from their paired copies' own
        # differences; None unpaired: the teacher then takes the two means as independent)
        self.last_dse = [[pair_se(by[i], by[k]) if i != k else 0.0 for k in range(len(cands))]
                         for i in range(len(cands))] if cfg.paired else None
        return [t / k if k else float("-inf") for t, k in zip(total, n)]

    def _run_units(self, env, team: int, cands: list[int], units: list, seeds, guesses: dict, ends: list[int],
                   blob: bytes | None = None, leads: list[int] | None = None):
        """Make and play on the copies `units` [(candidate index, copy j)] of env's battle: -> {(ci, j):
        score} (a copy's result if its battle ended, else the network's value where it stopped; a
        copy whose engine died counts for nothing), or None if a copy couldn't be made. blob: env
        packed as it stands (rl/teach.py pack_env), when the caller has it. leads: the ticks from now
        at which each candidate is played (0 / None: at once; _score)."""
        # [candidate index, env copy, the next moves {team: action}, copy j, its candidate still to
        # come (team, the tick it is ready, the move, the tick its search began, the opponent's cards
        # played by then) or None]
        runs = []
        made = []
        now = env.battle.tick
        # (the wait played while thinking: every copy starts alike, so the battle's own first one)
        mask0 = env._mask(team) if leads and any(leads) else None
        try:
            # (paired: every copy's dice known up front, so all copies are made at once - env_copies;
            # the same copies as one by one. Unpaired draws each copy's dice between card guesses: kept
            # one by one, the same draws)
            if seeds and FORK_AT_ONCE:
                made = env_copies(env, [(seeds[j], 1 - team) for _, j in units], blob)
            for n, (ci, j) in enumerate(units):
                if made:
                    e = made[n]
                else:
                    e = copy_env(env, env.battle.fork(seed=seeds[j] if seeds else self.rng.randrange(1, 2 ** 31),
                                                      hide=1 - team))
                b = e.battle
                if mask0 is not None and leads[ci] > 0:
                    runs.append([ci, e, {team: thinking_wait(mask0, leads[ci])}, j,
                                 (team, now + leads[ci], cands[ci], now, len(env.battle.played[1 - team]))])
                else:
                    runs.append([ci, e, {team: cands[ci]}, j, None])
                if seeds and j not in guesses:
                    guesses[j] = self._guess(b, 1 - team)
                if not self._hide_cards(b, 1 - team, guesses[j] if seeds else False):
                    self.stats["real_cards"] += 1
        except RuntimeError:
            for e in made or [r[1] for r in runs]:
                e.close()
            return None
        self.stats["copies"] += len(runs)
        out = {}
        try:
            self._me = team                     # (whose picks are "ours" in the copies: _how)
            self._play_out(runs, ends, seeds)
            ok = [r for r in runs if not r[1].battle.crashed]
            going = [r for r in ok if not r[1].battle.over]
            vals = {}
            if going:
                _, v = self._ask([r[1]._obs(team) for r in going], [r[1]._mask(team) for r in going], [True] * len(going))
                vals = {id(r): float(x) for r, x in zip(going, v)}
            rc = env.rcfg
            for r in ok:
                if id(r) in vals:
                    s = vals[id(r)]
                else:
                    w = r[1].battle.winner()
                    s = rc.draw if w in (None, -1) else rc.win if w == team else rc.loss
                out[(r[0], r[3])] = s
        finally:
            pool = getattr(self, "_pool", None) if self.cfg.bare else None
            if pool is not None and len(runs) > 1:
                # (bare: closing a copy waits ~1 ms for its engine to end - a fifth of a bare search
                # one after another; at once here, each copy its own connection)
                for f in [pool.submit(r[1].close) for r in runs]:
                    f.result()
            else:
                for r in runs:
                    r[1].close()
        return out

    def _asks(self, rs) -> list:
        """The deciding players of copies rs that have a choice: [(copy, team, its legal moves)]. One
        with a single legal move gets it here, without the network (SKIP_ONE_MOVE): the move it would
        have answered, as real battles do it (rl.infer.PolicyClient.forced)."""
        forced = getattr(self.client, "forced", None) if SKIP_ONE_MOVE else None
        ask = []
        for r in rs:
            for t in (0, 1):
                if t in r[2] or not r[1]._acting(t):
                    continue
                m = r[1]._mask(t)
                a = forced(self.key, m) if forced else None
                if a is None:
                    ask.append((r, t, m))
                else:
                    r[2][t] = a
                    self.stats["one_move"] += 1
        return ask

    def _play_out(self, runs, ends: list[int], seeds):
        """Every copy played on to its candidate's end (or its battle's), both sides' moves from the
        network. Lockstep (cfg.lockstep): each round every deciding player's move is asked at once,
        then every copy steps. Otherwise two halves take turns: while one half's moves are on their
        way, the other half steps with the moves it got - each copy the same moves as in lockstep
        (a copy's move depends only on what it shows and its own draw). A copy nobody has a choice in
        steps on at once, up to its next choice, instead of waiting for the others' answers."""
        from .infer import ROWS
        live = list(runs)
        if self.cfg.bare:
            # (bare: the candidate, then every player waits to the copy's end in one run of the
            # engine; no moves asked from the network)
            while live:
                self._bare_moves(live, ends)
                self._step_all(live, ends)
                live = [r for r in live if not r[1].battle.over and r[1].battle.tick < ends[r[0]]]
            return

        def waiting(rs):
            # (copies whose candidate is still to come - __init__, think / lead: its player waits on
            # until the thinking time is over, then plays it; no longer legal there: the network's
            # own move, asked with the rest)
            for r in rs:
                if r[4] is None or r[4][0] in r[2] or not r[1]._acting(r[4][0]):
                    continue
                t, ready, move, began, seen = r[4]
                if self.cfg.drop_on_play and len(r[1].battle.played[1 - t]) > seen:
                    r[4] = None                 # (the search would be thrown away here: the network's move)
                    continue
                m = r[1]._mask(t)
                if r[1].battle.tick < ready:
                    r[2][t] = thinking_wait(m, ready - r[1].battle.tick)
                    continue
                r[4] = None
                if self.cfg.trim_waits and move < ABILITY:
                    # (a wait counts from when its search began; over already: the network's move)
                    move = trimmed_wait(m, move, r[1].battle.tick - began)
                    if move is None:
                        continue
                if m[move]:
                    r[2][t] = move
                else:
                    self.stats["stale"] += 1
        slots = getattr(self.client, "slots", 0) + 1
        half = slots // 2
        if self.cfg.lockstep or len(live) < 4 or half < 1 or (len(live) + 1) // 2 * 2 > half * ROWS:
            while live:
                waiting(live)
                # the moves of every copy's players deciding now (both sides), asked at once
                ask = self._asks(live)
                if ask:
                    draws = [move_draw(seeds[r[3]], t, r[1].battle.tick) for r, t, _ in ask] if seeds else None
                    acts, _ = self._ask([r[1]._obs(t) for r, t, _ in ask], [m for _, _, m in ask], [self._how(t) for _, t, _ in ask], draws)
                    for (r, t, _), a in zip(ask, acts):
                        r[2][t] = int(a)
                self._step_all(live)
                live = [r for r in live if not r[1].battle.over and r[1].battle.tick < ends[r[0]]]
            return
        groups = [live[0::2], live[1::2]]
        first = [0, half]                           # (each half's own request slots: both can be out at once)
        out = [None, None]                          # (each half's moves on their way: (the players asked, requests))

        def done(r):
            return r[1].battle.over or r[1].battle.tick >= ends[r[0]]

        def launch(g):
            ask, free = [], groups[g]
            while free:
                waiting(free)
                got = self._asks(free)
                ask += got
                if not SKIP_ONE_MOVE:
                    break
                held = {id(r) for r, _, _ in got}
                free = [r for r in free if id(r) not in held]
                if free:
                    self._step_all(free)
                    free = [r for r in free if not done(r)]
            groups[g] = [r for r in groups[g] if not done(r)]
            out[g] = None
            if not ask:
                return
            draws = [move_draw(seeds[r[3]], t, r[1].battle.tick) for r, t, _ in ask] if seeds else [None] * len(ask)
            items = [(r[1]._obs(t), m, d, self._how(t)) for (r, t, m), d in zip(ask, draws)]
            reqs = [items[i:i + ROWS] for i in range(0, len(items), ROWS)]
            for s, req in enumerate(reqs):
                self.client.send([(self.key, [o], [m], h, [d]) for o, m, d, h in req], slot=first[g] + s)
            out[g] = (ask, len(reqs))

        def collect(g):
            # (the answers come oldest request first: the halves are always read in the order they asked)
            ask, n = out[g]
            out[g] = None
            acts = []
            for _ in range(n):
                for a, _, _ in self.client.recv():
                    acts.append(int(a[0]))
            return ask, acts

        try:
            launch(0)
            launch(1)
            while groups[0] or groups[1]:
                for g in (0, 1):
                    if not groups[g]:
                        continue
                    if out[g] is not None:
                        ask, acts = collect(g)
                        for (r, t, _), a in zip(ask, acts):
                            r[2][t] = a
                    self._step_all(groups[g])
                    groups[g] = [r for r in groups[g] if not done(r)]
                    launch(g)
        finally:
            for g in (0, 1):                        # (failed: the answers still out are read, unused)
                if out[g] is not None:
                    try:
                        collect(g)
                    except Exception:               # noqa: BLE001 (the first error is the one raised)
                        pass

    def _bare_moves(self, live, ends: list[int]):
        """A bare copy's moves (cfg.bare): its candidate when its time comes (as in every search: a
        candidate still to come waits out the thinking time first; no longer legal then, it is
        dropped - "stale" - and the player waits on), and a wait for every other deciding player."""
        for r in live:
            e = r[1]
            if r[4] is not None and r[4][0] not in r[2] and e._acting(r[4][0]):
                t, ready, move, began, seen = r[4]
                m = e._mask(t)
                if self.cfg.drop_on_play and len(e.battle.played[1 - t]) > seen:
                    r[4] = None
                elif e.battle.tick < ready:
                    r[2][t] = thinking_wait(m, ready - e.battle.tick)
                else:
                    r[4] = None
                    if self.cfg.trim_waits and move < ABILITY:
                        move = trimmed_wait(m, move, e.battle.tick - began)
                    if move is not None and m[move]:
                        r[2][t] = move
                    elif move is not None:
                        self.stats["stale"] += 1
            for t in (0, 1):
                if t not in r[2] and e._acting(t):
                    r[2][t] = thinking_wait(e._mask(t), ends[r[0]] - e.battle.tick)

    def _step_all(self, live, ends: list[int] | None = None):
        """Every live copy one step on, with its players' moves (r[2]); no observations made (the
        next round asks for the deciding players' own). With cfg.threads > 1 the copies step at once:
        their engines' round trips overlap (the engine waits let go of Python's lock). Each copy is
        its own env, battle and engine connection, so the result is the same as one at a time.
        ends (a bare search's copies, cfg.bare): once a copy's candidate is in, its step runs straight
        to the copy's end - nobody decides again, so nothing has to wake anybody: one run of the
        engine instead of one per event (2026-12-21: 22 steps a copy, each a round trip and a whole
        state read)."""
        def one(r):
            e = r[1]
            if ends is None or r[4] is not None:
                e.step([r[2].get(0, 0), r[2].get(1, 0)], observe=False)
            else:
                for t in (0, 1):
                    if e._acting(t):
                        e._apply(t, r[2].get(t, 0))
                e.wake_on_events = False
                e.busy = [max(ends[r[0]], e.battle.tick + 1)] * 2
                e._advance_and_reward()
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
    it play too much). As a teacher it is never played; at play time ("+choice" in an exam spec,
    rl/exam.py, user 2026-12-15) its pick is played, and with the noise check (z) another kind of move
    replaces the network's only when clearly better."""

    def choose(self, env, team: int, obs, mask, action: int) -> int:
        groups = legal_groups(mask)
        self.stats["plays"] += 1
        if len(groups) < 2:
            return action
        t0 = time.perf_counter()
        tops, _ = self._ask([obs] * len(groups), [mask] * len(groups),
                            [("top", MOVE_GROUPS[g][1], MOVE_GROUPS[g][2]) for g in groups])
        mine = move_group(action)
        conf = self._sureness(tops, action, tops[groups.index(mine)] if mine in groups else None)
        if self._skip_sure(conf):
            return action                           # (sure of its kind of move: played unsearched)
        if self._gate_skip("choice", self._gate_feats(env, team, action, conf, len(groups))):
            return action                           # ("G1": too little to gain, the gate guesses)
        cands, gs = [], []
        for g, a in zip(groups, tops):
            a = action if g == mine else a
            if MOVE_GROUPS[g][1] <= a < MOVE_GROUPS[g][2] and mask[a]:
                cands.append(a)
                gs.append(g)
        if len(cands) < 2:
            return action
        if self.follow > 0:                         # (a card pick is played later: its tile search comes first)
            scores = self._score(env, team, cands, None, [self.lead + self.think + (self.follow if a >= PLAY_BASE else 0)
                                                          for a in cands])
        else:
            scores = self._score(env, team, cands)
        if scores is None:
            return action
        best = max(range(len(cands)), key=lambda i: (scores[i], cands[i] == action))
        mine_i = cands.index(action)
        if self.cfg.z > 0 and best != mine_i and not self._clear(scores, best, mine_i):
            self.stats["held"] += 1
            best = mine_i                           # (not clearly better: the network's own kind of move)
        choice = cands[best]
        self.stats["searched"] += 1
        self.stats["moved"] += choice != action
        self.stats["seconds"] += time.perf_counter() - t0
        self._note_sure(conf, choice != action, scores[best] - scores[mine_i])
        if self.cfg.keep_rows:
            self.rows.append({"obs": obs, "mask": mask, "team": team, "tick": env.battle.tick, "picked": action,
                              "best": choice, "cands": cands, "groups": gs, "kind": "choice",
                              "kinds": ["top"] * len(cands), "scores": scores,
                              "se": list(getattr(self, "last_se", [float("inf")] * len(cands))),
                              "dse": getattr(self, "last_dse", None)})
        return choice

def choose_together(choice: ChoiceSearch, search: TileSearch, env, team: int, obs, mask, action: int) -> int:
    """Both searches at once (user 2026-12-15: "run both searches at once"): the move-choice
    search's candidates (each kind of move) and the tile search's (the network's card on its top
    tiles and random ones) scored in ONE batch of paired battle copies - their engines step
    together and their network calls go as one - instead of one search after the other. The
    picks follow the same rules as running them in turn (rl/exam.py: choice, then tiles): the kind
    of move first (another kind only when clearly better), then, if that is the network's own
    card, the best of its tiles. Only when the choice switches to another card (or from a wait to
    a card) does that card need its own tile search after - counted as "extra"."""
    t0 = time.perf_counter()
    search.batch_parts = (False, False)         # (which searches the batch ran: rl/exam.py batch_charge)
    groups = legal_groups(mask) if choice_worth_searching(mask) else []
    ccands, gs = [], []
    if len(groups) >= 2:
        choice.stats["plays"] += 1
        tops, _ = choice._ask([obs] * len(groups), [mask] * len(groups),
                              [("top", MOVE_GROUPS[g][1], MOVE_GROUPS[g][2]) for g in groups])
        mine = move_group(action)
        conf_c = choice._sureness(tops, action, tops[groups.index(mine)] if mine in groups else None) \
            if hasattr(choice, "_sureness") else None
        if conf_c is not None and choice._skip_sure(conf_c):
            groups, tops = [], []                   # (sure of its kind of move: not searched)
        elif hasattr(choice, "_gate_skip") and choice._gate_skip("choice", choice._gate_feats(env, team, action, conf_c, len(groups))):
            groups, tops = [], []                   # ("G1": too little to gain, the gate guesses)
        for g, a in zip(groups, tops):
            a = action if g == mine else a
            if MOVE_GROUPS[g][1] <= a < MOVE_GROUPS[g][2] and mask[a]:
                ccands.append(a)
                gs.append(g)
        if len(ccands) < 2:
            ccands, gs = [], []
    tcands, kinds = [], []
    if action >= PLAY_BASE:
        search.stats["plays"] += 1
        if search.rng.random() < search.cfg.share:
            slot = (action - PLAY_BASE) // CELLS
            ranked, _ = search._ask([obs] * search.cfg.k, [mask] * search.cfg.k,
                                    [("rank", slot, i) for i in range(search.cfg.k)])
            conf_t = search._sureness(ranked, action, ranked[0] if ranked else None) if hasattr(search, "_sureness") else None
            if conf_t is not None and search._skip_sure(conf_t):
                ranked = []                         # (sure of its tile: not searched)
            elif hasattr(search, "_gate_skip") and search._gate_skip("tile", search._gate_feats(env, team, action, conf_t, search.cfg.k)):
                ranked = []                         # ("G1": too little to gain, the gate guesses)
            tcands = list(dict.fromkeys(ranked + [action]))
            tcands = [a for a in tcands if PLAY_BASE + slot * CELLS <= a < PLAY_BASE + (slot + 1) * CELLS and mask[a]]
            kinds = ["top"] * len(tcands)
            for a, kind in search._outside(env, team, mask, slot, tcands):
                tcands.append(a)
                kinds.append(kind)
            if len(tcands) < 2:
                tcands, kinds = [], []
    search.batch_parts = (bool(ccands), bool(tcands))
    if not ccands and not tcands:
        return action
    # (one batch: the choice's candidates on its horizon, the tile candidates on theirs; the
    # network's move is in both lists - each scored on its own horizon)
    allc = ccands + tcands
    hz = [choice.cfg.horizon] * len(ccands) + [search.cfg.horizon] * len(tcands)
    # (searching from where the battle will be - TileSearch.__init__: the batch takes the longer of
    # the two searches; a pick of another card takes its own tile search on top)
    c_think, t_think = getattr(choice, "think", 0), getattr(search, "think", 0)
    lead = max(c_think if ccands else 0, t_think if tcands else 0)
    if ccands and tcands and getattr(search, "batch_think", 0) > 0:      # (12-16: only when both searches run)
        lead = search.batch_think               # (live "bN": the batch's own measured time, as the exam charges it)

    def other_card(a):
        return a >= PLAY_BASE and (action < PLAY_BASE or (a - PLAY_BASE) // CELLS != (action - PLAY_BASE) // CELLS)
    if lead > 0 or t_think > 0:
        scores = search._score(env, team, allc, hz, [lead + (t_think if other_card(a) else 0) for a in ccands]
                               + [lead] * len(tcands))
    else:
        scores = search._score(env, team, allc, hz)
    if scores is None:
        return action
    dse = search.last_dse

    def clear(i, k, z):
        d = dse[i][k] if dse is not None else (search.last_se[i] ** 2 + search.last_se[k] ** 2) ** 0.5
        return scores[i] - scores[k] > z * d

    pick = action
    if ccands:
        mine_i = ccands.index(action)
        best = max(range(len(ccands)), key=lambda i: (scores[i], ccands[i] == action))
        if choice.cfg.z > 0 and best != mine_i and not clear(best, mine_i, choice.cfg.z):
            choice.stats["held"] += 1
            best = mine_i
        pick = ccands[best]
        choice.stats["searched"] += 1
        choice.stats["moved"] += pick != action
        if hasattr(choice, "_note_sure"):
            choice._note_sure(conf_c, pick != action, scores[best] - scores[mine_i])
    off = len(ccands)
    if pick == action and tcands:
        mine_t = off + tcands.index(action)
        best = max(range(off, len(allc)), key=lambda i: (scores[i], allc[i] == action))
        if search.cfg.z > 0 and kinds[best - off] == "random" and not clear(best, mine_t, search.cfg.z):
            search.stats["held"] += 1
            best = max((i for i in range(off, len(allc)) if kinds[i - off] != "random"),
                       key=lambda i: (scores[i], allc[i] == action))
        pick = allc[best]
        search.stats["searched"] += 1
        search.stats["moved"] += pick != action
        if hasattr(search, "_note_sure"):
            search._note_sure(conf_t, pick != action, scores[best] - scores[mine_t])
    search.stats["together"] = search.stats.get("together", 0) + 1
    search.stats["together_s"] = search.stats.get("together_s", 0.0) + time.perf_counter() - t0
    if pick != action and pick >= PLAY_BASE and (action < PLAY_BASE or (pick - PLAY_BASE) // CELLS != (action - PLAY_BASE) // CELLS):
        # (the choice picked another card, or a card over a wait: its tiles weren't in the batch)
        t1 = time.perf_counter()
        search.lead = lead                          # (its thinking starts when the batch's is over)
        try:
            pick = search.choose(env, team, obs, mask, pick)
        finally:
            search.lead = 0
        search.stats["extra"] = search.stats.get("extra", 0) + 1
        search.stats["extra_s"] = search.stats.get("extra_s", 0.0) + time.perf_counter() - t1
    return pick
