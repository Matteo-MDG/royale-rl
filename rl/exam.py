"""A fixed exam for a policy: the same battles every time, so scores are comparable.

Game g uses seed BASE_SEED + g for the battle and the deck draw, and the examined player
takes the bottom side on even games and the top side on odd ones. With 200 games a 50% score
has a 95% interval of about +-7 points (the old 20-game check: +-22).

Players are given as specs: "heuristic", "random", the path of a saved policy (.pt), or as the
opponent "royalefish:<its model's path>" (RoyaleFish at full strength, rl/royalefish.py). A policy
plays as it does in training: it samples its moves from its probabilities (it doesn't always take
the single most likely one). A policy's path may end in "@<pick>" to pick its moves another way
for a measurement (rl.model.pick_how: "@t0.3" sharper, "@greedy", "@split0.3" the card and tile
sharper but not the timing); stage exams always sample. "+search" after that (with settings:
"+search:k8,c4,h180,p0.25") tries its plays' best tiles in copies of the battle first (rl/search.py,
off unless asked; needs the TCP engine host). "+choice" (with settings, "+choice:c4,h300,z1") searches
which kind of move to make (wait, save up, the ability, each card in hand: rl/search.py ChoiceSearch) at
decisions where a card or the ability can be used, before the tile search places a card it plays.

A balanced exam (balanced=True, where each side draws its own deck: "archetypes:...") gives every
pairing the same games instead of drawing the decks: game g plays pairing (g // 2) mod n*n, the
examined player's deck first, on side g % 2 (192 games with 4 decks: 6 per pairing and side).

A run's exams survive a restart (watch_run): each finished battle is written to
runs/<name>/exam_partial/<snapshot>_<key>.jsonl as it ends, and an exam of the same snapshot
against the same opponent, decks and games picks up where it left off - its battles are fixed
(seed, decks, side), so the ones already played count just the same. The key includes a
fingerprint of the code that decides how battles go (code_print); if that changed, the half-done
exam is dropped and starts over.

The battles run in worker processes that never load PyTorch; a saved policy's moves are picked in
the exam's own process, on the GPU when there is one (rl/infer.py).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict

BASE_SEED = 1_000_003
_X = {}
_CLOCKS: dict = {}          # ("+live:...,r1") a worker's thinking-time guesses, kept across its games


def load_agent(spec: str, cards, seed: int, client=None):
    """An agent for a player spec. A saved policy's moves come from the policy server (client)."""
    from .agents import HeuristicAgent, RandomAgent
    if spec == "heuristic":
        return HeuristicAgent(seed=seed)
    if spec.startswith("random"):                   # "random", or "random@0.3": plays on 30% of its decisions
        return RandomAgent(act_prob=float(spec.split("@")[1]) if "@" in spec else 0.05, seed=seed)
    if spec.startswith("royalefish:"):              # RoyaleFish, its moves from the exam's RF server
        from .royalefish import Inputs, RoyaleFishAgent, build_tables, rf_dir_of, stun_buffs
        if "rf_tables" not in _X:
            _X["rf_tables"] = (build_tables(rf_dir_of(spec.partition(":")[2])), stun_buffs())
        return RoyaleFishAgent(_X["rf_conn"], Inputs(*_X["rf_tables"]), random.Random(seed))
    from .infer import RemoteAgent
    spec, parts = search_parts(spec)
    path, how = policy_spec(spec)
    agent = RemoteAgent(client, path, greedy=how)
    if "search" in parts:
        from .search import SearchConfig, TileSearch
        agent.search = TileSearch(client, path, SearchConfig.parse(parts["search"]))
    if "choice" in parts:
        from .search import ChoiceSearch, SearchConfig
        agent.choice = ChoiceSearch(client, path, SearchConfig.parse(parts["choice"]))
    if "ahead" in parts:
        agent.ahead_lead = int(parts["ahead"].lstrip("Ll") or 55)   # (rl/ahead.py: its searches start that many ticks early)
    if "live" in parts:
        # (live timing, user 2026-12-15: the battle goes on while a search runs - "+live:c18,t32" =
        # ticks a wait-vs-play search and a tile search take, from solo timing - and the searched
        # move lands when it is done; the player does nothing meanwhile. ",a1" (user 2026-12-15): the
        # searches look ahead from where the battle will be when their move lands - each copy plays
        # the thinking time on first: rl/search.py TileSearch.__init__, think / lead / follow). ",w1"
        # (user 2026-12-16): a searched wait counts from when its search began - the thinking time is
        # taken off it (over already: the player decides again), rl/search.py trimmed_wait). ",e1"
        # (user 2026-12-16): the opponent playing a card while a search thinks throws it away - the
        # player decides anew on what it sees then (its usual searches included)). ",s1" (user
        # 2026-12-16): the network's own pick a wait shorter than a wait-vs-play search's thinking
        # time - no search, the wait played and the player deciding again after it (short_wait).
        # ",bN" (2026-12-16): ticks a batch of both searches takes, "+together:" - measured, not the longer of c / t)
        agent.live = {k[0]: int(k[1:]) for k in parts["live"].split(",") if k}
    if "together" in parts:
        # (rl/search.choose_together: both searches in one batch; "+together:mix" (user 2026-12-16): only
        # when the network's own move is a card - batch_now)
        agent.together = "mix" if parts["together"] == "mix" else True
    if "procs" in parts:
        # (rl/search_pool.py, user 2026-12-15: "+procs:N" - N helper processes per game share the
        # searches' copies; _run_games starts them)
        agent.procs = int(parts["procs"] or 1)
    if "audit" in parts:
        # (tools/mistake_study.py: the searches judge every decision but the network's own move is
        # played; each judged decision is kept in the row's "audit")
        agent.audit = int(parts["audit"].lstrip("c") or 8)   # (copies for each check of a flagged mistake)
        for k in ("search", "choice"):
            if getattr(agent, k, None) is not None:
                getattr(agent, k).cfg.keep_rows = True
    return agent


def together_mode(agent, choice, search):
    """The agent's one-batch setting - True ("+together:"), "mix" ("+together:mix") or False - when it has both
    searches, else False. (12-16 bug: `"mix" and a and b` gave True, so the mixed mode never ran.)"""
    return getattr(agent, "together", False) or False if choice is not None and search is not None else False


def batch_now(together, move: int) -> bool:
    """Both searches in one batch at this decision? "+together:" always; "+together:mix" (user 2026-12-16)
    only when the network's own move is a card - a wait (or the ability button) gets the wait-vs-play
    search alone, and a tile search only if that picks a card (as back to back): a batch costs more
    than the wait-vs-play search, and a wait needs no tile."""
    from .env import PLAY_BASE
    return bool(together) and (together != "mix" or move >= PLAY_BASE)


def batch_charge(live: dict, ran_choice: bool, ran_tile: bool):
    """One batch's thinking time (user 2026-12-16): -> (kind, ticks) for the searches it ran - both: "b" (its
    own measured time, else the longer of c / t); only wait vs play: "c"; only the tile search: "t" (the other
    skipped as sure, or no tile to search); none: (None, 0)."""
    if not (ran_choice or ran_tile):
        return None, 0
    k = "b" if ran_choice and ran_tile else "c" if ran_choice else "t"
    return k, {"b": live.get("b") or max(live.get("c", 0), live.get("t", 0)), "c": live.get("c", 0), "t": live.get("t", 0)}[k]


def short_wait(live: dict, move: int, together: bool = False, guess: dict | None = None) -> bool:
    """Live timing "s1" (user 2026-12-16): the network's own move is a wait shorter than the thinking
    time its search would take ("c" ticks; "b" with both searches in one batch, when given) - the
    searches are skipped and the wait played, the player deciding again when it is over (a search
    would only finish after that wait). guess: the rolling guesses {"c", "b"} ("s2" with "r1", user
    2026-12-17: the thinking time as it is now, not the fixed one) in place of the fixed c / b."""
    from .env import ABILITY, WAITS
    src = guess if guess else live
    think = src["b"] if together and live.get("b") and src.get("b") else src.get("c", 0)
    return bool(live.get("s")) and move < ABILITY and WAITS[move] < think


def search_parts(spec: str) -> tuple[str, dict]:
    """A player spec -> (the spec without its searches, {"search" / "choice" / "ahead": its settings
    text}): "path.pt@split0.1+choice:c4,h300+search:k8,c4" -> ("path.pt@split0.1", {"choice":
    "c4,h300", "search": "k8,c4"}). "+ahead:L55": the searches run ahead of the moments a card
    becomes affordable, as in a live game (rl/ahead.py), instead of at every decision."""
    base, *rest = spec.split("+")
    parts = {}
    for r in rest:
        name, _, settings = r.partition(":")
        if name not in ("search", "choice", "ahead", "audit", "together", "live", "procs"):
            raise ValueError(f"unknown search {name!r} in {spec!r}: +search, +choice, +ahead, +audit, +together, +live "
                             "or +procs")
        parts[name] = settings
    return base, parts


def policy_spec(spec: str):
    """A saved policy's spec -> (its path, how its moves are picked: rl.model.pick_how)."""
    spec = search_parts(spec)[0]
    if "@" in spec and not spec.rsplit("@", 1)[1].endswith(".pt"):
        path, pick = spec.rsplit("@", 1)
        from .pick import pick_how             # (not rl.model: the battle programs never load torch)
        return path, pick_how(pick)
    return spec, False


def is_frozen(opponent) -> bool:
    """Whether the opponent is a saved AI from before the deck families (rl.decks.knows_families):
    in a "families" stage it plays the 20 archetypes' main lists, the decks it knows. One saved
    from stage 7 on plays every list, as RoyaleFish and the bots do. (A pick after its name,
    "snap.pt@split0.1", doesn't change which decks it knows.)"""
    path = policy_spec(str(opponent))[0]
    if not path.endswith(".pt") or str(opponent).startswith("royalefish:"):
        return False
    from .decks import knows_families
    return not knows_families(path)


def draw_decks(stage, g: int, side: int, balanced: bool = False, frozen: bool = False):
    """Game g's decks (deck0, deck1), the examined player's at `side`: drawn from the game's seed,
    or with `balanced` (a stage where each side draws its own deck) pairing (g // 2) mod n*n.
    "families" (frozen: see is_frozen): every pairing of the families with the opponent's (the 20
    archetypes' main lists when frozen, else every family), the examined player's list - and an
    opponent's that isn't frozen - taken in turn inside its family, a step on every round.
    "human" with `balanced`: every two decks drawn are played twice, the players changing places (each plays
    both decks), so an uneven draw tilts nothing."""
    if balanced and stage.drawn:
        return stage.sample(random.Random(BASE_SEED + g // 2))
    if balanced and stage.lists and not stage.mirror:
        theirs = stage.mains if frozen and stage.mains else stage.decks
        m = len(theirs)
        k, rnd = (g // 2) % (len(stage.decks) * m), g // (2 * len(stage.decks) * m)
        mine, other = stage.decks[k // m], theirs[k % m]
        ls = stage.lists[mine.label]
        mine = ls[(k % m + rnd) % len(ls)]
        if not (frozen and stage.mains):
            lo = stage.lists[other.label]
            other = lo[(k // m + rnd) % len(lo)]
        return (mine, other) if side == 0 else (other, mine)
    if balanced and stage.decks and not stage.mirror and not stage.theirs:
        n = len(stage.decks)
        k = (g // 2) % (n * n)
        mine, theirs = stage.decks[k // n], stage.decks[k % n]
        return (mine, theirs) if side == 0 else (theirs, mine)
    if balanced and stage.decks and stage.theirs and not stage.mirror:
        # ("vs:A|B/C|D": every pairing of the examined player's decks with the opponent's)
        m = len(stage.theirs)
        k = (g // 2) % (len(stage.decks) * m)
        mine, theirs = stage.decks[k // m], stage.theirs[k % m]
        return (mine, theirs) if side == 0 else (theirs, mine)
    return stage.sample(random.Random(BASE_SEED + g), side, frozen) if stage.lists else stage.sample(random.Random(BASE_SEED + g), side)


# the code that decides how an exam battle goes: the game and its rules, what the players see, how
# a policy picks its moves, the decks. A half-done exam is kept across a restart only while their
# code is unchanged (_code_of: any change to the code counts, to be safe; comments, docstrings,
# layout and SHOWN_ONLY's names don't, user 2026-12-07)
CODE_FILES = ("engine.py", "env.py", "cards.py", "decks.py", "agents.py", "model.py", "infer.py", "exam.py")
# the RoyaleFish yardstick's battles also go by RoyaleFish's own moves
YARD_FILES = CODE_FILES + ("royalefish.py",)
# names in a file that only change what is shown (the viewer, reports), never how a battle goes
SHOWN_ONLY = {"decks.py": ("FAMILY_NAMES", "LIST_NAMES")}


def _code_of(name: str, src: bytes) -> bytes:
    """A file's code as its parsed tree, without its docstrings and SHOWN_ONLY's top-level names
    (a comment or a blank line is not in the tree at all); its text when it doesn't parse."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(body, list) and body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    skip = SHOWN_ONLY.get(name, ())
    named = lambda n: [n.target] if isinstance(n, ast.AnnAssign) else n.targets if isinstance(n, ast.Assign) else []  # noqa: E731
    tree.body = [n for n in tree.body if not any(isinstance(t, ast.Name) and t.id in skip for t in named(n))]
    return ast.dump(tree).encode()


def code_print(files=CODE_FILES) -> str:
    """A short fingerprint of the code in `files` (rl/; _code_of)."""
    import hashlib
    from pathlib import Path
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in files:
        f = here / name
        h.update(name.encode() + (_code_of(name, f.read_bytes()) if f.exists() else b"-"))
    return h.hexdigest()[:10]


def partial_key(player: str, opponent: str, decks: str, games: int, balanced: bool, files=CODE_FILES) -> str:
    """What a half-done exam must match to be picked up again: the same snapshot (by name),
    opponent, decks, number of games and draw, and the same battle code (code_print of `files`)."""
    import hashlib
    import json
    from pathlib import Path
    what = json.dumps([Path(player).name, opponent, decks, games, bool(balanced), code_print(files)])
    return hashlib.sha1(what.encode()).hexdigest()[:12]


def _init(player, opponent, decks, infer_conn=None, balanced=False, rf_conn=None):
    from .cards import CardTable
    from .decks import DeckStage
    from .env import TwoPlayerEnv
    from .infer import PolicyClient
    cards = CardTable()
    _X.update(cards=cards, env=TwoPlayerEnv(cards), stage=DeckStage.parse(decks, cards),
              player=player, opponent=opponent, agents={}, balanced=balanced, rf_conn=rf_conn,
              windows=_search_windows(),
              # (a tile search sends its battle copies' moves in many requests at once: rl/search.py)
              client=PolicyClient(infer_conn, slots=32 if ("+search" in player or "+choice" in player) else 1) if infer_conn is not None else None)


def _search_windows() -> dict | None:
    """The hindsight study's windows (tools/hindsight_study.py; EXAM_SEARCH_WINDOWS: a JSON file
    {game: {"from": tick, "to": tick, "plays": a recorded play_log}}): such a game is the recorded
    battle replayed up to "from", the agents taking over there; the examined player's searches run
    only before "to", and every move a search changed is kept in the row ("changed"). None: whole
    games, searches all game (the default)."""
    path = os.environ.get("EXAM_SEARCH_WINDOWS")
    if not path:
        return None
    import json
    with open(path, encoding="utf-8") as f:
        return {int(g): w for g, w in json.load(f).items()}


def _agent(spec, seed, role):
    # one agent per side, even when both sides are the same kind (rule-based agents keep state)
    a = _X["agents"].get((spec, role))
    if a is None:
        a = _X["agents"][(spec, role)] = load_agent(spec, _X["cards"], seed, _X["client"])
        for s in (getattr(a, "search", None), getattr(a, "choice", None)):
            if s is not None:
                # the opponent's unseen cards are guessed from the exam's decks (rl/search.py)
                st = _X["stage"]
                s.decks = [list(d.cards) for d in list(st.decks) + list(st.theirs)]
                s.cards = _X["cards"].playable_cards()
    if hasattr(a, "seed"):
        a.seed(seed)
    if getattr(a, "search", None) is not None:
        a.search.seed(seed)
    if getattr(a, "choice", None) is not None:
        a.choice.seed(seed + 1)
    return a


def _verdict(s, net: int, env=None, team: int = 0, confirm: int = 0):
    """The newest kept search row of s (popped) -> [its best move, its score minus the network's
    move's, that gap in standard errors of their paired difference], or None (no search ran).
    With `confirm` copies, a best move more than 2 standard errors ahead is checked again: the two
    moves alone, on fresh dice - the best of many noisy candidates is lucky by choice (12-15 smoke
    test: 30% of a won game's decisions flagged), a second look at just the two isn't. Its gap
    and standard errors are added: [..., gap again, standard errors again]."""
    if s is None or not s.rows:
        return None
    r = s.rows.pop()
    s.rows.clear()
    cands, sc = r["cands"], r["scores"]
    if net not in cands:
        return None
    i, b = cands.index(net), max(range(len(cands)), key=lambda k: sc[k])
    gap = sc[b] - sc[i]
    dse = r["dse"][b][i] if r.get("dse") else None
    z = gap / dse if dse and dse > 0 and dse != float("inf") else (0.0 if gap == 0 else None)
    out = [int(cands[b]), round(gap, 4), None if z is None else round(z, 2)]
    if confirm and z is not None and z > 2 and b != i:
        keep = s.cfg.copies
        s.cfg.copies = confirm
        try:
            sc2 = s._score(env, team, [cands[b], net])
        finally:
            s.cfg.copies = keep
        if sc2 is not None:
            g2 = sc2[0] - sc2[1]
            d2 = s.last_dse[0][1] if s.last_dse else None
            out += [round(g2, 4), round(g2 / d2, 2) if d2 and d2 != float("inf") else None]
    return out


def _judge(env, team: int, obs, mask, a: int, choice, search, confirm: int = 8) -> dict | None:
    """The searches' verdict on a decision whose move stays the network's own (+audit): the
    wait-vs-play search where a card can be played, the tile search where it plays one; with
    where it stood (tools/mistake_study.py sorts the mistakes by these)."""
    from .ahead import free_now
    from .env import PLAY_BASE
    from .search import choice_worth_searching
    out = {}
    if choice is not None and choice_worth_searching(mask):
        choice.choose(env, team, obs, mask, a)
        out["c"] = _verdict(choice, a, env, team, confirm)
    if search is not None and a >= PLAY_BASE:
        search.choose(env, team, obs, mask, a)
        out["t"] = _verdict(search, a, env, team, confirm)
    if not any(out.values()):
        return None
    b = env.battle
    mine = b.towers[3 * team].y if len(b.towers) == 6 else 0
    mid = (b.towers[0].y + b.towers[3].y) / 2 if len(b.towers) == 6 else 0
    ours = lambda u: (u.y - mid) * (mine - mid) > 0             # noqa: E731  (on this team's half)
    units = [u for u in b.units if not u.tower]
    return out | {"tick": b.tick, "elixir": round(free_now(b, team), 1), "net": int(a),
                  "hand": list(b.players[team].hand),
                  "enemies_here": sum(1 for u in units if u.team != team and ours(u)),
                  "mine_there": sum(1 for u in units if u.team == team and not ours(u)),
                  "crowns": b.crowns()[team], "lost": b.crowns()[1 - team]}


def _game(g: int) -> dict:
    from .agents import play_match
    from .env import ABILITY, ABILITY2, PLAY_BASE, TICK_MS
    from collections import Counter
    seed = BASE_SEED + g
    me = _agent(_X["player"], seed, "player")
    op = _agent(_X["opponent"], seed + 7, "opponent")
    opp = op
    if hasattr(op, "history"):                  # (RoyaleFish reads the battle's play history: a new one each battle)
        def opp(obs, mask, info):
            if op.history is not env.history:
                op.reset(env.history)
            return op(obs, mask, info)
    side = g % 2
    if getattr(op, "search", None) is not None or getattr(op, "choice", None) is not None:
        # (an opponent given searches too - "+choice" / "+search" in its spec - runs them as the
        # examined player's run: two searching AIs, 12-15 freeze check)
        from .search import choice_worth_searching as _worth

        def opp(obs, mask, info):
            a = op(obs, mask, info)
            if getattr(op, "choice", None) is not None and _worth(mask):
                a = op.choice.choose(env, 1 - side, obs, mask, a)
            if getattr(op, "search", None) is not None:
                a = op.search.choose(env, 1 - side, obs, mask, a)
            return a
    # the examined player's moves counted: plays (cards), waits (a sharper pick can get stuck waiting)
    count = {"plays": 0, "waits": 0, "ability": 0}
    search = getattr(me, "search", None)        # tile search (rl/search.py, "+search" in the spec)
    choice = getattr(me, "choice", None)        # move-choice search ("+choice"), before the tile search
    if choice is not None:
        from .search import choice_worth_searching
    # search helper processes ("+procs:N", rl/search_pool.py): the searches share their copies with them
    helpers = list(_X.get("helpers") or [])
    for s_ in (search, choice):
        if s_ is not None:
            s_.helpers = helpers
    win = (_X.get("windows") or {}).get(g)     # (hindsight study: a recorded battle taken over at win["from"])
    ahead = None
    if getattr(me, "ahead_lead", None):
        from .ahead import Ahead
        ahead = Ahead(me.ahead_lead, me, choice, search, seed + 2)
    fell, changed = [None], []                  # (the tick the examined player's first tower was seen down)

    audit, judged = getattr(me, "audit", False), []
    together = together_mode(me, choice, search)
    mix = together == "mix"                      # ("+together:mix": a batch only for a card - batch_now)
    live = getattr(me, "live", None)
    pending = [None]                             # (live: [ready tick, searched move] while it "thinks")
    lstat = {"searches": 0, "think_ticks": 0, "late_illegal": 0, "wait_over": 0, "dropped": 0, "short": 0,
             "early": 0, "late": 0, "card_to_wait": 0, "wait_to_card": 0, "mix_batch": 0}

    from .search import thinking_wait, trimmed_wait
    trim = bool(live and live.get("w"))          # (a searched wait counts from when its search began)
    drop = bool(live and live.get("e"))          # (the opponent playing a card throws a running search away)
    for s_ in (choice, search):
        if s_ is not None:
            s_.cfg.trim_waits, s_.cfg.drop_on_play = trim, drop
    # (searching from where the battle will be, "+live:...,a1"; set each game: a search is used again)
    aim = bool(live and live.get("a"))
    if choice is not None:
        choice.think = live.get("c", 0) if aim else 0
        choice.follow = live.get("t", 0) if aim and search is not None and (not together or mix) else 0
        choice.lead = 0
    if search is not None:
        search.think = live.get("t", 0) if aim else 0
        search.lead = 0
        # (one batch with its measured time "bN": its copies look ahead by that, as the delay charged)
        search.batch_think = live.get("b", 0) if aim and together else 0
    if together:
        from .search import choose_together
    # (user 2026-12-16) "v1": each search's thinking time drawn from measured ones (rl/think_clock.py,
    # ROYALE_THINK_TIMES), as a real game's vary; "r1": look-ahead aims at a rolling guess of it
    # (ThinkClock: the time 85% of the last 100 of that kind took; ROYALE_THINK_CLOCK keeps it between
    # sessions) instead of the fixed c / t / b; a search done before the time aimed at is held to it
    from .think_clock import ThinkClock, think_ticks, think_times
    vary = bool(live and live.get("v"))
    times = think_times() if vary else None
    vrng = random.Random(seed + 7)
    clock = None
    if live and live.get("r"):
        base = {"c": live.get("c", 0), "t": live.get("t", 0), "b": live.get("b") or max(live.get("c", 0), live.get("t", 0))}
        key = tuple(sorted(base.items()))
        if key not in _CLOCKS:
            _CLOCKS[key] = ThinkClock(base, path=os.environ.get("ROYALE_THINK_CLOCK"))
        clock = _CLOCKS[key]
    tms = {"c": [], "t": [], "b": []}           # (each search's own time, ms: the row's "think_ms")

    # ("m1", user 2026-12-16: real play) each search lets the battle run on for as long as it really took
    real = bool(live and live.get("m"))
    took = {"c": [], "t": [], "b": []}

    def draw(kind, fixed):
        if real and took.get(kind):
            return think_ticks(took[kind].pop(0))
        return think_ticks(vrng.choice(times[kind])) if vary and times.get(kind) else fixed

    def counted(obs, mask, info):
        b = env.battle
        if live is not None and pending[0] is not None:
            ready, move, began, seen = pending[0]
            if drop and len(b.played[1 - side]) > seen:
                lstat["dropped"] += 1            # (the opponent played a card meanwhile: a new decision)
                move = None
            elif b.tick < ready:
                return thinking_wait(mask, ready - b.tick)    # (still thinking: the battle goes on)
            pending[0] = None
            if move is not None and trim and move < ABILITY:
                move = trimmed_wait(mask, move, b.tick - began)
                if move is None:                 # (the wait is over already: a new decision)
                    lstat["wait_over"] += 1
            if move is not None and mask[move]:
                if move >= PLAY_BASE:
                    count["plays"] += 1
                elif move < ABILITY:
                    count["waits"] += 1
                elif move in (ABILITY, ABILITY2):
                    count["ability"] += 1
                return move
            lstat["late_illegal"] += move is not None    # (no longer legal when ready: a new decision)
        a = me(obs, mask, info)
        if True:                                 # (also paused: each search's time goes in the row)
            n0 = (choice.stats["searched"] if choice is not None else 0,
                  search.stats["searched"] if search is not None else 0, search.stats.get("extra", 0) if search is not None else 0)
        if audit:
            judged.append(_judge(env, side, obs, mask, a, choice, search, audit))
        if fell[0] is None and b.crowns()[1 - side] > 0:
            fell[0] = b.tick
        on = (win is None or b.tick < win["to"]) and ahead is None and not audit
        if ahead is not None:
            a = ahead.decide(env, side, mask, a)
        a0 = a
        tog = batch_now(together, a)             # (this decision: one batch, or the searches in turn)
        gc = gt = gb = 0
        if clock is not None:                    # ("r1": the rolling guesses of the thinking times)
            gc, gt, gb = clock.guess("c"), clock.guess("t"), clock.guess("b")
        if on and live is not None and short_wait(live, a, tog, {"c": gc, "b": gb} if clock is not None and live.get("s") == 2 else None):
            on = False                           # ("s1": a wait shorter than the thinking time - no search)
            lstat["short"] += 1
        if on and clock is not None and aim:      # ("r1": look ahead by the rolling guesses)
            if choice is not None:
                choice.think = gc
                choice.follow = gt if search is not None and not tog else 0
            if search is not None:
                search.think = gt
                search.batch_think = gb if tog else 0
        tc0 = time.perf_counter()
        n_ms = {k_: len(v_) for k_, v_ in tms.items()}
        x0 = search.stats.get("extra_s", 0.0) if search is not None else 0.0
        if search is not None:
            search.batch_parts = (False, False)  # (set by choose_together: which searches its batch ran)
        if on and tog:
            a = choose_together(choice, search, env, side, obs, mask, a)
            lstat["mix_batch"] += mix
        elif on and choice is not None and choice_worth_searching(mask):
            a = choice.choose(env, side, obs, mask, a)
        a1 = a
        tc1 = tt1 = time.perf_counter()
        if on and search is not None and not tog:
            if aim:                              # (its thinking starts when the move-choice search's is over)
                search.lead = (choice.think if choice is not None else 0) * ((choice.stats["searched"] if choice is not None else 0) - n0[0])
            a = search.choose(env, side, obs, mask, a)
            tt1 = time.perf_counter()
        dc = (choice.stats["searched"] if choice is not None else 0) - n0[0]
        dt = (search.stats["searched"] if search is not None else 0) - n0[1]
        nx = (search.stats.get("extra", 0) if search is not None else 0) - n0[2]
        if on and a != a0:                       # (what the searches turned the network's move into)
            lstat["card_to_wait"] += a0 >= PLAY_BASE and a < PLAY_BASE      # (a wait, save-up or the ability)
            lstat["wait_to_card"] += a0 < PLAY_BASE and a >= PLAY_BASE
        if tog:
            bk_, _ = batch_charge({}, *search.batch_parts)
            if bk_:
                xs = (search.stats.get("extra_s", 0.0) - x0) if nx else 0.0
                tms[bk_].append(round((tc1 - tc0 - xs) * 1000))
                if nx:
                    tms["t"].append(round(xs * 1000 / nx))
        else:
            if dc:
                tms["c"].append(round((tc1 - tc0) * 1000))
            if dt:
                tms["t"].append(round((tt1 - tc1) * 1000))
        if win is not None and a != a0:
            changed.append([b.tick, int(a0), int(a1), int(a), list(b.players[side].hand)])
        if real:                                 # ("m1": this decision's own search times)
            for k_ in took:
                took[k_] = list(tms[k_][n_ms[k_]:])
        if live is not None:
            r_ = clock is not None and aim       # (aimed at the rolling guesses: the plan is theirs)
            if tog:                         # (one batch: the longer of the two, plus any extra tile search;
                # "bN" (2026-12-16): a batch's own measured time - it does more work than either search alone)
                # (12-16: charged for the searches the batch ran - batch_charge)
                bk, fb = batch_charge(live, *search.batch_parts)
                act_b = draw(bk, fb) if fb else 0
                act_x = [draw("t", live.get("t", 0)) for _ in range(nx)]
                plan = (({"b": gb, "c": gc, "t": gt}[bk] if r_ else fb) if fb else 0) + nx * (gt if r_ else live.get("t", 0))
                act = act_b + sum(act_x)
                seen_k = ([(bk, act_b)] if fb else []) + [("t", x) for x in act_x]
            else:
                act_c = [draw("c", live.get("c", 0)) for _ in range(dc)]
                act_t = [draw("t", live.get("t", 0)) for _ in range(dt)]
                plan = dc * (gc if r_ else live.get("c", 0)) + dt * (gt if r_ else live.get("t", 0))
                act = sum(act_c) + sum(act_t)
                seen_k = [("c", x) for x in act_c] + [("t", x) for x in act_t]
            if clock is not None:
                for k_, x_ in seen_k:
                    clock.add(k_, x_)
            # (looking ahead, a search done early holds its move to the moment it aimed at; late: it lands late)
            d = max(act, plan) if aim else act
            if aim and act:
                lstat["early"] += act < plan
                lstat["late"] += act > plan
            if d > 0:
                lstat["searches"] += 1
                lstat["think_ticks"] += d
                pending[0] = (b.tick + d, int(a), b.tick, len(b.played[1 - side]))
                return thinking_wait(mask, d)
        if a >= PLAY_BASE:
            count["plays"] += 1
        elif a < ABILITY:
            count["waits"] += 1
        elif a in (ABILITY, ABILITY2):
            count["ability"] += 1               # (a champion's or hero's button pressed)
        return a

    rec = _recorder(g, side)                     # (EXAM_RECORD: the battle written for the viewer)
    decks = draw_decks(_X["stage"], g, side, _X["balanced"], is_frozen(_X["opponent"]))     # (the examined player's deck at `side`)
    env = _X["env"]
    for attempt in range(3):                    # a battle whose backend died is played again
        count.update(plays=0, waits=0, ability=0)
        fell[0] = None
        changed.clear()
        judged.clear()
        pending[0] = None
        for s_ in (search, choice):
            if s_ is not None:
                s_.log = []                      # ("L1": this game's searches, the row's "slog")
        lstat.update(searches=0, think_ticks=0, late_illegal=0, wait_over=0, dropped=0, short=0, early=0, late=0,
                     card_to_wait=0, wait_to_card=0, mix_batch=0)
        for v_ in tms.values():
            v_.clear()
        before = dict(search.stats) if search is not None else None
        before_c = dict(choice.stats) if choice is not None else None
        before_s = {k: dict(getattr(s_, "sure", {})) for k, s_ in (("search_sure", search), ("choice_sure", choice)) if s_ is not None}
        # (an opponent's own searches, when its spec has them: how many it ran this game)
        before_o = {k: getattr(op, k).stats["searched"] for k in ("search", "choice") if getattr(op, k, None) is not None}
        if hasattr(me, "_next_ms"):
            me._next_ms = 0                     # (play_match does this for the agents it is given)
        start = {"plays": [tuple(p) for p in win["plays"]], "until": win["from"]} if win else None
        if ahead is not None:
            ahead.plan = None
            ahead.stats = dict.fromkeys(ahead.stats, 0)
        w, _ = play_match(*((counted, opp) if side == 0 else (opp, counted)), env=env, decks=decks, seed=seed,
                          start=start, on_step=_steps(ahead, side, rec))
        if not env.battle.crashed:
            break
    else:
        raise RuntimeError(f"exam game {g}: the battle backend died 3 times")
    if rec is not None:
        rec.done(env)
    if clock is not None and clock.path:
        clock.save()                            # (the guesses carry over to the next session)
    labels = [d.label or d.source for d in env.decks]
    # measured only: the elixir each side held on average and wasted at a full bar (own, opponent's),
    # how the battle ended and its length in seconds
    end = env.end_summary(side) if env.battle is not None else None
    return {"game": g, "side": side, "won": w == side, "lost": w == 1 - side, "draw": w is None,
            "deck": labels[side], "opp_deck": labels[1 - side], "crowns": env.battle.crowns() if env.battle else None,
            # (a "families" exam: the list played inside the deck's family)
            **({"list": env.decks[side].name} if getattr(env.decks[side], "name", "") else {}),
            "plays": count["plays"], "waits": count["waits"], "ability": count["ability"], "fell": fell[0],
            **({"changed": changed, "start_matched": env.start_matched} if win is not None else {}),
            **({"ahead": dict(ahead.stats)} if ahead is not None else {}),
            **({"audit": [j for j in judged if j is not None]} if audit else {}),
            **({"live": dict(lstat)} if live is not None else {}),
            **({"slog": {k: s_.log for k, s_ in (("tile", search), ("choice", choice)) if s_ is not None and s_.log}}
               if any(s_ is not None and getattr(s_, "log", None) for s_ in (search, choice)) else {}),
            **({"think_ms": {k: list(v) for k, v in tms.items()}} if any(tms.values()) else {}),
            # (EXAM_KEEP_PLAYS: the battle's plays, for replaying it: None when it can't be replayed)
            **({"play_log": env.play_log if env.play_log_whole else None} if os.environ.get("EXAM_KEEP_PLAYS") else {}),
            **({"held": end["held"], "leak": end["leak"], "how": end["how"],
                "secs": round(env.battle.tick * TICK_MS / 1000, 1),
                # crown-tower health left (own, opponent's) and the examined player's plays by card
                "tower_hp": [round(env.battle.tower_fraction(t), 3) for t in (side, 1 - side)],
                # (every card of the deck, 0 for one never played: its kind is told from them, _rules)
                "cards": dict.fromkeys(env.decks[side].cards, 0) | Counter(c for _, c, _ in env.battle.played[side])} if end else {})} | (
        {"search": {k: round(v - before.get(k, 0), 2) for k, v in search.stats.items()}} if search is not None else {}) | (
        {"choice": {k: round(v - before_c.get(k, 0), 2) for k, v in choice.stats.items()}} if choice is not None else {}) | (
        # (how sure the network was at the searches, rl/search.py TileSearch.sure)
        {k: {kk: v - before_s[k].get(kk, 0) for kk, v in getattr(s_, "sure", {}).items()}
         for k, s_ in (("search_sure", search), ("choice_sure", choice)) if s_ is not None and getattr(s_, "sure", None)}) | (
        {"opp_searched": {k: getattr(op, k).stats["searched"] - v for k, v in before_o.items()}} if before_o else {})


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _worker(conn, infer_conn, player, opponent, decks, games, balanced=False, rf_conn=None, helpers=()):
    """An exam worker: play its share of the games, sending each result as it is done. helpers: the
    work pipes of its search helper processes ("+procs:N", rl/search_pool.py)."""
    import signal
    # Ctrl+C reaches every process in the window: the exam (or the training run it belongs to)
    # stops its workers itself, so one dying on its own isn't taken for a failed exam
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _init(player, opponent, decks, infer_conn, balanced, rf_conn)
        _X["helpers"] = list(helpers)
        for g in games:
            conn.send(("row", _game(g)))
        conn.send(("done", None))
    except Exception as e:                              # noqa: BLE001 (reported to the exam)
        try:
            conn.send(("err", f"{type(e).__name__}: {e}"))
        except (OSError, ValueError):
            pass
    finally:
        for h in _X.get("helpers", ()):
            try:
                h.send(None)                    # (its helpers end too)
            except (OSError, ValueError):
                pass
        if "env" in _X:
            _X["env"].close()
        if _X.get("client") is not None:
            _X["client"].close()


class ExamStopped(Exception):
    """The exam was called off (the training run it belongs to is stopping)."""


def scored(run_dir, opponent: str | None = None, decks: str | None = None) -> set:
    """The file names of the snapshots already in a run's exam.jsonl (by name: the paths recorded
    may be relative or absolute), against `opponent` and with `decks` (any when None)."""
    import json
    from pathlib import Path
    log = Path(run_dir) / "exam.jsonl"
    if not log.exists():
        return set()
    out = set()
    for ln in log.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        e = json.loads(ln)
        if ((opponent is None or e.get("opponent", "heuristic") == opponent)
                and (decks is None or e.get("decks", "mirror:Hog 2.6 Cycle") == decks)):
            out.add(Path(e["player"]).name)
    return out


def _rules(rows) -> dict:
    """{kind of deck: [score, games]} of the examined player's decks, for battles with real players' decks."""
    from .decks import HUMAN_LABEL
    if not any(r.get("deck") == HUMAN_LABEL for r in rows):
        return {}
    from .deck_names import count_rules
    return {k: [round(v[0], 1), v[1]] for k, v in sorted(count_rules(rows).items())}


def scored_specs(run_dir, opponent: str) -> dict:
    """{snapshot file name: the deck specs it was examined with against `opponent`} (exam.jsonl)."""
    import json
    from pathlib import Path
    log = Path(run_dir) / "exam.jsonl"
    out: dict = {}
    for ln in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []):
        if ln.strip():
            e = json.loads(ln)
            if e.get("opponent", "heuristic") == opponent:
                out.setdefault(Path(e["player"]).name, set()).add(e.get("decks", "mirror:Hog 2.6 Cycle"))
    return out


def record(res: dict, run_dir, log: str = "exam.jsonl"):
    """Append an exam result to the run's exam.jsonl (what the viewer and tools/exam.py read; `log`:
    another file, the yardstick's rf_exam.jsonl)."""
    import json
    import time
    from pathlib import Path
    with (Path(run_dir) / log).open("a", encoding="utf-8") as f:
        f.write(json.dumps(res | {"time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def watch_run(run_dir, pipes, stop, decks: str = "mirror:Hog 2.6 Cycle", games: int = 200, workers: int = 2,
              opponent="heuristic", report=print, since=None, balanced=False, between=None, pick=None, ahead=None):
    """Score every snapshot of a run as it appears, newest first (so the score shown is current;
    older ones are filled in afterwards), on a running policy server. Until `stop` is set.
    opponent / decks: a player spec / deck spec, or a function giving it (read before each exam:
    the curriculum moves on). since: a function giving the first update whose snapshots count
    (older ones are skipped: the snapshots of an earlier stage). balanced: a bool or a function
    giving it (see the top). Each snapshot is examined on the deck lists it trained with
    (rl.decks.era_spec: the spec as it was at its update, tagged with that deck era), so a change
    to the lists doesn't send the older snapshots back for another exam. between: called whenever
    no stage exam is left to run and after each one (the RoyaleFish yardstick, yardstick()).
    ahead: called before each stage exam and each `between`, whether it played anything (then again, until it has nothing left).
    pick: how both sides' moves are picked ("split0.1": as the AI plays for real, stage 8 on; None
    or "": sampled as in training), or a function giving it; a bot opponent plays as it does. The
    result keeps the plain names (what the viewer, the stage check and scored_specs go by) and
    says the pick in "pick". A snapshot with an averaged copy (rl.averaged) plays as that copy, and
    the result says so in "averaged"."""
    import re
    from pathlib import Path
    from .averaged import plays_as
    from .decks import era_spec
    run = Path(run_dir)
    deck_spec = decks
    while not stop.is_set():
        if ahead is not None and ahead():
            continue
        opp = opponent() if callable(opponent) else opponent
        decks = deck_spec() if callable(deck_spec) else deck_spec
        first = since() if since else 0
        even = balanced() if callable(balanced) else balanced
        how = (pick() if callable(pick) else pick) or ""
        at = lambda who: f"{who}@{how}" if how and str(who).endswith(".pt") else str(who)   # noqa: E731
        done = scored_specs(run, opp)

        def update_of(p):
            m = re.search(r"snap_0*(\d+)", p.name)
            return int(m.group(1)) - 1 if m else -1         # snap_N is saved after update N-1

        spec_of = lambda s: era_spec(decks, update_of(s))   # noqa: E731 (its own era's lists)
        todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True)
                if spec_of(s) not in done.get(s.name, ()) and update_of(s) >= first]
        # half-done exams (from before a restart): a matching one goes first, the rest are stale
        pdir = run / "exam_partial"
        keep = {s.stem + "_" + partial_key(at(plays_as(s)), at(opp), spec_of(s), games, even) + ".jsonl": s for s in todo}
        for f in (list(pdir.glob("*.jsonl")) if pdir.exists() else []):
            if f.name not in keep:
                f.unlink(missing_ok=True)
        resumable = [keep[f.name] for f in (pdir.glob("*.jsonl") if pdir.exists() else []) if f.name in keep]
        if resumable:
            todo = [max(resumable, key=update_of)] + [s for s in todo if s not in resumable]
        if not todo:
            _progress(run, {"waiting": True, "opponent": opp, "decks": decks})    # for the next snapshot
            if between is None or not between():
                stop.wait(30)
            continue
        spec, player = spec_of(todo[0]), plays_as(todo[0])
        partial = pdir / (todo[0].stem + "_" + partial_key(at(player), at(opp), spec, games, even) + ".jsonl")
        clock = {"started": time.time()}
        tell = lambda n: _progress(run, {"player": todo[0].name, "opponent": opp, "decks": spec, "games": games,  # noqa: E731
                                         "done": n, "started": clock["started"]})
        try:
            res = exam(at(player), at(opp), spec, games, workers, pipes=pipes, stop=stop, progress=tell, balanced=even,
                       partial=partial, clock=clock)
        except ExamStopped:
            _progress(run, None)
            return
        res["seconds"] = round(time.time() - clock["started"])   # how long it took, resumed or not (the viewer's estimates)
        if how:
            res.update(player=str(todo[0]), opponent=opp, pick=how)
        if player != todo[0]:
            res.update(player=str(todo[0]), averaged=True)
        record(res, run)
        partial.unlink(missing_ok=True)
        report(res)


def pairs_of(partial) -> list:
    """[pairs, the sum of their mean scores, the sum of those squared] of a finished balanced match's file: each two decks' two
    battles, the players changing places, count as one (a lopsided pairing gives 1 and 0: that is no luck, and isn't counted as any)."""
    import json
    by, seen = defaultdict(list), set()
    for ln in partial.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if r["game"] not in seen:
            seen.add(r["game"])
            by[r["game"] // 2].append(r["won"] + 0.5 * r["draw"])
    m = [sum(v) / 2 for v in by.values() if len(v) == 2]
    return [len(m), sum(m), sum(x * x for x in m)]


YARD_LOG = "rf_exam.jsonl"
HELD_LOG = "held_exam.jsonl"            # (on the human decks training never uses: rl.decks "human:held")


def yardstick(run_dir, pipes, stop, opponent: str, decks: str, games: int, workers: int, every: int,
              first: int = 0, chunk: int = 40, log: str = YARD_LOG, pick: str = "", against_itself: bool = False,
              begun=None) -> bool:
    """A match apart from the stage's exams, to measure against something outside the run: the
    newest snapshot of a run saved at a multiple of `every` updates (from update `first`) that
    `log` (rf_exam.jsonl) doesn't have yet plays `opponent` ("royalefish:<model>") on `decks` ("vs:its
    decks/the opponent's", every pairing once a side). At most `chunk` battles a call (the match
    goes on at the next call, from exam_partial_rf/ - as after a restart, and before a newer snapshot's), so a new snapshot's
    stage exam never waits for more than those -> whether any were played. While it runs
    exam_now.json still says the stage's exams are waiting (it isn't one), with the match's progress. pick: as
    watch_run's, for both sides. against_itself: the opponent is the snapshot, its averaged copy plays (one without a copy is
    left out), every two decks twice with the players changing places, other decks for each snapshot; its result has "pairs", what
    rl.averaged.judge adds up. begun: called when there is something to play, right before it is."""
    import json
    import re
    from pathlib import Path
    from .averaged import plays_as
    run = Path(run_dir)
    if every <= 0 or stop.is_set():
        return False
    no = lambda p: int(re.search(r"snap_0*(\d+)", p.name).group(1))    # noqa: E731
    at = lambda who: f"{who}@{pick}" if pick and str(who).endswith(".pt") else str(who)     # noqa: E731
    kept, done = run / log, set()
    for ln in (kept.read_text(encoding="utf-8").splitlines() if kept.exists() else []):
        try:
            done.add(Path(json.loads(ln)["player"]).name)
        except (ValueError, KeyError):
            pass
    todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True)
            if no(s) % every == 0 and no(s) - 1 >= first and s.name not in done and not (against_itself and plays_as(s) == s)]
    pdir = run / ("exam_partial_rf" if log == YARD_LOG else "exam_partial_" + log.split("_")[0])
    if not todo:
        return False
    # (one already begun is finished before a newer one starts: until 2026-12-26 the next snapshot due threw
    # its battles away, and with little time between the stage's exams none might ever have been finished)
    foe = lambda p: str(p) if against_itself else opponent      # noqa: E731
    name_of = lambda p: p.stem + "_" + partial_key(at(plays_as(p)), at(foe(p)), decks, games, True, YARD_FILES) + ".jsonl"  # noqa: E731
    snap = next((p for p in todo if (pdir / name_of(p)).exists()), todo[0])
    partial, player, opponent = pdir / name_of(snap), plays_as(snap), foe(snap)
    for f in (list(pdir.glob("*.jsonl")) if pdir.exists() else []):
        if f.name != partial.name:
            f.unlink(missing_ok=True)
    clock = {"started": time.time()}
    tell = lambda n: _progress(run, {"waiting": True, "yardstick": {"player": snap.name, "games": games, "done": n, "log": log,  # noqa: E731
                                                                    "started": clock["started"]}})
    if begun is not None:
        begun()
    try:
        res = exam(at(player), at(opponent), decks, games, workers, pipes=pipes, stop=stop, progress=tell,
                   balanced=against_itself or decks.startswith("vs:"), partial=partial, clock=clock, limit=chunk,
                   **({"first": no(snap) // every * games} if against_itself else {}))
    except ExamStopped:
        return False
    if res is None:                             # (more of it left: on at the next call)
        return True
    res["seconds"] = round(time.time() - clock["started"])
    if pick:
        res.update(player=str(snap), opponent=opponent, pick=pick)
    if player != snap:
        res.update(player=str(snap), averaged=True)
    if against_itself:
        res["pairs"] = pairs_of(partial)
    record(res, run, log)
    partial.unlink(missing_ok=True)
    return True


def _progress(run, state):
    """runs/<name>/exam_now.json: the exam in progress (snapshot, opponent, battles done of all,
    start time), or {"waiting": true} while there is no new snapshot to examine; "time" says
    when it was last written (at least every 30 s), so a reader can tell a stopped run's
    leftover. For the viewer's estimate of when the next result comes. None removes it."""
    import json
    import os
    path = run / "exam_now.json"
    try:
        if state is None:
            path.unlink(missing_ok=True)
            return
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(state | {"time": time.time()}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:                                 # (Windows: the viewer has it open) next time, then
        pass


def _policy_server(player, opponent, iconns):
    """The policy server (a thread) answering the pipes in iconns for the two players' saved policies."""
    import torch
    from .cards import CardTable
    from .env import Vocab
    from .infer import PolicyServer
    from .model import ClashNet
    from .nets import is_sym, net_for
    vocab = Vocab(CardTable())
    make = lambda: ClashNet(len(vocab.units), len(vocab.cards))         # noqa: E731
    sym = None                              # (the first player that is a rl.symnet.SymNet: the server is made for its kind,
    #                                         and one of the other kind answers by itself: rl.infer PolicyServer._other)
    # a saved policy with the attention core (rl.model.Core): every network of the server gets one
    # (a policy without it then plays with a zero core: the same moves), so the copies line up
    for spec in (player, opponent):
        path = policy_spec(spec)[0]
        if path.endswith(".pt") and os.path.exists(path):
            st = torch.load(path, map_location="cpu", weights_only=False)
            keys = st.get("net", st) if isinstance(st, dict) else st
            if is_sym(st):
                sym = sym or st
                continue
            if any(k.startswith("core.") for k in keys):
                ClashNet.use_core = True
            if any(k.startswith("slots.") for k in keys):      # (the shared slot scorer: likewise, off for one without)
                ClashNet.use_slots = True
            if "sym_on" in keys and float(keys["sym_on"]) > 0:   # (the symmetric network: every network
                ClashNet.symmetric = True                          # reads both halves, sym_on picks the answer)
            if "canon_on" in keys and float(keys["canon_on"]) > 0:   # (the one-pass symmetric network: every
                ClashNet.canonical = True                              # network turns, canon_on picks the answer)
    server = PolicyServer(lambda: iconns, make if sym is None else lambda: net_for(sym),
                          device="cuda" if torch.cuda.is_available() else "cpu")
    server.prepare()                        # the saved policy's moves through a recorded graph
    server.start()
    return server


class _Recorder:
    """EXAM_RECORD (user 2026-12-16): an exam game written for the viewer as training's --watch battles are
    (rl/replay.BattleWriter: a frame at least every 4 ticks, env.max_run / on_run - battle copies drop those),
    one file per game, all kept: tools/viewer.py --run <the folder's parent>."""

    def __init__(self, folder, g, side):
        from pathlib import Path
        from .replay import BattleWriter
        self.w, self.side, self.battle = BattleWriter(Path(folder), tag=f"g{g:04d}_", keep=None), side, None

    def step(self, env):
        if env.battle is not self.battle:       # (a new battle - a retried one starts its file again)
            self.battle = env.battle
            me, op = _X["player"], _X["opponent"]
            name = lambda s: ("RoyaleFish" if s.startswith("royalefish:") else
                              os.path.basename(policy_spec(search_parts(s)[0])[0]).removesuffix(".pt")
                              + (" (searching)" if "+search" in s or "+choice" in s else ""))
            names = [name(me), name(op)] if self.side == 0 else [name(op), name(me)]
            self.w.start(env, {"names": names, "decks": [getattr(env.decks[t], "name", "") or env.decks[t].label
                                                         or env.decks[t].source for t in (0, 1)]})
            env.max_run, env.on_run = 4, (lambda: self.w.frame(env))
        self.w.frame(env)

    def done(self, env):
        self.w.end_battle(env)
        env.max_run = env.on_run = None


def _recorder(g, side):
    folder = os.environ.get("EXAM_RECORD")
    return _Recorder(folder, g, side) if folder else None


def _steps(ahead, side, rec=None):
    """play_match's on_step: rl/ahead.py's and the recorder's (EXAM_RECORD), or None."""
    fns = ([lambda e: ahead.step(e, side)] if ahead is not None else []) + ([rec.step] if rec is not None else [])
    if not fns:
        return None

    def step(e):
        for f in fns:
            f(e)
    return step


def _run_games(player, opponent, decks, games, workers, pipes=None, stop=None, progress=None, balanced=False,
               on_row=None) -> list:
    """Play the games (a count: games 0..games-1, or a list of game numbers) in `workers`
    processes. pipes: run on a policy server that is already running (the training run's), by
    adding the workers' pipes to this list it serves; otherwise the exam starts its own. stop: a
    threading.Event that calls the exam off (ExamStopped). progress: called with the number of
    games done after each one; on_row: with each game's result as it comes."""
    if mp.parent_process() is not None:
        # (a script that calls this at its top level, without `if __name__ == "__main__":`, runs
        # again in every worker it starts on Windows: 12-15 freeze check)
        raise RuntimeError("_run_games was called inside an exam worker: the calling script needs "
                           "`if __name__ == \"__main__\":` around its top-level code")
    numbers = list(range(games)) if isinstance(games, int) else list(games)
    workers = max(1, min(workers, len(numbers)))
    from multiprocessing.connection import wait
    from .infer import raise_priority, worker_environment
    worker_environment()
    if pipes is None:
        raise_priority()
    ctx = mp.get_context("spawn")
    procs, conns, iconns, rconns = [], [], [], []
    rf = opponent.startswith("royalefish:")     # (its moves: an RF server of the exam's own, below)
    n_help = int(search_parts(player)[1].get("procs") or 1) if "+procs" in player else 0
    hprocs = []                                 # (search helper processes: rl/search_pool.py, "+procs:N")
    for k in range(workers):
        parent, child = ctx.Pipe()
        iparent, ichild = ctx.Pipe()
        rparent, rchild = ctx.Pipe() if rf else (None, None)
        share = numbers[k::workers]
        hwork = []
        for _ in range(n_help):
            from .search_pool import helper_main
            wparent, wchild = ctx.Pipe()
            hiparent, hichild = ctx.Pipe()
            hp = ctx.Process(target=helper_main, args=(wchild, hichild), daemon=True)
            hp.start()
            wchild.close()
            hichild.close()
            hprocs.append(hp)
            hwork.append(wparent)
            iconns.append(hiparent)             # (the policy server answers the helpers too)
        p = ctx.Process(target=_worker, args=(child, ichild, player, opponent, decks, share, balanced, rchild, hwork),
                        daemon=True)
        p.start()
        child.close()
        ichild.close()
        for w in hwork:
            w.close()                           # (the worker has its own ends)
        if rf:
            rchild.close()
            rconns.append(rparent)
        procs.append(p)
        conns.append(parent)
        iconns.append(iparent)
    server = rf_server = None
    if rf:
        import torch
        from .royalefish import RFServer
        rf_server = RFServer(lambda: rconns, opponent.partition(":")[2], "cuda" if torch.cuda.is_available() else "cpu")
        rf_server.start()
    if pipes is not None:
        pipes.extend(iconns)                    # the running server picks them up on its next round
    elif any(s != "heuristic" and not s.startswith(("random", "royalefish:")) for s in (player, opponent)):
        server = _policy_server(player, opponent, iconns)
    rows, open_ = [], set(range(workers))
    try:
        while open_:
            if stop is not None and stop.is_set():
                raise ExamStopped()
            for c in wait([conns[k] for k in open_], timeout=2.0):
                k = conns.index(c)
                try:
                    kind, payload = c.recv()
                except (EOFError, OSError):
                    kind, payload = "err", "its process ended"
                if kind == "row":
                    rows.append(payload)
                    if on_row is not None:
                        on_row(payload)
                    if progress is not None:
                        progress(len(rows))
                elif kind == "done":
                    open_.discard(k)
                else:
                    raise RuntimeError(f"exam worker {k}: {payload}")
            for k in list(open_):
                if not procs[k].is_alive() and not conns[k].poll():
                    raise RuntimeError(f"exam worker {k}: its process ended")
    finally:
        if server is not None:
            server.stop()
        if rf_server is not None:
            rf_server.stop()
        if stop is not None and stop.is_set():
            for p in procs:                     # called off: don't wait for the battles to end
                p.kill()
        for p in procs:
            p.join(5)
            if p.is_alive():
                p.kill()
        for p in hprocs:
            p.join(5)
            if p.is_alive():
                p.kill()
        if pipes is not None:
            for c in iconns:
                if c in pipes:
                    pipes.remove(c)
                c.close()
        for c in rconns:
            c.close()
    return sorted(rows, key=lambda r: r["game"])


def exam(player: str, opponent: str = "heuristic", decks: str = "mirror:Hog 2.6 Cycle", games: int = 200,
         workers: int = 4, pipes=None, stop=None, progress=None, balanced: bool = False, partial=None,
         clock=None, limit=None, first: int = 0) -> dict:
    """Score `player` against `opponent` over the fixed games. Draws count half. pipes / stop /
    progress: see _run_games; balanced: see the top. partial: a file (see the top) the games are
    written to as they end, and read back first: those already there aren't played again. clock:
    {"started": time}, moved back by the time the earlier part took (so a resumed exam's pace and
    duration are its whole own). limit (with partial): play at most this many of the games still
    missing; with more than that missing -> None (the rest another time, from the partial file). first:
    its games are first .. first + games - 1 (other games than the exams' own: other decks drawn)."""
    import json
    rows, spent = [], 0.0
    if partial is not None:
        from pathlib import Path
        partial = Path(partial)
        if partial.exists():
            seen = set()
            text = partial.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):
                with partial.open("a", encoding="utf-8") as f:
                    f.write("\n")                   # (a line cut short: the next ones start on their own)
            for ln in text.splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue                        # (a line cut short when the run stopped)
                if isinstance(r.get("game"), int) and first <= r["game"] < first + games and r["game"] not in seen:
                    seen.add(r["game"])
                    rows.append(r)
                    spent = max(spent, float(r.get("elapsed", 0.0)))
        partial.parent.mkdir(exist_ok=True)
    if clock is not None:
        clock["started"] -= spent
    t0 = clock["started"] if clock is not None else time.time() - spent
    have = {r["game"] for r in rows}
    resumed = len(rows)

    def keep(r):
        if partial is not None:
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r | {"elapsed": round(time.time() - t0, 1)}) + "\n")

    if progress is not None:
        progress(len(rows))
    todo = [g for g in range(first, first + games) if g not in have]
    if limit is not None and partial is not None and len(todo) > limit:
        _run_games(player, opponent, decks, todo[:limit], workers, pipes, stop,
                   (lambda n: progress(resumed + n)) if progress is not None else None, balanced, keep)
        return None
    if todo:
        rows += _run_games(player, opponent, decks, todo, workers, pipes, stop,
                           (lambda n: progress(resumed + n)) if progress is not None else None, balanced, keep)
    rows = sorted(rows, key=lambda r: r["game"])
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
    by_list = defaultdict(lambda: [0.0, 0])     # ("families": each list's own [score, games])
    for r in rows:
        if r.get("list"):
            by_list[r["list"]][0] += r["won"] + 0.5 * r["draw"]
            by_list[r["list"]][1] += 1
    return ({"player": player, "opponent": opponent, "decks": decks, "games": games, "wins": wins, "losses": losses,
            "draws": draws, "score": round(score, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "by_matchup": {k: round(v[0] / v[1], 3) for k, v in sorted(by_deck.items())}}
            | ({"by_list": {k: [round(v[0], 1), v[1]] for k, v in sorted(by_list.items())}} if by_list else {})
            # (real players' decks: by their kind, [score, games]; exams up to run5's 525 have broad types here, "by_kind")
            | ({"by_rule": rules} if (rules := _rules(rows)) else {})
            | ({"plays": round(sum(r["plays"] for r in rows) / len(rows), 1),
                "waits": round(sum(r["waits"] for r in rows) / len(rows), 1)}
               if rows and all("plays" in r for r in rows) else {})
            | ({"held": [round(sum(r["held"][i] for r in rows) / len(rows), 2) for i in (0, 1)],
                "leak": [round(sum(r["leak"][i] for r in rows) / len(rows), 2) for i in (0, 1)],
                "secs": round(sum(r["secs"] for r in rows) / len(rows), 1)}
               if rows and all("held" in r for r in rows) else {})
            | ({"search": {k: round(sum(r["search"][k] for r in rows if "search" in r), 1) for k in rows[0]["search"]}}
               if rows and "search" in rows[0] else {})
            | ({"choice": {k: round(sum(r["choice"][k] for r in rows if "choice" in r), 1) for k in rows[0]["choice"]}}
               if rows and "choice" in rows[0] else {})
            | ({"balanced": True} if balanced else {}) | ({"resumed": resumed} if resumed else {}))
