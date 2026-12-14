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
off unless asked; needs the TCP engine host).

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
    spec, _, search = spec.partition("+search")
    path, how = policy_spec(spec)
    agent = RemoteAgent(client, path, greedy=how)
    if _:
        from .search import SearchConfig, TileSearch
        agent.search = TileSearch(client, path, SearchConfig.parse(search.lstrip(":")))
    return agent


def policy_spec(spec: str):
    """A saved policy's spec -> (its path, how its moves are picked: rl.model.pick_how)."""
    spec = spec.partition("+search")[0]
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
    opponent's that isn't frozen - taken in turn inside its family, a step on every round."""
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
              # (a tile search sends its battle copies' moves in many requests at once: rl/search.py)
              client=PolicyClient(infer_conn, slots=32 if "+search" in player else 1) if infer_conn is not None else None)


def _agent(spec, seed, role):
    # one agent per side, even when both sides are the same kind (rule-based agents keep state)
    a = _X["agents"].get((spec, role))
    if a is None:
        a = _X["agents"][(spec, role)] = load_agent(spec, _X["cards"], seed, _X["client"])
        if getattr(a, "search", None) is not None:
            # the opponent's unseen cards are guessed from the exam's decks (rl/search.py)
            st = _X["stage"]
            a.search.decks = [list(d.cards) for d in list(st.decks) + list(st.theirs)]
            a.search.cards = _X["cards"].playable_cards()
    if hasattr(a, "seed"):
        a.seed(seed)
    if getattr(a, "search", None) is not None:
        a.search.seed(seed)
    return a


def _game(g: int) -> dict:
    from .agents import play_match
    from .env import ABILITY, PLAY_BASE, TICK_MS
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
    # the examined player's moves counted: plays (cards), waits (a sharper pick can get stuck waiting)
    count = {"plays": 0, "waits": 0, "ability": 0}
    search = getattr(me, "search", None)        # tile search (rl/search.py, "+search" in the spec)

    def counted(obs, mask, info):
        a = me(obs, mask, info)
        if search is not None:
            a = search.choose(env, side, obs, mask, a)
        if a >= PLAY_BASE:
            count["plays"] += 1
        elif a < ABILITY:
            count["waits"] += 1
        elif a == ABILITY:
            count["ability"] += 1               # (a champion's or hero's button pressed)
        return a

    decks = draw_decks(_X["stage"], g, side, _X["balanced"], is_frozen(_X["opponent"]))     # (the examined player's deck at `side`)
    env = _X["env"]
    for attempt in range(3):                    # a battle whose backend died is played again
        count.update(plays=0, waits=0, ability=0)
        before = dict(search.stats) if search is not None else None
        if hasattr(me, "_next_ms"):
            me._next_ms = 0                     # (play_match does this for the agents it is given)
        w, _ = play_match(*((counted, opp) if side == 0 else (opp, counted)), env=env, decks=decks, seed=seed)
        if not env.battle.crashed:
            break
    else:
        raise RuntimeError(f"exam game {g}: the battle backend died 3 times")
    labels = [d.label or d.source for d in env.decks]
    # measured only: the elixir each side held on average and wasted at a full bar (own, opponent's),
    # how the battle ended and its length in seconds
    end = env.end_summary(side) if env.battle is not None else None
    return {"game": g, "side": side, "won": w == side, "lost": w == 1 - side, "draw": w is None,
            "deck": labels[side], "opp_deck": labels[1 - side], "crowns": env.battle.crowns() if env.battle else None,
            # (a "families" exam: the list played inside the deck's family)
            **({"list": env.decks[side].name} if getattr(env.decks[side], "name", "") else {}),
            "plays": count["plays"], "waits": count["waits"], "ability": count["ability"],
            **({"held": end["held"], "leak": end["leak"], "how": end["how"],
                "secs": round(env.battle.tick * TICK_MS / 1000, 1),
                # crown-tower health left (own, opponent's) and the examined player's plays by card
                "tower_hp": [round(env.battle.tower_fraction(t), 3) for t in (side, 1 - side)],
                "cards": dict(Counter(c for _, c, _ in env.battle.played[side]))} if end else {})} | (
        {"search": {k: round(v - before[k], 2) for k, v in search.stats.items()}} if search is not None else {})


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _worker(conn, infer_conn, player, opponent, decks, games, balanced=False, rf_conn=None):
    """An exam worker: play its share of the games, sending each result as it is done."""
    import signal
    # Ctrl+C reaches every process in the window: the exam (or the training run it belongs to)
    # stops its workers itself, so one dying on its own isn't taken for a failed exam
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _init(player, opponent, decks, infer_conn, balanced, rf_conn)
        for g in games:
            conn.send(("row", _game(g)))
        conn.send(("done", None))
    except Exception as e:                              # noqa: BLE001 (reported to the exam)
        try:
            conn.send(("err", f"{type(e).__name__}: {e}"))
        except (OSError, ValueError):
            pass
    finally:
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
              opponent="heuristic", report=print, since=None, balanced=False, between=None, pick=None):
    """Score every snapshot of a run as it appears, newest first (so the score shown is current;
    older ones are filled in afterwards), on a running policy server. Until `stop` is set.
    opponent / decks: a player spec / deck spec, or a function giving it (read before each exam:
    the curriculum moves on). since: a function giving the first update whose snapshots count
    (older ones are skipped: the snapshots of an earlier stage). balanced: a bool or a function
    giving it (see the top). Each snapshot is examined on the deck lists it trained with
    (rl.decks.era_spec: the spec as it was at its update, tagged with that deck era), so a change
    to the lists doesn't send the older snapshots back for another exam. between: called whenever
    no stage exam is left to run and after each one (the RoyaleFish yardstick, yardstick()).
    pick: how both sides' moves are picked ("split0.1": as the AI plays for real, stage 8 on; None
    or "": sampled as in training), or a function giving it; a bot opponent plays as it does. The
    result keeps the plain names (what the viewer, the stage check and scored_specs go by) and
    says the pick in "pick"."""
    import re
    from pathlib import Path
    from .decks import era_spec
    run = Path(run_dir)
    deck_spec = decks
    while not stop.is_set():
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
        keep = {s.stem + "_" + partial_key(at(s), at(opp), spec_of(s), games, even) + ".jsonl": s for s in todo}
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
        spec = spec_of(todo[0])
        partial = pdir / (todo[0].stem + "_" + partial_key(at(todo[0]), at(opp), spec, games, even) + ".jsonl")
        clock = {"started": time.time()}
        tell = lambda n: _progress(run, {"player": todo[0].name, "opponent": opp, "decks": spec, "games": games,  # noqa: E731
                                         "done": n, "started": clock["started"]})
        try:
            res = exam(at(todo[0]), at(opp), spec, games, workers, pipes=pipes, stop=stop, progress=tell, balanced=even,
                       partial=partial, clock=clock)
        except ExamStopped:
            _progress(run, None)
            return
        res["seconds"] = round(time.time() - clock["started"])   # how long it took, resumed or not (the viewer's estimates)
        if how:
            res.update(player=str(todo[0]), opponent=opp, pick=how)
        record(res, run)
        partial.unlink(missing_ok=True)
        report(res)


YARD_LOG = "rf_exam.jsonl"


def yardstick(run_dir, pipes, stop, opponent: str, decks: str, games: int, workers: int, every: int,
              first: int = 0, chunk: int = 40) -> bool:
    """A match apart from the stage's exams, to measure against something outside the run: the
    newest snapshot of a run saved at a multiple of `every` updates (from update `first`) that
    rf_exam.jsonl doesn't have yet plays `opponent` ("royalefish:<model>") on `decks` ("vs:its
    decks/the opponent's", every pairing once a side). At most `chunk` battles a call (the match
    goes on at the next call, from exam_partial_rf/ - as after a restart), so a new snapshot's
    stage exam never waits for more than those -> whether any were played. While it runs
    exam_now.json still says the stage's exams are waiting (it isn't one), with the match's progress."""
    import json
    import re
    from pathlib import Path
    run = Path(run_dir)
    if every <= 0 or stop.is_set():
        return False
    no = lambda p: int(re.search(r"snap_0*(\d+)", p.name).group(1))    # noqa: E731
    log = run / YARD_LOG
    done = set()
    for ln in (log.read_text(encoding="utf-8").splitlines() if log.exists() else []):
        try:
            done.add(Path(json.loads(ln)["player"]).name)
        except (ValueError, KeyError):
            pass
    todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True)
            if no(s) % every == 0 and no(s) - 1 >= first and s.name not in done]
    pdir = run / "exam_partial_rf"
    if not todo:
        return False
    snap = todo[0]
    partial = pdir / (snap.stem + "_" + partial_key(str(snap), opponent, decks, games, True, YARD_FILES) + ".jsonl")
    for f in (list(pdir.glob("*.jsonl")) if pdir.exists() else []):
        if f.name != partial.name:
            f.unlink(missing_ok=True)
    clock = {"started": time.time()}
    tell = lambda n: _progress(run, {"waiting": True, "yardstick": {"player": snap.name, "games": games, "done": n,  # noqa: E731
                                                                    "started": clock["started"]}})
    try:
        res = exam(str(snap), opponent, decks, games, workers, pipes=pipes, stop=stop, progress=tell, balanced=True,
                   partial=partial, clock=clock, limit=chunk)
    except ExamStopped:
        return False
    if res is None:                             # (more of it left: on at the next call)
        return True
    res["seconds"] = round(time.time() - clock["started"])
    record(res, run, YARD_LOG)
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


def _run_games(player, opponent, decks, games, workers, pipes=None, stop=None, progress=None, balanced=False,
               on_row=None) -> list:
    """Play the games (a count: games 0..games-1, or a list of game numbers) in `workers`
    processes. pipes: run on a policy server that is already running (the training run's), by
    adding the workers' pipes to this list it serves; otherwise the exam starts its own. stop: a
    threading.Event that calls the exam off (ExamStopped). progress: called with the number of
    games done after each one; on_row: with each game's result as it comes."""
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
    for k in range(workers):
        parent, child = ctx.Pipe()
        iparent, ichild = ctx.Pipe()
        rparent, rchild = ctx.Pipe() if rf else (None, None)
        share = numbers[k::workers]
        p = ctx.Process(target=_worker, args=(child, ichild, player, opponent, decks, share, balanced, rchild),
                        daemon=True)
        p.start()
        child.close()
        ichild.close()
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
        import torch
        from .cards import CardTable
        from .env import Vocab
        from .infer import PolicyServer
        from .model import ClashNet
        vocab = Vocab(CardTable())
        # a saved policy with the attention core (rl.model.Core): every network of the server gets one
        # (a policy without it then plays with a zero core: the same moves), so the copies line up
        for spec in (player, opponent):
            path = policy_spec(spec)[0]
            if path.endswith(".pt") and os.path.exists(path):
                st = torch.load(path, map_location="cpu", weights_only=False)
                keys = st.get("net", st) if isinstance(st, dict) else st
                if any(k.startswith("core.") for k in keys):
                    ClashNet.use_core = True
                if any(k.startswith("slots.") for k in keys):      # (the shared slot scorer: likewise, off for one without)
                    ClashNet.use_slots = True
                if "sym_on" in keys and float(keys["sym_on"]) > 0:   # (the symmetric network: every network
                    ClashNet.symmetric = True                          # reads both halves, sym_on picks the answer)
                if "canon_on" in keys and float(keys["canon_on"]) > 0:   # (the one-pass symmetric network: every
                    ClashNet.canonical = True                              # network turns, canon_on picks the answer)
        server = PolicyServer(lambda: iconns, lambda: ClashNet(len(vocab.units), len(vocab.cards)),
                              device="cuda" if torch.cuda.is_available() else "cpu")
        server.prepare()                        # the saved policy's moves through a recorded graph
        server.start()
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
         clock=None, limit=None) -> dict:
    """Score `player` against `opponent` over the fixed games. Draws count half. pipes / stop /
    progress: see _run_games; balanced: see the top. partial: a file (see the top) the games are
    written to as they end, and read back first: those already there aren't played again. clock:
    {"started": time}, moved back by the time the earlier part took (so a resumed exam's pace and
    duration are its whole own). limit (with partial): play at most this many of the games still
    missing; with more than that missing -> None (the rest another time, from the partial file)."""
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
                if isinstance(r.get("game"), int) and 0 <= r["game"] < games and r["game"] not in seen:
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
    todo = [g for g in range(games) if g not in have]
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
            | ({"plays": round(sum(r["plays"] for r in rows) / len(rows), 1),
                "waits": round(sum(r["waits"] for r in rows) / len(rows), 1)}
               if rows and all("plays" in r for r in rows) else {})
            | ({"held": [round(sum(r["held"][i] for r in rows) / len(rows), 2) for i in (0, 1)],
                "leak": [round(sum(r["leak"][i] for r in rows) / len(rows), 2) for i in (0, 1)],
                "secs": round(sum(r["secs"] for r in rows) / len(rows), 1)}
               if rows and all("held" in r for r in rows) else {})
            | ({"search": {k: round(sum(r["search"][k] for r in rows if "search" in r), 1) for k in rows[0]["search"]}}
               if rows and "search" in rows[0] else {})
            | ({"balanced": True} if balanced else {}) | ({"resumed": resumed} if resumed else {}))
