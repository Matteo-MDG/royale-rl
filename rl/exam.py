"""A fixed exam for a policy: the same battles every time, so scores are comparable.

Game g uses seed BASE_SEED + g for the battle and the deck draw, and the examined player
takes the bottom side on even games and the top side on odd ones. With 200 games a 50% score
has a 95% interval of about +-7 points (the old 20-game check: +-22).

Players are given as specs: "heuristic", "random", or the path of a saved policy (.pt). A policy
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
        from .model import pick_how
        return path, pick_how(pick)
    return spec, False


def draw_decks(stage, g: int, side: int, balanced: bool = False):
    """Game g's decks (deck0, deck1), the examined player's at `side`: drawn from the game's seed,
    or with `balanced` (a stage where each side draws its own deck) pairing (g // 2) mod n*n."""
    if balanced and stage.decks and not stage.mirror and not stage.theirs:
        n = len(stage.decks)
        k = (g // 2) % (n * n)
        mine, theirs = stage.decks[k // n], stage.decks[k % n]
        return (mine, theirs) if side == 0 else (theirs, mine)
    return stage.sample(random.Random(BASE_SEED + g), side)


# the code that decides how an exam battle goes: the game and its rules, what the players see, how
# a policy picks its moves, the decks. A half-done exam is kept across a restart only while these
# are unchanged (any edit counts, to be safe)
CODE_FILES = ("engine.py", "env.py", "cards.py", "decks.py", "agents.py", "model.py", "infer.py", "exam.py")


def code_print() -> str:
    """A short fingerprint of CODE_FILES' contents."""
    import hashlib
    from pathlib import Path
    h = hashlib.sha1()
    here = Path(__file__).resolve().parent
    for name in CODE_FILES:
        f = here / name
        h.update(name.encode() + (f.read_bytes() if f.exists() else b"-"))
    return h.hexdigest()[:10]


def partial_key(player: str, opponent: str, decks: str, games: int, balanced: bool) -> str:
    """What a half-done exam must match to be picked up again: the same snapshot (by name),
    opponent, decks, number of games and draw, and the same battle code (code_print)."""
    import hashlib
    import json
    from pathlib import Path
    what = json.dumps([Path(player).name, opponent, decks, games, bool(balanced), code_print()])
    return hashlib.sha1(what.encode()).hexdigest()[:12]


def _init(player, opponent, decks, infer_conn=None, balanced=False):
    from .cards import CardTable
    from .decks import DeckStage
    from .env import TwoPlayerEnv
    from .infer import PolicyClient
    cards = CardTable()
    _X.update(cards=cards, env=TwoPlayerEnv(cards), stage=DeckStage.parse(decks, cards),
              player=player, opponent=opponent, agents={}, balanced=balanced,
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
    from .env import ABILITY, PLAY_BASE
    seed = BASE_SEED + g
    me = _agent(_X["player"], seed, "player")
    op = _agent(_X["opponent"], seed + 7, "opponent")
    side = g % 2
    # the examined player's moves counted: plays (cards), waits (a sharper pick can get stuck waiting)
    count = {"plays": 0, "waits": 0}
    search = getattr(me, "search", None)        # tile search (rl/search.py, "+search" in the spec)

    def counted(obs, mask, info):
        a = me(obs, mask, info)
        if search is not None:
            a = search.choose(env, side, obs, mask, a)
        if a >= PLAY_BASE:
            count["plays"] += 1
        elif a < ABILITY:
            count["waits"] += 1
        return a

    decks = draw_decks(_X["stage"], g, side, _X["balanced"])     # (the examined player's deck at `side`)
    env = _X["env"]
    for attempt in range(3):                    # a battle whose backend died is played again
        count.update(plays=0, waits=0)
        before = dict(search.stats) if search is not None else None
        if hasattr(me, "_next_ms"):
            me._next_ms = 0                     # (play_match does this for the agents it is given)
        w, _ = play_match(*((counted, op) if side == 0 else (op, counted)), env=env, decks=decks, seed=seed)
        if not env.battle.crashed:
            break
    else:
        raise RuntimeError(f"exam game {g}: the battle backend died 3 times")
    labels = [d.label or d.source for d in env.decks]
    return {"game": g, "side": side, "won": w == side, "lost": w == 1 - side, "draw": w is None,
            "deck": labels[side], "opp_deck": labels[1 - side], "crowns": env.battle.crowns() if env.battle else None,
            "plays": count["plays"], "waits": count["waits"]} | (
        {"search": {k: round(v - before[k], 2) for k, v in search.stats.items()}} if search is not None else {})


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _worker(conn, infer_conn, player, opponent, decks, games, balanced=False):
    """An exam worker: play its share of the games, sending each result as it is done."""
    import signal
    # Ctrl+C reaches every process in the window: the exam (or the training run it belongs to)
    # stops its workers itself, so one dying on its own isn't taken for a failed exam
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _init(player, opponent, decks, infer_conn, balanced)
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


def record(res: dict, run_dir):
    """Append an exam result to the run's exam.jsonl (what the viewer and tools/exam.py read)."""
    import json
    import time
    from pathlib import Path
    with (Path(run_dir) / "exam.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(res | {"time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


def watch_run(run_dir, pipes, stop, decks: str = "mirror:Hog 2.6 Cycle", games: int = 200, workers: int = 2,
              opponent="heuristic", report=print, since=None, balanced=False):
    """Score every snapshot of a run as it appears, newest first (so the score shown is current;
    older ones are filled in afterwards), on a running policy server. Until `stop` is set.
    opponent / decks: a player spec / deck spec, or a function giving it (read before each exam:
    the curriculum moves on). since: a function giving the first update whose snapshots count
    (older ones are skipped: the snapshots of an earlier stage). balanced: a bool or a function
    giving it (see the top). Each snapshot is examined on the deck lists it trained with
    (rl.decks.era_spec: the spec as it was at its update, tagged with that deck era), so a change
    to the lists doesn't send the older snapshots back for another exam."""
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
        done = scored_specs(run, opp)

        def update_of(p):
            m = re.search(r"snap_0*(\d+)", p.name)
            return int(m.group(1)) - 1 if m else -1         # snap_N is saved after update N-1

        spec_of = lambda s: era_spec(decks, update_of(s))   # noqa: E731 (its own era's lists)
        todo = [s for s in sorted(run.glob("snap_*.pt"), reverse=True)
                if spec_of(s) not in done.get(s.name, ()) and update_of(s) >= first]
        # half-done exams (from before a restart): a matching one goes first, the rest are stale
        pdir = run / "exam_partial"
        keep = {s.stem + "_" + partial_key(str(s), opp, spec_of(s), games, even) + ".jsonl": s for s in todo}
        for f in (list(pdir.glob("*.jsonl")) if pdir.exists() else []):
            if f.name not in keep:
                f.unlink(missing_ok=True)
        resumable = [keep[f.name] for f in (pdir.glob("*.jsonl") if pdir.exists() else []) if f.name in keep]
        if resumable:
            todo = [max(resumable, key=update_of)] + [s for s in todo if s not in resumable]
        if not todo:
            _progress(run, {"waiting": True, "opponent": opp, "decks": decks})    # for the next snapshot
            stop.wait(30)
            continue
        spec = spec_of(todo[0])
        partial = pdir / (todo[0].stem + "_" + partial_key(str(todo[0]), opp, spec, games, even) + ".jsonl")
        clock = {"started": time.time()}
        tell = lambda n: _progress(run, {"player": todo[0].name, "opponent": opp, "decks": spec, "games": games,  # noqa: E731
                                         "done": n, "started": clock["started"]})
        try:
            res = exam(str(todo[0]), opp, spec, games, workers, pipes=pipes, stop=stop, progress=tell, balanced=even,
                       partial=partial, clock=clock)
        except ExamStopped:
            _progress(run, None)
            return
        res["seconds"] = round(time.time() - clock["started"])   # how long it took, resumed or not (the viewer's estimates)
        record(res, run)
        partial.unlink(missing_ok=True)
        report(res)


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
    procs, conns, iconns = [], [], []
    for k in range(workers):
        parent, child = ctx.Pipe()
        iparent, ichild = ctx.Pipe()
        share = numbers[k::workers]
        p = ctx.Process(target=_worker, args=(child, ichild, player, opponent, decks, share, balanced), daemon=True)
        p.start()
        child.close()
        ichild.close()
        procs.append(p)
        conns.append(parent)
        iconns.append(iparent)
    server = None
    if pipes is not None:
        pipes.extend(iconns)                    # the running server picks them up on its next round
    elif any(s != "heuristic" and not s.startswith("random") for s in (player, opponent)):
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
                if any(k.startswith("core.") for k in (st.get("net", st) if isinstance(st, dict) else st)):
                    ClashNet.use_core = True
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
    return sorted(rows, key=lambda r: r["game"])


def exam(player: str, opponent: str = "heuristic", decks: str = "mirror:Hog 2.6 Cycle", games: int = 200,
         workers: int = 4, pipes=None, stop=None, progress=None, balanced: bool = False, partial=None,
         clock=None) -> dict:
    """Score `player` against `opponent` over the fixed games. Draws count half. pipes / stop /
    progress: see _run_games; balanced: see the top. partial: a file (see the top) the games are
    written to as they end, and read back first: those already there aren't played again. clock:
    {"started": time}, moved back by the time the earlier part took (so a resumed exam's pace and
    duration are its whole own)."""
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
    return ({"player": player, "opponent": opponent, "decks": decks, "games": games, "wins": wins, "losses": losses,
            "draws": draws, "score": round(score, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "by_matchup": {k: round(v[0] / v[1], 3) for k, v in sorted(by_deck.items())}}
            | ({"plays": round(sum(r["plays"] for r in rows) / len(rows), 1),
                "waits": round(sum(r["waits"] for r in rows) / len(rows), 1)}
               if rows and all("plays" in r for r in rows) else {})
            | ({"search": {k: round(sum(r["search"][k] for r in rows if "search" in r), 1) for k in rows[0]["search"]}}
               if rows and "search" in rows[0] else {})
            | ({"balanced": True} if balanced else {}) | ({"resumed": resumed} if resumed else {}))
