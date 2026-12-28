"""Search helper processes (user 2026-12-15, "+procs:N" in an exam spec): a game's searches done in more
than one process at once, giving the moves the searches give alone, only sooner.

A search shares its battle copies between its own process and its helpers (TileSearch.helpers); each
makes its share (from a copy of the battle of its own: fork_port / attach, as rl/teach.py's teachers)
and plays it on at the same time, and the scores come back (rl/search.py _score). One process's
Python work (what the network is shown, reading the engine's answers) can't run on several cores at
once: processes can. Timed 2026-12-15: 2 helpers took the tile search 1.07 -> 0.62 s, the move-choice
search 0.68 -> 0.50 s; a 3rd added nothing. (A tile search run in a helper alongside the move-choice
search was tried and dropped: no faster, the move-choice search losing a helper.)

A helper serves one exam worker over a pipe of its own ("work") and asks the policy server for moves
over another, as a worker does. rl/exam.py _run_games starts them.
"""
from __future__ import annotations

# the stats a helper's share of copies adds to its search's
_COPY_STATS = ("copies", "real_cards", "stale", "one_move")


def helper_loop(work, client):
    """Serve searches sent on `work` (a pipe end) until None or the pipe closes; moves from `client`
    (rl.infer.PolicyClient, or a stand-in in tests). A job: ("copies", port, env bytes, team, cands,
    units, seeds, guesses, ends, cfg, key, leads) -> ("copies", {(ci, j): score} or None, {stat: added}):
    TileSearch._run_units on a copy of the battle; one that fails -> ("fail", why)."""
    from .search import TileSearch
    from .teach import shared_objects, unpack_env
    shared = shared_objects()
    searches = {}
    while True:
        try:
            msg = work.recv()
        except (EOFError, OSError):
            break
        if msg is None:
            break
        env = None
        try:
            if msg[0] != "copies":
                raise ValueError(f"unknown job {msg[0]!r}")
            _, port, blob, team, cands, units, seeds, guesses, ends, cfg, key, leads = msg
            s = searches.get(key) or searches.setdefault(key, TileSearch(client, key, cfg))
            s.cfg = cfg
            env = unpack_env(blob, shared)
            env.battle.attach(port, hide=-1)
            before = {k: s.stats[k] for k in _COPY_STATS}
            res = s._run_units(env, team, cands, units, seeds, dict(guesses), ends, blob, leads)
            work.send(("copies", res, {k: s.stats[k] - before[k] for k in _COPY_STATS}))
        except Exception as e:                      # noqa: BLE001 (reported to the asker)
            work.send(("fail", f"{type(e).__name__}: {e}"[:300]))
        finally:
            if env is not None:
                env.close()


def helper_main(work, infer_conn):
    """A helper process (rl/exam.py _run_games): helper_loop with moves from the policy server."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # (as an exam worker: the exam stops it)
    from .infer import PolicyClient
    client = PolicyClient(infer_conn, slots=32)
    try:
        helper_loop(work, client)
    finally:
        client.close()
