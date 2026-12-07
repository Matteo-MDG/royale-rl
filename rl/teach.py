"""The search teacher (user 2026-12-06: "turn on the parallel searching"; OFF unless --teach N).

Beside training, N teacher processes run the tile search (rl/search.py) on situations taken from
the training battles, and the network learns the tile the search found best (train_selfplay.py
teach_term). The battles themselves are played by the network as always: the search never picks
a training move, so PPO's data stays the network's own.

How a situation gets to a teacher:
  * a teacher with nothing to do says so (want, a shared counter);
  * the next learner card play in any worker's battle takes that turn: the worker has the engine
    make a copy of the battle where it stands (EngineBattle.fork_port: the opponent's plays not
    landed yet are dropped, as in the search), and sends the copy's port, the battle's state
    (pack_env) and the decision (observation, legal moves, the network's play) - a few ms, the
    battle goes on at once;
  * the teacher connects to the copy (EngineBattle.attach) and searches the play as the exam's
    +search does: the card's K most likely tiles plus the one played, `copies` copies each with
    the opponent's unseen cards guessed and fresh dice, both sides played by the current network,
    each scored by the network's win prediction `horizon` ticks on;
  * the result goes to the trainer as a label: the situation and the best tile (Label).

The trainer keeps the labels of the last few updates and adds a loss pulling the network's tile
choice for that card toward the search's best tile (cross-entropy over the card's legal tiles).
Only the tile is taught, never the timing or which card: the search compares tiles of the card
the network chose.
"""
from __future__ import annotations

import io
import pickle
import time
import types

import numpy as np

from .env import PLAY_BASE


def _shared_kinds():
    """The big read-only objects an env points to, each process loading its own (by name)."""
    from .cards import CardTable
    from .decks import DeckPool
    from .engine import _SockProc
    from .env import Effects, Encoder
    return {"cards": CardTable, "pool": DeckPool, "enc": Encoder, "fx": Effects, "proc": _SockProc}


class _Packer(pickle.Pickler):
    def __init__(self, f):
        super().__init__(f, protocol=pickle.HIGHEST_PROTOCOL)
        self.kinds = _shared_kinds()

    def persistent_id(self, obj):
        for name, kind in self.kinds.items():
            if isinstance(obj, kind):
                return name                     # (the engine connection: none in the copy, attach makes it)
        if isinstance(obj, types.FunctionType) and "<" in obj.__qualname__:
            return "none"                       # (a lambda: the viewer recording's hook)
        return None


class _Unpacker(pickle.Unpickler):
    def __init__(self, f, shared: dict):
        super().__init__(f)
        self.shared = shared

    def persistent_load(self, pid):
        return None if pid in ("none", "proc") else self.shared[pid]


def pack_env(env) -> bytes:
    """A TwoPlayerEnv's state (and its battle's, with no engine connection) as bytes; the card
    table, deck pool and encoder are left for the other side's own (unpack_env)."""
    f = io.BytesIO()
    _Packer(f).dump(env)
    return f.getvalue()


def unpack_env(blob: bytes, shared: dict):
    """pack_env's env, around this process's shared objects: shared = {"cards", "pool", "enc",
    "fx"} (shared_objects)."""
    env = _Unpacker(io.BytesIO(blob), shared).load()
    env.max_run = env.on_run = None
    return env


def shared_objects():
    from .cards import CardTable
    from .decks import DeckPool
    from .env import Effects, Encoder
    cards = CardTable()
    return {"cards": cards, "pool": DeckPool.default(cards), "enc": Encoder(cards), "fx": Effects.shared()}


class TeachLink:
    """A worker's end: hands a teacher with nothing to do the next learner card play (offer)."""

    def __init__(self, want, queue):
        self.want, self.queue = want, queue
        self.sent = self.failed = 0
        self.seconds = 0.0

    def offer(self, env, team: int, obs, mask, action: int, deck_spec: str, version) -> bool:
        if action < PLAY_BASE or self.want.value <= 0:
            return False
        with self.want.get_lock():
            if self.want.value <= 0:
                return False
            self.want.value -= 1
        t0 = time.perf_counter()
        try:
            port = env.battle.fork_port(seed=0, hide=1 - team)
            # (made into bytes here: the queue sends from a thread of its own, after the battle moved on)
            self.queue.put(pickle.dumps((port, pack_env(env), team, obs, np.array(mask), int(action),
                                         deck_spec, version), protocol=pickle.HIGHEST_PROTOCOL))
            self.sent += 1
            return True
        except Exception:                       # noqa: BLE001 (the battle goes on; the teacher asks again)
            self.failed += 1
            with self.want.get_lock():
                self.want.value += 1
            return False
        finally:
            self.seconds += time.perf_counter() - t0


def label_of(row: dict, obs, version, seconds: float) -> dict:
    """What the trainer gets from one search (TileSearch row)."""
    return {"obs": {k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in obs.items()},
            "mask": np.packbits(row["mask"]), "best": int(row["best"]), "picked": int(row["picked"]),
            "cands": [int(c) for c in row["cands"]], "scores": [float(s) for s in row["scores"]],
            "kinds": list(row.get("kinds") or ["top"] * len(row["cands"])),
            "se": [float(s) for s in row.get("se") or [float("inf")] * len(row["cands"])],
            "version": version, "seconds": round(seconds, 2)}


def teacher_main(tid: int, want, queue, out, infer_conn, cfg_text: str, seed: int):
    """A teacher process: search what the workers hand it (TeachLink), send each label on `out`."""
    from .decks import DeckStage
    from .infer import PolicyClient
    from .search import SearchConfig, TileSearch
    shared = shared_objects()
    client = PolicyClient(infer_conn, slots=32)
    cfg = SearchConfig.parse(cfg_text)
    cfg.share, cfg.keep_rows, cfg.seed = 1.0, True, seed * 100 + tid
    search = TileSearch(client, "play", cfg, cards=shared["cards"].playable_cards())
    decks: dict = {}
    try:
        while True:
            with want.get_lock():
                want.value += 1
            item = queue.get()
            if item is None:
                break
            port, blob, team, obs, mask, action, deck_spec, version = pickle.loads(item)
            t0 = time.perf_counter()
            env = None
            try:
                env = unpack_env(blob, shared)
                env.battle.attach(port, hide=1 - team)
                if deck_spec not in decks:
                    st = DeckStage.parse(deck_spec, shared["cards"])
                    decks[deck_spec] = [list(d.cards) for d in list(st.decks) + list(getattr(st, "theirs", []) or [])]
                search.decks = decks[deck_spec]
                search.rows.clear()
                before = dict(search.stats)
                search.choose(env, team, obs, mask, action)
                if search.rows:
                    out.send(("label", label_of(search.rows[-1], obs, version, time.perf_counter() - t0)))
                else:
                    # (why: "failed" no copy could be made, else fewer than 2 legal candidate tiles)
                    out.send(("none", "failed" if search.stats["failed"] > before["failed"] else "one tile"))
            except Exception as e:              # noqa: BLE001 (reported; the next situation is searched)
                out.send(("fail", f"{type(e).__name__}: {e}"[:200]))
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:           # noqa: BLE001
                        pass
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    finally:
        client.close()
