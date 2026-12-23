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
With --teach-choice P, a share P of the searches is a move-choice search instead (ChoiceSearch:
wait vs ability vs save up vs each card, at any decision, not only a play), taught as a ranking of
those kinds of move (train_selfplay.py choice_lesson). Each teacher picks the kind of its next
search before it says it is free (want / want_choice), so the split is exact.
"""
from __future__ import annotations

import io
import pickle
import time
import types

import numpy as np

from .env import CELLS, PLAY_BASE

# --teach-choice-low: a move-choice search aimed at a card play that would leave this much elixir or
# less free (user 2026-12-07: where it overspends), besides the ones at any decision
LOW_LEFT = 3


def leaves_low(env, team: int, action: int) -> bool:
    """Is `action` a card play that leaves LOW_LEFT elixir or less free to spend?"""
    if action < PLAY_BASE:
        return False
    slot = (action - PLAY_BASE) // CELLS
    cost = env.battle.players[team].cost
    return slot < len(cost) and env.battle.free_elixir(team) - cost[slot] <= LOW_LEFT


# --teach-tile-fall: a tile search aimed at one of its card plays in the FALL_BEFORE ticks before one
# of its towers fell or it lost the battle (user 2026-12-07: placements that decided a tower). The
# fall comes after the play, so the moment is rebuilt by replay in the teacher (rebuild_moment);
# plays in the last FALL_LAND ticks are left out (they hadn't landed yet when it fell)
FALL_BEFORE, FALL_LAND = 300, 20


def fall_pick(recent, fell: int, rng):
    """Of `recent` [(tick, obs, mask, action)] card plays, one at random from the FALL_BEFORE ticks
    before tick `fell` (not its last FALL_LAND), or None."""
    near = [p for p in recent if fell - FALL_BEFORE <= p[0] <= fell - FALL_LAND]
    return rng.choice(near) if near else None


def rebuild_moment(env, team: int, replay: dict, mask) -> str | None:
    """Turn `env` (a TwoPlayerEnv copy, no battle of its own) into its battle at tick replay["until"]:
    the battle played again from its seed and decks with every play before that tick, then copied as
    a worker's teacher copy is (the opponent's plays not landed hidden: fork_port / attach).
    -> None, or why not: the replay didn't match, or the moves it offers differ from `mask`."""
    env.battle = None
    env.reset(seed=replay["seed"], decks=replay["decks"], start={"plays": replay["plays"], "until": replay["until"]})
    b = env.battle
    if not env.start_matched or b.over or b.tick != replay["until"]:
        return "replay differs"
    if not np.array_equal(np.asarray(env._mask(team), bool), np.asarray(mask, bool)):
        return "replay's moves differ"
    port = b.fork_port(seed=0, hide=1 - team)
    copy = b.state_copy()
    env.battle = copy.attach(port, hide=1 - team)
    b.close()
    if replay.get("read_dir") is not None:      # (the reading direction it had: kept from the moments before, READ_DIR)
        env.read_dir = list(replay["read_dir"])
    return None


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
    # (its battle's left-right view flip: kept by the encoder, which stays behind. Until 2026-12-15
    # the other side read the battle with its own encoder's flip - unflipped - whatever the battle's)
    pickle.dump(list(env.enc.flip) if getattr(env, "enc", None) is not None else None, f)
    return f.getvalue()


def unpack_env(blob: bytes, shared: dict):
    """pack_env's env, around this process's shared objects: shared = {"cards", "pool", "enc",
    "fx"} (shared_objects)."""
    f = io.BytesIO(blob)
    env = _Unpacker(f, shared).load()
    flip = pickle.load(f)
    if flip is not None and getattr(env, "enc", None) is not None:
        env.enc.flip = list(flip)               # (shared["enc"]: one battle at a time is read with it)
    env.max_run = env.on_run = None
    return env


def shared_objects():
    from .cards import CardTable
    from .decks import DeckPool
    from .env import Effects, Encoder
    cards = CardTable()
    return {"cards": cards, "pool": DeckPool.default(cards), "enc": Encoder(cards), "fx": Effects.shared()}


class TeachLink:
    """A worker's end: hands a teacher with nothing to do the next learner card play (offer), or
    for a move-choice search (want_choice, --teach-choice) the next decision where a card or the
    ability could be used instead of waiting or saving up (choice_worth_searching); for one aimed at
    low elixir (want_low, --teach-choice-low) the next such decision where it plays a card that leaves
    it LOW_LEFT elixir or less (leaves_low)."""

    def __init__(self, want, queue, want_choice=None, want_low=None, want_fall=None):
        self.want, self.queue, self.want_choice, self.want_low = want, queue, want_choice, want_low
        self.want_fall = want_fall
        self.sent = self.failed = 0
        self.seconds = 0.0

    @staticmethod
    def _take(counter) -> bool:
        if counter is None or counter.value <= 0:
            return False
        with counter.get_lock():
            if counter.value <= 0:
                return False
            counter.value -= 1
        return True

    def offer_fall(self, env, team: int, pick, replay: dict, deck_spec: str, version) -> bool:
        """One of its towers just fell (or it lost): a teacher free for a tile search before a fall
        (want_fall) gets `pick` = (tick, obs, mask, action), one of its card plays shortly before,
        with what rebuilds that moment (replay: seed, decks, the plays before it, until its tick)."""
        if pick is None or not self._take(self.want_fall):
            return False
        t0 = time.perf_counter()
        try:
            tick, obs, mask, action = pick
            self.queue.put(pickle.dumps((None, pack_env(env), team, obs, np.array(mask), int(action), deck_spec,
                                         version, "tile_fall", replay), protocol=pickle.HIGHEST_PROTOCOL))
            self.sent += 1
            return True
        except Exception:                       # noqa: BLE001 (the battle goes on; the teacher asks again)
            self.failed += 1
            with self.want_fall.get_lock():
                self.want_fall.value += 1
            return False
        finally:
            self.seconds += time.perf_counter() - t0

    def offer(self, env, team: int, obs, mask, action: int, deck_spec: str, version) -> bool:
        from .search import choice_worth_searching
        if self.want_low is not None and self.want_low.value > 0 and leaves_low(env, team, action) \
                and choice_worth_searching(mask) and self._take(self.want_low):
            kind, counter = "choice_low", self.want_low
        elif self.want_choice is not None and self.want_choice.value > 0 and choice_worth_searching(mask) \
                and self._take(self.want_choice):
            kind, counter = "choice", self.want_choice
        elif action >= PLAY_BASE and self._take(self.want):
            kind, counter = "tile", self.want
        else:
            return False
        t0 = time.perf_counter()
        try:
            port = env.battle.fork_port(seed=0, hide=1 - team)
            # (made into bytes here: the queue sends from a thread of its own, after the battle moved on)
            self.queue.put(pickle.dumps((port, pack_env(env), team, obs, np.array(mask), int(action),
                                         deck_spec, version, kind), protocol=pickle.HIGHEST_PROTOCOL))
            self.sent += 1
            return True
        except Exception:                       # noqa: BLE001 (the battle goes on; the teacher asks again)
            self.failed += 1
            with counter.get_lock():
                counter.value += 1
            return False
        finally:
            self.seconds += time.perf_counter() - t0


def label_of(row: dict, obs, version, seconds: float, aim: str = "any") -> dict:
    """What the trainer gets from one search (TileSearch row)."""
    return {"obs": {k: (v.astype(np.float16) if v.dtype == np.float32 else v) for k, v in obs.items()},
            "mask": np.packbits(row["mask"]), "best": int(row["best"]), "picked": int(row["picked"]),
            "cands": [int(c) for c in row["cands"]], "scores": [float(s) for s in row["scores"]],
            "kinds": list(row.get("kinds") or ["top"] * len(row["cands"])),
            "kind": row.get("kind", "tile"), "groups": [int(g) for g in row.get("groups") or []],
            "se": [float(s) for s in row.get("se") or [float("inf")] * len(row["cands"])],
            # (paired copies: each pair of candidates' standard error of the difference; rl/search.py)
            **({"dse": [[float(x) for x in r_] for r_ in row["dse"]]} if row.get("dse") else {}),
            "version": version, "seconds": round(seconds, 2), "aim": aim}


def teacher_main(tid: int, want, queue, out, infer_conn, cfg_text: str, seed: int,
                 choice_share: float = 0.0, choice_text: str = "c4,h300", want_choice=None,
                 low_share: float = 0.0, want_low=None, fall_share: float = 0.0, want_fall=None):
    """A teacher process: search what the workers hand it (TeachLink), send each label on `out`.
    choice_share: of its searches, the share that are move-choice searches (ChoiceSearch, settings
    choice_text), counted out exactly (each free turn adds the share; a whole one is a choice).
    low_share: of those, the share aimed at plays leaving little elixir (want_low), counted the same way.
    fall_share: of the tile searches, the share aimed at plays shortly before a tower fell (want_fall:
    the moment rebuilt by replay, rebuild_moment)."""
    from .decks import DeckStage
    from .infer import PolicyClient
    from .search import ChoiceSearch, SearchConfig, TileSearch
    shared = shared_objects()
    client = PolicyClient(infer_conn, slots=32)
    cfg = SearchConfig.parse(cfg_text)
    cfg.share, cfg.keep_rows, cfg.seed = 1.0, True, seed * 100 + tid
    tiles = TileSearch(client, "play", cfg, cards=shared["cards"].playable_cards())
    ccfg = SearchConfig.parse(choice_text)
    ccfg.share, ccfg.keep_rows, ccfg.seed = 1.0, True, seed * 100 + tid + 50
    choices = ChoiceSearch(client, "play", ccfg, cards=shared["cards"].playable_cards())
    decks: dict = {}
    owed = owed_low = owed_fall = 0.0
    try:
        while True:
            owed += choice_share if want_choice is not None else 0.0
            counter = want
            if owed >= 1.0:
                owed -= 1.0
                counter = want_choice
                owed_low += low_share if want_low is not None else 0.0
                if owed_low >= 1.0:
                    owed_low -= 1.0
                    counter = want_low
            else:
                owed_fall += fall_share if want_fall is not None else 0.0
                if owed_fall >= 1.0:
                    owed_fall -= 1.0
                    counter = want_fall
            with counter.get_lock():
                counter.value += 1
            item = queue.get()
            if item is None:
                break
            port, blob, team, obs, mask, action, deck_spec, version, kind, *more = pickle.loads(item)
            search = choices if kind.startswith("choice") else tiles
            t0 = time.perf_counter()
            env = None
            try:
                env = unpack_env(blob, shared)
                if kind == "tile_fall":
                    why = rebuild_moment(env, team, more[0], mask)
                    if why:
                        out.send(("none", why))
                        continue
                else:
                    env.battle.attach(port, hide=1 - team)
                if deck_spec not in decks:
                    st = DeckStage.parse(deck_spec, shared["cards"])
                    decks[deck_spec] = [list(d.cards) for d in list(st.decks) + list(getattr(st, "theirs", []) or [])
                                        + [d for ls in st.lists.values() for d in ls[1:]]]     # ("families": every list)
                search.decks = decks[deck_spec]
                search.rows.clear()
                before = dict(search.stats)
                search.choose(env, team, obs, mask, action)
                if search.rows:
                    out.send(("label", label_of(search.rows[-1], obs, version, time.perf_counter() - t0,
                                                {"choice_low": "low", "tile_fall": "fall"}.get(kind, "any"))))
                else:
                    # (why: "failed" no copy could be made, else fewer than 2 legal candidate tiles)
                    out.send(("none", "failed" if search.stats["failed"] > before["failed"]
                              else "one kind of move" if kind.startswith("choice") else "one tile"))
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
