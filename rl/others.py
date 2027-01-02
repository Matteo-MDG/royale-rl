"""Other people's AIs as training opponents, whole battles: GolemSmash, RoyaleFish's Lightning Minion Giant specialist and
its general AI v275 (--opponents ...,golemsmash:0.15,lightning:0.05,v275:0.05).

Their players are the ones the matches use, unchanged (watch/golemsmash.py, watch/rf_match.py, watch/firstlight.py: kept on
this PC only, as their model files are). New here is only who waits for whom (user 2026-12-31: their battles played at the
same time):
  * their networks run once, in a program of their own (serve), which answers every waiting battle in one pass;
  * a battle's opponent thinks on a thread of that battle (Thinker) while its worker goes on with its other battles.
Torch-free on the workers' side."""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

KINDS = ("golemsmash", "lightning", "v275")
ROOT = Path(__file__).resolve().parents[1]
LIGHTNING_DECK = "Minion Giant Control"             # (the only deck it plays)
LOG = "watch/logs/others_errors.txt"


def kinds_in(*mixes) -> list:
    """The KINDS some opponent mix ("self:0.7,golemsmash:0.1", several joined by ;) names."""
    names = {p.split(":")[0].split("=")[-1].strip() for m in mixes for q in str(m or "").split(";") for p in q.split(",")}
    return [k for k in KINDS if k in names]


def _players():
    """watch/ on the import path, last: nothing of ours is hidden by a file there"""
    if str(ROOT / "watch") not in sys.path:
        sys.path.append(str(ROOT / "watch"))


# ---- the workers' side

class Thinker:
    """One battle's opponent, thinking on a thread of its own. ask() starts a move, busy says whether it still thinks,
    get() waits for the move (and raises what went wrong in it)."""

    def __init__(self, told):
        self.told, self.q, self.out, self.busy = told, queue.SimpleQueue(), None, False
        threading.Thread(target=self._run, daemon=True).start()

    def ask(self, agent, *a):
        if self.busy or self.out is not None:
            raise RuntimeError("asked again before its last move was taken")
        self.busy = True
        self.q.put((agent, a))

    def _run(self):
        while True:
            agent, a = self.q.get()
            try:
                self.out = (agent(*a), None)
            except BaseException as e:                  # noqa: BLE001 (raised again by get)
                self.out = (None, e)
            self.busy = False
            self.told()

    def get(self):
        while self.busy:
            time.sleep(0.0005)
        (move, wrong), self.out = self.out, None
        if wrong is not None:
            raise wrong
        return move


class Others:
    """A battle worker's end: a player for each (battle slot, AI), made when it is first drawn."""

    def __init__(self, data, doors: dict):
        from multiprocessing import Pipe
        self.data, self.doors, self.made = data, doors, {}
        self.wake, self._w = Pipe(duplex=False)         # (a finished move writes here, so the worker can wait for both)
        self._lock = threading.Lock()
        self.broke = 0

    def _told(self):
        with self._lock:
            self._w.send_bytes(b".")

    def drain(self):
        while self.wake.poll():
            self.wake.recv_bytes()

    def _call(self, kind):
        from multiprocessing.connection import Client
        at, key = self.doors[kind]
        return Client(at, family="AF_PIPE", authkey=key)

    def _once(self, kind):
        """what every battle's player of this AI shares"""
        if kind in self.made:
            return self.made[kind]
        _players()
        if kind == "golemsmash":
            import golemsmash as G
            x = G
        elif kind == "lightning":
            keep = os.environ.get("CRREAD")
            import rf_match as RM                       # (it sets CRREAD for the matches: put back)
            os.environ.pop("CRREAD", None) if keep is None else os.environ.__setitem__("CRREAD", keep)
            import rl.royalefish as R
            if not getattr(R, "forms_and_buttons", False):      # (once a program: a second time on top of the first
                RM.patch_inputs()                               # scaled every health number twice, 2026-12-31)
                R.forms_and_buttons = True
            from .decks import DeckStage
            x = (R, DeckStage.parse("mirror:" + LIGHTNING_DECK, self.data).decks[0])
        else:
            import firstlight as L
            os.environ["FL_PIPE"], os.environ["FL_KEY"] = self.doors[kind][0], self.doors[kind][1].decode()
            x = (L, L.Names(self.data))
        self.made[kind] = x
        return x

    def decks(self, kind, stage, rng, side, decks):
        """The two decks of a battle against `kind`, from the ones drawn: Lightning plays its own deck; v275 has no table
        for some cards, so a pair with one of those is drawn again. None: no such pair found."""
        if decks is None:
            return None
        x = self._once(kind)
        if kind == "lightning":
            return tuple(d if t == side else x[1] for t, d in enumerate(decks))
        if kind == "v275":
            for _ in range(200):
                if all(map(x[1].knows, decks)):
                    return decks
                decks = stage.sample(rng, side)
            return None
        return decks

    def player(self, slot: dict, kind, rng, history):
        """This battle slot's player of `kind`, ready for a new battle."""
        import random
        mine = slot.setdefault("others", {})
        if kind not in mine:
            x, r = self._once(kind), random.Random(rng.randrange(2 ** 31))
            if kind == "golemsmash":
                mine[kind] = x.Agent(x.Build(self.data), Asked(self._call(kind)), r)
            elif kind == "lightning":
                c = self._call(kind)
                tables, stun = c.recv()
                mine[kind] = x[0].RoyaleFishAgent(c, x[0].Inputs(tables, stun), r)
            else:
                mine[kind] = x[0].Agent(x[1], x[0].Remote())
        slot.setdefault("thinker", Thinker(self._told))
        mine[kind].reset(history)
        return mine[kind]

    def answer(self, slot, obs, mask, info, rng):
        """The move slot's opponent made. A case its player can't handle costs it that battle's rest, not the worker: the
        simple bot plays on, the battle's result is marked, the error kept in LOG. Its networks' program gone: raised."""
        try:
            return slot["thinker"].get()
        except (EOFError, OSError, RuntimeError):
            raise
        except Exception as e:                          # noqa: BLE001
            self.broke += 1
            f = ROOT / LOG
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("a", encoding="utf-8") as h:
                h.write(f"=== {slot['opp_kind']} tick {info['battle'].tick} {time.strftime('%m-%d %H:%M:%S')}\n"
                        + "".join(traceback.format_exception(e)) + "\n")
            from .agents import HeuristicAgent
            slot["others"].pop(slot["opp_kind"], None)  # (nothing of the broken battle is kept)
            slot["opp"], slot["broke"] = HeuristicAgent(seed=rng.randrange(2 ** 31)), True
            return slot["opp"](obs, mask, info)


class Asked:
    """stands in for GolemSmash's network in a worker: the program with the networks answers"""

    def __init__(self, conn):
        self.c = conn

    def run(self, names, x):
        self.c.send((x["observations"][0], x["masks"][0]))
        r = self.c.recv()
        if isinstance(r, str):
            raise RuntimeError("the networks' program stopped: " + r)
        return r


# ---- the networks' program

class GolemNet(threading.Thread):
    """GolemSmash's network on the processor, every waiting battle in one pass"""

    def __init__(self, conns, threads=2):
        super().__init__(daemon=True)
        _players()
        import golemsmash as G
        import onnxruntime as ort
        import hashlib
        if not hashlib.sha256(G.MODEL.read_bytes()).hexdigest().startswith(G.SHA):
            raise RuntimeError("not the model file GolemSmash's player was made for")
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")      # (its threads sleep between passes)
        self.net = ort.InferenceSession(str(G.MODEL), sess_options=o, providers=["CPUExecutionProvider"])
        self.conns, self.n, self.looks, self.busy, self.error = conns, 0, 0, 0.0, None

    def many(self, asked):
        import numpy as np
        out = self.net.run(["first_logp", "tile_logp", "value"],
                           {"observations": np.stack([o for o, _ in asked]), "masks": np.stack([m for _, m in asked])})
        n, off = len(asked), 1 if os.environ.get("OTHERS_BREAK") == "mixed" else 0       # (a known mistake, to prove the check)
        return [[q[j:j + 1] for q in out] for j in ((i + off) % n for i in range(n))]

    def run(self):
        from multiprocessing.connection import wait
        try:
            while True:
                if not self.conns:
                    time.sleep(0.05)
                    continue
                got = []
                for c in wait(list(self.conns), 0.2):
                    try:
                        got.append((c, c.recv()))
                    except (EOFError, OSError):
                        self.conns.remove(c)
                if not got:
                    continue
                t = time.perf_counter()
                for (c, _), a in zip(got, self.many([x for _, x in got])):
                    try:
                        c.send(a)
                    except OSError:
                        pass
                self.n += 1
                self.looks += len(got)
                self.busy += time.perf_counter() - t
        except Exception as e:                          # noqa: BLE001 (every battle told, so nothing waits forever)
            self.error = traceback.format_exc()
            for c in self.conns:
                try:
                    c.send(f"{type(e).__name__}: {e}")
                except OSError:
                    pass


def _door(conns, hello=None):
    """A named pipe the workers' battles call: each goes on `conns` (told `hello` first) -> (its address, its key)"""
    import secrets
    from multiprocessing.connection import Listener
    at, key = "\\\\.\\pipe\\others_" + secrets.token_hex(6), secrets.token_hex(16).encode()
    door = Listener(at, family="AF_PIPE", authkey=key, backlog=64)

    def wait_there():
        while True:
            try:
                c = door.accept()
                if hello is not None:
                    c.send(hello)
                conns.append(c)
            except Exception:                           # noqa: BLE001 (a caller gone at once)
                time.sleep(0.05)
    threading.Thread(target=wait_there, daemon=True).start()
    return at, key


def serve(conn, kinds, device, gs_threads):
    """The program with the networks: sends {kind: door}, then answers "how" with {kind: (passes, looks, seconds, error)}."""
    try:
        sys.path[:0] = [str(ROOT)]
        _players()
        doors, how = {}, {}
        sure = bool(os.environ.get("OTHERS_SURE"))      # (watch/others_check.py: always the likeliest move, so a battle can be played again)
        if "golemsmash" in kinds:
            cs: list = []
            g = GolemNet(cs, gs_threads)
            g.start()
            doors["golemsmash"], how["golemsmash"] = _door(cs), lambda: (g.n, g.looks, g.busy, g.error)
        if "lightning" in kinds:
            import rf_match as RM
            import rl.royalefish as R
            RM.make_server()
            model = RM.RF / (RM.MODELS["minion_lightning"][0] + ".pt")
            hello = (R.build_tables(R.rf_dir_of(model)), R.stun_buffs())
            rc: list = []
            r = R.RFServer(lambda: rc, model, device)
            round_, times = r._round, [0, 0.0]

            def timed(*a):
                t = time.perf_counter()
                out = round_(*a)
                times[0] += 1
                times[1] += time.perf_counter() - t
                return out
            r._round = timed
            if sure:
                r._pick = lambda lp: lp.argmax(-1)
            r.start()
            doors["lightning"] = _door(rc, hello)
            how["lightning"] = lambda: (times[0], r.served, times[1], None if r.is_alive() else "its thread ended")
        if "v275" in kinds:
            import firstlight as L
            import fl_match as M
            from rl.cards import CardTable
            # On the processor, whatever `device` says (2026-12-31): beside training the card is full, and its learning step
            # took up to 175 s for 27; there a pass took 62-95 ms, here ~90 for one battle and ~175 for four. And its passes
            # recorded on the card can't share a program with another network there: recording one while Lightning
            # answered stopped both.
            s = L.Server(L.load("general"), "cpu", M.example(L, CardTable()))
            import torch
            torch.set_num_threads(2)                    # (4 threads are no faster)
            if sure:
                s.m.set_ppo_gate_temperature(1e-3), s.m.set_ppo_action_temperature(1e-3), s.m.set_ppo_continue_temperature(1e-3)
            s.start()
            doors["v275"] = (os.environ["FL_PIPE"], os.environ["FL_KEY"].encode())
            how["v275"] = lambda: (s.n, s.looks, s.busy, s.error)
        conn.send(doors)
        while conn.recv() == "how":
            conn.send({k: f() for k, f in how.items()})
    except EOFError:                                    # (the trainer is gone)
        pass
    except Exception:                                   # noqa: BLE001
        try:
            conn.send(traceback.format_exc())
        except OSError:
            pass
    os._exit(0)


class Networks:
    """The trainer's end of serve(): .doors for the workers, how() for the log, stop()"""

    def __init__(self, kinds, device="cuda", gs_threads=2):
        import multiprocessing as mp
        c = mp.get_context("spawn")
        self.c, far = c.Pipe()
        self.p = c.Process(target=serve, args=(far, list(kinds), str(device), gs_threads), daemon=True)
        self.p.start()
        far.close()
        try:
            self.doors = self.c.recv()
        except EOFError:
            self.doors = "it ended at once"
        if isinstance(self.doors, str):
            raise RuntimeError("the other AIs' program didn't start: " + self.doors)
        self.last = {k: (0, 0, 0.0) for k in kinds}

    def how(self) -> dict:
        """Since the last call: {kind: [looks, looks a pass, ms a pass]}; raises if one of them stopped."""
        self.c.send("how")
        now, out = self.c.recv(), {}
        for k, (n, looks, busy, error) in now.items():
            if error:
                raise RuntimeError(f"{k}'s network stopped: {error}")
            n0, l0, b0 = self.last[k]
            self.last[k], d = (n, looks, busy), max(n - n0, 1)
            out[k] = [looks - l0, round((looks - l0) / d, 1), round(1000 * (busy - b0) / d, 1)]
        return out

    def stop(self):
        try:
            self.c.send("stop")
            self.p.join(10)
        except OSError:
            pass
        if self.p.is_alive():
            self.p.terminate()
