"""Choosing moves with the network in one place (the main process, on the GPU) for battles that
run in other processes.

Worker processes play battles and never load PyTorch: loading it sets aside ~1.4 GB of memory in
every process (its GPU libraries), which with 14+ workers made Windows grow the page file to tens
of GB. Each worker instead hands the observations of the players deciding to the main process
(PolicyClient) and gets back the moves, their log-probabilities and the value estimates. The main
process answers all workers from one thread (PolicyServer), batching what has arrived into one
forward pass per network, on the GPU when there is one.

The observations go through shared memory, not the pipe: a Windows pipe holds 8 KB, so sending a
request's ~60 KB of observations blocked each worker until the server read it (that took most of
a worker's time). Each worker owns a block of shared memory with room for every battle it plays
(a "slot" each, plus one for one-off requests); a request on the pipe only says which rows to read.
A slot's rows are written again only after its answer came back, so the server always reads a
complete request.

A request is a list of parts, each for one network: (key, observations, masks). Networks are named
by key: "play" (the policy collecting the current batch, set with set_net) or the path of a saved
policy (.pt, loaded on first use, a few kept). A worker may send several requests before reading
the answers (they come back in order): it asks for one battle's moves and runs another meanwhile.

The server's GPU work has its own stream (PolicyServer.own_stream): the main thread's learning
step runs on the default one, and on a shared stream every answer waited behind whatever part of
the learning step was queued ahead of it.

This module imports PyTorch only inside PolicyServer, so workers can import it freely.
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from multiprocessing import shared_memory

import numpy as np

from .env import OBS_KEYS, PLAY_BASE, SAVE_BASE

ROWS = 4                        # observations a slot holds (a request has at most 3: two players + a snapshot)


def worker_environment():
    """Settings for worker processes, made before they start (they inherit the environment):
    numpy's maths library would otherwise set aside memory for every core in each worker."""
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def raise_priority():
    """Run this process above normal priority (Windows): it picks the moves for every battle, and
    with the battles keeping all cores busy it would otherwise wait its turn for each one."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            k32.SetPriorityClass.restype = wintypes.BOOL
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x8000)      # ABOVE_NORMAL_PRIORITY_CLASS
        except Exception:                           # noqa: BLE001 (only a speed-up)
            pass


def _views(buf, spec, n_slots, rows):
    """numpy arrays over a shared block: per field, shape (n_slots, rows, *field shape)."""
    out, off = {}, 0
    for name, shape, dtype in spec:
        dt = np.dtype(dtype)
        n = n_slots * rows * int(np.prod(shape)) * dt.itemsize
        out[name] = np.ndarray((n_slots, rows, *shape), dt, buffer=buf, offset=off)
        off += (n + 63) // 64 * 64
    return out, off


def _draws(v, s, i, n) -> np.ndarray:
    """Rows i..i+n of slot s's shared move draws (-1 where a block has none: an older client)."""
    return v["draw"][s, i:i + n] if "draw" in v else np.full(n, -1, np.int64)


class PolicyClient:
    """A worker's end: hand over observations, get moves (torch-free). slots: battles that may
    have a request out at the same time (slot `slots` is used by policy())."""

    def __init__(self, conn, slots: int = 1):
        self.conn, self.slots = conn, slots
        self.shm = self.views = None
        # the requests out, oldest first: None for one the server answers, else the number of
        # (empty) parts of one answered here (see send)
        self.pending: deque = deque()
        self.never_saves: set = set()   # the networks known never to save up (the server says so with an answer: see _flush)

    def forced(self, key: str, mask) -> int | None:
        """The only move network `key` can make here, None when it has a choice. Save-ups don't count for one that never saves up."""
        at = np.flatnonzero(mask)
        if len(at) > 1 and key in self.never_saves:
            at = at[(at < SAVE_BASE) | (at >= PLAY_BASE)]
        return int(at[0]) if len(at) == 1 else None

    def _setup(self, obs, mask):
        spec = ([(k, tuple(obs[k].shape), obs[k].dtype.str) for k in OBS_KEYS] + [("mask", tuple(mask.shape), "|b1")]
                + [("draw", (), "<i8")])        # (a row's shared move draw, -1: its own; rl.model.draw_table)
        n_slots = self.slots + 1
        size = sum((n_slots * ROWS * int(np.prod(s)) * np.dtype(d).itemsize + 63) // 64 * 64 for _, s, d in spec)
        self.shm = shared_memory.SharedMemory(create=True, size=size)
        self.views, _ = _views(self.shm.buf, spec, n_slots, ROWS)
        self.conn.send(("hello", self.shm.name, spec, n_slots, ROWS))

    def _put(self, slot, row, obs, mask, draw=-1):
        if self.shm is None:
            self._setup(obs, mask)
        for k in OBS_KEYS:
            self.views[k][slot, row] = obs[k]
        self.views["mask"][slot, row] = mask
        self.views["draw"][slot, row] = draw

    def send(self, parts: list, slot: int = 0, greedy=False):
        """Ask without waiting. parts: [(key, obs_list, mask_list), ...] (lists may be empty).
        greedy: how the moves are picked (rl.model.pick_how / pick_moves; every way through the
        recorded graphs since 2026-12-11); a part may carry its
        own as a 4th item (key, obs_list, mask_list, how), and as a 5th each observation's row of
        the shared move draws (rl.model.draw_table; -1 or None: a draw of its own)."""
        msg, row = [], 0
        for part in parts:
            key, obs_list, mask_list = part[:3]
            how = part[3] if len(part) > 3 else greedy
            if not obs_list:
                msg.append(None)
                continue
            if row + len(obs_list) > ROWS:
                raise ValueError(f"a request holds at most {ROWS} observations")
            draws = part[4] if len(part) > 4 and part[4] is not None else [-1] * len(obs_list)
            for o, m, dw in zip(obs_list, mask_list, draws):
                self._put(slot, row, o, m, -1 if dw is None else int(dw))
                row += 1
            msg.append((key, slot, row - len(obs_list), len(obs_list), how))
        if all(m is None for m in msg):
            # nothing to ask (a battle step where only the bot moves): answered here, in its turn,
            # without a trip to the server. On run3 (2026-12-02) half of all requests were empty
            # and each waited ~1.5 rounds of the server (~14 ms) like the others
            self.pending.append(len(msg))
            return
        self.pending.append(None)
        self.conn.send(msg)

    def recv(self) -> list:
        """The answer to the oldest request not read yet: per part (actions, log-probs, values)."""
        here = self.pending.popleft() if self.pending else None
        if here is not None:
            return [([], [], []) for _ in range(here)]
        r = self.conn.recv()
        while isinstance(r, tuple) and r and r[0] == "never saves":     # (comes before an answer)
            self.never_saves.update(r[1])
            r = self.conn.recv()
        if isinstance(r, tuple) and r and r[0] == "error":
            raise RuntimeError(f"the policy server failed: {r[1]}")
        return [x if x is not None else ([], [], []) for x in r]

    def policy(self, key: str, obs_list: list, mask_list: list, greedy=False):
        """Ask and wait: -> (actions, log-probabilities, values), one each per observation."""
        if not obs_list:
            return [], [], []
        acts, logps, vals = [], [], []
        for i in range(0, len(obs_list), ROWS):         # (in pieces of what one request holds)
            self.send([(key, obs_list[i:i + ROWS], mask_list[i:i + ROWS])], slot=self.slots, greedy=greedy)
            a, lp, v = self.recv()[0]
            acts += a; logps += lp; vals += v
        return acts, logps, vals

    def close(self):
        if self.shm is not None:
            self.views = None
            self.shm.close()
            try:
                self.shm.unlink()
            except Exception:                       # noqa: BLE001 (Windows frees it with the last handle)
                pass
            self.shm = None


def _pieces(parts: list, size: int) -> list:
    """parts ((views, slot, start, n), ...) cut into pieces of at most `size` rows, in order (a part
    split across two pieces where it has to be): the rows come back in the same order."""
    out, cur, k = [], [], 0
    for v, s, i, n in parts:
        while n:
            take = min(n, size - k)
            cur.append((v, s, i, take))
            k, i, n = k + take, i + take, n - take
            if k == size:
                out.append(cur)
                cur, k = [], 0
    if cur:
        out.append(cur)
    return out


class RemoteAgent:
    """An agent(obs, mask, info) whose moves come from the server's network `key`."""

    def __init__(self, client: PolicyClient, key: str, greedy=False):
        self.client, self.key, self.greedy = client, key, greedy

    def __call__(self, obs, mask, info):
        a = self.client.forced(self.key, mask)
        if a is not None:                           # (the only move there is: nothing to ask)
            return a
        return int(self.client.policy(self.key, [obs], [mask], self.greedy)[0][0])


def training_elsewhere(match: str = "train_selfplay.py") -> int | None:
    """The process id of a trainer running outside this process and its parents, or None. A second
    program's move server on the 4 GB GPU starves it (2026-12-13: a stand-alone exam's server took
    the card from 2.0 to 3.9 GB used and update 26215 took 544 s instead of ~20)."""
    try:
        import psutil
    except ImportError:
        return None
    mine = {os.getpid()} | {q.pid for q in psutil.Process().parents()}
    for q in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = q.info["cmdline"] or []
            if (q.info["pid"] not in mine and "python" in (q.info["name"] or "").lower()
                    and any(match in c for c in cmd) and not any(c.endswith("restart_at_snapshot.py") for c in cmd)):
                return q.info["pid"]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


class PolicyServer(threading.Thread):
    """Answers the workers' PolicyClient requests. connections(): the current list of pipe ends
    (read each round, so a replaced worker's new pipe is picked up). make_net(): a fresh network."""

    # saved policies kept loaded (league snapshots, ~7 MB each). 24 until 2026-12-11: --snapshot-focus
    # draws from the last 20 and the stage's kept ones (23 at 24451, one more every 500 updates); with
    # the frozen opponent and the AI that was over 24, and one was dropped and loaded again from disk
    CACHE = 48
    # Saved policies kept in networks of their own, each with its graphs and GPU stream (see
    # _answer_streams): a round answers each network asked on its own stream, all at once. At least
    # SLOTS; more (up to SLOTS_MAX) while the slots' GPU memory stays within SLOT_BUDGET_MB. 3 until
    # 2026-12-13: a round asked for more saved policies than that (league snapshots, the frozen AI,
    # the exam's two), the rest went one after another through the spare network, weights copied in
    # each time (n_copied ~1300-1900 an update, 3-7 s of the server's ~20). A slot took ~220 MB then
    # (each bucket's graph its own memory pool); the 3 slots' ~660 MB plus ~240 is the budget
    # (the card had ~550 MB free with training and an exam running)
    # 2026-12-20: every start made 8 slots (814-852 MB, ~110 MB each) and rounds still asked for more saved
    # policies than that (467 answers an update one after another, weights copied in each time, ~2.3 s of
    # the server's time; 2,942 weight copies into slots). A slot no longer records the 64-row size
    # (SLOT_BUCKETS): over the 215 updates since 30448 not one of 1,834,683 slot answers needed it (993
    # needed 32), and it was ~20 MB of each slot's ~110. At least 8 slots now (never fewer than before:
    # fewer means more copies), more while the total stays within SLOT_BUDGET_MB - lowered 900 -> 860 so
    # the slots together never hold more than the 852 MB they held before (9 at ~90 MB: 810)
    SLOTS = 8
    SLOTS_MAX = 12
    SLOT_BUDGET_MB = 860

    # saved policies kept on the CPU for --saved-on-cpu (~7 MB each in normal memory)
    CPU_CACHE = 32

    # check_half: half precision is good enough while, on average over the positions compared, at most this share of a
    # network's chances moves and its win estimate moves at most HALF_WIN (run5's start over 12,410 human positions: 0.0004
    # and at most 0.0085 at one position; one update's learning moves ~0.05), and at no position more than HALF_MOST
    HALF_MOVED, HALF_WIN, HALF_MOST = 0.01, 0.02, 0.25

    def __init__(self, connections, make_net, device: str = "cpu", cpu_saved: int = 0, check_half: bool = False):
        super().__init__(daemon=True)
        import torch
        self.torch = torch
        self.connections, self.make_net, self.device = connections, make_net, device
        # --saved-on-cpu: saved policies asked for sampled moves (training's snapshot and frozen
        # opponents; an exam's picks stay on the GPU) answered by this many CPU threads in this
        # process, beside the GPU's work and not in its rounds: a request waiting on one is sent
        # when it is done, each worker's answers still in the order asked. The GPU was ~98% busy
        # and heat-throttled (2026-12-14); a CPU pass took ~15-30 ms for 1-4 positions on 2
        # threads and slowed a Python loop beside it only to ~96% (one process of its own would
        # set aside ~1.4 GB for PyTorch, and the PC had ~2 GB left)
        self.cpu_saved = int(cpu_saved or 0)
        self.cpu_nets: OrderedDict = OrderedDict()
        self.cpu_lock = threading.Lock()
        self.cpu_pool = None
        self.cpu_done: deque = deque()          # (finished job, its items), filled by the CPU threads
        self.outq: dict = {}                    # pipe -> its requests not answered yet, in order
        self._wake = None                       # (a pipe the CPU threads ping when a job is done)
        if self.cpu_saved > 0:
            import multiprocessing as _mp
            from concurrent.futures import ThreadPoolExecutor
            self.cpu_pool = ThreadPoolExecutor(self.cpu_saved, thread_name_prefix="saved-on-cpu")
            self._wake = _mp.Pipe(duplex=False)
            self._wake_lock = threading.Lock()
        if str(device).startswith("cuda") and os.environ.get("CR_GPU_SHARE") != "1":
            pid = training_elsewhere()
            if pid is not None:
                raise RuntimeError(f"training (process {pid}) is using the GPU: a second move server on it starves "
                                   f"training (2026-12-13: an update took 544 s). Run this on the CPU "
                                   f"(CUDA_VISIBLE_DEVICES=-1), in a restart gap, or set CR_GPU_SHARE=1 to share anyway")
        self.nets: OrderedDict = OrderedDict()
        self.never_saves: set = set()           # the networks (keys) that never save up (rl.symnet), and which each
        self.told: dict = {}                    # worker has been told of (_tell): they then leave out moments with one move
        # "play" / "spare" -> batch size -> a recorded CUDA graph (see _record_graphs)
        self.graphs: dict = {}
        # moves worked out in half precision on the GPU (user 2026-12-16, a speed test; ROYALE_SERVE_HALF=1):
        # the network under autocast float16, as the learning step runs it; answers back in float32
        # (user 2026-12-16: on for real play - same moves, searches 3-9% faster; for training too since
        # 2026-12-25, checked: check_half)
        self.half = os.environ.get("ROYALE_SERVE_HALF", "1") != "0" and str(device).startswith("cuda")
        # check_half (training, user 2026-12-25): a network answers in half precision only once it was compared with
        # itself in full on real positions (check_half, _check_net); until then, and after a failed check, in full
        self.checking = bool(check_half) and self.half
        self.half_ok: set = set()   # the networks (keys) whose half precision passed
        self.half_rows = None       # the positions to compare on (obs, mask): the newest batch's
        self.half_log: list = []    # the checks since the trainer last took them (half_checks)
        self.spare = None           # the network saved policies are copied into for their graphs
        # the saved policy whose weights the spare network holds now (its key and its network):
        # copied again only when another one is asked for (see _to_spare)
        self.spare_key, self.spare_holds = None, None
        self.spare_copies = 0       # times a saved policy's weights were copied into the spare
        self.stream = None          # the server's own GPU stream (see own_stream), None: the default one
        self._stream_tried = False
        self.shared: dict = {}      # pipe -> (shared block, its views)
        self.lock = threading.Lock()
        self.stopping = False
        self.served = 0             # observations answered (for the log)
        # where the server's time goes: counted always (the trainer logs it), printed with CRTIMING set
        # (per answer through a recorded graph: n_/s_ its count and seconds by kind - "play" the
        # playing policy, "spare" a saved policy the spare network held already, "copied" one whose
        # weights were copied in first, "plain" one answered without a graph; "fill" the seconds
        # putting the inputs together, "obs" the observations answered, "rows" with the padding)
        self.timing = {"rounds": 0, "requests": 0, "groups": 0, "read": 0.0, "answer": 0.0, "send": 0.0,
                       "n_play": 0, "s_play": 0.0, "n_spare": 0, "s_spare": 0.0, "n_copied": 0, "s_copied": 0.0,
                       "n_plain": 0, "s_plain": 0.0, "n_other": 0, "n_short": 0, "fill": 0.0, "obs": 0, "rows": 0, "n_picked": 0, "n_pieces": 0,
                       "n_cpu": 0, "s_cpu": 0.0, "obs_cpu": 0}      # (--saved-on-cpu: passes, their seconds, observations)
        self.timing_print = bool(os.environ.get("CRTIMING"))
        # the saved-policy slots (prepare): each {"net", "graphs", "stream", "key", "holds", "last"};
        # "key"/"holds" the saved policy whose weights it has (as spare_key/spare_holds)
        self.slots: list = []
        self.slot_mb: list = []     # GPU memory each slot took when made (MB reserved, prepare)
        self.slot_copies = 0        # times a saved policy's weights were copied into a slot
        # Several networks of a round each on its own stream (slots, _answer_streams); CRSTREAMS=0:
        # one after another. Run3 15996-17675 ran side by side with every graph recorded on torch's
        # one capture stream: the playing policy got wrong odds for 14-18% of its answers when a
        # saved policy was answered in the same round (up to 33 nats off), ~6% of training moves.
        # Off from 17676 (exact, but the learning step ran at ~68% of its speed beside the server
        # against ~79% side by side: measured 2026-12-04); back on once each network's graphs had a
        # capture stream of their own (_record_graphs) and the side-by-side checks were exact
        # (tests: test_networks_answered_on_their_own_streams; scratchpad gpu_server_probe)
        self.streams_on = self._graphs_on() and os.environ.get("CRSTREAMS", "1") != "0"
        self.round_no = 0
        # (per round answered on several streams: n_streams rounds, b_streams networks in them,
        # s_streams seconds)
        self.timing.update({"n_streams": 0, "b_streams": 0, "s_streams": 0.0, "n_slot": 0, "n_slot_copied": 0,
                            "n_merged": 0})   # (n_merged: saved policies answered for several picks in one replay)
        # (measuring only, 2026-12-20: which recorded batch size each slot answer used - slot_p8 .. slot_p64 -
        # and saved-policy asks too big for any (saved_big, answered one after another): whether slots could
        # keep only the small sizes, which would shrink them without sending anything one after another.
        # bucket_mb: the GPU memory a network's graphs had reserved after each size was recorded)
        self.timing.update({f"slot_p{p}": 0 for p in self.BUCKETS})
        self.timing["saved_big"] = 0
        self.bucket_mb: dict = {}

    def set_net(self, key: str, state_dict):
        """Put (or replace) network `key` with these weights (copied into the same memory, so the
        recorded graphs of "play" keep working with the new weights)."""
        with self.lock:
            net = self.nets.get(key)
            if net is None:
                net = self.nets[key] = self.make_net().to(self.device).eval()
            net.load_state_dict(state_dict)
            self._note_saves(key, net)
            with self.cpu_lock:
                self.cpu_nets.pop(key, None)                    # (a CPU copy would have the old weights)
            if net is self.spare_holds:
                self.spare_key = self.spare_holds = None        # (the spare has its old weights)
            for sl in self.slots:
                if net is sl["holds"]:
                    sl["key"] = sl["holds"] = None              # (that slot has its old weights)
            if key == "play" and "play" not in self.graphs and self._graphs_on():
                try:
                    self.graphs["play"] = self._record_graphs(net)
                except Exception as e:              # noqa: BLE001 (the plain way still works)
                    print(f"policy server: no CUDA graphs ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                    self.graphs.pop("play", None)
            self._settle()
        self.prepare()

    def _in_full(self, key) -> bool:
        """Is network `key` to answer in full precision for now (half precision not checked yet, or found off)?"""
        return self.checking and key not in self.half_ok

    def check_half(self, obs: dict, mask) -> None:
        """Compare half precision with full on these positions: "play" as it is now, and every loaded saved network not
        compared yet. One loaded later is compared as it is loaded (_net). Called by the trainer once new weights are in and
        before any battle asks them; a "play" that fails answers in full precision until the next call."""
        if not self.checking:
            return
        with self.lock:
            self.half_rows = ({k: np.asarray(obs[k]) for k in OBS_KEYS}, np.asarray(mask, bool))
            self.half_ok.discard("play")
            for key in [k for k in self.nets if k not in self.half_ok]:
                self._check_net(key, self.nets[key])

    def half_checks(self) -> list:
        """The checks since the last call: [{"key", "ok", "moved", "most", "win"}]."""
        out, self.half_log = self.half_log, []
        return out

    def _check_net(self, key, net):
        """check_half for one network (the lock held): answered the way the workers' requests are - through its recorded
        graph, a saved one through the spare network's - against the same network run in full precision."""
        torch = self.torch
        ob, m = self.half_rows
        name, n_all, size = "play" if key == "play" else "spare", len(m), self.BUCKETS[-1]
        res, was = {"key": key, "ok": False}, dict(self.timing)
        try:
            hn = self.graphs[name][size]["host_np"] if name in self.graphs and not self._other(net) else None
            views = {k: (v if hn is None else v.astype(hn[k].dtype, copy=False))[None] for k, v in {**ob, "mask": m}.items()}
            moved, win = [], []
            for i in range(0, n_all, size):
                n = min(size, n_all - i)
                dev = {k: torch.as_tensor(v[i:i + n], device=self.device) for k, v in ob.items()}
                dev = {k: v.float() if v.dtype == torch.float16 else v for k, v in dev.items()}
                dm = torch.as_tensor(m[i:i + n], device=self.device)
                with torch.inference_mode():
                    if hn is None:
                        with self._amp():
                            lg, v = net(dev, dm)
                        got = lg.float().masked_fill(~dm, -1e9), v.float().reshape(-1)
                    else:
                        self._settle()
                        with (torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()):
                            if name == "spare":
                                self._to_spare(key, net)
                            gr = self._launch(self.graphs[name], [(views, 0, i, n)], n)
                            got = gr["lg"][:n].cpu(), gr["out"][2][:n].cpu()
                    lg, v = net(dev, dm)
                    want = lg.float().masked_fill(~dm, -1e9), v.float().reshape(-1)
                    p, q = (torch.softmax(x[0].cpu(), -1) for x in (got, want))
                    moved.append(0.5 * (p - q).abs().sum(-1))
                    win.append((got[1].cpu() - want[1].cpu()).abs())
            moved, win = torch.cat(moved), torch.cat(win)
            num = lambda x: round(float(x), 6) if math.isfinite(float(x)) else None     # noqa: E731 (None: a number gone wrong)
            res.update(moved=num(moved.mean()), most=num(moved.max()), win=num(win.mean()))
            # (written so that a number gone wrong - NaN - fails)
            res["ok"] = bool(moved.mean() <= self.HALF_MOVED and moved.max() <= self.HALF_MOST and win.mean() <= self.HALF_WIN)
        except Exception as e:                      # noqa: BLE001 (not compared: full precision)
            res["error"] = f"{type(e).__name__}: {e}"[:200]
        self.timing.update(was)                     # (these answers are no battle's)
        (self.half_ok.add if res["ok"] else self.half_ok.discard)(key)
        self.half_log.append(res)
        if not res["ok"]:
            print(f"half precision for moves: check failed {res} -> full precision"
                  + (" until the next update's check" if key == "play" else " for this saved network"), flush=True)

    def _graphs_on(self) -> bool:
        return self.device.startswith("cuda") and not os.environ.get("CRNOGRAPH")

    def _settle(self):
        """Wait until the GPU work this thread has queued is done. The server's answers run on
        their own stream, which doesn't wait for the caller's: weights copied here must be there
        in full before the next answer reads them."""
        if self.device.startswith("cuda"):
            self.torch.cuda.current_stream(self.device).synchronize()

    def own_stream(self):
        """The server's own GPU stream, made once (None: its work runs on the default stream, as
        it did until 2026-12-02). The main thread's learning step runs on the default stream; with
        the server on it too, each answer queued behind the learning step's work (measured on
        run3, 2026-12-02: battles played at about half speed while a learning step ran, the server
        thread waiting for the GPU 63% of the time against 44% between steps, nobody holding
        Python's lock). A recorded graph runs on whichever stream replays it. The stream asks for
        the highest priority the GPU gives: the answers are small and every battle waits on them.
        CRNOSTREAM=1 turns it off."""
        if not self._stream_tried:
            self._stream_tried = True
            if self._graphs_on() and not os.environ.get("CRNOSTREAM"):
                try:
                    self.stream = self.torch.cuda.Stream(device=self.device, priority=-1)
                except Exception as e:              # noqa: BLE001 (the default stream still works)
                    print(f"policy server: no GPU stream of its own ({type(e).__name__}: {e})",
                          file=sys.stderr, flush=True)
        return self.stream

    def prepare(self):
        """Record the graphs of the spare network that saved policies (league snapshots, an
        examined policy) are copied into before each answer. Called before the workers ask: a
        graph is recorded while nothing else runs on the GPU."""
        with self.lock:
            self.own_stream()
            if "spare" in self.graphs or not self._graphs_on():
                return
            try:
                self.spare = self.make_net().to(self.device).eval()
                self._one_block(self.spare)         # (before recording: a graph keeps where the weights are)
                self.graphs["spare"] = self._record_graphs(self.spare)
            except Exception as e:                  # noqa: BLE001 (the plain way still works)
                print(f"policy server: no CUDA graphs for saved policies ({type(e).__name__}: {e})",
                      file=sys.stderr, flush=True)
                self.graphs.pop("spare", None)
            if self.streams_on and self.stream is not None and "spare" in self.graphs:
                try:
                    mb = lambda: self.torch.cuda.memory_reserved(self.device) / 2**20   # noqa: E731
                    while len(self.slots) < self.SLOTS_MAX:
                        # (past SLOTS: only while one more slot of the last one's size fits the budget)
                        if len(self.slots) >= self.SLOTS and sum(self.slot_mb) + self.slot_mb[-1] > self.SLOT_BUDGET_MB:
                            break
                        before = mb()
                        net = self.make_net().to(self.device).eval()
                        self._one_block(net)
                        self.slots.append({"net": net, "graphs": self._record_graphs(net, self.SLOT_BUCKETS), "key": None, "holds": None,
                                           "stream": self.torch.cuda.Stream(device=self.device, priority=-1), "last": -1})
                        self.torch.cuda.synchronize(self.device)
                        self.slot_mb.append(round(mb() - before, 1))
                except Exception as e:              # noqa: BLE001 (one network after another still works)
                    print(f"policy server: no saved-policy slots ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                    self.slots = []
                if self.slots:
                    print(f"policy server: {len(self.slots)} saved-policy slots, {sum(self.slot_mb):.0f} MB "
                          f"({', '.join(f'{x:.0f}' for x in self.slot_mb)})", flush=True)
            self._settle()

    # Batch sizes with a recorded graph of "play": a request batch is padded up to the next one.
    # Replaying a graph launches the whole network at once; run op by op, launching its ~50 GPU
    # operations costs more than computing them (measured: 1.15 vs 2.74 ms for 20 observations).
    # Every size costs the same per row (run5's network, 2026-12-25: 0.19-0.21 ms a row from 16 rows to 128), so padding is
    # wasted work: 4, 24 and 48 since then (31,000 positions an update were padded to 52,000)
    BUCKETS = (4, 8, 16, 24, 32, 48, 64)
    # ... and the sizes a saved-policy slot records (see SLOTS): an ask of more rows than its largest goes
    # the one-after-another way through the spare network, which records them all (BUCKETS). Each size a
    # slot records adds to its memory (the last restart's slot: 44 MB with 8 rows, 48 with 16, 68 with 32,
    # 88 with 64). CR_SLOT_BUCKETS="8,16,32,64" records them all again, as before 2026-12-20
    SLOT_BUCKETS = tuple(sorted(int(x) for x in os.environ.get("CR_SLOT_BUCKETS", "4,8,16,32").split(",")))

    def _amp(self):
        """The network's pass in half precision when self.half (autocast; weights cast on the fly, no
        cache, so a recorded graph holds no stale copy of them), else as it is."""
        if not self.half:
            return contextlib.nullcontext()
        return self.torch.autocast("cuda", dtype=self.torch.float16, cache_enabled=False)

    def _record_graphs(self, net, buckets=None) -> dict:
        """-> batch size -> a recorded graph of `net` (forward pass and sampling), for each size in
        `buckets` (default BUCKETS), smallest first."""
        torch = self.torch
        graphs = {}
        from .env import (CARD_SLOTS, CL_F, FX_F, GRID_C, H, MAX_PLAYS, MAX_SHOTS, MAX_UNITS, N_ACTIONS, N_SCALARS, OPP_KINDS,
                          PLAY_F, SHOT_F, UNIT_F, US_F, W)
        from .model import draw_table
        shapes = {"grid": ((GRID_C, H, W), torch.float32), "units": ((MAX_UNITS, UNIT_F), torch.float32),
                  "unit_ids": ((MAX_UNITS,), torch.int64), "hand": ((5,), torch.int64), "cycle": ((3,), torch.int64),
                  "opp": ((8,), torch.int64), "scalars": ((N_SCALARS,), torch.float32),
                  "opp_kind": ((len(OPP_KINDS),), torch.float32), "opp_real": ((8,), torch.int64), "opp_elixir": ((1,), torch.float32),
                  "read": ((1,), torch.float32),
                  "plays": ((MAX_PLAYS, PLAY_F), torch.float32), "play_ids": ((MAX_PLAYS,), torch.int64),
                  "unit_fx": ((MAX_UNITS, FX_F), torch.float32), "unit_bits": ((MAX_UNITS, 2), torch.int64),
                  "unit_state": ((MAX_UNITS, US_F), torch.float32),
                  "shots": ((MAX_SHOTS, SHOT_F), torch.float32), "shot_ids": ((MAX_SHOTS,), torch.int64),
                  "card_live": ((CARD_SLOTS, CL_F), torch.float32), "tower_kind": ((2,), torch.int64),
                  "deck": ((8,), torch.int64), "card_level": ((CARD_SLOTS, 2), torch.float32)}
        assert set(shapes) == set(OBS_KEYS), "a recorded graph needs the shape of every part of the observation"
        # Each network's graphs are recorded on a capture stream of its own. torch.cuda.graph's
        # default is one capture stream for the whole process, and cuBLAS keeps its scratch memory
        # (workspace) per stream, so every recorded graph had the same scratch memory baked in:
        # replayed side by side (_answer_streams) they wrote over each other's half-done numbers -
        # the wrong odds of 2026-12-04. A network's own buckets are never replayed at once.
        cap = torch.cuda.Stream(device=self.device)
        # one memory pool for all of a network's buckets: they are never replayed at once (one
        # bucket a round, on the network's one stream), so their working memory can be the same
        # (each bucket's own pool made a slot ~220 MB, 2026-12-13). What a graph hands back (out,
        # lg) stays held, so a later capture doesn't reuse it
        pool = None
        mb0 = torch.cuda.memory_reserved(self.device) if torch.cuda.is_available() else 0
        for P in sorted(buckets or self.BUCKETS):
            # every input and the mask in one block of memory, on the GPU and pinned on the host, so a
            # batch goes over in one copy instead of one per part (~20). Each copy is a driver call
            # that queues behind the learning step's (run3 16200, py-spy: the per-part copies were
            # ~30% of the server's time while learning ran)
            lay, off = {}, 0
            for k, (s, d) in list(shapes.items()) + [("mask", ((N_ACTIONS,), torch.bool)), ("draw", ((), torch.int64))]:
                nb = P * math.prod(s) * torch.empty((), dtype=d).element_size()
                lay[k] = (off, nb, s, d)
                off += (nb + 255) // 256 * 256      # (each part aligned)
            dev_b = torch.zeros(off, dtype=torch.uint8, device=self.device)
            host_b = torch.zeros(off, dtype=torch.uint8).pin_memory()

            def part(buf, k):
                o, nb, s, d = lay[k]
                return buf[o:o + nb].view(d).view(P, *s)
            st = {k: part(dev_b, k) for k in shapes}
            st_m = part(dev_b, "mask")
            st_m[:, 0] = True                       # (a legal move in every row while recording)
            st_u = torch.rand((P, N_ACTIONS), device=self.device)
            st_d = part(dev_b, "draw")              # (each row's shared move draw, -1: its own)
            table = draw_table(self.device)
            host_np = {k: part(host_b, k).numpy() for k in list(shapes) + ["mask", "draw"]}

            def body():
                with self._amp():
                    logits, v = net(st, st_m)
                logits, v = logits.float(), v.float()
                lg = logits.masked_fill(~st_m, -1e9)
                # Gumbel-max: argmax(logits + Gumbel noise) is a sample of softmax(logits); a row
                # with a shared move draw takes its noise from that row of the table
                u = torch.where((st_d >= 0)[:, None], table[st_d.clamp_min(0)], st_u)
                a = (lg - torch.log(-torch.log(u.clamp_min(1e-20)))).argmax(-1)
                # (lg also comes out: a forced pick - a search's "i-th best tile" or "best of this
                # kind of move", or greedy - is made from it after the replay, see _graph_moves.
                # It is computed anyway; as an output it only stays where it is, P x N_ACTIONS floats)
                return a, torch.log_softmax(lg, -1).gather(1, a[:, None])[:, 0], v.reshape(-1), lg

            with torch.inference_mode():
                cap.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap):       # (warmed up where it is recorded)
                    for _ in range(3):
                        body()
                torch.cuda.current_stream().wait_stream(cap)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=cap, capture_error_mode="thread_local"):
                    out = body()
                pool = g.pool()
                # (a network that can leave its empty rows out, rl.symnet: the same pass cut to SHORT rows, for when they fit;
                # the same inputs and memory)
                short = None
                if getattr(net, "SHORT", None):
                    net.short = net.SHORT
                    try:
                        with torch.cuda.stream(cap):
                            for _ in range(3):
                                body()
                        torch.cuda.current_stream().wait_stream(cap)
                        gs = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gs, pool=pool, stream=cap, capture_error_mode="thread_local"):
                            outs = body()
                    finally:
                        net.short = None
                    short = {"g": gs, "out": outs[:3], "lg": outs[3], "rows": net.SHORT, "used": net.rows_used}
            self.bucket_mb[P] = round((torch.cuda.memory_reserved(self.device) - mb0) / 2**20, 1)
            graphs[P] = {"g": g, "in": st, "m": st_m, "u": st_u, "d": st_d, "dev_b": dev_b, "host_b": host_b, "host_np": host_np,
                         "out": out[:3], "lg": out[3], "short": short}
        return graphs

    def _answer_graph(self, name, parts, n):
        """An answer through a recorded graph of network `name`: -> flat (acts, logps, vals)."""
        return self._collect(self._launch(self.graphs[name], parts, n), n)

    @staticmethod
    def _collect(gr, n):
        """The answer of a graph replayed by _launch (waits for it): -> flat (acts, logps, vals)."""
        a, lp, val = (x[:n].cpu() for x in gr["out"])
        return a.tolist(), lp.tolist(), val.tolist()

    def _launch(self, graphs, parts, n):
        """The inputs into one of `graphs` (batch size -> recorded graph) and its replay queued on
        the current stream, not waited for: -> that graph (_collect reads its answer)."""
        torch = self.torch
        P = next(p for p in graphs if p >= n)                 # (graphs: smallest size first)
        gr = graphs[P]
        hn = gr["host_np"]
        with torch.inference_mode():
            t0 = time.perf_counter()
            for k in OBS_KEYS + ("mask",):
                h = hn[k]
                np.concatenate([v[k][s, i:i + c] for v, s, i, c in parts], out=h[:n])
                h[n:] = h[0]                        # padding rows: copies of a real one
            np.concatenate([_draws(v, s, i, c) for v, s, i, c in parts], out=hn["draw"][:n])
            self.timing["fill"] += time.perf_counter() - t0
            self.timing["obs"] += n
            self.timing["rows"] += P
            gr["dev_b"].copy_(gr["host_b"], non_blocking=True)      # (all the parts at once)
            gr["u"].uniform_()
            sh = gr["short"]
            if sh is not None and int(sh["used"]({k: hn[k][:n] for k in OBS_KEYS}).max()) <= sh["rows"]:
                gr = {**gr, "g": sh["g"], "out": sh["out"], "lg": sh["lg"]}
                self.timing["n_short"] += 1
            gr["g"].replay()
        return gr

    def _graph_moves(self, name, key, src, parts, n, how=False):
        """_answer_graph on the server's own stream (own_stream), a saved policy's weights (`src`)
        put into the spare network first. Everything here works on memory set aside before: the
        stream takes no GPU memory of its own. how: a pick other than sampling (rl.model.pick_how:
        greedy, a temperature, a search's forced pick) is made by pick_moves from the graph's
        logits after the replay - as the plain way (_answer) makes it from the network's."""
        torch = self.torch
        with (torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()):
            if src is not None:
                self._to_spare(key, src)
            if how is False or how is None:
                return self._answer_graph(name, parts, n)
            from .model import pick_moves
            gr = self._launch(self.graphs[name], parts, n)
            with torch.inference_mode():
                a, lp = pick_moves(gr["lg"][:n], gr["m"][:n], how, draw=gr["d"][:n])
                return a.tolist(), lp.tolist(), gr["out"][2][:n].tolist()

    @staticmethod
    def _weights(net) -> list:
        """A network's weights as a list, in state_dict order (kept on the network: the tensors
        stay the same ones when new weights are loaded into it)."""
        w = net.__dict__.get("_weight_list")
        if w is None:
            w = net.__dict__["_weight_list"] = list(net.state_dict().values())
        return w

    def _one_block(self, net):
        """Lay the network's learned weights out in one block of memory (each weight then a view
        into it), so that all of them are copied from one network to another in one go (see
        _to_spare). The block is kept on the network with what is not in it (the buffers).
        Takes GPU memory for a moment: called where a network is loaded, on the default stream."""
        torch = self.torch
        named, seen, ps = dict(net.named_parameters(remove_duplicate=False)), set(), []
        for name in net.state_dict():               # (state_dict order: the same for every network)
            p = named.get(name)
            if p is not None and id(p) not in seen and p.dtype == torch.float32:
                seen.add(id(p))
                ps.append(p)
        with torch.no_grad():
            block = torch.cat([p.detach().reshape(-1) for p in ps])
            at = 0
            for p in ps:
                p.data = block[at:at + p.numel()].view(p.shape)
                at += p.numel()
        net.__dict__.pop("_weight_list", None)      # (the old list pointed at the old memory)
        net.__dict__["_block"] = block
        net.__dict__["_block_rest"] = [t for t in net.state_dict().values()
                                       if not any(t.data_ptr() == p.data_ptr() for p in ps)]
        return block

    def _to_spare(self, key: str, net):
        """The saved policy's weights (`net`, from _net(key)) into the spare network the graphs
        were recorded on, unless the spare holds them already. Until 2026-12-02 they were copied
        before every answer: with one saved policy asked again and again (an exam: one snapshot
        for 800 battles) that was the same ~60 tensors over and over, 15-28% of the server
        thread's time on run3. Since later that day the copy is one block (_one_block) instead of
        ~75 tensors one by one: with an exam running beside the league's snapshots the spare
        changed hands before 0.9 answers a round, ~3.5 ms each time, 48% of the server's GPU time."""
        if self.spare_holds is net and self.spare_key == key:
            return
        a, b = self.spare.__dict__.get("_block"), net.__dict__.get("_block")
        with self.torch.inference_mode():
            if a is not None and b is not None and a.shape == b.shape:
                a.copy_(b)
                for x, y in zip(self.spare.__dict__["_block_rest"], net.__dict__["_block_rest"]):
                    x.copy_(y)
            else:                                   # (a network not laid out in one block: one by one)
                ws, wn = self._weights(self.spare), self._weights(net)
                if len(ws) != len(wn) or any(x.shape != y.shape for x, y in zip(ws, wn)):
                    # (not the same layers - one has the attention core, the other not: a copy would
                    # put weights in the wrong places. Never in training, where --core gives every
                    # network of the server one)
                    raise RuntimeError(f"saved policy {key} has other layers than the server's networks "
                                       "(the attention core or the slot scorer?): set rl.model.ClashNet.use_core / use_slots to match")
                self.torch._foreach_copy_(ws, wn)
        self.spare_key, self.spare_holds = key, net
        self.spare_copies += 1

    def _saved(self, key: str):
        """The network of a saved AI's file, on the CPU: of this server's own make when it is of that kind (so that its
        weights fit the recorded networks), else as its file says it is (rl.nets: run3's AIs beside run5's)."""
        from .nets import alike, is_sym, net_for, weights
        st = self.torch.load(key, map_location="cpu", weights_only=False)
        net = self.make_net()
        if is_sym(st) or is_sym(net.state_dict()):
            own = net
            net = net_for(st)
            net.__dict__["_other_kind"] = not alike(net, own)
        else:                                       # (both rl.model.ClashNet)
            net.load_state_dict(weights(st))
        return net

    @staticmethod
    def _other(net) -> bool:
        """Has this network other layers than the server's own (_saved)? It can't be copied into the networks the graphs were
        recorded on, so it answers by itself."""
        return net.__dict__.get("_other_kind", False)

    def _net(self, key: str):
        net = self.nets.get(key)
        if net is None:
            net = self._saved(key).to(self.device).eval()
            self._note_saves(key, net)
            if self.spare is not None and "_block" in self.spare.__dict__ and not self._other(net):
                self._one_block(net)
            self._settle()                          # (on the GPU in full before the server's stream reads it)
            self.nets[key] = net
            self.half_ok.discard(key)
            if self.checking and self.half_rows is not None:
                self._check_net(key, net)
            while len(self.nets) > self.CACHE:
                old = next((k for k in self.nets if k != "play"), None)
                if old is None:
                    break
                self.nets.pop(old)
        else:
            self.nets.move_to_end(key)
        return net

    def stop(self):
        self.stopping = True
        if self.cpu_pool is not None:
            self.cpu_pool.shutdown(wait=False, cancel_futures=True)

    def _on_cpu(self, key, greedy) -> bool:
        """Is this group answered on the CPU (--saved-on-cpu)? A saved policy's sampled moves from
        a file; never "play" or a pick made another way (an exam's)."""
        return (self.cpu_pool is not None and key != "play" and (greedy is False or greedy is None)
                and isinstance(key, str) and os.path.isfile(key))

    def _cpu_net(self, key):
        with self.cpu_lock:
            net = self.cpu_nets.get(key)
            if net is not None:
                self.cpu_nets.move_to_end(key)
                return net
        net = self._saved(key).to("cpu").eval()
        self._note_saves(key, net)
        with self.cpu_lock:
            net = self.cpu_nets.setdefault(key, net)
            while len(self.cpu_nets) > self.CPU_CACHE:
                self.cpu_nets.popitem(last=False)
        return net

    def _cpu_answer(self, key, greedy, ob, m, dr):
        """One CPU pass for a saved policy (in a CPU thread) -> (acts, logps, vals) as lists."""
        torch = self.torch
        from .model import pick_moves
        t0 = time.perf_counter()
        net = self._cpu_net(key)
        with torch.inference_mode():
            o = {k: torch.as_tensor(v) for k, v in ob.items()}
            for k in OBS_KEYS:
                if o[k].dtype == torch.float16:
                    o[k] = o[k].float()
            mt = torch.as_tensor(m)
            logits, val = net(o, mt)
            a, lp = pick_moves(logits, mt, greedy, draw=dr if (dr >= 0).any() else None)
            out = a.tolist(), lp.tolist(), val.reshape(-1).tolist()
        t = self.timing
        t["n_cpu"] += 1
        t["s_cpu"] += time.perf_counter() - t0
        t["obs_cpu"] += len(out[0])
        return out

    def _cpu_submit(self, key, greedy, items, entries):
        """Hand a saved policy's group to the CPU threads (copies of its rows: the worker writes
        its block again only after its answer)."""
        parts = [it[2] for it in items]
        ob = {k: np.concatenate([v[k][s, i:i + n] for v, s, i, n in parts]) for k in OBS_KEYS}
        m = np.concatenate([v["mask"][s, i:i + n] for v, s, i, n in parts])
        dr = np.concatenate([_draws(v, s, i, n) for v, s, i, n in parts])
        fut = self.cpu_pool.submit(self._cpu_answer, key, greedy, ob, m, dr)
        job = (key, [(entries[r], j, it[3]) for r, j, it in items])

        def done(f, job=job):
            self.cpu_done.append((f, job))
            with self._wake_lock:
                try:
                    self._wake[1].send(None)
                except (OSError, ValueError):
                    pass
        fut.add_done_callback(done)

    def _cpu_collect(self):
        """The CPU threads' finished answers into their requests."""
        while self.cpu_done:
            f, (key, places) = self.cpu_done.popleft()
            try:
                a, lp, val = f.result()
                err = None
            except Exception as e:                  # noqa: BLE001 (that request gets an error, not a hang)
                err = f"{key}: {type(e).__name__}: {e}"
            j0 = 0
            for entry, j, n in places:
                if err is None:
                    entry["ans"][j] = (a[j0:j0 + n], lp[j0:j0 + n], val[j0:j0 + n])
                    self.served += n
                else:
                    entry["err"] = entry["err"] or err
                j0 += n
                entry["left"] -= 1

    def _note_saves(self, key, net):
        """Remember whether network `key` never saves up."""
        if getattr(net, "no_saves", False):
            self.never_saves.add(key)
        elif key in self.never_saves:
            raise RuntimeError(f"network {key} never saved up and now does: the workers were told otherwise")

    def _tell(self, c):
        """Before an answer to pipe c: the networks that never save up which it hasn't been told of."""
        new = self.never_saves - self.told.setdefault(c, set())
        if new:
            c.send(("never saves", sorted(new)))
            self.told[c] |= new

    def _flush(self):
        """Send every request whose answers are all in, each pipe's in the order asked."""
        for c, q in list(self.outq.items()):
            while q and q[0]["left"] <= 0:
                e = q.popleft()
                try:
                    self._tell(c)
                    c.send(("error", e["err"]) if e["err"] else e["ans"])
                except (OSError, ValueError):
                    pass
            if not q:
                self.outq.pop(c, None)

    def _forget(self, c):
        self.outq.pop(c, None)
        self.told.pop(c, None)
        sh = self.shared.pop(c, None)
        if sh is not None:
            try:
                sh[0].close()
            except Exception:                       # noqa: BLE001
                pass

    def _fits(self, name, parts) -> bool:
        """Do these observations have the shapes and types the graphs were recorded with?"""
        g = self.graphs[name] if isinstance(name, str) else name
        gr = g[min(g)]                              # (its smallest size: a slot's sizes need not be BUCKETS)
        v, hn = parts[0][0], gr["host_np"]
        for k in OBS_KEYS:
            if v[k].shape[2:] != hn[k].shape[1:] or v[k].dtype != hn[k].dtype:
                return False
        return v["mask"].shape[2:] == hn["mask"].shape[1:]

    def _to_slot(self, sl, key, net):
        """A saved policy's weights into slot `sl` (as _to_spare, on the current stream)."""
        a, b = sl["net"].__dict__.get("_block"), net.__dict__.get("_block")
        with self.torch.inference_mode():
            if a is not None and b is not None and a.shape == b.shape:
                a.copy_(b)
                for x, y in zip(sl["net"].__dict__["_block_rest"], net.__dict__["_block_rest"]):
                    x.copy_(y)
            else:
                self.torch._foreach_copy_(self._weights(sl["net"]), self._weights(net))
        sl["key"], sl["holds"] = key, net
        self.slot_copies += 1

    def _answer_streams(self, groups) -> tuple:
        """The groups ((key, greedy) -> items, as run() makes them) that recorded graphs can answer,
        each network on its own GPU stream, all queued before any is waited for: "play" on the
        server's stream, each saved policy in a slot of its own (its weights copied in only when the
        slot held another). The networks' GPU work overlaps: a round of 3 networks took ~15-30%
        less time than one after another (measured 2026-12-04 with training running; the network
        is small, so each pass leaves most of the GPU idle). A saved policy's moves picked another
        way than sampling (rl.model.pick_how: an exam's "split0.1") go this way too, the pick made
        from the graph's logits as _graph_moves does: until 2026-12-12 they went one after another
        through the one spare network, its weights copied in for nearly every answer as the two
        sides took turns - stage 8's first exam (both sides at split0.1) ran ~14 games a minute
        against stage 7's ~62, and slowed training's own moves ~3x meanwhile.
        A saved policy asked with several picks in one round is answered by one replay for all of them
        (n_merged).
        -> ({(key, greedy): flat answers}, the groups left for _answer: the playing policy's
        picked moves (the searches' forced picks), too many rows, more saved policies than slots)."""
        torch = self.torch
        from .model import pick_moves
        done, rest, plan, want = {}, {}, [], []
        # One pass per network a round, over every pick asked of it: a saved policy asked with several
        # picks at once - the frozen AI sampled as a training opponent and at split0.1 in the exam -
        # took a slot (or an answer one after another, its weights copied in) for each until
        # 2026-12-12. A unit: (key, [(its group, items, parts, rows)]), answered by one replay.
        by_key: dict = {}
        for (key, greedy), items in groups.items():
            parts = [it[2] for it in items]
            n = sum(p[3] for p in parts)
            picked = not (greedy is False or greedy is None)
            if key != "play":
                self._net(key)                      # (loaded now, so that half precision is compared for it first)
            if (picked and key == "play") or self._in_full(key) or n > (self.BUCKETS[-1] if key == "play" else self.SLOT_BUCKETS[-1]):
                rest[(key, greedy)] = items
                if key != "play" and not self._in_full(key):
                    self.timing["saved_big"] += 1
            else:
                by_key.setdefault(key, []).append(((key, greedy), items, parts, n))
        units = []
        for key, subs in by_key.items():
            if len(subs) > 1 and sum(s[3] for s in subs) <= (self.BUCKETS[-1] if key == "play" else self.SLOT_BUCKETS[-1]):
                units.append((key, subs))
                self.timing["n_merged"] += 1
            else:                                   # (too many rows for one replay: each pick on its own)
                units += [(key, [s]) for s in subs]
        for key, subs in units:
            parts = [p for s in subs for p in s[2]]
            n = sum(s[3] for s in subs)
            if key == "play":
                if "play" in self.graphs and self._fits("play", parts):
                    plan.append(((key, subs), parts, n, self.graphs["play"], self.stream, None, None))
                else:
                    rest.update({s[0]: s[1] for s in subs})
            elif self._fits(self.slots[0]["graphs"], parts) and not self._other(self._net(key)):
                want.append(((key, subs), parts, n, self._net(key)))
            else:
                rest.update({s[0]: s[1] for s in subs})
        # saved policies: first those a slot holds already, then the others into the slots left
        # (the one used longest ago first); any beyond the slots go one after another (_answer)
        taken = set()
        for w in sorted(want, key=lambda w: not any(x["holds"] is w[3] and x["key"] == w[0][0] for x in self.slots)):
            u, parts, n, net = w
            sl = next((x for x in self.slots if x["holds"] is net and x["key"] == u[0] and id(x) not in taken), None)
            if sl is None:
                free = [x for x in self.slots if id(x) not in taken
                        and not any(v[3] is x["holds"] and v[0][0] == x["key"] for v in want)]
                sl = min(free, key=lambda x: x["last"]) if free else None
            if sl is None:
                rest.update({s[0]: s[1] for s in u[1]})
                continue
            taken.add(id(sl))
            plan.append((u, parts, n, sl["graphs"], sl["stream"], sl, net))
        if not plan:
            return done, rest
        t0 = time.perf_counter()
        self.round_no += 1
        launched = []
        # (no stream waits for the default one, where the learning step runs: weights loaded or
        # set there are waited for in full where they are (_net, set_net: _settle))
        for u, parts, n, graphs, stream, sl, net in plan:
            with torch.cuda.stream(stream):
                if sl is not None:
                    self.timing["n_slot"] += 1
                    self.timing[f"slot_p{next(p for p in self.BUCKETS if p >= n)}"] += 1
                    if not (sl["holds"] is net and sl["key"] == u[0]):
                        self._to_slot(sl, u[0], net)
                        self.timing["n_slot_copied"] += 1
                    sl["last"] = self.round_no
                else:
                    self.timing["n_play"] += 1
                launched.append((u, stream, self._launch(graphs, parts, n), n))
        for u, stream, gr, n in launched:
            with torch.cuda.stream(stream):
                flat = None
                j = 0                               # (each pick's rows, in the order its parts went in)
                for g, _, _, m in u[1]:
                    if g[1] is False or g[1] is None:
                        if flat is None:
                            flat = self._collect(gr, n)
                        done[g] = tuple(x[j:j + m] for x in flat)
                    else:                           # (a pick made from the graph's logits: _graph_moves)
                        with torch.inference_mode():
                            a, lp = pick_moves(gr["lg"][j:j + m], gr["m"][j:j + m], g[1], draw=gr["d"][j:j + m])
                            done[g] = (a.tolist(), lp.tolist(), gr["out"][2][j:j + m].tolist())
                        self.timing["n_picked"] += 1
                    j += m
        self.timing["n_streams"] += 1
        self.timing["b_streams"] += len(plan)
        self.timing["s_streams"] += time.perf_counter() - t0
        return done, rest

    def _answer(self, key, greedy, parts):
        """One forward pass for every part asking network `key`. parts: (views, slot, start, n).
        -> per part (acts, logps, vals)."""
        torch = self.torch
        from .model import pick_moves
        n_all = sum(p[3] for p in parts)
        name = "play" if key == "play" else "spare"
        # Through the recorded graphs: every pick (a sampled move, or one pick_moves makes from the
        # graph's logits: greedy, a temperature, a search's forced pick), and more rows than the
        # largest graph in pieces of it. Until 2026-12-11 only sampled moves of at most 64 rows
        # went this way; the rest - mostly the searches' forced candidate picks, ~9 per search -
        # went the plain way, op by op on the default stream behind the learning step's work:
        # ~50 ms each, 12-17 s of the server's ~31 s per update with 4 search teachers (run3 24600)
        with self.lock:
            other = name == "spare" and self._other(self._net(key))
            full = self._in_full(key)               # (read after _net: a network just loaded is compared there)
        if name in self.graphs and not other and not full and self._fits(name, parts):
            with self.lock:
                # (a saved policy is loaded on the default stream, like everything that takes GPU memory)
                src = self._net(key) if name == "spare" else None
                copies, t_g = self.spare_copies, time.perf_counter()
                a, lp, val = [], [], []
                pieces = _pieces(parts, self.BUCKETS[-1])
                for piece in pieces:
                    n = sum(p[3] for p in piece)
                    try:
                        x = self._graph_moves(name, key, src, piece, n, greedy)
                    except Exception as e:              # noqa: BLE001
                        if self.stream is None:
                            raise
                        # its own stream failed: back to the default one for good, and this answer again
                        print(f"policy server: its own GPU stream failed ({type(e).__name__}: {e}); "
                              "using the default stream", file=sys.stderr, flush=True)
                        self.stream = None
                        self.spare_key = self.spare_holds = None
                        x = self._graph_moves(name, key, src, piece, n, greedy)
                    a += x[0]; lp += x[1]; val += x[2]
                kind = "play" if src is None else "copied" if self.spare_copies > copies else "spare"
                self.timing["n_" + kind] += 1
                self.timing["s_" + kind] += time.perf_counter() - t_g
                if not (greedy is False or greedy is None):
                    self.timing["n_picked"] += 1        # (a pick made from the graph's logits)
                self.timing["n_pieces"] += len(pieces) - 1
            out, j = [], 0
            for *_, n in parts:
                out.append((a[j:j + n], lp[j:j + n], val[j:j + n]))
                j += n
            return out
        t_g = time.perf_counter()
        self.timing["n_plain"] += 1
        self.timing["n_other"] += other             # (a saved AI of the other kind)
        with self.lock, torch.inference_mode():
            net = self._net(key)
            ob = {k: torch.as_tensor(np.concatenate([v[k][s, i:i + n] for v, s, i, n in parts]), device=self.device)
                  for k in OBS_KEYS}
            for k in OBS_KEYS:
                if ob[k].dtype == torch.float16:
                    ob[k] = ob[k].float()
            m = torch.as_tensor(np.concatenate([v["mask"][s, i:i + n] for v, s, i, n in parts]), device=self.device)
            with (contextlib.nullcontext() if full else self._amp()):
                logits, val = net(ob, m)
            logits, val = logits.float(), val.float()
            dr = np.concatenate([_draws(v, s, i, n) for v, s, i, n in parts])
            a, lp = pick_moves(logits, m, greedy, draw=dr if (dr >= 0).any() else None)
            a, lp, val = a.tolist(), lp.tolist(), val.reshape(-1).tolist()
        self.timing["s_plain"] += time.perf_counter() - t_g
        self.timing["obs"] += n_all
        self.timing["rows"] += n_all
        out, j = [], 0
        for *_, n in parts:
            out.append((a[j:j + n], lp[j:j + n], val[j:j + n]))
            j += n
        return out

    def run(self):
        from multiprocessing.connection import wait
        while not self.stopping:
            conns = [c for c in self.connections() if c is not None and not c.closed]
            for c in list(self.shared):
                if c not in conns:
                    self._forget(c)                 # a replaced worker's block
            if not conns:
                threading.Event().wait(0.05)
                continue
            try:
                ready = wait(conns + ([self._wake[0]] if self._wake else []), timeout=0.1)
            except (OSError, ValueError):           # a pipe closed while waiting (a worker replaced)
                continue
            if self._wake and self._wake[0] in ready:
                ready = [c for c in ready if c is not self._wake[0]]
                while self._wake[0].poll():
                    self._wake[0].recv()
            if self.cpu_pool is not None:
                self._cpu_collect()
                self._flush()
            t_round = time.perf_counter()
            # every request waiting on a ready pipe (a worker may have sent more than one)
            reqs = []
            for c in ready:
                try:
                    while True:
                        msg = c.recv()
                        if isinstance(msg, tuple) and msg and msg[0] == "hello":
                            _, name, spec, n_slots, rows = msg
                            self._forget(c)
                            shm = shared_memory.SharedMemory(name=name)
                            self.shared[c] = (shm, _views(shm.buf, spec, n_slots, rows)[0])
                        else:
                            reqs.append((c, msg))
                        if not c.poll():
                            break
                except (EOFError, OSError):
                    self._forget(c)                 # that worker is gone; it will be replaced
            if not reqs:
                continue
            t_read = time.perf_counter()
            # one forward pass per network over all parts that ask it
            groups: dict = {}
            for r, (c, msg) in enumerate(reqs):
                views = self.shared.get(c, (None, None))[1]
                if views is None:
                    # its pipe closed after this request was read (an exam closes its pipes as it ends):
                    # nobody waits for the answer. Until 2026-12-18 its parts went in with no observations,
                    # failed the whole round - every request asking the same network (training's own games
                    # against the frozen AI too) answered with an error - and switched the streams off
                    continue
                for j, part in enumerate(msg):
                    if part is not None:
                        key, slot, start, n, greedy = part
                        groups.setdefault((key, greedy), []).append((r, j, (views, slot, start, n)))
            answers = [[None] * len(msg) for _, msg in reqs]
            failed: dict = {}                       # request -> why one of its networks failed
            entries = None
            if self.cpu_pool is not None:
                # (each request waits in its pipe's queue until its CPU answers are in too)
                entries = [{"ans": answers[r], "left": 0, "err": None} for r in range(len(reqs))]
                for g in [g for g in groups if self._on_cpu(*g)]:
                    items = groups.pop(g)
                    for r, _, _ in items:
                        entries[r]["left"] += 1
                    try:
                        self._cpu_submit(g[0], g[1], items, entries)
                    except Exception as e:          # noqa: BLE001
                        for r, _, _ in items:
                            failed[r] = f"{g[0]}: {type(e).__name__}: {e}"
                            entries[r]["left"] -= 1
            if self.slots and self.stream is not None:
                try:
                    with self.lock:
                        flat, groups_left = self._answer_streams(groups)
                    for g, (a, lp, val) in flat.items():
                        j = 0
                        for r, jj, part in groups[g]:
                            n = part[3]
                            answers[r][jj] = (a[j:j + n], lp[j:j + n], val[j:j + n])
                            self.served += n
                            j += n
                    groups = groups_left
                except Exception as e:              # noqa: BLE001 (one network after another still works)
                    import traceback                # (2026-12-18: the reason alone did not say where it failed)
                    traceback.print_exc()
                    print(f"policy server: answering on several streams failed ({type(e).__name__}: {e}); "
                          "one network after another from now on", file=sys.stderr, flush=True)
                    self.slots = []
            # (the saved policy the spare network holds first: no copy for it, see _to_spare)
            for (key, greedy), items in sorted(groups.items(), key=lambda g: g[0][0] != self.spare_key):
                try:
                    res = self._answer(key, greedy, [it[2] for it in items])
                except Exception as e:              # noqa: BLE001 (answered, so no worker is left waiting)
                    for r, _, _ in items:
                        failed[r] = f"{key}: {type(e).__name__}: {e}"
                    continue
                for (r, j, _), x in zip(items, res):
                    answers[r][j] = x
                    self.served += len(x[0])
            t_answer = time.perf_counter()
            if entries is not None:
                for r, (c, _) in enumerate(reqs):
                    if r in failed:
                        entries[r]["err"] = entries[r]["err"] or failed[r]
                    self.outq.setdefault(c, deque()).append(entries[r])
                self._cpu_collect()
                self._flush()
            else:
                for r, (c, _) in enumerate(reqs):
                    try:
                        self._tell(c)
                        c.send(("error", failed[r]) if r in failed else answers[r])
                    except (OSError, ValueError):
                        pass
            if self.timing is not None:
                t = self.timing
                t["rounds"] += 1
                t["requests"] += len(reqs)
                t["groups"] += len(groups)
                t["read"] += t_read - t_round
                t["answer"] += t_answer - t_read
                t["send"] += time.perf_counter() - t_answer
                if self.timing_print and t["rounds"] % 2000 == 0:
                    n = t["rounds"]
                    print(f"server: {t['requests'] / n:.1f} requests and {t['groups'] / n:.1f} networks per round; "
                          f"ms per round: read {1000 * t['read'] / n:.2f}, answer {1000 * t['answer'] / n:.2f}, "
                          f"send {1000 * t['send'] / n:.2f}; saved-policy weight copies {self.spare_copies}; "
                          f"{'its own GPU stream' if self.stream is not None else 'the default GPU stream'}",
                          file=sys.stderr, flush=True)
        for c in list(self.shared):
            self._forget(c)
