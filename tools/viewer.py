"""Watch battles on the battle backend in a browser.

    python -I tools/viewer.py                          heuristic vs heuristic
    python -I tools/viewer.py --p0 runs/run1/latest.pt --p1 heuristic
    python -I tools/viewer.py --deck0 "Hog 2.6 Cycle" --deck1 "Golem Beatdown" --speed 1   (real time)

Then open http://localhost:8765. Battles run in this process as fast as the backend goes (one
backend program, as configured for rl/engine.py) and every tick is recorded. The page plays
the recording back smoothly at the speed you pick (default --speed 4), with a timeline to
scrub and a list of battles to switch between; at the end of a battle it goes on to the next
one (or, with "Jump to newest" ticked, to the newest recorded). The server keeps the last 30
battles and stops simulating while it is more than two battles ahead of the page.

These are the viewer's own battles, not the training run's: to watch the current policy, pass
--p0 runs/<name>/latest.pt (it is reloaded at the start of every battle, so it follows a run).

Players: "heuristic", "random", or the path of a saved policy (.pt state dict, as the trainer
writes: latest.pt, snap_*.pt).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.agents import HeuristicAgent, RandomAgent  # noqa: E402
from rl.decks import ARCHETYPES, DeckEntry, to_internal, validate  # noqa: E402
from rl.env import TICK_MS, TwoPlayerEnv, Vocab  # noqa: E402
from rl.cards import CardTable  # noqa: E402
from rl.replay import PlayLog, display_names, frame_of, result_of  # noqa: E402

PAGE = Path(__file__).resolve().parent / "viewer.html"
NAMES = display_names(CardTable())


def off_board() -> list:
    """The arena's edges nothing can be placed on, as [arena row, left edge, right edge] in tiles
    (row 0 = the bottom player's back row): that row is playable only from x = left to x = right.
    From the measured maps (rl/placement.json): the back row beside the king and the river-bank
    corners. The backend's zones are symmetric about the middle (x = 9) but their edges can sit
    exactly on tile centres, where a play on the left edge counts as inside and one on the right
    edge as outside (back row: columns 5-11 taken, i.e. x from 5.5 to 12.5); the edges drawn are
    the symmetric ones that fit what was measured."""
    doc = json.loads((ROOT / "rl" / "placement.json").read_text(encoding="utf-8"))
    out = []
    for team in (0, 1):
        rows = doc[f"team{team}"]["troop"][::-1]          # row 0 = that player's back row
        for r in (0, 14):
            taken = [c for c, ch in enumerate(rows[r]) if ch != "."]
            a, b = min(taken), max(taken)
            # a play at a tile centre x = c + 0.5 is taken when left <= x < right:
            # left in (a - 0.5, a + 0.5], right in (b + 0.5, b + 1.5]; symmetric: right = 18 - left
            lo, hi = max(a - 0.5, 16.5 - b), min(a + 0.5, 17.5 - b)
            left = hi if lo >= hi else (lo + hi) / 2
            out.append([r if team == 0 else 31 - r, left, 18 - left])
    return out


OFF_BOARD = off_board()
KEEP = 30           # battles kept in memory (~5 MB each)
AHEAD = 2           # finished battles the server may be ahead of the page


def make_agent(spec: str, env: TwoPlayerEnv, seed: int):
    if spec == "heuristic":
        return HeuristicAgent(seed=seed)
    if spec == "random":
        return RandomAgent(seed=seed)
    import torch
    from rl.model import ClashNet, TorchAgent
    vocab = Vocab(env.cards)
    net = ClashNet(len(vocab.units), len(vocab.cards))
    st = torch.load(spec, map_location="cpu", weights_only=False)
    net.load_state_dict(st["net"] if isinstance(st, dict) and "net" in st else st)
    net.eval()
    return TorchAgent(net, greedy=False)


class Recorder:
    """Recorded battles (every tick), shared between the battle thread and the page."""

    def __init__(self):
        self.lock = threading.Condition()
        self.games: OrderedDict[int, dict] = OrderedDict()     # id -> {"info", "frames", "done"}
        self.watching = -1                                      # newest battle the page asked for

    def start(self, gid: int, info: dict):
        with self.lock:
            self.games[gid] = {"info": info, "frames": [], "done": False}
            while len(self.games) > KEEP:
                self.games.popitem(last=False)

    def add(self, gid: int, frame: dict):
        with self.lock:
            self.games[gid]["frames"].append(json.dumps(frame, separators=(",", ":")))

    def finish(self, gid: int, result: dict):
        with self.lock:
            self.games[gid]["done"] = True
            self.games[gid]["info"]["result"] = result
            self.lock.notify_all()

    def wait_for_viewer(self, gid: int):
        """Don't run far ahead of what is being watched."""
        with self.lock:
            while gid - self.watching > AHEAD:
                self.lock.wait(0.5)

    def index(self) -> dict:
        with self.lock:
            return {"games": [{"id": g, "done": v["done"], "frames": len(v["frames"]), **v["info"]}
                              for g, v in self.games.items()]}

    def frames(self, gid: int, start: int, count: int = 2000) -> str:
        with self.lock:
            g = self.games.get(gid)
            if g is None:
                return '{"missing":true}'
            self.watching = max(self.watching, gid)
            self.lock.notify_all()
            chunk = g["frames"][start:start + max(1, min(count, 2000))]
            return '{"done":%s,"total":%d,"frames":[%s]}' % ("true" if g["done"] else "false", len(g["frames"]),
                                                             ",".join(chunk))


def battle_loop(rec: Recorder, a):
    rng = random.Random(a.seed)
    cards = None
    gid = 0
    names = [Path(p).stem if p.endswith(".pt") else p for p in (a.p0, a.p1)]
    while True:
        rec.wait_for_viewer(gid)
        env = TwoPlayerEnv(cards, seed=rng.randrange(2 ** 31), heartbeat=a.heartbeat, fast_wake=False)
        cards = env.cards
        decks = None
        if a.deck0 or a.deck1:
            pick = lambda lbl: (DeckEntry(validate(cards, to_internal(cards, ARCHETYPES[lbl])), "archetype", lbl)
                                if lbl else env.pool.sample(env.rng))
            decks = (pick(a.deck0), pick(a.deck1))
        agents = [make_agent(a.p0, env, rng.randrange(2 ** 31)), make_agent(a.p1, env, rng.randrange(2 ** 31))]
        obs, info = env.reset(seed=rng.randrange(2 ** 31), decks=decks)
        for ag in agents:
            if hasattr(ag, "_next_ms"):
                ag._next_ms = 0
        b = env.battle
        rec.start(gid, {"names": names, "decks": [env.decks[t].label or env.decks[t].source for t in (0, 1)]})
        plays = PlayLog()

        def tick_hook(orig=b.advance):
            # the env runs the battle one tick at a time; record each tick
            def advance(ticks):
                orig(ticks)
                rec.add(gid, frame_of(env, plays.update(b)))
            return advance

        b.advance = tick_hook()
        rec.add(gid, frame_of(env, plays.update(b)))
        done = False
        while not done:
            masks = env.action_masks()
            acts = tuple(ag(obs[t], masks[t], info[t]) if info[t]["acting"] else 0 for t, ag in enumerate(agents))
            obs, _, done, info = env.step(acts)
        rec.finish(gid, result_of(env))
        env.close()
        gid += 1


def follow_run(rec: Recorder, folder: Path):
    """Load the battles a training run saves (train_selfplay.py --watch) as they are written."""
    ids: dict[str, int] = {}
    read: dict[str, int] = {}               # file -> bytes read so far
    while True:
        files = sorted(folder.glob("battle_*.jsonl"))
        for f in files[-KEEP:]:
            name = f.name
            if name not in ids:
                ids[name] = len(ids)
                read[name] = 0
            gid = ids[name]
            if gid in rec.games and rec.games[gid]["done"]:
                continue
            try:
                with f.open("r", encoding="utf-8") as fh:
                    fh.seek(read[name])
                    chunk = fh.read()
            except OSError:
                continue
            if not chunk:
                continue
            last_nl = chunk.rfind("\n")        # only whole lines (the trainer may be mid-write)
            if last_nl < 0:
                continue
            read[name] += len(chunk[:last_nl + 1].encode("utf-8"))
            for ln in chunk[:last_nl].splitlines():
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if "info" in d:
                    rec.start(gid, d["info"])
                elif "end" in d:
                    if gid in rec.games:
                        rec.finish(gid, d["end"])
                elif gid in rec.games:
                    rec.add(gid, d)
        time.sleep(0.25)


def make_handler(rec: Recorder, a):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                html = PAGE.read_text(encoding="utf-8").replace("__SPEED__", json.dumps(a.speed))
                self._send(html.encode(), "text/html; charset=utf-8")
            elif u.path == "/layout":
                self._send(json.dumps({"off": OFF_BOARD}).encode(), "application/json")
            elif u.path == "/names":
                self._send(json.dumps(NAMES).encode(), "application/json")
            elif u.path == "/index":
                self._send(json.dumps(rec.index()).encode(), "application/json")
            elif u.path == "/frames":
                self._send(rec.frames(int(q.get("game", 0)), int(q.get("from", 0)), int(q.get("count", 2000))).encode(),
                           "application/json")
            else:
                self.send_error(404)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p0", default="heuristic", help="bottom player: heuristic | random | path to a .pt policy")
    ap.add_argument("--p1", default="heuristic", help="top player")
    ap.add_argument("--deck0", choices=sorted(ARCHETYPES), help="archetype for the bottom player (default: from the deck pool)")
    ap.add_argument("--deck1", choices=sorted(ARCHETYPES))
    ap.add_argument("--speed", default=None,
                    help="playback speed the page starts at: 1 = real time, 'pace' = as fast as training played it "
                         "(default: 4, or 'pace' with --run)")
    ap.add_argument("--heartbeat", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", help="runs/<name>: show the battles that training run plays (train_selfplay.py --watch) "
                                  "instead of playing its own")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    a.speed = a.speed or ("pace" if a.run else "4")
    a.speed = "pace" if a.speed == "pace" else float(a.speed)
    rec = Recorder()
    if a.run:
        live = Path(a.run) / "live"
        live.mkdir(parents=True, exist_ok=True)
        rec.watching = 10 ** 9              # nothing to hold back: training decides the pace
        threading.Thread(target=follow_run, args=(rec, live), daemon=True).start()
    else:
        threading.Thread(target=battle_loop, args=(rec, a), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(rec, a))
    srv.daemon_threads = True
    print(f"viewer on http://localhost:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
