"""Watch recorded battles in a browser.

    python -I tools/viewer.py --run runs/run3                              a training run's battles
    python -I tools/viewer.py --run runs/search_rf_1216/viewer/final --port 8766   a recorded match's

Then open http://localhost:8765 (or the --port). It follows <run>/live/: the battles a training run
saves as it plays (one worker, unless --no-watch), or a match recorded with tools/search_test.py
--record (or rl/exam.py's EXAM_RECORD). The page plays them back smoothly at the speed you pick
(default: as fast as they were played), with a timeline to scrub and a list of battles to switch
between; at the end of a battle it goes on to the next one (or, with "Jump to newest" ticked, to
the newest recorded). The server keeps the last 30 battles (--keep).

(Until 2026-12-16 it could also play battles of its own, --p0 / --p1: removed, user - not needed
next to the recorded matches.)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# numpy's maths library sets aside working memory for every core when it loads (~500 MB on 16
# cores); the viewer's numpy work is tiny. Before the first numpy import (rl.* below). Torch's own
# threads (a policy played on the CPU) are left alone.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from rl.decks import ARCHETYPES, DECK_CHANGES, HUMAN_LABEL, changes_in, to_internal, validate  # noqa: E402
from rl.cards import CardTable  # noqa: E402
from rl.replay import display_names  # noqa: E402
from rl.deck_names import HumanDecks  # noqa: E402
from rl.averaged import REACH, SURE, WHOLE, counted, plays_as  # noqa: E402
from rl.lineage import gap_of  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))      # (python -I leaves this folder out)
import deck_types  # noqa: E402


_TRAINING_SEEN = {}


def training_state(run: str) -> dict:
    """{"running": whether a trainer for this run (examples/train_selfplay.py --name <run>) is running now, None if it can't be told,
    "began": when it was started, "checks": whether the checks before a start are running, by the restart tool or on their own}, looked up at most every 10 s."""
    at, was = _TRAINING_SEEN.get(run, (0.0, None))
    if was is not None and time.time() - at < 10:
        return was
    now = {"running": None, "began": None, "checks": False}
    try:
        import psutil
        now["running"] = False
        for p in psutil.process_iter(["name", "cmdline", "create_time"]):
            try:
                c = p.info["cmdline"] or []
                if "python" not in (p.info["name"] or "").lower():
                    continue
                of = lambda key: run in [c[i + 1] for i, x in enumerate(c[:-1]) if x == key]          # noqa: E731, B023
                if any(x.endswith("train_selfplay.py") for x in c) and of("--name"):
                    now.update(running=True, began=min(p.info["create_time"], now["began"] or 1e18))
                elif (any(x.endswith("restart_at_snapshot.py") for x in c) and of("--run")
                      or any(x.replace("\\", "/").endswith(("watch/rehearse.py", "watch/restart_checks.py")) for x in c)):
                    now["checks"] = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except ImportError:
        pass
    now["checks"] = now["checks"] and now["running"] is False          # (it stays up as the parent of the trainer it started)
    _TRAINING_SEEN[run] = (time.time(), now)
    return now


CHECKS_LOG = Path(__file__).resolve().parents[1] / "watch" / "logs" / "restart_checks.log"


def checks_end(log: Path = CHECKS_LOG):
    """When the checks running before a start should be done (seconds since 1970), None while it can't be told: as long as the newest
    passed ones with about as many tests to run took (not those with the nearest count: 2026-12-29 that was a run with a practice match
    in it, 9 min longer; tools/restart_at_snapshot.py writes the log; user 2026-12-29)."""
    try:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 400_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    clock = lambda s, how: time.mktime(time.strptime(s, how))           # noqa: E731
    past, now = [], None                                                # (now: the last one begun, until its end is there)
    for ln in lines:
        if m := re.match(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d [AP]M) check \d+: ", ln):
            now = {"day": m[1], "t": clock(f"{m[1]} {m[2]}", "%Y-%m-%d %I:%M:%S %p"), "n": None}
        elif now and (m := re.search(r"(\d+) failed last time, (\d+) others to run", ln)):
            now["n"] = int(m[1]) + int(m[2])
        elif now and ln.startswith("using the rehearsal"):              # (all but the human games passed before)
            now["n"] = 0
        elif now and (m := re.match(r"(\d\d:\d\d:\d\d [AP]M) check (passed|failed)", ln)):
            took = (clock(f"{now['day']} {m[1]}", "%Y-%m-%d %I:%M:%S %p") - now["t"]) % 86400       # (one may go past midnight)
            if m[2] == "passed" and now["n"] is not None:
                past.append((now["n"], took))
            now = None
    if not now or now["n"] is None:
        return None
    near = [took for n, took in past if abs(n - now["n"]) <= max(5, .15 * now["n"])]
    return now["t"] + near[-1] if near else None


def trainer_now(run: str) -> dict:
    """training_state for the page, with when the checks before a start should be done."""
    t = training_state(run)
    return {**t, "checks_end": checks_end() if t["checks"] else None}


def training_running(run: str) -> bool | None:
    """Whether a trainer for this run is running now, None if it can't be told. While it isn't, the page says so (user 2026-12-27)
    and shows no result times (user 2026-12-11)."""
    return training_state(run)["running"]


PAGE = Path(__file__).resolve().parent / "viewer.html"
# the graphs (one array literal), kept apart so an open page swaps in a changed copy without a refresh
# (user 2026-12-14): its version rides on every /stats answer, the page fetches /metrics when it differs
METRICS_JS = Path(__file__).resolve().parent / "viewer_metrics.js"


def metrics_ver() -> str:
    st = METRICS_JS.stat()
    return f"{st.st_mtime_ns}-{st.st_size}"


def page_ver() -> str:
    st = PAGE.stat()
    return f"{st.st_mtime_ns}-{st.st_size}"


def page_html(speed) -> str:
    """The page with the graphs put in (and the version they came from)."""
    ver, page = metrics_ver(), page_ver()
    js = METRICS_JS.read_text(encoding="utf-8")
    html = PAGE.read_text(encoding="utf-8")
    assert html.count("/*METRICS*/[]") == 1, "viewer.html lost its /*METRICS*/[] mark"
    return (html.replace("__SPEED__", json.dumps(speed)).replace("__METRICS_VER__", ver).replace("__PAGE_VER__", page)
                .replace("/*METRICS*/[]", "(\n" + js + "\n)"))
NAMES = display_names(CardTable())
CARD_KEYS = CardTable().playable_cards()
# each archetype's cards as the battles name them (internal names, in the deck's order), so the page's
# card graphs follow a deck's current 8 and not a card it had before its list changed: re-read from
# rl/decks.py whenever that file changes (until 2026-12-02 read once at start, so a viewer left running
# through a deck change kept the old cards)
_DECKS_PY = ROOT / "rl" / "decks.py"
_decks = {"mtime": None, "lists": ARCHETYPES, "changes": DECK_CHANGES, "cards": {}, "family_cards": {}, "family_lists": {}, "family_list_cards": {}, "family_names": {}, "list_names": {}, "champions": []}


def decks_now() -> dict:
    """{"lists": ARCHETYPES, "changes": DECK_CHANGES, "cards": {label: internal names}} as rl/decks.py
    has them now (reloaded when the file's time changes; the last good one kept if it fails to load).
    The deck families (stage 7) too: "cards" also holds the main list of each family that is no
    archetype, "family_lists" {family: its lists' names, the main one first} and "family_cards"
    {family: the cards only its other lists hold}, "family_list_cards" {family: {list: its cards}}, and "family_names" {family: the name it is shown by}, "list_names" {list: the name it is shown by}."""
    try:
        m = _DECKS_PY.stat().st_mtime
    except OSError:
        m = _decks["mtime"]
    if m != _decks["mtime"]:
        try:
            import importlib
            import rl.decks as mod
            if _decks["mtime"] is not None:
                importlib.reload(mod)
            ct = CardTable()
            inner = lambda names: validate(ct, to_internal(ct, names))
            fams = {f: {n: inner(c) for n, c in ls.items()} for f, ls in mod.FAMILIES.items()}
            main = {f: next(iter(ls.values())) for f, ls in fams.items()}
            _decks.update(mtime=m, lists=dict(mod.ARCHETYPES), changes=list(mod.DECK_CHANGES),
                          cards={**main, **{lb: inner(names) for lb, names in mod.ARCHETYPES.items()}},
                          family_lists={f: list(ls) for f, ls in fams.items()},
                          family_list_cards=fams,
                          family_cards={f: list(dict.fromkeys(c for cs in ls.values() for c in cs if c not in main[f]))
                                        for f, ls in fams.items()},
                          family_names=dict(getattr(mod, "FAMILY_NAMES", {})),
                          list_names=dict(getattr(mod, "LIST_NAMES", {})),
                          champions=to_internal(ct, list(getattr(mod, "CHAMPIONS", ()))))
        except Exception as e:                  # (a half-saved file: keep the lists it had)
            print(f"viewer: rl/decks.py not reloaded ({e})", flush=True)
            _decks["mtime"] = m
    return _decks


decks_now()
SPELL_KEYS = [k for k in CARD_KEYS if CardTable().kind(k) == "spell"]
_FX = json.loads((Path(__file__).resolve().parent / "effect_radius.json").read_text(encoding="utf-8"))
RADIUS, ROLL, LIFE = _FX["radius"], _FX.get("roll", {}), _FX.get("life", {})
# every buff that slows, speeds up or stops a unit, by the game's own data (2026-12-29: the viewer's own list had missed 23 of them,
# the hero Ice Wizard's slow and the Electro Dragon's stun among them)
BUFF_SPEED = {**{k: v["speed"] for k, v in json.loads((Path(__file__).resolve().parents[1] / "rl" / "effects.json").read_text(
    encoding="utf-8"))["buffs"].items() if v.get("speed")}, **_FX.get("buff_speed", {})}
# (box: an area shaped as a rectangle, [half width, half height] in tiles; hide: the game's helper areas,
# never shown - both from tools/fill_effects.py, 2026-12-18)
BOX, MARK = _FX.get("box", {}), _FX.get("marker", [])
SIZE = json.loads((Path(__file__).resolve().parent / "unit_size.json").read_text(encoding="utf-8"))
SIZE.pop("about", None)


def off_board() -> list:
    """The arena's edges nothing can be placed on, as [arena row, left edge, right edge] in tiles
    (row 0 = the bottom player's back row): that row is playable only from x = left to x = right.
    From the placement rules the AI plays by (rl.env): the back row's 6 tiles behind the king and
    the river-bank corners."""
    from rl.env import _placement_maps
    out = []
    for team in (0, 1):
        troop = _placement_maps(team)["troop"]
        for r in (0, 14):
            cols = [c for c in range(18) if troop[r][c]]
            out.append([r if team == 0 else 31 - r, min(cols), max(cols) + 1])
    return out


OFF_BOARD = off_board()
# how the AI's (bottom player's) moves are picked when it plays for real: see the top
KEEP = 30           # battles kept in memory (~5 MB each)


class Recorder:
    """Recorded battles (every tick), shared between the battle thread and the page."""

    def __init__(self):
        self.lock = threading.Condition()
        self.games: OrderedDict[int, dict] = OrderedDict()     # id -> {"info", "frames", "done"}
        self.watching = -1                                      # newest battle the page asked for
        self.reading = None                                     # the battle the page last read
        self.human = HumanDecks()

    def start(self, gid: int, info: dict):
        with self.lock:
            # ("shown": the name of a real players' deck, from its cards; a side with any other deck keeps None)
            info.setdefault("shown", [None, None])
            self.games[gid] = {"info": info, "frames": [], "done": False, "seen": [set(), set()]}
            # the oldest dropped, but never the one being watched: a training run records a battle
            # every ~15-20 s, so one watched at 1x fell out of the newest KEEP mid-battle and the
            # page jumped to the newest (user 2026-12-05)
            while len(self.games) > KEEP:
                old = next((g for g in self.games if g != self.reading), None)
                if old is None:
                    break
                del self.games[old]

    def add(self, gid: int, frame: dict):
        with self.lock:
            g = self.games[gid]
            g["frames"].append(json.dumps(frame, separators=(",", ":")))
            g["info"]["ticks"] = frame.get("tick", 0)
            for t, p in enumerate(frame.get("players") or []):
                if g["info"].get("decks", ["", ""])[t] != HUMAN_LABEL or g["info"]["shown"][t]:
                    continue
                new = {*p.get("hand", ()), p.get("next")} - g["seen"][t]
                if new:
                    g["seen"][t] |= new
                    g["info"]["shown"][t] = self.human.find(g["seen"][t], (g["info"].get("forms") or [{}, {}])[t])

    def finish(self, gid: int, result: dict):
        with self.lock:
            self.games[gid]["done"] = True
            self.games[gid]["info"]["result"] = result
            self.lock.notify_all()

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
            self.reading = gid
            self.lock.notify_all()
            chunk = g["frames"][start:start + max(1, min(count, 2000))]
            return '{"done":%s,"total":%d,"frames":[%s]}' % ("true" if g["done"] else "false", len(g["frames"]),
                                                             ",".join(chunk))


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
                # bytes, not text: the offset must count line endings as written (\r\n on Windows)
                with f.open("rb") as fh:
                    fh.seek(read[name])
                    chunk = fh.read()
            except OSError:
                continue
            last_nl = chunk.rfind(b"\n")       # only whole lines (the trainer may be mid-write)
            if last_nl < 0:
                continue
            read[name] += last_nl + 1
            for ln in chunk[:last_nl].decode("utf-8", "replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if "info" in d:
                    # (its file: the page finds the battle it watches again after a viewer restart,
                    # which numbers the battles anew)
                    rec.start(gid, {**d["info"], "file": name})
                elif "end" in d:
                    if gid in rec.games:
                        rec.games[gid]["info"]["ended"] = f.stat().st_mtime      # (how often battles come: the page's playback speed)
                        rec.finish(gid, d["end"])
                elif gid in rec.games:
                    rec.add(gid, d)
        time.sleep(0.25)


# train_selfplay's --stages shorthands, by stage name
_STAGE_SETS = {"with-1.5": ["0.5", "1", "1.5", "2"], "with-3": ["0.5", "1", "1.5", "2", "3"],
               "with-4": ["0.5", "1", "1.5", "2", "3", "4"],
               "with-5": ["0.5", "1", "1.5", "2", "3", "4", "5"],
               "with-6": ["0.5", "1", "1.5", "2", "3", "4", "5", "6"],
               "with-7": ["0.5", "1", "1.5", "2", "3", "4", "5", "6", "7"],
               "with-8": ["0.5", "1", "1.5", "2", "3", "4", "5", "6", "7", "8"],
               "run5": ["1"], "run5-2": ["1", "2"]}


# how many times the --weights scale each prediction's setting is (rl/learn.py WEIGHTS, without loading PyTorch here)
_PER_WEIGHT = {"vf": 8.0, "aux_damage": 100.0, "aux_dealt": 100.0, "aux_next": 1.0, "aux_where": 1.0, "aux_when": 1.0}


def _stages_line(a, b) -> str:
    """A --stages change in words: the stages added (or dropped) by name."""
    names = lambda v: _STAGE_SETS.get(str(v)) or [x.split("=", 1)[0].strip() for x in str(v).split(",")]  # noqa: E731
    old, new = names(a), names(b)
    added, gone = [x for x in new if x not in old], [x for x in old if x not in new]
    parts = ([f"Stage {', '.join(added)} added to the curriculum"] if added else []) +             ([f"stage {', '.join(gone)} dropped"] if gone else [])
    return "; ".join(parts) or "Stages changed (same names)"


_TEACH_MODES = {"sure": "only clearly better tiles", "graded": "graded", "rank": "ranking"}


def _search_change(a, b) -> str:
    """A --teach-search change ("k8,c4,h180" -> "k8,c4,h180,r2") in words: what differs."""
    def parts(t):
        d = {"k": 8, "c": 4, "h": 180, "r": 0}
        for it in filter(None, str(t or "").split(",")):
            if it[0] in d:
                d[it[0]] = float(it[1:])
        return d
    x, y = parts(a), parts(b)
    words = {"k": ("its top tiles tried", 1, ""), "c": ("copies per tile", 1, ""), "h": ("looks ahead", 20, " s"),
             "r": ("random tiles tried", 1, "")}
    out = [f"{w} {x[k] / s:g} → {y[k] / s:g}{u}" for k, (w, s, u) in words.items() if x[k] != y[k]]
    return "; ".join(out) or f"{a} → {b}"


def _stages_added(a, b) -> list:
    """The stages a --stages change added, by name."""
    names = lambda v: _STAGE_SETS.get(str(v)) or [x.split("=", 1)[0].strip() for x in str(v).split(",")]  # noqa: E731
    return [x for x in names(b) if x not in names(a)]


_MIX_WHO = {"stage": "the stage's opponent", "heuristic": "the bot", "self": "itself", "snapshot": "older snapshots",
            "random": "the random bot"}


def _mixes_line(a, b) -> str:
    """A --stage-opponents change in words: each stage whose battle mix was added or changed."""
    def parse(v):
        out = {}
        for part in str(v or "").split(";"):
            if "=" in part:
                name, mix = part.split("=", 1)
                out[name.strip()] = [kv.split(":") for kv in mix.split(",") if kv.count(":") == 1]
        return out
    old, new = parse(a), parse(b)
    words = lambda m: ", ".join(f"{float(w):.0%} {_MIX_WHO.get(k.strip(), k.strip())}" for k, w in m)  # noqa: E731
    parts = [f"Stage {n} battle mix{'' if n in old else ' added'}: {words(m)}" for n, m in new.items() if old.get(n) != m]
    parts += [f"stage {n}'s own battle mix dropped" for n in old if n not in new]
    return "; ".join(parts) or "Battle mixes changed"


class RunStats:
    """A training run's numbers for the page (--run): its log (one line per update, read as it
    grows) and its exam results."""

    KEEP = 600                      # updates kept for the trend lines

    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.Lock()
        self.offset = 0
        self.rows: list[dict] = []
        # updates read so far (the page asks for those past the count it has) and this reading's
        # token (a new server starts its count again: the page then takes the whole list)
        self.count = 0
        self.token = f"{time.time():.3f}"
        self.problems: list[dict] = []
        self.notes: list[dict] = []
        self.totals = {"updates": 0, "battles": 0, "decisions": 0, "seconds": 0.0, "refused": 0, "crashed": 0}
        # each roll back's update and the battles it dropped from the count (for the battle list's numbers)
        self.battle_drops: list[tuple] = []
        self.gaps: list[tuple] = []         # each roll back: (snapshot it went back to, at which update)
        self.at: dict = {}          # update -> (training seconds, battles) by its end
        self.swaps: list = []       # the updates training went on from its averaged copy (rl.averaged)
        self.at_dec: dict = {}      # update -> decisions by its end (for a roll back: _rolled_back)
        # each number's own last KEEP updates that had it (now only read for the numbers that
        # stopped before the kept rows: _stopped). Kept as (update, value, at_s, at_battles), not the
        # update's whole line (~64 KB of JSON each): whole lines held ~1.5 GB on a 15,000-update run
        self.by_key: dict = {}
        self.stage_starts: list[dict] = []      # [{"it", "stage"}]: the first update of each stage
        self._stage = None
        # {stage: snapshot number}: the frozen earlier self each stage plays now (from the trainer's
        # notes "stage 6 begins: against the frozen ..._snap016550" / "stage 6 now plays the frozen
        # ..._snap017900"), for the page's texts: a stage that began again plays a new winner
        self.frozen: dict = {}
        # [{"it", "what"}]: the first update after a training setting changed (from what each
        # update logs: the card floor is on when cards_low is logged; the entropy floor's value)
        self.events: list[dict] = []
        self._set = {}
        self._start_prev = None     # the last training start logged (its settings and changes)
        self._start_before = None   # the start before that one (for a start that trained no update)
        self._change_text = {}      # each CHANGES id -> its text at the newest start (a line shows that)
        # each stretch of training at one learning rate (from the starts' settings), with its updates'
        # update size (kl0) and clipped share (clip0) added up: [{"from", "to", "lr", "kl", "clip", "n"}]
        self.lr_periods: list[dict] = []

    # settings that get their own line from what each update logs (see _read_log), and ones that
    # don't change training (the exam, recording for the viewer, speed and hardware): a start only
    # marks the others. Lines are for changes to training, not to what is logged or shown
    _OWN_LINES = {"card_floor", "card_coef", "ent", "ent_floor", "save_floor", "save_coef", "lam", "steps",
                  "opponents", "big_damage", "big_from", "big_fade", "big_save_floor", "big_play_floor",
                  "big_floor_coef", "xbow_floor", "xbow_coef"}
    # settings with a line in words when they change (none when they first appear: CHANGES has that)
    _LABELS = {"teach_search": lambda a, b: "Search teacher: " + _search_change(a, b),
               "teach_mode": lambda a, b: f"Search teacher lessons: {_TEACH_MODES.get(a, a)} → {_TEACH_MODES.get(b, b)}",
               "teach_weight": lambda a, b: f"Search teacher lesson weight {a:g} → {b:g}",
               "teach_shrink": lambda a, b: f"Graded lessons' noise cut {a:g} → {b:g} standard errors",
               "teach_anchor": lambda a, b: "Graded lessons: " + ("a fixed target, still once reached" if b
                                                                   else "the target moves with its odds again"),
               "teach_choice": lambda a, b: f"Move-choice searches: {a:.0%} → {b:.0%} of the teacher's searches",
               "real_start_share": lambda a, b: f"Self-play battles begun from a RoyaleFish record (where one fits): {a:.0%} → {b:.0%}",
               "loss_start_share": lambda a, b: f"Battles vs the frozen copy begun again from its losses: {a:.0%} → {b:.0%}",
               "real_start_rf": lambda a, b: ("RoyaleFish plays on in its replayed battles" if b
                                              else "Replayed RoyaleFish battles: the AI plays both sides again"),
               "loss_start_back": lambda a, b: f"Loss restarts hand over {a} → {b} ticks before its first tower fell",
               "place_floors": lambda a, b: (f"Placement push on: {b}" if b else "Temporary push off: " +
                                             str(a).replace("barrel_tower", "Goblin Barrels on a tower")),
               "matchup_mirror": lambda a, b: (f"Matchup pass marks: a mirror needs {a:.0%} → {b:.0%}" if b
                                               else "Matchup pass marks off (90% overall, 80% each deck)"),
               "deck_margin": lambda a, b: f"Each deck may be {a:.0%} → {b:.0%} under its own mark",
               "pair_focus": lambda a, b: f"Pairing shares: by the gap to the power {a:g} → {b:g}",
               "pair_teach_floor": lambda a, b: (f"Pairing shares: a pairing counts as won at least {a:.0%} → {b:.0%} of its mark"
                                                 if b else "Pairing shares: the floor by the mark off"),
               "overall_margin": lambda a, b: f"The last exams' average may be {a:.1%} → {b:.1%} under the overall mark",
               "tiles_lr_boost": lambda a, b: f"Units on tiles' learning rate boost {a:g}x → {b:g}x",
               "tiles_boost_until": lambda a, b: f"Units on tiles' boost lasts to update {a} → {b}",
               "new_layer_boost": lambda a, b: f"Added layers' learning rate boost {a:g}x → {b:g}x",
               "new_layer_boost_for": lambda a, b: f"Added layers' boost lasts {a} → {b} updates",
               "bot_mirror_weight": lambda a, b: (f"Marks allow for how well the bot plays each deck: {a:.0%} → {b:.0%} of the way"
                                                  if b else "Marks: one skill edge for every deck again"),
               "deck_pass_exams": lambda a, b: f"Each deck needs its mark in one of the last {a} → {b} exams",
               "deck_share_mark": lambda a, b: f"Deck shares measured from {a:.0%} → {b:.0%}" if b
                                                else "Deck shares measured from the stage's pass mark",
               "save_floors": lambda a, b: f"Save floors {a or 'none'} \u2192 {b or 'none'}",
               "card_save_coef": lambda a, b: f"Card save floors' push {a} \u2192 {b}" if b else "Card save floors off",
               "spell_aim_tower_hp": lambda a, b: f"Spell-aim: a tower counts as a target at {a:.0f} → {b:.0f} HP or less",
               "spell_aim_floor": lambda a, b: f"Spell-aim floor {a:.0%} \u2192 {b:.0%}" if b else "Spell-aim floor off",
               "spell_aim_coef": lambda a, b: f"Spell-aim floor's push {a} \u2192 {b}" if b else "Spell-aim floor off",
               "deck_focus": lambda a, b: "Deck shares: by the gap below 80% " +
                                          ("squared" if a == 2 else f"to the power {a}") + " → " +
                                          ("in proportion to the gap" if b == 1 else f"to the power {b}"),
               "snapshot_focus": lambda a, b: (f"Past snapshots picked by how often we lose to them, to the power {a:g} → {b:g}"
                                               if a and b else "Past snapshots picked by how often we lose to them" if b
                                               else "Past snapshots picked evenly again"),
               "deck_min_share": lambda a, b: f"Each deck's smallest share of training battles {a:.0%} → {b:.0%}",
               "deck_exams": lambda a, b: f"Deck shares judged on the last {a} → {b} exams",
               # (the stages by name: a stage added at the end gets its own amber line when it begins)
               "stages": lambda a, b: _stages_line(a, b),
               "lr": lambda a, b: f"Learning rate {a:g} → {b:g}" + (" (smaller, steadier steps)" if b < a else " (bigger steps)"),
               "pair_window": lambda a, b: f"Pairing shares and the bot check judged on the last {a} → {b} updates",
               "stage_opponents": lambda a, b: _mixes_line(a, b),
               "hold": lambda a, b: (f"May move from human play: {a:g} → {b:g}" if b else "Hold to human play off"),
               "hold_max": lambda a, b: (f"Pull towards human play fixed at {b:g}" if b <= 0.03 else f"Pull towards human play: at most {b:g}"
                                         if b < 3 else "Pull towards human play adjusts itself again"),
               "hold_to": lambda a, b: "Pulled towards " + ("its own recent self" if b == "recent" else "human play"),
               "hold_share": lambda a, b: f"Human-taught AI asked about {a:.0%} → {b:.0%} of each batch",
               # (every weight on the one scale of --weights, which the settings don't use: rl/learn.py WEIGHTS; a test compares)
               **{k: (lambda a, b, t=t, per=_PER_WEIGHT[k]: f"{t}: {'on' if not a else 'off' if not b else f'weight {a / per:g} → {b / per:g}'}")
                  for k, t in (("vf", "Win prediction"), ("aux_damage", "Predicts tower damage taken"), ("aux_dealt", "Predicts tower damage dealt"),
                               ("aux_next", "Predicts the opponent's next card"), ("aux_when", "Predicts when the opponent plays"),
                               ("aux_where", "Predicts where the opponent plays"))},
               "human_share": lambda a, b: f"Battles between decks people play: {a:.0%} → {b:.0%}",
               "value_first": lambda a, b: f"First updates for the win estimate alone: {a} → {b}",
               "mirror": lambda a, b: ("Mirror training off" if not b else "Mirror training on" if not a
                                       else f"Mirror training: {a:.0%} → {b:.0%} of the chosen decisions")}
    # settings added with no CHANGES entry: a line when one first appears turned on (2026-12-11:
    # --snapshot-focus went live at 24451 with no line, user asked why)
    _ADDED_ON = {"snapshot_focus"}
    _NOT_TRAINING = {"name", "iterations", "watch", "smoke", "stall_timeout", "timing", "exam_workers", "exam_games",
                     "device", "max_engines", "overlap", "tf32", "seed", "others_threads",
                     "free_gpu_cache", "snapshot_keep_every", "snapshot_keep_last",
                     "move_to",       # (a stage moved to by hand: the stage's own line marks it)
                     "stop_after_pass",   # (when training stops by itself: changes nothing it learns)
                     "roll_back", "roll_back_anew",     # (a roll back: its CHANGES entry marks it, once)
                     "real_starts",   # (the records' file: real_start_share's line marks it)
                     "graph_learn",   # (the recorded learning pass: same maths, speed only)
                     "envs_per_worker",   # (battles per worker: the same decisions per update, --steps,
                                          # split over more battles at once; 2 -> 4 moved them +2%)
                     "batch_on_host",     # (where the learning batch waits: same maths, speed only)
                     "saved_on_cpu",      # (saved opponents answered on the CPU: speed only - a line
                                          # for its 2 -> 0 drew on 2026-12-14 and the user asked why)
                     # measuring only: what is saved or measured beside training, never what it learns
                     # ("--dump-rows 10 -> 120" drew a line on 2026-12-17 and the user asked why)
                     "held_exam_every", "held_exam_games", "exam_decks", "exam_from",
                     "avg_match_every", "avg_match_games",    # (its swaps draw their own lines)
                     "start_from",    # (a new run's first weights: nothing once it has begun)
                     "micro",         # (the learning batch's pieces: the same step, less memory)
                     "dump_rows", "dump_dir", "dump_max_gb", "measure_every", "measure_piece",
                     "rf_exam_every", "rf_exam_games", "rf_half", "eval_every", "eval_games", "exam_pick", "half_audit",
                     "allow_helpers",     # (a permission to use a setting, the setting's own line says it: "--allow-helpers
                                          # -> ent" drew a line on 2026-12-25 and the user asked what it means)
                     "gpu_cap_mb", "slot_budget_mb", "core_recompute",    # (memory only)
                     "stop_on_pass", "deck_pass"}     # (when a stage passes: its mark is on the exam graph)
    # CHANGES entries that only made training faster (same moves, same learning): no line (user
    # 2026-12-05: lines are for changes to what the AI sees, does or learns)
    # CHANGES entries for an option that is off unless a setting turns it on: their line waits for a
    # start with it on (2026-12-06: "teach-choice" drew a line while --teach-choice was 0). Turned on
    # later, the setting's own line marks it (_LABELS)
    _OPTION_OF = {"teach-choice": "teach_choice", "teach-anchor": "teach_anchor", "loss-starts": "loss_start_share", "loss-back": "loss_start_share",
                  "rf-plays-on": "real_start_rf", "rf-handicap": "real_start_rf",
                  "rf-skip-3s": "real_start_rf", "rf-skip-scaled": "real_start_rf",
                  "rf-band": "real_start_rf", "mirror-good": "mirror_good"}
    _SPEED_ONLY = {"server-speed-2", "server-stream", "tiles-playable-rows", "server-side-by-side",
                   "aim-first-pass", "graph-learn", "graph-learn-off", "learn-no-waits"}
    # changes to what is measured only, not to the AI or its training: no line on the graphs either
    # (user 2026-12-07)
    _NOT_AI = {"ends-all"}
    # CHANGES entries that only repeat a setting's own line (user 2026-12-15: "bot-5pct" said the same as
    # the battle-mix line drawn from --stage-opponents): no line of their own
    _SETTING_ONLY = {"bot-5pct"}
    # CHANGES entries that say a setting's change in words: that setting's own line at the same
    # start is left out (user 2026-12-12: "--teach 4 -> 0" beside "Both search teachers off")
    _SAYS_SETTING = {"teachers-off": ("teach", "teach_choice"), "mirror": ("mirror", "mirror_on", "mirror_rest"),
                     "mirror-full": ("mirror_weight",), "mirror-good": ("mirror_good",),
                     "mirror-bad": ("mirror_good", "mirror_bad"), "mirror-ratio": ("mirror_ratio",),
                     "aux-dealt": ("aux_dealt",)}
    # a feature's own options: no line of their own when the feature itself turns on or off at the
    # same start, or while it stays off (user 2026-12-13: "--mirror-on plays -> all" and "--mirror-rest
    # 0.1 -> 0" beside "--mirror 1 -> 0" were confusing)
    _PART_OF = {"mirror_on": "mirror", "mirror_rest": "mirror", "mirror_weight": "mirror", "mirror_good": "mirror", "mirror_bad": "mirror", "mirror_ratio": "mirror"}

    def _started(self, d: dict):
        """A training start (train_selfplay logs its settings and CHANGES): a line at its first
        update for each setting that differs from the start before, and each change new since
        then. (The first start logged has nothing to compare with.)"""
        prev = self._start_prev
        if prev is not None and prev.get("start") == d.get("start"):
            # the start before trained no update (it died, or the restart tool fell back to the old
            # command): its lines go and this start is compared with the one before it (user
            # 2026-12-12: one change drew lines at 25715, the start that died, and 25731)
            self.events = [e for e in self.events if e["it"] != d["start"]]
            prev = self._start_before
        else:
            self._start_before = prev
        self._start_prev = d
        # an entry whose text is the same but for its numbers ("in the next 5 s" -> "10 s") is a change to training under the same
        # name: a line of its own, and the lines before keep the text they had (user 2026-12-27: the next card's 10 s had none
        # at 641). Any other new text is a line reworded
        blank = lambda t: re.sub(r"\d+(?:\.\d+)?", "#", t)  # noqa: E731
        was = (prev or {}).get("changes") or {}
        moved = {cid for cid, t in (d.get("changes") or {}).items() if cid in was and was[cid] != t and blank(was[cid]) == blank(t)}
        for e in self.events:
            if e.get("cid") in moved:
                e["what"] = was[e.pop("cid")]
        self._change_text.update(d.get("changes") or {})    # (a line's text reworded later: the newest)
        lr = (d.get("settings") or {}).get("lr")
        if lr is not None and (not self.lr_periods or self.lr_periods[-1]["lr"] != lr):
            self.lr_periods.append({"from": d["start"], "to": None, "lr": lr, "kl": 0.0, "clip": 0.0, "n": 0})
        if prev is None:
            return
        old, new = prev.get("settings") or {}, d.get("settings") or {}
        # the CHANGES entries new at this start, and an off option's entry whose setting turns on here
        # when it words that setting (2026-12-13: "mirror-good" came in off at 26453, its line belongs
        # at 26458 where --mirror-good went on)
        fresh = {cid for cid in (d.get("changes") or {}) if cid not in (prev.get("changes") or {})
                 or (cid in self._OPTION_OF and cid in self._SAYS_SETTING
                     and new.get(self._OPTION_OF[cid]) and not old.get(self._OPTION_OF[cid]))}
        said = {k for cid in fresh for k in self._SAYS_SETTING.get(cid, ())}
        for k in sorted(set(old) | set(new)):
            if k in self._OWN_LINES or k in self._NOT_TRAINING or old.get(k) == new.get(k) or k in said:
                continue
            top = self._PART_OF.get(k)
            if top and (old.get(top) != new.get(top) or not new.get(top)):
                continue
            if k in self._ADDED_ON and k not in old and new.get(k):
                self.events.append({"it": d["start"], "what": self._LABELS[k](None, new[k])})
                continue
            if k not in old or k not in new:
                continue                    # a setting just added (or retired): its line is a CHANGES entry
                                            # (else "--pair-window off -> 100" beside it)
            show = lambda v: "off" if v is None or v is False else "on" if v is True else v   # noqa: E731
            if k in self._LABELS:
                if old.get(k) is None:
                    continue                # (just added: its line is a CHANGES entry)
                what = self._LABELS[k](old.get(k), new.get(k))
            else:
                what = f"--{k.replace('_', '-')} {show(old.get(k))} \u2192 {show(new.get(k))}"
            ev = {"it": d["start"], "what": what}
            if k == "stage_opponents":
                ev["stage_mix"] = True
            if k == "stages":               # (left out if the stage it adds begins right there)
                ev["added"] = _stages_added(old.get(k), new.get(k))
            self.events.append(ev)
        for cid in sorted(moved):               # (no cid: this text stays, whatever the entry says later)
            if new.get(self._OPTION_OF.get(cid, cid.replace("-", "_")), True) and cid not in self._SPEED_ONLY | self._NOT_AI:
                self.events.append({"it": d["start"], "what": d["changes"][cid]})
        for cid, what in (d.get("changes") or {}).items():
            if cid in fresh and cid not in self._SPEED_ONLY and cid not in self._NOT_AI and cid not in self._SETTING_ONLY:
                if cid in self._OPTION_OF and not new.get(self._OPTION_OF[cid]):
                    continue                # (an option left off: nothing changed in training)
                self.events.append({"it": d["start"], "what": what, "cid": cid})

    def _events(self) -> list:
        """The setting lines, less a --stages change whose added stages all began within a few
        updates of it (the stage's own "Stage N began here" line says it already)."""
        began = lambda st, it: any(str(x["stage"]) == st and abs(x["it"] - it) <= 5 for x in self.stage_starts)  # noqa: E731
        # (the mix an update logs changing right where a line in words gives the very same shares - a
        # --stage-opponents change, or a CHANGES line such as 7124's "Stage 3: 50% itself, ..." - is
        # left out: one line, the worded one (user 2026-12-11, two lines at 24531). Only then: a mix
        # change with no worded line giving its shares keeps its own line, so a change is never left
        # without one (the user, after --snapshot-focus had none at 24451)
        text = lambda e: self._change_text.get(e.get("cid"), e["what"])  # noqa: E731
        shares = lambda t: sorted(int(x) for x in re.findall(r"(\d+)%", t))  # noqa: E731
        worded = [(e["it"], shares(seg)) for e in self.events if not e.get("mix")
                  and (e.get("stage_mix") or "% itself" in text(e)) for seg in text(e).split("; ")]
        said = lambda e: bool(e.get("mix")) and any(abs(e["it"] - w) <= 5 and sh == shares(e["what"])  # noqa: E731
                                                    for w, sh in worded)
        return [{"it": e["it"], "what": self._change_text.get(e.get("cid"), e["what"])} for e in self.events
                if not (e.get("added") and "dropped" not in e["what"] and all(began(st, e["it"]) for st in e["added"]))
                and not said(e)]

    def _rolled_back(self, d: dict):
        """A roll back (train_selfplay --roll-back logs a note: rolled_back snap_N.pt): the training
        time, battles and decisions go back to what the weights it went back to had (snap_N is saved
        after update N-1), so they count only the training behind the network in use; the updates
        dropped no longer count (user 2026-12-04). The update count carries on, as in training."""
        if gap_of(d):
            self.gaps.append(gap_of(d))
        m = re.search(r"snap_0*(\d+)", str(d["rolled_back"]))
        if not m:
            return
        # its own line on the graphs, unless a CHANGES line at that start already says it (user
        # 2026-12-13: the roll back to 26550 at 26624 had no code change, so no line)
        at = d.get("at_update")
        if at is not None and not any(e["it"] == at and "rolled back" in self._change_text.get(e.get("cid"), e["what"]).lower()
                                      for e in self.events):
            self.events.append({"it": at, "what": f"Rolled back to snapshot {int(m.group(1))}"})
        done = [k for k in self.at if k <= int(m.group(1)) - 1]
        if not done:
            return
        k = max(done)
        t = self.totals
        self.battle_drops.append((d.get("at_update"), t["battles"] - self.at[k][1]))
        t["seconds"], t["battles"] = float(self.at[k][0]), self.at[k][1]
        t["decisions"] = self.at_dec.get(k, t["decisions"])

    def _read_log(self):
        for ln in self._new_lines(self.folder / "log.jsonl"):
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if "it" not in d:
                if "problem" in d:
                    # (with how many updates the run had logged by then, for "N updates ago")
                    self.problems = (self.problems + [d | {"after_update": self.totals["updates"]}])[-5:]
                elif "note" in d:           # a stage passed, and the like
                    self.notes = (self.notes + [d | {"after_update": self.totals["updates"]}])[-5:]
                    if d.get("rolled_back"):
                        self._rolled_back(d)
                    if d.get("swapped_in"):     # (rl.averaged: training went on from the averaged copy)
                        self.swaps.append(int(d.get("at_update") or 0))
                        self.events.append({"it": self.swaps[-1], "what": "Swapped in the averaged AI"})
                    m = re.search(r"stage (\S+) (?:begins: against|now plays) the frozen \S*?snap0*(\d+)", d["note"])
                    if m:
                        self.frozen[m.group(1)] = int(m.group(2))
                elif "settings" in d:       # a training start: what changed since the start before
                    self._started(d)
                continue
            if self.lr_periods and d.get("kl0") is not None and d.get("clip0") is not None:
                p = self.lr_periods[-1]
                p["kl"] += d["kl0"]
                p["clip"] += d["clip0"]
                p["n"] += 1
                p["to"] = d["it"]
            t = self.totals
            t["updates"] += 1
            t["battles"] += d.get("episodes", 0) or 0
            t["decisions"] += d.get("steps", 0) or 0
            t["seconds"] += (d.get("steps", 0) or 0) / max(1, d.get("sps", 1) or 1)
            t["refused"] += d.get("refused", 0) or 0
            t["crashed"] += d.get("crashed", 0) or 0
            # where in the run this update ends: training time (pauses don't count) and battles
            d["at_s"], d["at_battles"] = round(t["seconds"]), t["battles"]
            if d["it"] == (self._start_prev or {}).get("start"):
                d["first"] = True                   # (a start's first update waits for every battle to begin: ~3x as long)
            self.at[d["it"]] = (d["at_s"], d["at_battles"])
            self.at_dec[d["it"]] = t["decisions"]
            if d.get("stage") is not None and d["stage"] != self._stage:
                if self._stage is not None:         # (not the stage the run began in)
                    self.stage_starts.append({"it": d["it"], "stage": d["stage"]})
                self._stage = d["stage"]
            # the card floor: its value when logged; before that was logged it only ever ran at 1%
            # (cards_low logged), else "off"
            card = d.get("card_floor") if "card_floor" in d else (0.01 if "cards_low" in d else "off")
            now = {"card floor": card, "entropy floor": ("off" if d["ent_floor"] is None else d["ent_floor"]) if "ent_floor" in d else self._set.get("entropy floor"),
                   # save-up actions: their count is logged with every update that finished battles
                   "save-ups": ("on" if "saves" in d else "off") if "plays" in d else self._set.get("save-ups"),
                   # (before these were logged they only ever had these values)
                   "save floor": d.get("save_floor", "off"),
                   "credit horizon": d.get("lam", 0.81),
                   "batch": d.get("steps_per_worker", 1024),
                   "big reward": "on" if d.get("big_w", 0) > 0 else "off",
                   "big floors": d.get("big_floors", "off"),
                   "xbow floor": d.get("xbow_floor", "off") if "plays" in d else self._set.get("xbow floor"),
                   # its push (0.01, the other floors', before this was logged)
                   "xbow push": (d.get("xbow_coef", 0.01) if "xbow_floor" in d else None) if "plays" in d else self._set.get("xbow push"),
                   "battle mix": d.get("opponents", "stage:0.5,self:0.3,snapshot:0.2"),
                   # the network's layout; run3 started the tile position features (update 3541)
                   # in the same restart as the per-deck learning numbers, before "net" was logged
                   "network": d.get("net") or ("tile-pos" if "deck_learn" in d else "base"),
                   # the kind of save-ups (to 6/8/10 before this was logged)
                   "save kind": d.get("save_kind", "fixed" if "saves" in d else None) if "plays" in d else self._set.get("save kind")}
            for k, v in now.items():
                was = self._set.get(k)
                if k in self._set and v != was and was is not None and v is not None:   # (not: first logged)
                    if k == "card floor":
                        pc = lambda x: f"{x:.1%}" if isinstance(x, float) else x   # noqa: E731
                        if was == "off":
                            self.events.append({"it": d["it"], "what": "Card floor turned on"
                                                + (f" ({pc(v)})" if isinstance(v, float) else "")})
                        elif v == "off":
                            self.events.append({"it": d["it"], "what": "Card floor turned off"})
                        else:
                            self.events.append({"it": d["it"], "what": f"Card floor {pc(was)} → {pc(v)}"})
                    elif k == "save floor":
                        self.events.append({"it": d["it"], "what": "Save floor turned off" if v == "off" else
                                            f"Save floor turned on ({v:.0%})" if was == "off" else f"Save floor {was:.0%} → {v:.0%}"})
                    elif k == "xbow floor":
                        self.events.append({"it": d["it"], "what": "X-Bow placement floor " +
                                            ("off" if v == "off" else f"on: at least {v:.0%} of X-Bows aimed in range of a tower")})
                    elif k == "xbow push":
                        self.events.append({"it": d["it"], "what": f"X-Bow placement floor's push {was} → {v}"})
                    elif k == "big floors":
                        self.events.append({"it": d["it"], "what": "Big-card floors " +
                                            ("off" if v == "off" else f"on ({v}: save up for / play 5+ elixir cards)")})
                    elif k == "big reward":
                        self.events.append({"it": d["it"], "what": "Big-card damage reward " +
                                            (f"starts (weight {d.get('big_w')}, fading to 0)" if v == "on" else "ended")})
                    elif k == "batch":
                        self.events.append({"it": d["it"], "what": f"Batch {was} → {v} decision rounds per worker"})
                    elif k == "credit horizon":
                        self.events.append({"it": d["it"], "what": f"Credit horizon (lam) {was} → {v}"})
                    elif k == "battle mix":
                        mix = ", ".join(f"{kind} {float(w):.0%}" for kind, w in (x.split(":") for x in str(v).split(",")))
                        self.events.append({"it": d["it"], "what": f"Battle mix: {mix}", "mix": True})
                    elif k == "save kind":
                        self.events.append({"it": d["it"], "what": "Save-ups now: for a card in hand or to 9 elixir; only threats wake them"})
                    elif k == "network":
                        what = {"tile-pos": "Tiles get their own position features: the AI can learn where on the "
                                            "board to play",
                                "unit-attn": "Units look at each other: an attention layer over the unit list "
                                             "(starts with zero effect)"}.get(v, f"Network: {was} → {v}")
                        self.events.append({"it": d["it"], "what": what})
                    elif k == "save-ups":
                        self.events.append({"it": d["it"], "what": "Save-up actions " + ("added" if v == "on" else "removed")})
                    else:
                        self.events.append({"it": d["it"], "what": "Choice entropy floor turned off" if v == "off" else
                                            f"Choice entropy floor turned on ({v})" if was == "off" else f"Choice entropy floor {was} → {v}"})
                self._set[k] = v
            if self.rows:                           # (the page reads these from the newest update only)
                for k in self._NEWEST_ONLY:
                    v = self.rows[-1].pop(k, None)
                    if k not in d and v is not None:
                        d[k] = v                    # (training logs them every 10th update: the newest carried on)
            self.rows.append(d)
            if len(self.rows) > 2 * self.KEEP:      # (a long log read at once: don't hold all of it)
                del self.rows[:-self.KEEP]
            self.count += 1
            row = (d["it"], d["at_s"], d["at_battles"])
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    q = self.by_key.setdefault(k, collections.deque(maxlen=self.KEEP))
                    q.append((row, v))
                    # the Layers numbers (use_*, attn_*), measured every 2nd update, keep the same span
                    # of updates as the graphs measured every update instead of reaching twice as far
                    # back (user 2026-12-04; not the exams, which come from exam.jsonl)
                    if k.startswith(("use_", "attn_")):
                        while q[0][0][0] <= d["it"] - self.KEEP:
                            q.popleft()
        self.rows = self.rows[-self.KEEP:]

    def _new_lines(self, path):
        """The log's whole lines past self.offset, one at a time (a line still being written is
        left for the next read), moving self.offset past each."""
        try:
            fh = path.open("rb")
        except OSError:
            return
        with fh:
            fh.seek(self.offset)
            for raw in fh:
                if not raw.endswith(b"\n"):
                    return
                self.offset += len(raw)
                yield raw.decode("utf-8", "replace")

    def _stopped(self) -> list:
        """The numbers logged before the kept rows but in none of them: stopped so long ago that
        the page can't tell from its rows (their graphs hide). Names only: their points are older
        than any graph draws (the last 300 updates), so they are not sent (user 2026-12-09)."""
        if not self.rows:
            return []
        first = self.rows[0]["it"]
        return sorted(k for k, rows in self.by_key.items() if rows and rows[-1][0][0] < first)

    def version(self) -> str:
        """Which state of the run's logs (log.jsonl, exam.jsonl, drift.jsonl, rf_exam.jsonl, held_exam.jsonl) a snapshot shows:
        their sizes."""
        out = []
        for name in ("log.jsonl", "exam.jsonl", "drift.jsonl", "rf_exam.jsonl", "held_exam.jsonl", "avg_match.jsonl"):
            try:
                out.append(str((self.folder / name).stat().st_size))
            except OSError:
                out.append("-")
        return ":".join(out)

    # numbers the page reads from the newest update only (big per-pairing tables, ~16 KB each):
    # left out of the older ones
    _NEWEST_ONLY = ("pair_weights", "pair_marks", "list_weights")

    def _rows_for(self, since, token) -> dict:
        """The updates for the page: those after the first `since` it has when it has some of this
        reading's (its token matches and they're still kept), else all kept ones."""
        slim = lambda rs: [{k: v for k, v in r.items() if k not in self._NEWEST_ONLY} for r in rs[:-1]] + rs[-1:]  # noqa: E731
        first = self.count - len(self.rows)            # (updates read before the kept ones)
        if token == self.token and since is not None and first <= since <= self.count:
            return {"rows": slim(self.rows[since - first:]), "append": True}
        return {"rows": slim(self.rows)}

    def snapshot(self, since=None, token=None) -> dict:
        with self.lock:
            self._read_log()
            exam = []
            try:
                for ln in (self.folder / "exam.jsonl").read_text(encoding="utf-8").splitlines():
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    row = {k: e.get(k) for k in ("player", "opponent", "decks", "games", "wins", "losses", "draws",
                                                 "score", "ci95", "time", "by_matchup", "seconds")}
                    m = re.search(r"snap_0*(\d+)", str(e.get("player", "")))
                    if m and int(m.group(1)) - 1 in self.at:      # snap_N is saved after update N-1
                        row["at_s"], row["at_battles"] = self.at[int(m.group(1)) - 1]
                    exam.append(row)
            except OSError:
                pass
            # how far each snapshot's choices moved from the one before (tools/drift_watch.py, beside training)
            drift = []
            try:
                for ln in (self.folder / "drift.jsonl").read_text(encoding="utf-8").splitlines():
                    try:
                        e = json.loads(ln)
                    except ValueError:
                        continue
                    m = re.search(r"snap_0*(\d+)", str(e.get("player", "")))
                    if m:
                        # (its update, so the graph spans the same updates as the others: fewer points,
                        # not further back - user 2026-12-06, as the Layers graphs)
                        e["it"] = int(m.group(1)) - 1
                        if e["it"] in self.at:
                            e["at_s"], e["at_battles"] = self.at[e["it"]]
                    drift.append(e)
            except OSError:
                pass
            drift.sort(key=lambda e: str(e.get("player")))
            # its matches apart from the stage's exams (rl.exam.yardstick): against full-strength RoyaleFish
            # (--rf-exam-every), and on the held-back human decks (--held-exam-every)
            yard, held, avg = self._matches("rf_exam.jsonl"), self._matches("held_exam.jsonl"), self._matches("avg_match.jsonl")
            log = self.folder / "log.jsonl"
            started = log.stat().st_ctime if log.exists() else None
            updated = log.stat().st_mtime if log.exists() else None
            return {"run": self.folder.name, "training": training_running(self.folder.name), "trainer": trainer_now(self.folder.name),
                    **self._rows_for(since, token), "seq": self.count, "token": self.token,
                    "keep": self.KEEP, "stopped": self._stopped(), "totals": self.totals, "exam": exam, "drift": drift, "rf_exam": yard, "held_exam": held,
                    # (its averaged copy against itself: what the matches say together, and the one begun or due)
                    "avg_match": self._together(avg),
                    "avg_match_every": ((self._start_prev or {}).get("settings") or {}).get("avg_match_every"),
                    "avg_match_first": self._first_match(),
                    "avg_match_games": ((self._start_prev or {}).get("settings") or {}).get("avg_match_games"),
                    "avg_match_per": next(((r.get("seconds_alone") or r["seconds"]) / r["games"] for r in avg[::-1]
                                           if (r.get("seconds_alone") or r["seconds"]) and r["games"]), None),     # (seconds a battle)
                    "avg_match_due": self._match_due("avg_match", avg),
                    "stage_starts": self.stage_starts, "frozen": self.frozen, "gaps": self.gaps, "events": self._events(), "deck_cards": decks_now()["cards"],
                    "family_cards": decks_now()["family_cards"], "family_lists": decks_now()["family_lists"],
                    "family_list_cards": decks_now()["family_list_cards"],
                    "family_names": decks_now()["family_names"], "list_names": decks_now()["list_names"],
                    "champions": decks_now()["champions"], "deck_types": {"of": deck_types.TYPE_OF, "same": deck_types.SAME},
                    # (the updates are run3's: another run has no deck eras)
                    "deck_eras": [u for u, _, _ in (decks_now()["changes"] if changes_in(self.folder.name) else [])],
                    # each learning rate's stretch and the average update size / clipped share it gave
                    "lr_periods": [{"from": p["from"], "to": p["to"], "lr": p["lr"], "n": p["n"],
                                    "kl": p["kl"] / p["n"] if p["n"] else None,
                                    "clip": p["clip"] / p["n"] if p["n"] else None} for p in self.lr_periods],
                    "exam_now": self._exam_now(), "problems": self.problems, "notes": self.notes,
                    "queue": self._queue(),
                    "pair_marks": self._pair_marks(),
                    # the updates training scores each pairing over (its --pair-window, from its last start)
                    "pair_window": ((self._start_prev or {}).get("settings") or {}).get("pair_window"),
                    # the updates between snapshots (its last start; 50 before 2026-12-14), for the next exam's time
                    "snapshot_every": ((self._start_prev or {}).get("settings") or {}).get("snapshot_every"),
                    # how often the RoyaleFish match runs (its last start), for that graph's counter
                    "rf_exam_every": ((self._start_prev or {}).get("settings") or {}).get("rf_exam_every"),
                    "human_share": ((self._start_prev or {}).get("settings") or {}).get("human_share"),
                    "held_exam_every": ((self._start_prev or {}).get("settings") or {}).get("held_exam_every"),
                    "exam_half": self._half_exam(), "held_exam_due": self._match_due("held_exam", held), "rf_exam_due": self._match_due("rf_exam", yard),
                    "exam_decks": ((self._start_prev or {}).get("settings") or {}).get("exam_decks"),
                    "newest_snap": self.newest_snap(),
                    "started": started, "updated": updated, "now": time.time()}

    def _matches(self, name: str) -> list:
        """A run's matches apart from its stage exams (rl.exam.yardstick's `name`.jsonl), oldest snapshot first."""
        out = []
        try:
            lines = (self.folder / name).read_text(encoding="utf-8").splitlines()
        except OSError:
            return out
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            m = re.search(r"snap_0*(\d+)", str(e.get("player", "")))
            if m and isinstance(e.get("score"), (int, float)):
                row = {k: e.get(k) for k in ("player", "games", "score", "ci95", "time", "seconds")}     # (seconds: the next one's time)
                row.update({k: e[k] for k in ("pairs", "seconds_alone") if k in e})
                row["it"] = int(m.group(1)) - 1         # (its update: the same span as the other graphs)
                if row["it"] in self.at:
                    row["at_s"], row["at_battles"] = self.at[row["it"]]
                out.append(row)
        return sorted(out, key=lambda e: e["it"])

    def _together(self, rows: list) -> list:
        """The averaged AI's matches (avg_match.jsonl) as the graph draws them: each point is the newest battles a proof takes,
        as rl.averaged.judge adds them up - one match, or the three of 400 of 2026-12-29 (user: one point for the three)."""
        out = []
        for r in rows:
            n = r["it"] + 1
            swap = max((s for s in self.swaps if s < n), default=0)
            last = counted([q["pairs"] for q in rows if q.get("pairs") and q["it"] <= r["it"] and (not swap or q["it"] + 1 > swap + REACH)
                    and not any(a < q["it"] + 1 <= at for a, at in self.gaps)])
            k, s, sq = (sum(p[i] for p in last) for i in range(3))
            if 2 * k < WHOLE or r.get("pairs") is not last[-1]:
                continue
            m, err = s / k, (max(sq / k - (s / k) ** 2, 1e-4) / (k - 1)) ** 0.5
            out.append({x: r[x] for x in r if x not in ("pairs", "seconds", "seconds_alone")}
                       | {"score": m, "games": 2 * k, "matches": len(last), "ci95": [m - 1.96 * err, m + 1.96 * err], "need": 0.5 + SURE * err})
        return out

    def _half_exam(self):
        """The stage exam training was stopped in the middle of, as {"player", "done", "games"}, None if there is none or training runs
        (exam_now.json tells of it then). The page keeps its battles in view, without a result time (user 2026-12-27)."""
        if training_running(self.folder.name) is not False:
            return None
        half = sorted((self.folder / "exam_partial").glob("snap_*.jsonl"), key=lambda p: int(re.search(r"snap_0*(\d+)", p.name).group(1)))
        games = ((self._start_prev or {}).get("settings") or {}).get("exam_games") or 0
        try:
            done = half[-1].read_bytes().count(b"\n") if half else 0
        except OSError:
            done = 0
        return {"player": re.match(r"snap_\d+", half[-1].name).group(0) + ".pt", "done": min(done, games), "games": games} if done and games else None

    def _first_match(self) -> int:
        """The averaged AI's matches play only later than this update: REACH after the last swap, as the trainer's do."""
        return self.swaps[-1] + REACH if self.swaps else 0

    def _match_due(self, kind: str, played: list):
        """The extra match (rl.exam.yardstick) begun or due as {"player", "done", "games"}, None if there is none: the one
        it has battles of, else the newest snapshot at a multiple of its --*-every without a result. It waits while a stage
        exam plays, and exam_now.json tells of that one only (the page showed nothing for it, user 2026-12-27)."""
        st = (self._start_prev or {}).get("settings") or {}
        every, games = st.get(kind + "_every") or 0, st.get(kind + "_games") or 0
        if not (every > 0 and games > 0):
            return None
        first = self._first_match() if kind == "avg_match" else 0
        done, no = {e["it"] + 1 for e in played}, lambda p: int(re.search(r"snap_0*(\d+)", p.name).group(1))
        due = [p for p in self.folder.glob("snap_*.pt") if no(p) % every == 0 and no(p) not in done
               and no(p) > first and (kind != "avg_match" or plays_as(p) != p)]          # (no averaged copy: no match)
        had = {}
        for f in (self.folder / ("exam_partial_" + kind.split("_")[0])).glob("snap_*.jsonl"):
            try:
                had[no(f)] = f.read_bytes().count(b"\n")
            except OSError:
                pass
        if not due:
            return None
        snap = max(due, key=lambda p: (no(p) in had, no(p)))
        return {"player": snap.name, "done": min(had.get(no(snap), 0), games), "games": games}

    def kept_numbers(self, idx: dict) -> dict:
        """The battle list's numbers as the totals count battles: training numbers each battle by all
        it has played, roll backs included, so each roll back at or before a battle's update takes
        off the battles it dropped (user 2026-12-06; every roll back in the log, past ones too)."""
        with self.lock:
            self._read_log()
            drops = list(self.battle_drops)
        for g in idx.get("games", []):
            u, n = g.get("update"), g.get("battle_no")
            if isinstance(u, int) and isinstance(n, int):
                g["battle_no"] = max(1, n - sum(x for at, x in drops if isinstance(at, int) and at <= u))
        return idx

    def _pair_marks(self) -> dict:
        """{"mine vs theirs": mark} for the current stage's pairings when it has matchup marks (the
        newest row logs deck_marks; the run's --matchup-mirror from its last start): the same as
        train_selfplay.matchup_targets, odds between equal players shifted by one skill edge."""
        import math
        from rl.decks import MATCHUP_ODDS
        last = self.rows[-1] if self.rows else {}
        if last.get("pair_marks"):                  # (training logs its own: they follow its odds)
            return last["pair_marks"]
        mirror = ((self._start_prev or {}).get("settings") or {}).get("matchup_mirror")
        decks = list(last.get("deck_marks") or {})
        if not decks or not mirror:
            return {}
        logit = lambda p: math.log(p / (1 - p))           # noqa: E731
        return {f"{x} vs {y}": round(1 / (1 + math.exp(-(logit(MATCHUP_ODDS.get((x, y), 0.5)) + logit(mirror)))), 4)
                for x in decks for y in decks}

    EXAM_S = 1200                  # an exam's usual length when the run has none yet (200 battles on 2 battle programs)

    def newest_snap(self) -> int:
        """The update number of the newest snapshot saved in the run folder (snap_N.pt), 0 if none: a
        saved one the exams haven't reached yet is the next result (the exam program looks for it every
        30 s; the page counted to the snapshot after it, 28 min late - user 2026-12-14)."""
        nums = [int(m.group(1)) for f in self.folder.glob("snap_*.pt") if (m := re.match(r"snap_0*(\d+)\.pt$", f.name))]
        return max(nums, default=0)

    def _usual_exam_s(self) -> float:
        """How long this run's exams take now: the middle of the last 5 that say so (exam.jsonl "seconds"; one played with training stopped doesn't), else
        EXAM_S. (A fixed 20 min put the first estimate of a 12 min exam - 4 battle programs, stage 3 -
        8 min too late, until the exam's own pace took over.) Re-read when the file grows."""
        f = self.folder / "exam.jsonl"
        try:
            size = f.stat().st_size
        except OSError:
            return self.EXAM_S
        if getattr(self, "_exam_s_cache", (None,))[0] != size:
            took = []
            for ln in f.read_text(encoding="utf-8").splitlines():
                try:
                    v = json.loads(ln).get("seconds")
                except ValueError:
                    continue
                if isinstance(v, (int, float)) and v > 0:
                    took.append(v)
            took = sorted(took[-5:])
            self._exam_s_cache = (size, took[len(took) // 2] if took else self.EXAM_S)
        return self._exam_s_cache[1]

    def _queue(self):
        """What is planned for training (plan/queue.json in the project folder, kept current by hand:
        user 2026-12-09; out of runs/, which is training output, 2026-12-10), or None when there is
        no such file."""
        try:
            return json.loads((Path(__file__).resolve().parent.parent / "plan" / "queue.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _exam_now(self):
        """The exam in progress (rl/exam.py writes exam_now.json), with "eta": when its result
        should come, from its pace so far blended with the usual length (the usual length alone until it has a few battles). None when
        there is none, or the file is a stopped run's leftover (not written for 3 minutes)."""
        try:
            s = json.loads((self.folder / "exam_now.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        now = time.time()
        if now - s.get("time", 0) > 180:
            return None
        if s.get("waiting"):                        # no snapshot to examine yet
            return s
        done, games, t0 = s.get("done", 0), s.get("games", 200), s.get("started", now)
        if done >= 10:
            # its own pace weighed by how far along it is, the usual length for the rest: the first
            # minutes after a training start run slow (the trainer and the exam's battles starting
            # together) - a 26-minute exam read ~52 at 56 of 1458 battles (user 2026-12-13)
            w = min(1.0, done / max(1, games))
            s["eta"] = t0 + w * (now - t0) / done * games + (1 - w) * self._usual_exam_s()
        else:
            s["eta"] = t0 + self._usual_exam_s()
        return s


def make_handler(rec: Recorder, a):
    stats = RunStats(Path(a.run)) if a.run else None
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
                self._send(page_html(a.speed).encode(), "text/html; charset=utf-8")
            elif u.path == "/metrics":
                ver = metrics_ver()
                self._send(json.dumps({"version": ver, "js": METRICS_JS.read_text(encoding="utf-8")}).encode(),
                           "application/json")
            elif u.path == "/layout":
                self._send(json.dumps({"off": OFF_BOARD}).encode(), "application/json")
            elif u.path == "/names":
                self._send(json.dumps({"names": NAMES, "cards": CARD_KEYS, "spells": SPELL_KEYS, "radius": RADIUS, "roll": ROLL, "life": LIFE,
                                       "buff_speed": BUFF_SPEED, "box": BOX, "marker": MARK, "size": SIZE, "list_names": decks_now()["list_names"]}).encode(), "application/json")
            elif u.path == "/stats":
                # the whole answer only when the run's logs have changed since the version the page
                # has (?v=); otherwise just the exam's progress (the page asks every 5 s, training
                # logs every ~20 s, and the whole answer is several MB)
                # When it has changed, the page gets only the updates it hasn't got yet (?since= the
                # count it has, ?run= this server's run token), not all KEEP of them again: the
                # whole answer was ~40 MB by 2026-12-02 and reading it froze the battle for ~0.75 s
                # every update
                ver = stats.version() if stats else None
                if stats and q.get("v") == ver:
                    # (whether training runs too: a stopped trainer writes no rows, so without it the page
                    # kept the flag from the last new rows and showed "Next result" through a stop)
                    body = json.dumps({"same": True, "exam_now": stats._exam_now(), "exam_half": stats._half_exam(), "now": time.time(),
                                       "newest_snap": stats.newest_snap(),
                                       "queue": stats._queue(),          # (the queue file changes on its own)
                                       "training": training_running(stats.folder.name), "trainer": trainer_now(stats.folder.name),
                                       "metrics_ver": metrics_ver(), "page_ver": page_ver()})
                else:
                    since = int(q["since"]) if q.get("since", "").isdigit() else None
                    body = json.dumps((stats.snapshot(since, q.get("run")) | {"version": ver, "metrics_ver": metrics_ver(), "page_ver": page_ver()})
                                      if stats else {"run": None})
                self._send(body.encode(), "application/json")
            elif u.path == "/index":
                self._send(json.dumps(stats.kept_numbers(rec.index()) if stats else rec.index()).encode(), "application/json")
            elif u.path == "/frames":
                self._send(rec.frames(int(q.get("game", 0)), int(q.get("from", 0)), int(q.get("count", 2000))).encode(),
                           "application/json")
            else:
                self.send_error(404)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", default=None,
                    help="playback speed the page starts at: 1 = real time, 'pace' = as fast as training played it "
                         "(default: pace)")
    ap.add_argument("--run", required=True,
                    help="runs/<name>: show the battles saved in its live/ folder - a training run's "
                         "(train_selfplay.py --watch) or a recorded match's (tools/search_test.py --record)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="the address it listens on: 127.0.0.1 this PC only (default); 0.0.0.0 also other devices "
                         "on the network, e.g. a phone on the home Wi-Fi or over Tailscale (the PC's firewall must "
                         "let the port in; there is no password, so never on a network others share)")
    ap.add_argument("--keep", type=int, default=KEEP, help=f"battles kept in memory (default {KEEP}; ~1-5 MB each)")
    a = ap.parse_args(argv)
    globals()["KEEP"] = max(1, a.keep)
    a.speed = a.speed or "pace"
    a.speed = "pace" if a.speed == "pace" else float(a.speed)
    rec = Recorder()
    # (a plain name is looked up in runs/; a folder that isn't there stops here instead of being made: 2026-12-26 "--run run5"
    # without runs/ made an empty folder and showed an empty page)
    if not Path(a.run).is_dir() and (Path("runs") / a.run).is_dir():
        a.run = str(Path("runs") / a.run)
    if not Path(a.run).is_dir():
        ap.error(f"no folder {Path(a.run).resolve()}: --run takes the run's folder, e.g. runs/run5")
    live = Path(a.run) / "live"
    live.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=follow_run, args=(rec, live), daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(rec, a))
    srv.daemon_threads = True
    print(f"viewer of {a.run} on http://localhost:{a.port}" + (f" (and this PC's network addresses: --host {a.host})"
                                                    if a.host != "127.0.0.1" else ""), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
