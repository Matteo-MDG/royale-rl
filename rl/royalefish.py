"""RoyaleFish (github.com/FabioTreglia/RoyaleFish, Apache-2.0) as a player in our battles: its 12.67M
NetB models, downloaded outside the project (../RoyaleFish: repo/, models/, royalesim-0.1.55/).

Used by training's --real-start-rf: battles begun from a RoyaleFish record go on with RoyaleFish
playing its own side. The same adapter as the RoyaleFish match runner (tools/royalefish_match.py on
the comparison branch):

What RoyaleFish sees is built here from our battle the way its own league workers build it from
RoyaleSim (training/league.py encode + conversion/prepare_dataset.py encode):
  * the board from its own side (team 1: both x and y mirrored), units as 20 numbers each, sorted
    towers first then by distance from the river, at most 64; spell objects of spell cards in flight
    or down as extra rows;
  * 25 global numbers (elixir, time as if its play landed now (+20 ticks), overtime, tower HP,
    elixir rate, ability buttons - none in our decks), its hand and next card, the whole battle's
    plays (its own at once, the opponent's once landed, with their tile);
  * the unit type ids of RoyaleSim's table (237 rows of its default table plus the 6 units new in
    16.635, row = index + 1) and each unit's card: the card in the battle whose play made it (the
    16.635 card table's summon / spawn / death-spawn chains), as RoyaleSim reports it.
It decides every 10 ticks (0.5 s), like in its training, and only when it holds a card it can play
(no decision while one of its plays is on its way). Its choice: play or wait from its tau gate, which
card, then the tile from its cell head (its own half, anywhere for spells / Goblin Barrel / Miner /
Drill) - kept to the tiles our game takes for that card; the first card at full elixir is forced,
as in its league. It samples its moves, as in its training.

Not the same as its training: no evolutions or heroes, our card levels, and stun / knockback /
ability columns only where our engine says so (stun from the freeze-type buffs, no knockback).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import threading
from pathlib import Path

LAND = 20                   # RoyaleFish's command delay: a play lands 20 ticks after it is sent
DECIDE = 10                 # a decision every 10 ticks
HOLD_FULL = 120             # the handicap: a play it waits out holds it back 6 s x the handicap
                            # (3 s at 0.5; at least a decision's 10 ticks), so one dial sets both
MAXE, MAXH = 64, 160
T = 0.5
WAIT_LOG = math.log(4.0)
RF_TABLE = "client160635007_20261103"
# our archetypes its league played (11 with the same 8 cards, LavaLoon and Royal Giant Fisherman 7 of
# 8): the decks it is given as an opponent
RF_DECKS = ("Hog 2.6 Cycle", "Classic Log Bait", "X-Bow 3.0", "LavaLoon", "Miner WB", "PEKKA Bridge Spam",
            "Royal Giant Fisherman", "Splashyard", "Mega Knight Miner", "Giant Sparky", "Lumberloon Freeze",
            "Royal Hogs Recruits", "Hog EQ")


def rf_plays(label: str) -> bool:
    """Whether RoyaleFish is given this deck as a training opponent: any list of the deck families
    (rl.decks.LISTS: the 20 archetypes and every list added beside them). Its league played 13 of
    the archetypes (RF_DECKS, which the yardstick match keeps to), but it is no weaker elsewhere.
    The stage 6 winner against it at full strength, 2026-12-07: 5.6% on the 13; 1.6% on the other
    7 archetypes (3 wins in 182 battles); 4.1% on the 82 added lists (27 wins in 656: four of our
    decks against each list once a side), 1.8% on those with 3+ cards no archetype holds. Its
    card table names every card of ours."""
    from .decks import LISTS
    return label in LISTS


def rf_dir_of(model_path) -> Path:
    """The RoyaleFish download folder a model file is in (<dir>/models/<model>.pt)."""
    return Path(model_path).resolve().parent.parent


def build_tables(rf_dir) -> dict:
    """RoyaleFish's vocabulary, unit type rows and card kinds, and which card makes each unit (from
    RoyaleSim's own 16.635 table). Plain lists / dicts, for the torch-free battle workers."""
    sys.path.insert(0, str(Path(rf_dir) / "royalesim-0.1.55"))
    import royalesim
    b = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2)
    cat = json.loads(b.catalogue_json())
    vocab = ["<pad>", "<king>", "<princess>", "<unknown>"] + [r[0] for r in cat]
    units = json.loads(b.unit_types_json())
    new = json.loads(royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2, calibration_overrides={
        "cards.CARD_TABLE": json.dumps(RF_TABLE)}).unit_types_json())
    units = units + [u for u in new if u not in units]
    table = json.loads(royalesim.EMBEDDED_CARDS_160635007_20261103_JSON)
    chars = table["units"]
    keys = ("summon_character", "character", "character2", "spawn_character", "spawn")

    def walk(obj, out, seen):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in keys and isinstance(v, str) and v not in seen:
                    seen.add(v)
                    out.append(v)
                    walk(chars.get(v), out, seen)
                elif isinstance(v, (dict, list)):
                    walk(v, out, seen)
        elif isinstance(obj, list):
            for v in obj:
                walk(v, out, seen)

    makers: dict[str, list[str]] = {}
    for c in table["cards"]:
        out: list[str] = []
        walk(c, out, set())
        for u in out:
            makers.setdefault(u, []).append(c["name"])
    return {"vocab": vocab, "units": units, "kind": {r[0]: r[1] for r in cat}, "makers": makers}


def stun_buffs() -> list:
    """Our buffs that stop a unit (freeze-type): RoyaleFish's stun column."""
    eff = json.loads((Path(__file__).with_name("effects.json")).read_text(encoding="utf-8"))
    return sorted(n for n, v in eff["buffs"].items() if v.get("speed", 0) <= -100 and v.get("hit", 0) <= -100)


class Inputs:
    """RoyaleFish's network inputs for one side of one of our battles (numpy only)."""

    def __init__(self, tables: dict, stun: set):
        import numpy as np
        self.np = np
        self.vid = {n: i for i, n in enumerate(tables["vocab"])}
        self.unit_row = {n: i + 1 for i, n in enumerate(tables["units"])}
        self.kind = tables["kind"]
        self.makers = tables["makers"]
        self.stun = set(stun)
        self.unknown_units: dict[str, int] = {}

    def card_of(self, name: str, team: int, decks) -> str | None:
        """The battle card whose play made unit `name` (its own deck's first)."""
        m = self.makers.get(name, ())
        for d in (decks[team], decks[1 - team]):
            for c in m:
                if c in d:
                    return c
        base = name.split("_EV1")[0]
        if base != name:
            return self.card_of(base, team, decks)
        for d in (decks[team], decks[1 - team]):          # (a unit named after its card: RageBottle)
            c = max((c for c in d if name.startswith(c)), key=len, default=None)
            if c:
                return c
        return None

    def build(self, b, history, team: int):
        """-> (E, G, H, M, ready, S): see league.py encode (S: the hand cards that may go anywhere)."""
        np = self.np
        mir = team == 1

        def xy(x, y):
            return (18000 - x, 32000 - y) if mir else (x, y)

        decks = [set(b.decks[0]), set(b.decks[1])]
        rows = []
        tower_ids = {tw.id: k for k, tw in enumerate(b.towers)}
        for u in b.units:
            x, y = xy(u.x, u.y)
            k = tower_ids.get(u.id)
            if k is not None:
                nid, ut = (self.vid["<king>"] if k % 3 == 0 else self.vid["<princess>"]), 0
            else:
                card = self.card_of(u.name, u.team, decks)
                nid = self.vid.get(card, self.vid["<unknown>"]) if card else self.vid["<unknown>"]
                ut = self.unit_row.get(u.name, 0)
                if not ut:
                    self.unknown_units[u.name] = self.unknown_units.get(u.name, 0) + 1
            form = 1 if "_EV1" in u.name else 0
            mhp = max(1, u.max_hp)
            stun = any(n in self.stun for n, _ in u.buffs)
            charged = "c" in u.flags or u.charge >= 10000
            rows.append([nid, ut, form, 1.0 if u.team == team else 0.0, x / 18000, y / 32000,
                         max(0, u.hp) / mhp, math.log1p(max(u.max_hp, 0)) / 9,
                         1.0 if u.air else 0.0, 1.0 if u.state == 4 else 0.0, 1.0 if u.state == 2 else 0.0,
                         1.0 if k is not None else 0.0, 1.0 if stun else 0.0, 0.0, 1.0 if u.shield > 0 else 0.0,
                         1.0 if charged else 0.0, min(len(u.buffs), 4) / 4, 0.0, 0.0, 0.0])
        spells = {c for d in b.decks for c in d if self.kind.get(c) in (2, 3, 4)}
        spells_long = sorted(spells, key=len, reverse=True)
        for e in b.effects:
            card = next((c for c in spells_long if e[3].startswith(c)), None)
            if card is None:
                continue
            tgt = e[8] if len(e) > 8 and e[8] is not None else (e[4], e[5])
            x, y = xy(tgt[0], tgt[1])
            rows.append([self.vid.get(card, 3), 0, 0, 1.0 if e[2] == team else 0.0, x / 18000, y / 32000, 1.0, 0.0,
                         0, 1.0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0, 1.0])
        rows.sort(key=lambda r: (r[11] == 0.0, r[19], abs(r[5] * 32000 - 16000)))
        E = np.array(rows[:MAXE], np.float32).reshape(-1, 20)

        now = b.tick + LAND
        th = []
        for t in (team, 1 - team):
            tw = b.towers[3 * t:3 * t + 3]
            th += [max(0, w.hp) for w in tw] + [0] * (3 - len(tw))
        maxk, maxp = max(th[0], th[3], 1), max(th[1], th[2], th[4], th[5], 1)
        rate = 1 if b.tick < 2401 else 2 if b.tick < 4801 else 3
        me = b.players[team]
        g = [me.elixir / 10, now / 7200, 1.0 if b.tick >= 3600 else 0.0, th[0] / maxk, th[1] / maxp, th[2] / maxp,
             th[3] / maxk, th[4] / maxp, th[5] / maxp, rate / 3] + [0.0] * 15
        G = np.array(g, np.float32)
        if team == 1:                                  # (the princess towers from its own left and right. Its simulator
            G[[4, 5, 7, 8]] = G[[5, 4, 8, 7]]          # gives them in the board's order, the wrong way round for the top
                                                       # side: 486 games, 14 +- 3 points stronger this way, 2026-12-24)

        H = np.zeros((8, 3), np.int64)
        hand = list(me.hand[:4]) + [b.decks[team][me.queue[0]] if me.queue else "-"]
        for k, c in enumerate(hand):
            if c not in ("-", ""):
                H[k] = [self.vid.get(c, 3), 0, 0]

        mrows = []
        for t, real, x, y, sent, landed, _, _, card, *_ in history.log[-MAXH:]:
            mine = t == team
            if not mine and landed is None:
                continue
            if x is None:
                x, y = 9000, 16000
            mx, my = xy(x, y)
            mrows.append([self.vid.get(card, 3), 0, 1.0 if mine else 0.0, mx / 18000, my / 32000, (b.tick - sent) / 600, 1.0])
        M = np.array(mrows, np.float32).reshape(-1, 7)
        S = np.array([self.kind.get(c) in (2, 4, 5) for c in hand[:4]] + [False] * (4 - len(hand[:4])), bool)
        return E, G, H, M, 0, S


class RoyaleFishAgent:
    """agent(obs, mask, info) for one side: RoyaleFish's moves, its network answered by the RF server
    through `conn`. reset() before each battle; it reads the battle's play history from the env
    (info["battle"] and env.history, set as .history). handicap: the share of the plays it chooses
    that it waits out instead, each holding it back .hold ticks (HOLD_FULL x handicap; 0: RoyaleFish as
    it is), drawn with `rng`."""

    def __init__(self, conn, inputs: Inputs, rng=None):
        import random
        self.conn, self.inp = conn, inputs
        self.rng = rng or random.Random(0)
        self.history = None
        self.reset()

    def reset(self, history=None, handicap=0.0):
        self.history = history
        self.handicap = float(handicap)
        self.hold = max(DECIDE, round(HOLD_FULL * self.handicap))
        self.next_tick = 0
        self.stats = {"asked": 0, "plays": 0, "waits": 0, "forced": 0, "off_tile": 0, "held_back": 0}

    def __call__(self, obs, mask, info):
        from rl.env import CELLS, N_SLOTS, PLAY_BASE, W, WAITS, play_action, wait_action
        np = self.inp.np
        b, team = info["battle"], info["team"]
        if b.tick < self.next_tick:
            left = self.next_tick - b.tick
            return wait_action(max(w for w in WAITS if w <= left))
        self.next_tick = b.tick + DECIDE
        if b.pending[team]:
            return wait_action(DECIDE)
        tiles = mask[PLAY_BASE:].reshape(N_SLOTS, CELLS)
        A = tiles.any(1)
        if not A.any():
            return wait_action(DECIDE)
        E, G, H, M, ready, S = self.inp.build(b, self.history, team)
        legal = tiles.reshape(N_SLOTS, 32, W)
        # their frame mirrors x for team 1 (rows already own-side first); ours flips a side's view
        # left-right when the encoder says so (rl.env FLIP): swap where the two differ
        swap = (team == 1) != bool(info["encoder"].flip[team])
        if swap:
            legal = legal[:, :, ::-1]
        legal = legal.reshape(N_SLOTS, CELLS)
        theirs = np.zeros((N_SLOTS, CELLS), bool)
        theirs[:, :15 * W] = True
        theirs[S] = True
        cells = legal & theirs
        empty = ~cells.any(1)
        cells[empty] = legal[empty]                    # (only tiles it never learned: take ours)
        forced = bool(b.players[team].elixir >= 10 and not any(e[0] == team for e in self.history.log))
        self.stats["asked"] += 1
        self.conn.send((E, G, H, M, ready, A, cells, forced))
        choice, cell = self.conn.recv()
        if 1 <= choice <= 4 and self.handicap and self.rng.random() < self.handicap:
            self.stats["held_back"] += 1               # (the handicap: this play waited out,
            self.next_tick = b.tick + self.hold        # and nothing more for a while; the waits above
            return wait_action(DECIDE)                 # keep it holding when an event wakes it)
        if 1 <= choice <= 4:
            slot = choice - 1
            cy, cx = divmod(int(cell), W)
            col = 17 - cx if swap else cx
            a = play_action(slot, col, cy)
            if mask[a]:
                self.stats["plays"] += 1
                self.stats["forced"] += forced
                return a
            self.stats["off_tile"] += 1
            return wait_action(DECIDE)
        self.stats["waits"] += 1
        return wait_action(DECIDE)


class RFServer(threading.Thread):
    """Answers the workers' RoyaleFish requests in batches on the GPU. conns: a callable giving the
    current request pipes (re-read every round: a replaced worker brings a new one).

    On the GPU its rounds run on their own high-priority stream, so they no longer queue behind the
    learning step's work, with one copy back per round. half: a half-precision copy of its network
    answers (the full one stays for the checks), checked:
    a round with a number that is not finite, or an audit (every AUDIT_EVERY-th round, run in full
    precision too) whose move or tile odds move by more than HALF_TOL in total, is answered from full
    precision and turns half precision off for good (half_off says why). Its moves are sampled as
    before (Gumbel-max: the same odds, drawn without a sync)."""

    AUDIT_EVERY = 25
    HALF_TOL = 0.05

    def __init__(self, conns, model_path, device: str, half: bool = False):
        super().__init__(daemon=True)
        import torch
        rf_dir = rf_dir_of(model_path)
        sys.path.insert(0, str(rf_dir / "repo"))
        from royalefish12m.model import NetB
        meta = json.loads((rf_dir / "repo" / "royalefish12m" / "meta.json").read_text())
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
        net = NetB(len(meta["vocab"]), meta["units"], meta["g_w"])
        net.load_state_dict({k[4:]: v.float() for k, v in ck.items() if k.startswith("net.")})
        self.net = net.to(device).eval()
        self.tau = float(ck["tau"])
        self.torch, self.device, self.conns = torch, device, conns
        cuda = torch.device(device).type == "cuda"
        self.stream = torch.cuda.Stream(device=device, priority=-1) if cuda else None
        self.half = bool(half and cuda)
        self.net16 = copy.deepcopy(self.net).half() if self.half else None     # (its half-precision copy)
        self.half_off = ""
        self.audits: list = []                  # (each audit's largest odds change; read and cleared by training)
        self.rounds = 0
        self.stopping = False
        self.served = 0

    def stop(self):
        self.stopping = True

    def _odds(self, inp, Ac, Cc, X, half: bool):
        """Move odds (log, [n, 1+4+...]) and, per row, the network's state for the tile head."""
        torch = self.torch
        F = torch.nn.functional
        if half:
            E, N, G, H, M, R = inp
            h, lg = self.net16(E.half(), N, G.half(), H, M.half(), R)
        else:
            h, lg = self.net(*inp)
        lg = lg.float().clone()
        lg[:, 1:5] = lg[:, 1:5].masked_fill(~Ac, -1e4)
        act = lg[:, 1:]
        z = torch.logsumexp(act, -1) - (lg[:, 0] + WAIT_LOG)
        x = (z - math.log(self.tau / (1 - self.tau))) / T
        lp = torch.cat([F.logsigmoid(-x)[:, None], F.logsigmoid(x)[:, None] + F.log_softmax(act / T, -1)], 1)
        lp[:, 0] = lp[:, 0].masked_fill(X, -1e4)        # (forced: the first card at full elixir)
        lp[:, 5:] = -1e4                       # (no ability buttons in our decks)
        return h, lp

    def _tiles(self, h, sl, Cc, half: bool):
        torch = self.torch
        lg = (self.net16 if half else self.net).pos_logits(h, sl)
        m = Cc[torch.arange(len(sl), device=sl.device), sl]
        return torch.nn.functional.log_softmax((lg.float() / T).masked_fill(~m, -1e9), -1)

    def _pick(self, lp):
        u = self.torch.rand_like(lp).clamp_(1e-12, 1 - 1e-7)
        return (lp - (-u.log()).log()).argmax(-1)

    def _round(self, E, N, G, H, M, R, A, C, X):
        """One batch: (move, tile) per row, from half precision when it is on and checked."""
        torch = self.torch
        d = self.device
        t = lambda a, ty=torch.float32: torch.as_tensor(a, device=d).to(ty)      # noqa: E731
        inp = (t(E), t(N, torch.long), t(G), t(H, torch.long), t(M), t(R, torch.long))
        Ac, Cc, Xc = t(A, torch.bool), t(C, torch.bool), t(X, torch.bool)
        half = self.half
        audit = half and self.rounds % self.AUDIT_EVERY == 0
        self.rounds += 1
        h, lp = self._odds(inp, Ac, Cc, Xc, half)
        c = self._pick(lp)
        sl = (c - 1).clamp(0, 3)
        tl = self._tiles(h, sl, Cc, half)
        if half:
            fine = torch.isfinite(lp).all() & torch.isfinite(tl).all()
            if audit:
                h32, lp32 = self._odds(inp, Ac, Cc, Xc, False)
                tl32 = self._tiles(h32, sl, Cc, False)
                gap = torch.maximum((lp.exp() - lp32.exp()).abs().sum(1).max(),
                                    (tl.exp() - tl32.exp()).abs().sum(1).max()) / 2
                gap = float(gap.masked_fill(~fine, 1.0))
                self.audits.append(gap)
                if gap > self.HALF_TOL:
                    self.half, self.half_off = False, f"an audit's odds moved by {gap:.3f}"
                    lp, tl = lp32, tl32
                    c = self._pick(lp)
                    tl = self._tiles(h32, (c - 1).clamp(0, 3), Cc, False)
            elif not bool(fine):
                self.half, self.half_off = False, "a number that was not finite"
                h, lp = self._odds(inp, Ac, Cc, Xc, False)
                c = self._pick(lp)
                tl = self._tiles(h, (c - 1).clamp(0, 3), Cc, False)
        cell = torch.where((c >= 1) & (c <= 4), self._pick(tl), torch.zeros_like(c))
        return torch.stack([c, cell]).cpu().tolist()

    def run(self):
        import contextlib
        from multiprocessing.connection import wait

        import numpy as np
        torch = self.torch
        dead = set()
        on_stream = torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()
        with on_stream:
            while not self.stopping:
                live = [c for c in self.conns() if id(c) not in dead and not c.closed]
                if not live:
                    threading.Event().wait(0.5)
                    continue
                try:
                    ready = wait(live, timeout=0.5)
                except (OSError, ValueError):               # (a pipe closed while waiting: read the list again)
                    continue
                reqs = []
                for c in ready:
                    try:
                        reqs.append((c, c.recv()))
                    except (EOFError, OSError):
                        dead.add(id(c))
                if not reqs:
                    continue
                n = len(reqs)
                ne = max(1, max(r[0].shape[0] for _, r in reqs))
                hl = max(1, max(r[3].shape[0] for _, r in reqs))
                E = np.zeros((n, ne, 20), np.float32)
                M = np.zeros((n, hl, 7), np.float32)
                N = np.zeros(n, np.int64)
                G = np.stack([r[1] for _, r in reqs])
                H = np.stack([r[2] for _, r in reqs])
                R = np.array([r[4] for _, r in reqs], np.int64)
                A = np.stack([r[5] for _, r in reqs])
                C = np.stack([r[6] for _, r in reqs])
                X = np.array([r[7] for _, r in reqs], bool)
                for i, (_, r) in enumerate(reqs):
                    E[i, :len(r[0])] = r[0]
                    M[i, :len(r[3])] = r[3]
                    N[i] = len(r[0])
                with torch.inference_mode():
                    c, cell = self._round(E, N, G, H, M, R, A, C, X)
                for k, (conn, _) in enumerate(reqs):
                    try:
                        conn.send((c[k], cell[k]))
                    except (OSError, BrokenPipeError):
                        pass
                self.served += n
