"""Is today's network at its size limit? (2026-12-17) A direct check on the one thing that can be checked offline
against the truth: who wins.

Training saves a sample of each update's decisions (train_selfplay --dump-rows). From one saved snapshot, copies of
today's network are taught on those decisions to predict the battle's real result, then compared on battles none of
them trained on:

  head   only the win estimate's own last layer learns (the rest stays as saved): what re-aiming today's reading
         of the board at the plain result gives, with nothing new learned about the board
  same   today's network, every layer learning
  grown  today's network with more room: its attention core 3 layers -> 6 and a deeper win estimate. The new layers
         start out passing everything through unchanged, so it begins as an exact copy
  wide   today's network with each unit described by 128 numbers instead of 64 (a second set of 64 beside the
         first, read by the trunk, the attention core and the units-on-tiles reader); begins as an exact copy
  both   wide and grown together (the planned "bigger network", roughly)

grown clearly ahead of same: more room finds more in the same battles (size is holding it back, on this measure).
same ~ grown, both ahead of head: it can learn more, but room isn't what's missing. All three alike: who wins can't
be told better from what it sees. It measures the win estimate only - never how well moves are picked.

python -I tools/ceiling_test.py --rows experiments/ceiling_1218/rows --snapshot runs/run3/snap_028975.pt
Results: <--out>/result.json and the printed table. Runs on the CPU beside training (--threads) or on the GPU."""
import argparse, collections, json, math, re, sys, time, zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def said(*x):
    print(*x, flush=True)


# ---------------------------------------------------------------- the saved decisions

def load_index(folder: Path, breaks=()) -> list:
    """Every rows_<update>.npz in update order -> [{it, path, sid, n, t_end, done, rew}] (the small parts only)."""
    from rl.env import N_ACTIONS
    out = []
    for f in sorted(folder.glob("rows_*.npz")):
        if ".tmp" in f.name:
            continue
        with np.load(f) as z:
            # (rows saved under another list of moves would be read one place off without any error:
            # 2317 moves until the save-up for an ability's elixir, 2026-12-20; files from then on say)
            had = int(z["n_actions"]) if "n_actions" in z.files else 2317
            if had != N_ACTIONS:
                raise SystemExit(f"{f}: saved with {had} moves, the code now has {N_ACTIONS} (a move was added since): "
                                 "its move numbers no longer line up. Dump new rows (--dump-rows) to test with.")
            out.append({"it": int(z["it"]), "path": f, "sid": z["seg_sid"].astype(np.int64), "n": z["seg_n"].astype(np.int64),
                        "t_end": z["seg_t_end"].astype(np.int64), "done": z["done"].astype(bool), "rew": z["rew"].astype(np.float32),
                        "row_seg": z["row_seg"].astype(np.int64), "row_at": z["row_at"].astype(np.int64),
                        "row_t_ms": z["row_t_ms"].astype(np.int64)})
    return out


def results_of(index: list, breaks=()) -> list:
    """Each saved decision's battle result and battle id, following a worker slot (sid) from one update's piece
    into the next until its battle ends. -> per file (result [rows] float32, NaN where the battle's end isn't in
    the saved updates; battle [rows] int64, -1 there). A battle is not followed across a missing update, an
    update number in `breaks` (a restart: every slot began a new battle) or a piece whose battle clock starts
    before the last piece's ended (a new battle: the same)."""
    breaks = set(int(b) for b in breaks)
    outs = [(np.full(len(f["row_at"]), np.nan, np.float32), np.full(len(f["row_at"]), -1, np.int64)) for f in index]
    waiting = {}                # sid -> ([(file index, row indices)], the battle clock at its last piece's end)
    n_battle = 0
    prev_it = None
    for fi, f in enumerate(index):
        if prev_it is not None and (f["it"] != prev_it + 1 or f["it"] in breaks):
            waiting = {}
        prev_it = f["it"]
        start = np.concatenate([[0], np.cumsum(f["n"])])
        for j, sid in enumerate(f["sid"].tolist()):
            done = np.flatnonzero(f["done"][start[j]:start[j + 1]])
            rows = np.flatnonzero(f["row_seg"] == j)
            at = f["row_at"][rows]
            held = waiting.pop(sid, None)
            if held is not None:
                head = rows[at <= done[0]] if len(done) else rows
                if len(head) and int(f["row_t_ms"][head].min()) < held[1] - 1:
                    held = None             # (the clock ran backwards: not the battle that was waiting)
            if len(done):
                which = np.searchsorted(done, at, side="left")
                has = which < len(done)
                outs[fi][0][rows[has]] = f["rew"][start[j] + done[which[has]]]
                outs[fi][1][rows[has]] = n_battle + which[has]
                if held is not None:        # the waiting decisions' battle ends at this piece's first end
                    for hf, hrows in held[0]:
                        outs[hf][0][hrows] = f["rew"][start[j] + done[0]]
                        outs[hf][1][hrows] = n_battle
                n_battle += len(done)
                waiting[sid] = ([(fi, rows[~has])], int(f["t_end"][j]))
            else:
                waiting[sid] = ((held[0] if held is not None else []) + [(fi, rows)], int(f["t_end"][j]))
    return outs


def split_of(battle: np.ndarray) -> np.ndarray:
    """0 train (70%), 1 pick-the-stopping-point (15%), 2 test (15%), by the battle's id; -1 for no battle."""
    h = np.array([zlib.crc32(int(b).to_bytes(8, "little")) % 100 if b >= 0 else -1 for b in battle.tolist()])
    return np.where(h < 0, -1, np.where(h < 70, 0, np.where(h < 85, 1, 2)))


def read_rows(f: dict, keep: np.ndarray) -> tuple:
    """One file's kept decisions -> (obs {key: array}, the legal-move marks still packed [n, bytes])."""
    from rl.env import OBS_KEYS
    with np.load(f["path"]) as z:
        obs = {}
        for k in OBS_KEYS:
            x = z["obs_" + k][keep]
            obs[k] = x.astype(np.int32) if x.dtype.kind in "iu" else x      # (whole numbers: half the memory)
        mask = z["row_mask"][keep]
    return obs, mask


def unpacked(mask: np.ndarray, n_actions: int) -> np.ndarray:
    return np.unpackbits(mask, axis=1)[:, :n_actions].astype(bool)


# ---------------------------------------------------------------- the networks

def build(snapshot: Path, torch):
    """Today's network from a saved snapshot, built as training builds it."""
    from rl.cards import CardTable
    from rl.env import Vocab
    from rl.model import ClashNet
    st = torch.load(snapshot, map_location="cpu", weights_only=False)
    st = st["net"] if isinstance(st, dict) and "net" in st else st
    for flag, pre in (("use_core", "core."), ("use_slots", "slots."), ("use_opp_real", "opp_real."), ("use_dmg", "dmg."),
                      ("use_next", "nxt."), ("use_where", "nxt_where."), ("use_when", "nxt_when.")):
        if any(k.startswith(pre) for k in st):
            setattr(ClashNet, flag, True)
    canon = "canon_on" in st and float(st["canon_on"]) > 0.5
    if canon:
        ClashNet.canonical = True
    v = Vocab(CardTable())
    net = ClashNet(len(v.units), len(v.cards))
    missing = net.load_state_dict(st, strict=False)
    if canon:
        net.canon_on.fill_(1.0)
    return net, missing


def grow(net, torch, layers: int = 3, hidden: int = 256):
    """More room, starting as an exact copy: `layers` more attention-core layers after its third (each passes
    its input through unchanged until it learns), and a small extra reader beside the win estimate's last layer
    (adds nothing until it learns). -> the new parts' parameters."""
    from torch import nn
    from rl.model import Core, CoreBlock

    class Stack(nn.Module):
        def __init__(self, first, more):
            super().__init__()
            self.first, self.more = first, nn.ModuleList(more)

        def forward(self, t, bias, keep=None):
            t = self.first(t, bias)
            for b in self.more[:-1]:
                t = b(t, bias)
            return self.more[-1](t, bias, keep)

    class Reader(nn.Module):
        def __init__(self, v, hidden):
            super().__init__()
            self.v = v
            self.more = nn.Sequential(nn.Linear(v.in_features, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))
            nn.init.zeros_(self.more[-1].weight)
            nn.init.zeros_(self.more[-1].bias)

        def forward(self, x):
            return self.v(x) + self.more(x)

    new = []
    if layers and net.core3 is not None:
        blocks = [CoreBlock(Core.D, Core.HEADS).quiet() for _ in range(layers)]
        net.core3 = Stack(net.core3, blocks)
        new += [p for b in blocks for p in b.parameters()]
    if hidden:
        net.v = Reader(net.v, hidden)
        new += list(net.v.more.parameters())
    return new


def widen(net, torch, more: int = 64):
    """Each unit described by 64 + `more` numbers instead of 64, starting as an exact copy: a second set of
    numbers worked out beside the first from the same inputs (the unit's own reader, its effects, its timers,
    the units looking at each other), and every reader of the units - the summary the trunk gets, the attention
    core, the units-on-tiles reader - gets extra inputs for them that start at zero. -> the new parameters."""
    from torch import nn
    from rl.model import UnitFx, UnitState
    d0 = net.unit_mlp[-2].out_features

    class Two(nn.Module):                       # the old reader's numbers, then the new one's, side by side
        def __init__(self, old, new):
            super().__init__()
            self.old, self.new = old, new

        def forward(self, *xs):
            return torch.cat([self.old(*xs), self.new(*xs)], -1)

    class Look(nn.Module):                      # the units looking at each other: the old numbers as before; the new
        HEADS = 4                               # ones look with all the numbers in view

        def __init__(self, old):
            super().__init__()
            self.old = old
            self.norm = nn.LayerNorm(d0 + more)
            self.qkv = nn.Linear(d0 + more, 3 * more)
            self.out = nn.Linear(more, more)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, u, present):
            from rl.model import Fn, far_below
            B, N, _ = u.shape
            h = self.HEADS
            q, k, v = self.qkv(self.norm(u)).view(B, N, 3, h, more // h).permute(2, 0, 3, 1, 4)
            bias = (~present).to(q.dtype)[:, None, None, :] * far_below(q.dtype)
            a_ = Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(B, N, more)
            return torch.cat([self.old(u[..., :d0], present), u[..., d0:] + self.out(a_)], -1)

    class MoreIn(nn.Module):                    # a trained layer whose input grew: the old inputs as before, the
        def __init__(self, old, n_in, new_at, n_new):      # new ones through a layer of their own that starts at zero
            super().__init__()
            self.old = old
            keep = torch.ones(n_in, dtype=torch.bool)
            keep[new_at] = False
            self.register_buffer("at_old", torch.nonzero(keep).flatten(), persistent=False)
            self.register_buffer("at_new", torch.as_tensor(new_at), persistent=False)
            self.extra = nn.Linear(n_new, old.out_features, bias=False)
            nn.init.zeros_(self.extra.weight)
            self.in_features, self.out_features = n_in, old.out_features

        def forward(self, z):
            return self.old(z.index_select(-1, self.at_old)) + self.extra(z.index_select(-1, self.at_new))

    class MoreOut(nn.Module):                   # a trained layer whose output grew: the new outputs start at zero
        def __init__(self, old, n_new):
            super().__init__()
            self.old = old
            self.extra = nn.Linear(old.in_features, n_new)
            nn.init.zeros_(self.extra.weight)
            nn.init.zeros_(self.extra.bias)

        def forward(self, z):
            return torch.cat([self.old(z), self.extra(z)], -1)

    new = []

    def fresh(m):
        new.extend(m.parameters())
        return m
    n_in = net.unit_mlp[0].in_features
    net.unit_mlp = Two(net.unit_mlp, fresh(nn.Sequential(nn.Linear(n_in, more), nn.ReLU(), nn.Linear(more, more), nn.ReLU())))
    net.unit_fx = Two(net.unit_fx, fresh(UnitFx(more)))
    net.unit_state = Two(net.unit_state, fresh(UnitState(more)))
    look = Look(net.unit_attn)
    new.extend(p_ for n_, p_ in look.named_parameters() if not n_.startswith("old."))
    net.unit_attn = look
    # the trunk's first layer reads [board | units' average | units' most | cards | numbers]: both unit parts grew
    w = net.cnn[-2].out_features
    wide = d0 + more
    at = list(range(w + d0, w + wide)) + list(range(w + wide + d0, w + 2 * wide))
    first = MoreIn(net.trunk[0], net.trunk[0].in_features + 2 * more, at, 2 * more)
    new.extend(first.extra.parameters())
    net.trunk[0] = first
    if net.core is not None:
        u_in = MoreIn(net.core.u_in, wide, list(range(d0, wide)), more)
        u_out = MoreOut(net.core.u_out, more)
        new.extend(list(u_in.extra.parameters()) + list(u_out.extra.parameters()))
        net.core.u_in, net.core.u_out = u_in, u_out
    proj = MoreIn(net.unit_tiles.proj, wide, list(range(d0, wide)), more)
    new.extend(proj.extra.parameters())
    net.unit_tiles.proj = proj
    return new


def same_answers(base, other, obs, mask, torch) -> float:
    """The largest difference between two networks' answers (move scores and win estimate) on the same
    decisions, read the learning step's way and the playing way: a grown copy must start at ~0."""
    worst = 0.0
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            (la, va), (lb, vb) = base(obs, mask), other(obs, mask)
        ok = torch.isfinite(la) & torch.isfinite(lb)
        worst = max(worst, float((la - lb)[ok].abs().max().detach()), float((va - vb).abs().max().detach()))
        for net in (base, other):
            for k_ in ("last_dmg", "last_next", "last_where", "last_when"):
                if hasattr(net, k_):
                    setattr(net, k_, None)
    return worst


def to_dev(obs: dict, mask, dev, torch):
    o = {}
    for k, x in obs.items():
        t = torch.as_tensor(x, device=dev)
        o[k] = t.float() if t.dtype == torch.float16 else (t.long() if not t.dtype.is_floating_point else t)
    return o, torch.as_tensor(mask, device=dev)


class Arm:
    def __init__(self, name, net, params_new, mode, a, torch, lr_x: float = 1.0):
        self.name, self.net, self.torch = name, net, torch
        for p in net.parameters():
            p.requires_grad_(False)
        if mode == "head":
            groups = [{"params": list(net.v.parameters()) + (list(net.opp_real.parameters()) if net.opp_real is not None else []),
                       "lr": a.lr_new}]
        else:
            new_ids = {id(p) for p in params_new}
            old = [p for p in net.parameters() if id(p) not in new_ids and p.dtype.is_floating_point]
            groups = [{"params": old, "lr": a.lr * lr_x}] + ([{"params": params_new, "lr": a.lr_new}] if params_new else [])
        for g in groups:
            for p in g["params"]:
                p.requires_grad_(True)
        self.opt = torch.optim.Adam(groups)
        self.n_learn = sum(p.numel() for g in groups for p in g["params"])
        self.n_all = sum(p.numel() for p in net.parameters())
        self.best = (math.inf, None, None)          # (stopping-point error, test numbers there, rows trained)
        self.trail = []
        self.secs = 0.0

    def step(self, obs, mask, z):
        torch = self.torch
        t0 = time.perf_counter()
        self.net.train()
        _, v = self.net(obs, mask)
        loss = ((v.float() - z) ** 2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], 1.0)
        self.opt.step()
        for k_ in ("last_dmg", "last_next", "last_where", "last_when"):
            if hasattr(self.net, k_):
                setattr(self.net, k_, None)
        self.secs += time.perf_counter() - t0
        return float(loss.detach())

    def predict(self, obs, mask):
        torch = self.torch
        self.net.train()
        with torch.enable_grad():       # (the network leaves empty rows out only on this path: the same numbers, ~half the work)
            _, v = self.net(obs, mask)
        for k_ in ("last_dmg", "last_next", "last_where", "last_when"):
            if hasattr(self.net, k_):
                setattr(self.net, k_, None)
        return v.detach().float().cpu().numpy()


def scores(pred: np.ndarray, z: np.ndarray, battle: np.ndarray, t_ms: np.ndarray) -> dict:
    """How well `pred` tells the result z (+1 win, -1 loss, -0.5 draw): error, share of the results' spread
    explained, how often it names the winner (draws left out), and the same by how far into the battle."""
    def one(m):
        if not m.any():
            return None
        e = float(((pred[m] - z[m]) ** 2).mean())
        var = float(z[m].var())
        dec = m & (np.abs(z) > 0.75)
        return {"n": int(m.sum()), "mse": round(e, 5), "r2": round(1 - e / var, 4) if var > 0 else None,
                "names_winner": round(float((np.sign(pred[dec]) == np.sign(z[dec])).mean()), 4) if dec.any() else None}
    allm = np.ones(len(z), bool)
    out = one(allm)
    out["battles"] = int(len(np.unique(battle)))
    out["first_minute"] = one(t_ms < 60_000)
    out["minute_1_to_2"] = one((t_ms >= 60_000) & (t_ms < 120_000))
    out["after_2_minutes"] = one(t_ms >= 120_000)
    return out


def paired(pa: np.ndarray, pb: np.ndarray, z: np.ndarray, battle: np.ndarray, draws: int = 2000) -> dict:
    """Is b's error lower than a's on the same test decisions? Battles redrawn `draws` times (a battle's
    decisions go together). -> the error difference (a - b: above 0 = b better) with its 95% range."""
    ids, inv = np.unique(battle, return_inverse=True)
    da = np.bincount(inv, (pa - z) ** 2, len(ids))
    db = np.bincount(inv, (pb - z) ** 2, len(ids))
    n = np.bincount(inv, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(draws):
        pick = rng.integers(0, len(ids), len(ids))
        diffs.append((da[pick].sum() - db[pick].sum()) / n[pick].sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mse_drop": round(float((da.sum() - db.sum()) / n.sum()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="the folder train_selfplay --dump-rows saved to")
    ap.add_argument("--snapshot", required=True, help="the snapshot every arm starts from (one saved before the rows)")
    ap.add_argument("--out", default="", help="where result.json goes (default: beside the rows folder)")
    ap.add_argument("--arms", default="head,same,grown",
                    help="head, same, grown (deeper core + win reader), wide (unit numbers 64 -> 128), both; a number "
                         "after the name multiplies the trained layers' step size (same4: 4x)")
    ap.add_argument("--held-per-battle", type=int, default=0,
                    help="at most this many held-out decisions a battle (0: all saved); they are kept in memory, ~27 KB each")
    ap.add_argument("--readers", type=int, default=4, help="files unpacked ahead while training")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (beside training: few)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=2.0, help="passes over the training decisions")
    ap.add_argument("--lr", type=float, default=2.5e-5, help="the trained layers' step size (training's own)")
    ap.add_argument("--lr-new", type=float, default=1.25e-4, help="new layers', and the head arm's last layer's (training's 5x boost)")
    ap.add_argument("--per-battle", type=int, default=0, help="at most this many decisions a battle (0: all saved)")
    ap.add_argument("--max-files", type=int, default=0, help="only the first this many updates' files (0: all)")
    ap.add_argument("--checks", type=int, default=6, help="how many times each pass the arms are measured")
    ap.add_argument("--grow-layers", type=int, default=3)
    ap.add_argument("--grow-hidden", type=int, default=256)
    ap.add_argument("--breaks", default="", help="update numbers where training was restarted (battles not followed across)")
    ap.add_argument("--time-only", type=int, default=0, help="only time this many training steps an arm, then stop")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, a.threads))
    torch.manual_seed(0)
    from rl.env import N_ACTIONS
    dev = torch.device(a.device)
    folder = Path(a.rows)
    out_dir = Path(a.out) if a.out else folder.parent
    index = load_index(folder)
    if a.max_files:
        index = index[:a.max_files]
    res = results_of(index, [int(x) for x in a.breaks.split(",") if x])
    rng = np.random.default_rng(0)
    files, n_split, n_b = [], [0, 0, 0], set()
    for f, (z, battle) in zip(index, res):
        sp = split_of(battle)
        keep = np.flatnonzero(sp >= 0)
        if a.per_battle:
            order = rng.permutation(keep)
            _, first = np.unique(battle[order], return_index=True)
            cnt, take = {}, []
            for i in order:
                b = int(battle[i])
                if cnt.get(b, 0) < a.per_battle:
                    cnt[b] = cnt.get(b, 0) + 1
                    take.append(i)
            keep = np.sort(np.array(take, np.int64))
        x = {"f": f, "keep": keep, "z": z[keep], "battle": battle[keep], "split": sp[keep], "t_ms": f["row_t_ms"][keep]}
        x["held"] = x["split"] >= 1
        if a.held_per_battle:                   # (a battle's decisions tell much the same: a few of each are enough)
            cnt = {}
            for i in rng.permutation(np.flatnonzero(x["held"])):
                b = int(x["battle"][i])
                cnt[b] = cnt.get(b, 0) + 1
                if cnt[b] > a.held_per_battle:
                    x["held"][i] = False
        files.append(x)
        for s in range(3):
            n_split[s] += int((sp[keep] == s).sum())
        n_b.update(battle[keep].tolist())
    known = sum(len(x["keep"]) for x in files)
    total = sum(len(f["row_at"]) for f in index)
    said(f"{len(index)} updates ({index[0]['it']}-{index[-1]['it']}), {total} saved decisions, {known} with their battle's result "
         f"({len(n_b)} battles): train {n_split[0]}, stopping point {n_split[1]}, test {n_split[2]}")
    zs = np.concatenate([x["z"] for x in files])
    said(f"results: win {float((zs > 0.75).mean()):.1%}, loss {float((zs < -0.75).mean()):.1%}, draw {float((np.abs(zs) < 0.75).mean()):.1%}")

    arms = []
    for name in [x for x in a.arms.split(",") if x]:
        kind, lr_x = re.fullmatch(r"([a-z]+)(\d*)", name).groups()
        net, missing = build(Path(a.snapshot), torch)
        new = widen(net, torch) if kind in ("wide", "both") else []
        new += grow(net, torch, a.grow_layers, a.grow_hidden) if kind in ("grown", "both") else []
        net = net.to(dev)
        if kind not in ("head", "same"):        # a bigger copy must start out answering exactly as today's network
            base, _ = build(Path(a.snapshot), torch)
            base = base.to(dev).train()
            x0 = files[0]
            o0, m0 = read_rows(x0["f"], x0["keep"][:48])
            o0, m0 = to_dev(o0, unpacked(m0, N_ACTIONS), dev, torch)
            gap = same_answers(base, net.train(), o0, m0, torch)
            said(f"arm {name}: starts {gap:.1e} from today's network's answers")
            assert gap < 1e-3, f"{name} does not start as a copy ({gap})"
            del base
        arms.append(Arm(name, net, new, "head" if kind == "head" else "all", a, torch, float(lr_x or 1)))
        said(f"arm {name}: {arms[-1].n_all:,} weights, {arms[-1].n_learn:,} learning" + (f"; not in the snapshot: {missing.missing_keys}" if missing.missing_keys else ""))

    held = {}

    def held_rows() -> dict:
        """The held-out decisions (stopping point + test), read once and kept."""
        if not held:
            parts, masks = [], []
            for x in files:
                m = np.flatnonzero(x["held"])
                if not len(m):
                    continue
                obs, mask = read_rows(x["f"], x["keep"][m])
                parts.append(obs)
                masks.append(mask)
                for k in ("z", "battle", "t_ms", "split"):
                    held.setdefault(k, []).append(x[k][m])
            held.update({k: np.concatenate(held[k]) for k in ("z", "battle", "t_ms", "split")})
            held["obs"] = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
            held["mask"] = np.concatenate(masks)
            said(f"held-out decisions in memory: {len(held['z'])} ({sum(v.nbytes for v in held['obs'].values()) / 2**30:.1f} GB)")
        return held

    def measure(only=None) -> tuple:
        """Every arm's predictions on the held-out decisions (stopping point + test) -> ({arm: pred}, the
        results, battles, battle clocks, which part each is in)."""
        h = held_rows()
        preds = {arm.name: [] for arm in arms if only is None or arm.name in only}
        step_ = 1024 if dev.type == "cuda" else 512
        for s in range(0, len(h["z"]), step_):
            o, mk = to_dev({k: v[s:s + step_] for k, v in h["obs"].items()}, unpacked(h["mask"][s:s + step_], N_ACTIONS), dev, torch)
            for arm in arms:
                if arm.name in preds:
                    preds[arm.name].append(arm.predict(o, mk))
        return {k: np.concatenate(v) for k, v in preds.items()}, h["z"], h["battle"], h["t_ms"], h["split"]

    def train_files(order):
        """The files' training decisions in `order`, unpacked a few files ahead by --readers threads."""
        from concurrent.futures import ThreadPoolExecutor

        def load(fi):
            x = files[fi]
            m = np.flatnonzero(x["split"] == 0)
            return (x, m) + (read_rows(x["f"], x["keep"][m]) if len(m) else (None, None))
        with ThreadPoolExecutor(max(1, a.readers)) as ex:
            it_, futs = iter(order), collections.deque()
            for fi in it_:
                futs.append(ex.submit(load, fi))
                if len(futs) >= max(1, a.readers):
                    break
            while futs:
                out = futs.popleft().result()
                nxt = next(it_, None)
                if nxt is not None:
                    futs.append(ex.submit(load, nxt))
                yield out

    if a.time_only:
        x = files[0]
        m = np.flatnonzero(x["split"] == 0)[:a.batch]
        obs, mask = read_rows(x["f"], x["keep"][m])
        o, mk = to_dev(obs, unpacked(mask, N_ACTIONS), dev, torch)
        z = torch.as_tensor(x["z"][m], device=dev)
        for arm in arms:
            arm.step(o, mk, z)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            arm.secs = 0.0
            for _ in range(a.time_only):
                arm.step(o, mk, z)
            if dev.type == "cuda":
                torch.cuda.synchronize()
                said(f"  GPU memory peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")
            t0 = time.perf_counter()
            arm.predict(o, mk)
            said(f"{arm.name}: {arm.secs / a.time_only:.2f} s a training step of {len(m)} decisions, {time.perf_counter() - t0:.2f} s to read them")
        return 0

    # before any learning: the saved network's own win estimate (it was taught a time-discounted result, so its
    # numbers run closer to 0 than the plain result: `head` is the fair starting line)
    result = {"snapshot": str(a.snapshot), "updates": [index[0]["it"], index[-1]["it"]], "decisions": known, "battles": len(n_b),
              "split": n_split, "settings": {k: v for k, v in vars(a).items()}, "arms": {}}
    p0, z2, b2, t2, s2 = measure(only=[arms[0].name])
    result["as_saved"] = scores(p0[arms[0].name][s2 == 2], z2[s2 == 2], b2[s2 == 2], t2[s2 == 2])
    said(f"as saved, on the test battles: r2 {result['as_saved']['r2']}, names the winner {result['as_saved']['names_winner']}")

    train_n = n_split[0]
    steps_total = int(a.epochs * train_n / a.batch)
    check_every = max(1, int(train_n / a.batch / a.checks))
    step = 0
    t_start = time.time()
    done = False
    while not done:
        for x, m, obs, mask in train_files(rng.permutation(len(files)).tolist()):
            if not len(m):
                continue
            order = rng.permutation(len(m))
            for s in range(0, len(order) - a.batch // 2, a.batch):
                idx = order[s:s + a.batch]
                o, mk = to_dev({k: v[idx] for k, v in obs.items()}, unpacked(mask[idx], N_ACTIONS), dev, torch)
                z = torch.as_tensor(x["z"][m][idx], device=dev)
                for arm in arms:
                    arm.step(o, mk, z)
                step += 1
                if step % check_every == 0 or step >= steps_total:
                    pa, za, ba, ta, sa = measure()
                    pv, zv = {k: v[sa == 1] for k, v in pa.items()}, za[sa == 1]
                    pt, zt, bt, tt_ = {k: v[sa == 2] for k, v in pa.items()}, za[sa == 2], ba[sa == 2], ta[sa == 2]
                    line = [f"step {step}/{steps_total} ({step * a.batch / train_n:.2f} passes, {(time.time() - t_start) / 60:.0f} min)"]
                    for arm in arms:
                        ev = float(((pv[arm.name] - zv) ** 2).mean())
                        sc = scores(pt[arm.name], zt, bt, tt_)
                        arm.trail.append({"step": step, "stop_mse": round(ev, 5), "test": sc})
                        if ev < arm.best[0]:
                            arm.best = (ev, sc, step, pt[arm.name])
                        line.append(f"{arm.name}: stop {ev:.4f} test r2 {sc['r2']} winner {sc['names_winner']}")
                    said(" | ".join(line))
                    for arm in arms:
                        result["arms"][arm.name] = {"weights": arm.n_all, "learning": arm.n_learn, "best_step": arm.best[2],
                                                    "test": arm.best[1], "trail": arm.trail, "train_seconds": round(arm.secs)}
                    names = [arm.name for arm in arms]
                    result["compare"] = {f"{x_} -> {y_}": paired(arms[i].best[3], arms[j].best[3], zt, bt)
                                         for i, x_ in enumerate(names) for j, y_ in enumerate(names) if i < j}
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
                if step >= steps_total:
                    done = True
                    break
            if done:
                break
    said("\n| Arm | Weights | Test error | Spread explained | Names the winner |\n|---|---|---|---|---|")
    sv = result["as_saved"]
    said(f"| as saved | | {sv['mse']} | {sv['r2']} | {sv['names_winner']} |")
    for arm in arms:
        sc = arm.best[1]
        said(f"| {arm.name} | {arm.n_all:,} | {sc['mse']} | {sc['r2']} | {sc['names_winner']} |")
    for k, v in result.get("compare", {}).items():
        said(f"{k}: test error lower by {v['mse_drop']} (95% range {v['ci95'][0]} to {v['ci95'][1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
