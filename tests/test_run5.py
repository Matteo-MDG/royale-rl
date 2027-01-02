"""The symmetrical network (rl/symnet.py) in training: loading and saving, the move server beside the old kind, the
learning step, the hold to the human copy, the win-estimate-first start, and the human decks (run5, 2026-12-25)."""
import copy
import json
import os
import random
import sys
import tempfile
import types
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "examples"), str(ROOT / "tests"), str(ROOT / "tools")]
if os.environ.get("ROYALE_GPU_SPY"):            # (which of these tests ask for the graphics card: tools/gpu_spy.py)
    import gpu_spy
    gpu_spy.install(os.environ["ROYALE_GPU_SPY"])

import torch  # noqa: E402

import train_selfplay as ts  # noqa: E402
from rl.cards import CardTable  # noqa: E402
from rl.engine import Unit  # noqa: E402
from rl.env import N_ACTIONS, OBS_KEYS, PLAY_BASE, SAVE_BASE, WAIT, Encoder  # noqa: E402
from rl.infer import PolicyClient  # noqa: E402
from rl.model import masked_dist  # noqa: E402
from rl.nets import alike, ids, is_sym, load, net_for  # noqa: E402
from rl.symnet import SymNet  # noqa: E402

from test_rl import HAVE_BACKEND  # noqa: E402
ts.torch = torch
CARDS = CardTable()
ENC = Encoder(CARDS)
NAMES = [c for c in CARDS.playable_cards() if CARDS.placement(c) != "spell"]


def rows(n: int, seed: int = 0):
    """n made-up situations: (observations, legal moves), each stacked [n, ...]."""
    from test_rl import FakeBattle
    rng, obs, masks = random.Random(seed), [], []
    for i in range(n):
        b = FakeBattle(hand=("Knight", "Fireball", "Archer", "Cannon"), elixir=rng.choice((1.0, 3.0, 7.0, 10.0)))
        b.units = list(b.towers) + [Unit(5000010 + j, rng.randrange(2), rng.choice(("Knight", "Minion", "Archer")),
                                         rng.randrange(500, 17500), rng.randrange(1000, 31000), rng.randrange(50, 600), 600)
                                    for j in range(rng.randrange(1, 9))]
        for t in b.towers[1:3] + b.towers[4:]:
            t.hp = rng.randrange(1, 3000)
        obs.append(ENC.observe(b, i % 2))
        masks.append(ENC.action_mask(b, i % 2))
    return {k: np.stack([o[k] for o in obs]) for k in OBS_KEYS}, np.stack(masks)


def tiny(seed: int = 0, no_saves: bool = True) -> SymNet:
    torch.manual_seed(seed)
    net = SymNet(*ids(), "tiny").eval()
    with torch.no_grad():                       # (a new network is nearly even on every move: made to have opinions)
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
        net.unit_emb.weight[0] = net.card_emb.weight[0] = net.real_emb.weight[0] = 0
    net.no_saves = no_saves
    return net


def tens(obs, dev="cpu"):
    return {k: torch.as_tensor(v, device=dev).float() if v.dtype == np.float16 else torch.as_tensor(v, device=dev) for k, v in obs.items()}


def fewer_columns(net, had: int) -> dict:
    """The weights of `net` as if taught when a unit had `had` of the game's numbers (the newest columns taken out)."""
    sd, cols, own = net.state_dict(), net.stats_unit.shape[1], net.stats_card_own.shape[1]
    a, w = own + cols, sd["card_num.0.weight"]
    return {**sd, "unit_num.0.weight": sd["unit_num.0.weight"][:, :had],
            "card_num.0.weight": torch.cat([w[:, :own + had], w[:, a:a + had]], 1)}


class NewInputs(unittest.TestCase):
    """Columns added to the game's numbers (2026-12-25: what a card brings hits air; the Ram Rider's snare rule)."""

    def test_new_columns_change_nothing(self):
        """A network from before them plays exactly as it did: its card layer reads own + first kind + second kind in one
        row, so the zeros go in the middle too, and every old weight still reads the number it was taught on."""
        now, had = tiny(2), tiny(2).stats_unit.shape[1] - 2
        cols, own = had + 2, now.stats_card_own.shape[1]
        old = fewer_columns(now, had)
        new = SymNet(*ids(), "tiny").eval()
        new.load_state_dict(old)
        w, was = new.card_num[0].weight, now.card_num[0].weight
        self.assertFalse(bool(w[:, own + had:own + cols].any()) or bool(w[:, own + cols + had:].any()) or bool(new.unit_num[0].weight[:, had:].any()))
        self.assertTrue(torch.equal(w[:, :own + had], was[:, :own + had]) and torch.equal(w[:, own + cols:own + cols + had], was[:, own + cols:own + cols + had]))
        # the same as the network of then: the one that knew those columns, with nothing in them
        bare = tiny(2)
        for k, at in (("stats_unit", had), ("stats_card_a", had), ("stats_card_b", had)):
            self.assertTrue(k == "stats_card_b" or bool(getattr(now, k)[:, at:].any()), k)      # (the new columns do say something)
            getattr(bare, k)[:, at:] = 0
        obs, mask = rows(16, 5)
        with torch.no_grad():
            a, b = (n(tens(obs), torch.as_tensor(mask)) for n in (new, bare))
        ok = torch.as_tensor(mask)
        self.assertLess(float((a[0] - b[0])[ok].abs().max()), 1e-5)
        self.assertLess(float((a[1] - b[1]).abs().max()), 1e-5)
        self.assertGreater(float((now.unit_num(now.stats_unit) - new.unit_num(new.stats_unit)).abs().max()), 1e-4)
        # what the optimizer keeps goes in the same places; a size nothing explains is refused, never guessed
        self.assertTrue(torch.equal(new.widen("card_num.0.weight", old["card_num.0.weight"], had), w))
        with self.assertRaises(ValueError):
            new.widen("card_num.0.weight", old["card_num.0.weight"][:, 1:], had)

    def test_real_elixir_for_the_win_prediction_only(self):
        """(2026-12-28) The win prediction reads the opponent's real elixir, the moves never do; a network (and what the
        optimizer keeps) from before it gets zeros there and predicts exactly as it did; rows without it use the count."""
        from rl.env import OPP_COUNT
        net, (obs, mask) = tiny(4), rows(12, 7)
        ob, m = tens(obs), torch.as_tensor(mask)
        other = {**ob, "opp_elixir": 1 - ob["opp_elixir"]}
        sd = net.state_dict()
        old = SymNet(*ids(), "tiny").eval()
        old.load_state_dict({**sd, "v.0.weight": sd["v.0.weight"][:, :-1]})
        with torch.no_grad():
            (l1, v1), (l2, v2) = net(ob, m), net(other, m)
            (l3, v3), (l4, v4) = old(ob, m), old(other, m)
            none = net({k: v for k, v in ob.items() if k != "opp_elixir"}, m)[1]
            count = net({**ob, "opp_elixir": ob["scalars"][:, OPP_COUNT:OPP_COUNT + 1]}, m)[1]
        self.assertTrue(torch.equal(l1, l2) and torch.equal(l1, l3) and torch.equal(l3, l4))
        self.assertGreater(float((v1 - v2).abs().min()), 0)
        self.assertTrue(torch.equal(v3, v4) and torch.equal(none, count))
        self.assertFalse(bool(old.v[0].weight[:, -1].any()))
        self.assertTrue(torch.equal(old.v[0].weight[:, :-1], sd["v.0.weight"][:, :-1]))
        kept = torch.rand_like(sd["v.0.weight"][:, :-1])                      # (Adam's averages)
        self.assertTrue(torch.equal(net.widen("v.0.weight", kept, 0)[:, :-1], kept))
        with self.assertRaises(ValueError):
            net.widen("v.0.weight", kept[:, 1:], 0)

    def test_taught_ais_play_as_before(self):
        """Both human-taught AIs, with the network cut back to the columns they were taught on and with the new ones."""
        import rl.model as M
        found = [p for p in (ROOT / "experiments" / d / "half_buttons.pt" for d in ("run5_teach_ns", "run5_teach")) if p.exists()]
        if not found:
            self.skipTest("the taught AIs are not on this machine")
        raw, new = json.loads(M.STATS_FILE.read_text(encoding="utf-8")), ("brings_air", "fresh_first")
        drop = lambda c: c in new or c[2:] in new                             # noqa: E731
        old = {**raw, "cols": [c for c in raw["cols"] if not drop(c)], "card_cols": [c for c in raw["card_cols"] if not drop(c)],
               **{p: {n: {c: v for c, v in r.items() if not drop(c)} for n, r in raw[p].items()} for p in ("units", "cards")}}
        obs, mask = rows(24, 9)
        file = M.STATS_FILE
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "old.json").write_text(json.dumps(old), encoding="utf-8")
            for p in found:
                got = []
                for table in (Path(td) / "old.json", file):
                    try:
                        M.STATS_FILE = table
                        with torch.no_grad():
                            got.append(load(p)(tens(obs), torch.as_tensor(mask)))
                    finally:
                        M.STATS_FILE = file
                ok = torch.as_tensor(mask)
                self.assertLess(float((got[0][0] - got[1][0])[ok].abs().max()), 1e-5, p)
                self.assertLess(float((got[0][1] - got[1][1]).abs().max()), 1e-5, p)


def segments(net, n=48, seed=0, pieces=3):
    """A made-up batch played by `net`: its own moves and chances, results at random."""
    obs, mask = rows(n, seed)
    torch.manual_seed(seed)
    with torch.no_grad():
        logits, val = net(tens(obs), torch.as_tensor(mask))
        d = masked_dist(logits, torch.as_tensor(mask))
        act = d.sample()
        lp = d.log_prob(act)
    rng, out, k = np.random.default_rng(seed), [], n // pieces
    for i in range(0, n, k):
        s = slice(i, i + k)
        done = np.zeros(k, bool)
        done[-1] = True
        out.append({"obs": {q: v[s] for q, v in obs.items()}, "act": act.numpy()[s], "logp": lp.numpy()[s], "val": val.numpy()[s],
                    "rew": np.where(done, rng.choice((-1.0, 1.0)), 0.0).astype(np.float32), "done": done, "last_val": 0.0,
                    "mask": np.stack([np.packbits(m) for m in mask[s]]), "t_ms": np.arange(k, dtype=np.int64) * 1000, "t_end": k * 1000,
                    "deck": ["Hog 2.6 Cycle" if j % 2 else "Human decks" for j in range(k)]})
    return out


def settings(**kw):
    return types.SimpleNamespace(**{**dict(epochs=2, minibatch=16, micro=0, clip=0.2, vf=0.5, gamma=0.996, lam=0.98, target_kl=0.0, half=0,
                                           batch_on_host=1, measure_every=1, hold=0.0, places={}, lr=1e-3), **kw})


def learn(net, segs, a, lr=1e-3, updates=1, adam=True):
    """adam=False: plain steps, for comparing two ways of working out the same step (Adam's first steps are the learning
    rate's size however small the gradient, so it blows a rounding difference up to a whole step)."""
    np.random.seed(0)
    torch.manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr=lr) if adam else torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(updates):
        out = ts.sym_update(net, opt, segs, a, N_ACTIONS)
    return out


def ts_kinds(net):
    from rl.model import card_kinds
    return card_kinds(net.card_emb.weight.shape[0] - 1)


class Files(unittest.TestCase):
    def test_what_a_file_says_is_kept(self):
        """Size and never saving up come through every way a network is saved: human_teach.py's files, bare weights (the
        move server's copies), snapshots and the trainer's file; and through a second save of the loaded one."""
        for off in (False, True):
            net = tiny(1, off)
            sd = net.state_dict()
            old = {k: v for k, v in sd.items() if k != "saves_off"}
            for st in (sd, {"net": sd}, {"net": sd, "iteration": 3, "opt": {}}, {"net": old, "size": "tiny", "no_saves": off}):
                with tempfile.TemporaryDirectory() as tmp:
                    torch.save(st, Path(tmp) / "a.pt")
                    got = load(Path(tmp) / "a.pt")
                self.assertTrue(is_sym(st) and alike(net, got))
                self.assertEqual((got.no_saves, got.size), (off, net.size))
                self.assertTrue(all(torch.equal(v, got.state_dict()[k]) for k, v in sd.items()))
        with self.assertRaises(KeyError):           # (nothing says whether it saves up: refused, not guessed)
            net_for({"net": old})
        with self.assertRaises(KeyError):
            tiny().load_state_dict(old)

    def test_no_saves_plays_none(self):
        obs, mask = rows(8)
        self.assertTrue(mask[:, SAVE_BASE:PLAY_BASE].any())
        for off in (True, False):
            with torch.no_grad():
                p = masked_dist(tiny(0, off)(tens(obs), torch.as_tensor(mask))[0], torch.as_tensor(mask)).probs[:, SAVE_BASE:PLAY_BASE].sum()
            self.assertEqual(float(p) == 0.0, off)

    def test_sides_are_the_same(self):
        """A situation flipped left-right gets the flipped moves with the same chances and the same win estimate."""
        from rl.mirror import corner_table, mirror_act, mirror_mask, mirror_obs, slot_corner
        from rl.engine import MIRROR
        obs, mask = rows(12, 5)
        o, m, net = tens(obs), torch.as_tensor(mask), tiny(2)
        corner = slot_corner(o["hand"], o["cycle"], corner_table(ENC.vocab, CARDS), ENC.vocab.card_id.get(MIRROR, 0))
        fm = mirror_mask(m, corner)
        with torch.no_grad():
            (a, va), (b, vb) = net(o, m), net(mirror_obs(o), fm)
        pa, pb = masked_dist(a, m).probs, masked_dist(b, fm).probs
        self.assertLess(float((va - vb).abs().max()), 1e-4)
        n = 0
        for act in range(N_ACTIONS):
            to, ok = mirror_act(torch.full((len(m),), act), corner)
            for i in torch.nonzero(m[:, act] & ok)[:, 0].tolist():
                self.assertAlmostEqual(float(pa[i, act]), float(pb[i, int(to[i])]), places=4)
                n += 1
        self.assertGreater(n, 1000)


class Server(unittest.TestCase):
    """The two kinds of network in one move server: each answer is what its own network gives."""

    def check(self, dev, play_old=False):
        from rl.env import Vocab
        from rl.infer import PolicyServer
        from rl.model import ClashNet
        vocab = Vocab(CARDS)
        obs, mask = rows(6, 7)
        torch.manual_seed(9)
        old, new, other = ClashNet(len(vocab.units), len(vocab.cards)).eval(), tiny(3), tiny(4, False)
        self.assertLessEqual(int(SymNet.rows_used(obs).max()), SymNet.SHORT)         # (the cut-down graph's case)
        play = old if play_old else new
        with tempfile.TemporaryDirectory() as tmp:
            paths = {str(Path(tmp) / f"{n}.pt"): net for n, net in (("old", old), ("new", new), ("other", other))}
            for p, net in paths.items():
                torch.save({"net": net.state_dict()}, p)
            server = PolicyServer(lambda: [], lambda: copy.deepcopy(play).cpu(), device=dev)
            server.set_net("play", play.state_dict())
            views = {k: v[None] for k, v in obs.items()} | {"mask": mask[None]}
            nets = {"play": play, **paths}
            groups = {(k, False): [(0, 0, (views, 0, 0, 6))] for k in nets}
            with server.lock:
                done, rest = server._answer_streams(groups) if dev == "cuda" else ({}, groups)
            for g in rest:
                done[g] = server._answer(*g, [it[2] for it in rest[g]])[0]
        for (k, _), got in done.items():
            a, lp, val = got
            net = copy.deepcopy(nets[k]).to(dev)
            with torch.no_grad():
                logits, v = net(tens(obs, dev), torch.as_tensor(mask, device=dev))
                want = torch.log_softmax(logits.float().cpu().masked_fill(~torch.as_tensor(mask), -1e9), 1)
            for i in range(6):
                self.assertTrue(mask[i][a[i]])
                self.assertAlmostEqual(float(lp[i]), float(want[i, a[i]]), places=3, msg=f"{k} on {dev}")
                self.assertAlmostEqual(float(val[i]), float(v[i]), places=3, msg=f"{k} on {dev}")
        self.assertEqual(len(done), 4)

    def test_workers_hear_which_never_save(self):
        """A worker learns with its first answer which networks never save up; only for those does a save-up not count as a choice."""
        import multiprocessing as mp
        from rl.infer import PolicyServer
        obs, mask = rows(1, 7)
        one, m = {k: v[0] for k, v in obs.items()}, np.zeros(N_ACTIONS, bool)
        m[[WAIT, SAVE_BASE]] = True
        for never in (True, False):
            mine, theirs = mp.Pipe()
            server = PolicyServer(lambda: [theirs], lambda: tiny(3, never), device="cpu")       # noqa: B023
            server.set_net("play", tiny(3, never).state_dict())
            server.start()
            c = PolicyClient(mine)
            try:
                self.assertIsNone(c.forced("play", m))
                self.assertEqual(len(c.policy("play", [one], [mask[0]])[0]), 1)
                self.assertEqual(c.forced("play", m), WAIT if never else None)
                self.assertIsNone(c.forced("old.pt", m))
                self.assertIsNone(c.forced("play", mask[0]))
            finally:
                server.stop()
                server.join(5)
                c.close()

    def test_half_precision_only_once_checked_gpu(self):
        """Moves in half precision in training: full until a network was compared with itself in full; a "play" that fails
        answers in full until its next check, and a saved network loaded later is compared before it answers."""
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        from rl.infer import PolicyServer
        half = mock.patch.dict(os.environ, {"ROYALE_SERVE_HALF": "1"})
        half.start()
        self.addCleanup(half.stop)
        obs, mask = rows(70, 7)
        views = {k: v[None] for k, v in obs.items()} | {"mask": mask[None]}
        play = tiny(3)

        def full_of(key, net):
            """Which precision `key` answers in: its chances are exactly the network's own in one of them."""
            with server.lock:
                done, rest = server._answer_streams({(key, False): [(0, 0, (views, 0, 0, 6))]})
            a, lp, _ = done[(key, False)] if done else server._answer(key, False, [(views, 0, 0, 6)])[0]
            off = []
            for half in (False, True):
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
                    lg, _ = net({k: v[:6] for k, v in tens(obs, "cuda").items()}, torch.as_tensor(mask[:6], device="cuda"))
                want = torch.log_softmax(lg.float().cpu().masked_fill(~torch.as_tensor(mask[:6]), -1e9), 1)
                off.append(max(abs(float(want[i, a[i]]) - lp[i]) for i in range(6)))
            self.assertLess(min(off), 1e-3)
            return off[0] < 1e-5

        with tempfile.TemporaryDirectory() as tmp:
            old, late = (str(Path(tmp) / f"{n}.pt") for n in ("old", "late"))
            torch.save({"net": tiny(4).state_dict()}, old)
            torch.save({"net": tiny(5).state_dict()}, late)
            server = PolicyServer(lambda: [], lambda: tiny(3), device="cuda", check_half=True)
            server.set_net("play", play.state_dict())
            play = play.cuda()
            nets = {old: tiny(4).cuda(), late: tiny(5).cuda()}
            self.assertTrue(full_of("play", play))                              # (nothing compared yet)
            self.assertTrue(full_of(old, nets[old]))
            self.assertEqual(server.half_checks(), [])
            server.check_half({**obs, "grid": np.zeros_like(obs["grid"])}, mask)        # (the board picture isn't read)
            got = server.half_checks()
            self.assertEqual({c["key"]: c["ok"] for c in got}, {"play": True, old: True})
            self.assertTrue(all(0 < c["moved"] < 0.01 for c in got), got)       # (really two precisions)
            self.assertFalse(full_of("play", play))
            self.assertFalse(full_of(old, nets[old]))
            self.assertFalse(full_of(late, nets[late]))                         # (compared as it was loaded)
            self.assertEqual([(c["key"], c["ok"]) for c in server.half_checks()], [(late, True)])
            server.HALF_MOVED = 0.0                                             # (now nothing is good enough)
            server.check_half(obs, mask)
            self.assertEqual([(c["key"], c["ok"]) for c in server.half_checks()], [("play", False)])
            self.assertTrue(full_of("play", play))
            self.assertFalse(full_of(old, nets[old]))
            del server.HALF_MOVED
            server.check_half(obs, mask)
            self.assertFalse(full_of("play", play))
            # a number gone wrong, and the recorded graph holding other weights than the network
            server.half_checks()
            with torch.no_grad():
                bad = next(p for p in server.nets["play"].parameters() if p.dim() > 1)
                keep = bad.clone()
                bad.view(-1)[0] = float("nan")
            server.check_half(obs, mask)
            got = server.half_checks()
            self.assertFalse(got[0]["ok"])
            json.dumps(got, allow_nan=False)                                    # (logged: the viewer can't read a NaN)
            with torch.no_grad():
                bad.copy_(keep)
            graphs, server.graphs["play"] = server.graphs["play"], server._record_graphs(nets[old])
            server.check_half(obs, mask)
            self.assertFalse(server.half_checks()[0]["ok"])
            server.graphs["play"] = graphs
        server = PolicyServer(lambda: [], lambda: tiny(3), device="cuda")       # (real play: no checks, half at once)
        server.set_net("play", tiny(3).state_dict())
        self.assertFalse(server._in_full("play"))

    def test_half_check_halves_a_scale_that_runs_over(self):
        """The scale doubles until half precision's numbers run over: the check then halves it and compares again, as a learning
        step does (2026-12-27: it took that for a failure, ~5 min in full precision each time). A real failure stays one."""
        a = types.SimpleNamespace(clip=0.2, vf=0.5)
        for dev in ("cpu",) + (("cuda",) if torch.cuda.is_available() else ()):
            net, (obs, mask) = tiny(3).to(dev), rows(12, 7)
            m, ob = torch.as_tensor(mask, device=dev), tens(obs, dev)
            act = m.float().argmax(1)
            x = (ob, m, act, torch.full((12,), -3.0, device=dev), torch.linspace(-2, 2, 12, device=dev), torch.linspace(-1, 1, 12, device=dev), a, 1)
            scaler = torch.amp.GradScaler(dev, init_scale=2.0 ** 34)
            self.assertFalse(ts.half_compare(net, scaler, *x)["finite"], dev)       # (what it met: over at this scale)
            got = ts.half_check(net, scaler, *x)
            self.assertTrue(got["finite"] and got["grad_cos"] > 0.99, (dev, got))
            self.assertEqual(got["scale_cut"], [2.0 ** 34, scaler.get_scale()])
            self.assertNotIn("scale_cut", ts.half_check(net, scaler, *x))          # (and it stays where the numbers fit)
            fine = scaler.get_scale()
            bad = (*x[:4], x[4] * float("nan"), *x[5:])
            self.assertFalse(ts.half_check(net, scaler, *bad)["finite"])
            self.assertEqual(scaler.get_scale(), fine)

    def test_rows_for_the_half_check(self):
        """The positions compared are a batch's own rows, each with its own legal moves."""
        some_rows = ts.some_rows
        segs = segments(tiny(0), n=48)
        bare = [{**s, "obs": {k: v for k, v in s["obs"].items() if k != "grid"}} for s in segs]     # (as run5's workers send them)
        ob, m = some_rows(bare, 10)
        self.assertEqual({k: (v.shape, v.dtype) for k, v in ob.items() if k == "grid"},
                         {"grid": ((10,) + segs[0]["obs"]["grid"].shape[1:], np.dtype(np.float32))})
        self.assertEqual(set(ob), set(OBS_KEYS))
        for n in (10, 100):
            ob, m = some_rows(segs, n)
            self.assertEqual(len(m), min(n, 48))
            all_ob = {k: np.concatenate([s["obs"][k] for s in segs]) for k in ob}
            all_m = np.unpackbits(np.concatenate([s["mask"] for s in segs]), axis=1)[:, :N_ACTIONS].astype(bool)
            for i in range(len(m)):
                self.assertTrue(any(all(np.array_equal(ob[k][i], all_ob[k][j]) for k in ob) and np.array_equal(m[i], all_m[j])
                                    for j in range(48)))

    def test_both_kinds_cpu(self):
        self.check("cpu")
        self.check("cpu", play_old=True)

    def test_both_kinds_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        self.check("cuda")
        self.check("cuda", play_old=True)


class Picks:
    """A stand-in for the move server's client: the same situation always gets the same move, and a "win estimate" of its own."""

    def __init__(self, never_saves=()):
        self.never_saves, self.out, self.conn, self.asked = set(never_saves), [], types.SimpleNamespace(poll=lambda: True), []

    forced = PolicyClient.forced

    def pick(self, key, obs, mask):
        m = mask.copy()
        m[SAVE_BASE:PLAY_BASE] = False                          # (as a network that never saves up)
        at = np.flatnonzero(m)
        code = zlib.crc32(obs["scalars"].tobytes() + obs["units"].tobytes() + obs["hand"].tobytes())
        plays = at[at >= PLAY_BASE]
        a = plays[code // 7 % len(plays)] if len(plays) and code % 3 == 0 else at[code // 7 % min(len(at), 7)]
        self.asked.append((key, len(at)))
        return int(a), -1.0, code % 1000 / 1000

    def policy(self, key, obs, masks, greedy=False):
        x = [self.pick(key, o, m) for o, m in zip(obs, masks)]
        return tuple(map(list, zip(*x))) if x else ([], [], [])

    def send(self, parts, slot=0):
        self.out.append([self.policy(k, o, m) for k, o, m in parts])

    def recv(self):
        return self.out.pop(0)


@unittest.skipUnless(HAVE_BACKEND, "no battle backend configured (ROYALE_BATTLE_CMD / rl/backend_local.json)")
class Recording(unittest.TestCase):
    """--both-sides and --skip-forced (2026-12-25) on real battles: the same battles are played, and what each side's
    recording says is what happened to that side."""

    def test_human_decks_only(self):
        """--human-share 1 in the workers themselves, against itself and saved AIs: no battle on a family's deck."""
        for mix in ({"self": 1.0}, {"snapshot": 1.0}):
            segs, ended, _, _ = self.play(True, True, mix, human=1.0)
            self.assertGreater(len(ended), 0)
            self.assertEqual({d for s in segs for x in s for d in x["deck"]} | {e[k] for e in ended for k in ("deck", "opp_deck")}, {"Human decks"})

    def play(self, both, skip, mix, steps=(260, 700), human=None):
        from rl.env import RewardConfig
        old = dict(ts._W)
        ts._W.clear()
        try:
            ts._worker_init(1, 5, dict(RewardConfig().__dict__), 1, "families")
            c = ts._W["client"] = Picks({"play", "old.pt"})
            segs, ended, waits = [], [], 0
            for n in steps:                 # (two pieces: battles go on from one into the next)
                s, f, crashed, times = ts._rollout((1, ["old.pt"], mix, n, 0, None, 0.0, None, None, None, None, None, None, None, None,
                                                    human or 0.0, OBS_KEYS, (both, skip)))
                self.assertEqual(crashed, 0)
                segs.append(s); ended += f; waits += times["forced"]
            return segs, ended, waits, c
        finally:
            for s in ts._W.get("slots", []):
                s["env"].close()
            ts._W.clear()
            ts._W.update(old)

    def test_other_ais_are_known_and_need_their_program(self):
        """Other people's AIs in the mix (rl/others.py): the trainer and the players name the same ones, a mix's are found, each
        counts as a saved AI for the win prediction, and where their networks' program doesn't run the AI plays itself."""
        from rl.others import KINDS, kinds_in
        self.assertEqual(ts.OTHERS, KINDS)
        self.assertEqual(kinds_in("self:0.8,golemsmash:0.15,v275:0.05", "2=self:0.9,lightning:0.1"), list(KINDS))
        self.assertEqual(kinds_in("self:0.65,stage:0.15,snapshot:0.2", ""), [])
        for k in KINDS:
            np.testing.assert_array_equal(ts._ONE_HOT[k], ts._ONE_HOT["snapshot"])
            with mock.patch.dict(ts._W, {"rng": random.Random(1)}, clear=True):
                self.assertEqual(ts._pick_opponent([], {k: 1.0}), ("self", None))
                ts._W["others"] = object()
                self.assertEqual(ts._pick_opponent([], {k: 1.0}), (k, None))

    def test_a_slow_opponent_does_not_hold_up_the_rest(self):
        """A battle's opponent thinks on a thread of its own: the call returns at once, the move comes when it is done, a move
        can't be asked for twice, and what went wrong in it is raised where the move is taken."""
        import time
        from rl.others import Thinker
        told = []
        t = Thinker(lambda: told.append(1))
        t0 = time.perf_counter()
        t.ask(lambda x: time.sleep(0.2) or x + 1, 4)
        self.assertLess(time.perf_counter() - t0, 0.1)
        self.assertTrue(t.busy)
        with self.assertRaises(RuntimeError):
            t.ask(lambda x: x, 1)
        self.assertEqual(t.get(), 5)
        t.ask(lambda x: 1 // x, 0)
        with self.assertRaises(ZeroDivisionError):
            t.get()
        self.assertEqual(t.get.__self__.out, None)

    def test_same_battles_right_rewards(self):
        mix = {"self": 1.0}
        plain, b0, n0, _ = self.play(False, False, mix)
        full, b1, n1, c = self.play(True, True, mix)
        self.assertGreater(len(b0), 0, "no battle ended: play longer")
        self.assertEqual([(b["ticks"], b["won"], b["plays"], b["deck"]) for b in b0], [(b["ticks"], b["won"], b["plays"], b["deck"]) for b in b1])
        self.assertEqual(n0, 0)
        self.assertGreater(n1, 50)
        # (only the win estimates where the two pieces are cut off, at most one a side)
        self.assertLessEqual(sum(n == 1 for _, n in c.asked), 4, "a moment with one possible move was asked")
        for a, b in zip(plain, full):
            self.assertEqual((len(a), len(b)), (1, 2))          # (one battle at a time: its own recording, and the other side's)
            mine = [x for x in b if x["sid"] % 1000 < 500][0]
            masks = np.unpackbits(a[0]["mask"], axis=1)[:, :N_ACTIONS].astype(bool)
            masks[:, SAVE_BASE:PLAY_BASE] = False
            choice = masks.sum(1) > 1
            for k in ("act", "val", "t_ms", "mask"):
                np.testing.assert_array_equal(np.asarray(a[0][k])[choice], np.asarray(mine[k]), err_msg=k)
            for k in OBS_KEYS:
                np.testing.assert_array_equal(a[0]["obs"][k][choice], mine["obs"][k], err_msg=k)
            self.assertAlmostEqual(float(a[0]["rew"].sum()), float(mine["rew"].sum()), 4)
            self.assertEqual(int(a[0]["done"].sum()), int(mine["done"].sum()))
        # what one side wins the other loses, battle by battle, and each battle's result is on that battle's last decision
        sides = [[np.concatenate([x[k] for s in full for x in s if (x["sid"] % 1000 >= 500) == o]) for k in ("rew", "done", "t_ms")]
                 for o in (False, True)]
        got = []
        for rew, done, _ in sides:
            at = np.flatnonzero(done)
            self.assertEqual(len(at), len(b1))
            got.append([float(x.sum()) for x in np.split(rew, at + 1)[:len(at)]])
        for x, y, b in zip(*got, b1):
            self.assertAlmostEqual(x, b["ret"], 4)
            self.assertAlmostEqual(x, -y, 4)

    def test_a_result_stays_in_its_battle(self):
        """What comes in while a player has no decision counts for its last one of the same battle; before its first one of a
        battle it waits for that one, and never goes to the battle before."""
        from unittest import mock
        b = types.SimpleNamespace(crashed=False, towers=[], played=[[], []], sent=[[], []], tick=0)
        env = types.SimpleNamespace(battle=b, decks=[types.SimpleNamespace(label="x", source="")] * 2, enc=ENC)
        s = {"env": env, "info": [{"t_ms": 0}] * 2, "obs": [{"scalars": np.zeros(20)}] * 2}
        with mock.patch.dict(ts._W, {"keep": ()}):
            rec = ts._new_record()
        mask, pre = np.ones((2, N_ACTIONS), bool), (0, [0, 0], [0, 0])
        step = lambda mine, r, done=False: ts._record(s, rec, 1, (0, 0.0, 0.0) if mine else None, mask, (-r, r), done, s["info"], pre)   # noqa: E731
        step(True, 0.0); step(False, 0.25); step(False, 1.0, True)          # (ends while it waits)
        step(False, 0.5); step(True, 0.125); step(True, -1.0, True)         # (the next one begins with a wait)
        self.assertEqual(rec["traj"]["rew"], [1.25, 0.625, -1.0])
        self.assertEqual(rec["traj"]["done"], [True, False, True])

    def test_other_opponents_are_not_recorded(self):
        full, ended, n, c = self.play(True, True, {"snapshot": 1.0}, steps=(200,))
        self.assertEqual(len(full[0]), 1)
        self.assertTrue(any(k == "old.pt" for k, _ in c.asked))


class LearningStep(unittest.TestCase):
    def test_pieces_make_the_same_step(self):
        """--micro: a minibatch in pieces gives the step it gives whole."""
        start, segs = tiny(0), segments(tiny(0))
        got = []
        for micro in (0, 5):
            net = copy.deepcopy(start)
            a = settings(micro=micro, hold=0.1, _hold_net=tiny(8), _hold_strength=0.5)
            out = learn(net, segs, a, lr=0.1, adam=False)
            got.append((net.state_dict(), out, a._times))
        for k, v in got[0][0].items():
            self.assertLess(float((v - got[1][0][k]).abs().max()), 2e-5, k)
        self.assertGreater(max(float((v - start.state_dict()[k]).abs().max()) for k, v in got[0][0].items()), 1e-4)
        for nums, _, by_deck in (got[0][1], got[1][1]):
            json.dumps([nums, by_deck, got[0][2], got[1][2]])           # (they go into the log as they are)
        for x, y in zip(got[0][1][0][:6], got[1][1][0][:6]):
            self.assertAlmostEqual(float(x), float(y), places=3)
        for k in ("hold_what", "hold_card", "hold_tile", "win_err", "move_change"):
            self.assertAlmostEqual(got[0][2][k], got[1][2][k], places=3, msg=k)

    def test_same_step_as_the_old_learning_step(self):
        """With nothing extra on, sym_update steps as ppo_update does (the same losses, shuffles and clip)."""
        segs, start = segments(tiny(0)), tiny(0)
        one, two = copy.deepcopy(start), copy.deepcopy(start)
        learn(one, segs, settings(minibatch=48, epochs=3), lr=0.1, adam=False)
        np.random.seed(0)
        torch.manual_seed(0)
        a = settings(minibatch=48, epochs=3, ent=0.0, ent_floor=None, card_coef=0.0, card_floor=0.0, save_coef=0.0, save_floor=0.0,
                     big_floor_coef=0.0, xbow_coef=0.0, xbow_floor=0.0, xbow_id=None, card_cost=None, big_card_cost=5, target_kl=None)
        two.card_kind = ts_kinds(two)           # (the old network keeps this table itself)
        ts.ppo_update(two, torch.optim.SGD(two.parameters(), lr=0.1), segs, a, N_ACTIONS)
        for k, v in one.state_dict().items():
            self.assertLess(float((v - two.state_dict()[k]).abs().max()), 2e-5, k)

    def test_the_batch_is_moved_not_copied(self):
        """The trainer's own batch (_own_batch) is taken apart as it is learned, and holds no board picture: the same step."""
        segs, start = segments(tiny(0)), tiny(0)
        mine = [{**s, "obs": {k: v for k, v in s["obs"].items() if k != "grid"}} for s in segs]
        one, two = copy.deepcopy(start), copy.deepcopy(start)
        learn(one, segs, settings())
        learn(two, mine, settings(_own_batch=True))
        for k, v in one.state_dict().items():
            self.assertTrue(torch.equal(v, two.state_dict()[k]), k)
        self.assertFalse(any(s["obs"] for s in mine))                       # (nothing held twice)
        self.assertTrue(all(len(s["obs"]) == len(OBS_KEYS) for s in segs))   # (others' batches are left alone)

    @unittest.skipUnless(sys.platform == "win32", "Windows' memory promises")
    def test_room_for_the_learning_step(self):
        """The block held between updates counts as promised, is given back whole, and a block too big is refused quietly."""
        from rl.room import Room, free_gb
        room, t = Room(0.4, 0.1), []
        for _ in range(5):                      # (other programs take and give memory meanwhile: the best of 5)
            a = free_gb()
            self.assertTrue(room.hold() and room.at)
            b = free_gb()
            room.drop()
            t.append(((a - b), (free_gb() - b)))
        self.assertIsNone(room.at)
        self.assertTrue(any(abs(x - 0.4) < 0.1 and abs(y - 0.4) < 0.1 for x, y in t), t)
        self.assertFalse(Room(1e5).hold())

    def test_it_learns_what_wins(self):
        """A move that always went well is played more after a few updates, one that went badly less."""
        net = tiny(0)
        segs = segments(net, 48)
        for s in segs:
            won = np.arange(len(s["act"])) % 2 == 0
            s["rew"], s["done"], s["val"] = np.where(won, 1.0, -1.0).astype(np.float32), np.ones(len(won), bool), np.zeros(len(won), np.float32)
        obs = {k: np.concatenate([s["obs"][k] for s in segs]) for k in OBS_KEYS}
        mask = np.concatenate([np.unpackbits(s["mask"], axis=1)[:, :N_ACTIONS] for s in segs]).astype(bool)
        act = torch.as_tensor(np.concatenate([s["act"] for s in segs]))
        won = torch.as_tensor(np.concatenate([s["rew"] for s in segs]) > 0)
        lp = lambda: masked_dist(net(tens(obs), torch.as_tensor(mask))[0], torch.as_tensor(mask)).log_prob(act).detach()     # noqa: E731
        before = lp()
        learn(net, segs, settings(), updates=4)
        d = lp() - before
        self.assertGreater(float(d[won].mean()), 0.01)
        self.assertLess(float(d[~won].mean()), -0.01)

    def test_value_first(self):
        """While only the win estimate learns no move's chance changes at all; afterwards every weight learns again."""
        net, segs = tiny(0), segments(tiny(0))
        obs, mask = rows(10, 3)
        look = lambda: [x.detach().clone() for x in net(tens(obs), torch.as_tensor(mask))]        # noqa: E731
        p0, v0 = look()
        a = settings(_value_first=True, hold=0.1, _hold_net=tiny(0), _hold_strength=0.03)
        learn(net, segs, a, updates=3)
        p1, v1 = look()
        self.assertTrue(torch.equal(p0, p1))
        self.assertGreater(float((v0 - v1).abs().max()), 1e-3)
        self.assertEqual(a._times["value_first"], 1)
        self.assertEqual(a._hold_strength, 0.03)
        a._value_first = False
        learn(net, segs, a)
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        self.assertFalse(torch.equal(p1, look()[0]))

    def test_half_check_takes_half_a_piece(self):
        """The half-precision check works in full precision too: on a whole piece it took 2.3 GB, twice the learning itself,
        and the 4 GB card spilled over (2026-12-25: updates 95 s, the comparison with the human copy 60 s of it)."""
        seen, real = [], ts.half_check
        try:
            ts.half_check = lambda net, sc, ob, mask, *x, **k: seen.append(len(mask)) or {"finite": True, "grad_cos": 1.0}
            learn(tiny(0), segments(tiny(0)), settings(half=2, half_audit=1, micro=10), updates=2)
        finally:
            ts.half_check = real
        self.assertEqual(seen, [5, 5])

    def test_half_precision_on_the_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("needs a GPU (the tests usually run without one: CUDA_VISIBLE_DEVICES=-1)")
        segs = segments(tiny(0))
        got = []
        for half in (0, 1):
            net = tiny(0).cuda()
            a = settings(half=half, micro=7, hold=0.1, _hold_net=tiny(8).cuda(), _hold_strength=0.5)
            learn(net, segs, a, updates=2)
            got.append(torch.cat([p.detach().flatten().cpu() - q.flatten() for p, q in zip(net.parameters(), tiny(0).parameters())]).detach())
        self.assertEqual(a._times["half_on"], 1)
        self.assertGreater(a._times["half_audit"], 0.95)
        self.assertGreater(float(torch.nn.functional.cosine_similarity(got[0], got[1], dim=0)), 0.9)


class Hold(unittest.TestCase):
    def test_kl_adds_up(self):
        """The hold's parts are the whole KL between the two networks' moves: what + P(card) x (card + tile)."""
        from rl.learn import choice_logs, hold_kl
        obs, mask = rows(10, 1)
        o, m = tens(obs), torch.as_tensor(mask)
        with torch.no_grad():
            la, lb = tiny(1)(o, m)[0], tiny(2)(o, m)[0]
        p, q = torch.log_softmax(la, 1), torch.log_softmax(lb, 1)
        whole = (p.exp() * (p - q)).sum(1)
        for i in range(len(m)):
            total, some = 0.0, m[i:i + 1]
            card = p[i, PLAY_BASE:].view(4, -1).exp().sum(1)
            legal = torch.nonzero(m[i, PLAY_BASE:].view(4, -1).any(1))[:, 0].tolist()
            for s in legal or [None]:
                act = torch.tensor([WAIT if s is None else PLAY_BASE + s * (N_ACTIONS - PLAY_BASE) // 4])
                kl, on = hold_kl(choice_logs(la[i:i + 1], act), choice_logs(lb[i:i + 1], act), act, some)
                if s is not None:
                    total += float(card[s] * kl[0, 2])
            total += float(kl[0, 0] + card.sum() * kl[0, 1])
            self.assertAlmostEqual(total, float(whole[i]), places=4)
            self.assertEqual(on[0].tolist(), [True, bool(legal), bool(legal)])

    def test_hold_share(self):
        """--hold-share: the human copy is asked about that share of the decisions only, others each update; nothing pulls on the
        rest, whose places in its answers are never read; the step is the same in pieces."""
        from rl.learn import choice_logs, hold_kl
        obs, mask = rows(12, 1)
        o, m, act = tens(obs), torch.as_tensor(mask), torch.full((12,), WAIT)
        now, asked = tiny(2)(o, m)[0].detach().requires_grad_(), torch.arange(12) % 3 == 0
        with torch.no_grad():
            ref = choice_logs(tiny(1)(o, m)[0], act)
        junk = [torch.where(asked[:, None], x, torch.full_like(x, 7.0)) for x in ref]
        kl, on = hold_kl(junk, choice_logs(now, act), act, m, asked)
        whole, _ = hold_kl(ref, choice_logs(now, act), act, m)
        self.assertTrue(torch.equal(kl[asked], whole[asked]))
        self.assertEqual((float(kl[~asked].detach().abs().sum()), bool(on[~asked].any())), (0.0, False))
        kl.sum().backward()
        self.assertTrue(bool(torch.isfinite(now.grad).all()))
        self.assertEqual(float(now.grad[~asked].abs().sum()), 0.0)
        self.assertGreater(float(now.grad[asked].abs().sum()), 0.0)
        segs, start, seen, got = segments(tiny(0)), tiny(0), [], []
        n = sum(len(s["act"]) for s in segs)
        for share, micro in ((1.0, 5), (0.5, 0), (0.5, 5)):
            human, net, count = tiny(8), copy.deepcopy(start), []
            human.register_forward_pre_hook(lambda _, x, c=count: c.append(len(x[1])))
            a = settings(micro=micro, hold=0.1, hold_share=share, _hold_net=human, _hold_strength=0.5)
            learn(net, segs, a, lr=0.1, adam=False)
            seen.append(sum(count))
            got.append((net.state_dict(), a._times["hold_far"] if "hold_far" in a._times else a._times["hold_what"]))
        self.assertEqual(seen, [n, round(n / 2), round(n / 2)])
        for k, v in got[1][0].items():
            self.assertLess(float((v - got[2][0][k]).abs().max()), 2e-5, k)
        self.assertGreater(got[1][1], 0.3 * got[0][1])               # (an average over the ones asked, not over all)
        self.assertLess(got[1][1], 3 * got[0][1])

    def test_pushes_of_the_whole_step(self):
        """The logged pushes are the whole learning step's, however many pieces it is learned in - not the first piece's, the
        emptiest boards (user 2026-12-28)."""
        segs, seen = segments(tiny(0)), []
        for micro in (0, 5):
            net = tiny(0)
            a = settings(micro=micro, minibatch=16, epochs=1, measure_every=1)
            learn(net, segs, a)
            seen.append((a._times["grad_parts"], a._times["win_split"]))
        for whole, pieces in zip(*seen):
            self.assertEqual(set(whole), set(pieces))
            for k, v in whole.items():
                for x, y in zip(np.atleast_1d(v), np.atleast_1d(pieces[k])):
                    self.assertAlmostEqual(float(x), float(y), delta=2e-3 + 0.01 * abs(float(x)), msg=k)

    def test_weights_on_one_scale(self):
        """--weights: run5's weights so far come out as exactly the settings it had, and back; a missing name, one given twice
        or beside the old option is refused."""
        from rl.learn import WEIGHTS, even_weights, read_weights
        now = "win=0.0625,taken=0.01,dealt=0.01,next=0.15,where=0.15,when=0.15"
        old = dict(vf=0.5, aux_damage=1.0, aux_dealt=1.0, aux_next=0.15, aux_where=0.15, aux_when=0.15)
        self.assertEqual(read_weights(now), old)
        self.assertEqual(even_weights(old), {k: float(v) for k, v in (x.split("=") for x in now.split(","))})
        for bad in ("win=1", now + ",win=1", now.replace("0.01", "x"), now.replace("when", "wehn"), now.replace("0.0625", "-1")):
            self.assertRaises(ValueError, read_weights, bad)
        options = {x.dest: x.default for x in ts.make_parser()._actions}
        self.assertEqual({s for s, _ in WEIGHTS.values()} - set(options), set())
        # a number that varies s times as much, on its own scale, pushes the same: what the scale is for
        z, y = torch.randn(64, 80), torch.randn(64)
        def push(s):
            w = torch.zeros(80, requires_grad=True)
            (torch.nn.functional.mse_loss(z @ w * s, y * s) / s ** 2).backward()
            return w.grad
        self.assertLess(float((push(0.1) - push(1.0)).abs().max()), 1e-5)

    def test_it_holds(self):
        """The stronger the hold, the nearer the AI stays to the human copy; and its strength follows how far it is."""
        from rl.learn import STRENGTH_MAX, STRENGTH_MIN, next_strength
        segs, far = segments(tiny(0)), []
        for strength in (0.0, 3.0):
            net = tiny(0)
            a = settings(hold=0.1, _hold_net=tiny(0))
            for _ in range(6):
                a._hold_strength = strength
                learn(net, segs, a, lr=3e-3)
            far.append(a._times["hold_what"] + a._times["hold_card"] + a._times["hold_tile"])
        self.assertLess(far[1], 0.6 * far[0])
        self.assertEqual(next_strength(0.1, (0.01, 0.16, 0.0), 0.1), 0.2)
        self.assertEqual(next_strength(0.1, (0.01, 0.06, 0.0), 0.1), 0.05)
        self.assertEqual(next_strength(0.1, (0.01, 0.10, 0.0), 0.1), 0.1)
        self.assertEqual(next_strength(STRENGTH_MAX, (9, 9, 9), 0.1), STRENGTH_MAX)
        self.assertEqual(next_strength(STRENGTH_MIN, (0, 0, 0), 0.1), STRENGTH_MIN)
        # --hold-max: never above it, and fixed when it is the lowest (2026-12-28)
        self.assertEqual([next_strength(s, (9, 9, 9), 0.1, 0.06) for s in (0.03, 0.06, 0.12)], [0.06] * 3)
        for kl in (0.0, 0.1, 9.0):
            self.assertEqual([next_strength(s, (kl, 0, 0), 0.1, STRENGTH_MIN) for s in (0.03, 0.12)], [STRENGTH_MIN] * 2)
        net = tiny(0)
        for most, used, after, aim in ((3.0, 0.12, 0.06, 0.1), (STRENGTH_MIN, STRENGTH_MIN, STRENGTH_MIN, 0.0)):
            a = settings(hold=0.1, hold_max=most, _hold_net=tiny(0), _hold_strength=0.12)      # (as a resumed run's; no distance yet)
            learn(net, segments(net, 24), a)
            self.assertEqual((a._times["hold_strength"], a._hold_strength, a._times["hold_target"]), (used, after, aim))


class HumanDecks(unittest.TestCase):
    def test_lists(self):
        """Every human deck is one the game allows; the held-back ones are ~5%, none of them ours or trained on."""
        from rl.decks import HUMAN_CAP, LISTS, human_decks, special_slots_ok, to_internal, tower_row
        train, held, every = (human_decks(CARDS, w) for w in ("train", "held", "all"))
        of = lambda ds: {frozenset(d.cards) for d in ds}                       # noqa: E731
        self.assertEqual(len(every), len(of(every)))
        self.assertGreater(len(every), 5000)
        self.assertEqual(of(train) | of(held), of(every))
        self.assertFalse(of(train) & of(held))
        self.assertFalse(of(held) & {frozenset(to_internal(CARDS, c)) for c in LISTS.values()})
        self.assertTrue(0.04 < len(held) / len(every) < 0.06)
        most = max(len(set(h.cards) & o) for h in held for o in [*of(every), *(frozenset(to_internal(CARDS, c)) for c in LISTS.values())]
                   if o != frozenset(h.cards))
        self.assertLessEqual(most, 5)            # (unlike every other deck, trained on or not)
        for d in every:
            tower_row(d.tower)
            self.assertTrue(special_slots_ok(CARDS, d.cards, [c for c, m in d.forms.items() if m == "e"], [c for c, m in d.forms.items() if m == "h"]))
        w = [d.weight for d in train]
        self.assertEqual(max(w), HUMAN_CAP)
        self.assertLess(sum(sorted(w)[-50:]) / sum(w), 0.15)

    def test_the_exam_on_human_decks(self):
        """--exam-decks human:all: the same 600 battles every time, each two decks played from both places by the examined AI, the
        popular ones more often; its result tells the types apart."""
        import collections
        from rl.decks import HUMAN_LABEL, DeckStage, human_decks
        from rl.exam import _rules, draw_decks
        st, every = DeckStage.parse("human:all", CARDS), human_decks(CARDS, "all")
        games = [draw_decks(st, g, g % 2, True) for g in range(600)]
        self.assertEqual(games, [draw_decks(DeckStage.parse("human:all", CARDS), g, g % 2, True) for g in range(600)])
        self.assertTrue(all(games[g] == games[g + 1] for g in range(0, 600, 2)))        # (seats alike, the players swap them)
        self.assertGreater(len({frozenset(d.cards) for p in games for d in p}), 450)
        many = [d for g in range(0, 40000, 2) for d in draw_decks(st, g, 0, True)]
        want, got = (collections.Counter() for _ in range(2))
        for d in every:
            want.update({c: d.weight for c in d.cards})
        for d in many:
            got.update(d.cards)
        total = sum(d.weight for d in every)
        self.assertLess(max(abs(got[c] / len(many) - w / total) for c, w in want.items()), 0.015)
        rows = [{"deck": HUMAN_LABEL, "won": g % 3 == 0, "draw": False, "cards": dict.fromkeys(games[g][g % 2].cards, 0)} for g in range(600)]
        kinds = _rules(rows)
        self.assertEqual((sum(n for _, n in kinds.values()), sum(w for w, _ in kinds.values())), (600, 200))
        self.assertGreater(len(kinds), 20)
        self.assertEqual(_rules([{"deck": "Hog 2.6 Cycle"}]), {})

    def test_the_stage_passes_on_its_exam_decks(self):
        """Every place of the trainer that picks, plays or counts the stage's exams asks for the exam's decks, not training's."""
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        part = lambda name: src[src.index(f"    def {name}("):].split("\n    def ", 1)[0]           # noqa: E731
        self.assertIn("exam_decks_now()", part("balanced_now"))
        self.assertIn("watch_run(run, exam_pipes, exam_stop, exam_decks_now,", src)
        self.assertIn("stage_exams(int(m.group(1)), opp, on)", part("check_stage"))
        self.assertIn('res.get("decks", on) not in (on, now_spec(on))', part("check_stage"))
        self.assertNotIn("decks_now()", part("balanced_now").replace("exam_decks_now()", ""))

    def test_the_viewer_says_weights_on_the_one_scale(self):
        """A weight's line on the graphs is what --weights said (damage 0.01 -> 0.03, not the setting's 1 -> 3), for all six."""
        import viewer
        from rl.learn import WEIGHTS
        self.assertEqual(viewer._PER_WEIGHT.keys(), {s for s, _ in WEIGHTS.values()})
        for s, per in WEIGHTS.values():
            self.assertAlmostEqual(viewer._PER_WEIGHT[s], per)
            self.assertIn("weight 0.01 \u2192 0.03", viewer.RunStats._LABELS[s](0.01 * per, 0.03 * per))

    def test_the_averaged_copy(self):
        """A snapshot's averaged copy: the last 8 the run kept (none a roll back dropped, one from before the win prediction's newest
        input read into today's shapes), and it plays the exam under the snapshot's name; a snapshot without one plays itself."""
        import threading
        import rl.averaged as av
        import rl.exam as ex
        fresh = lambda: SymNet(*ids(), "tiny")          # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            run, nets = Path(d) / "runs" / "x", {}
            run.mkdir(parents=True)
            for n in range(25, 351, 25):
                torch.manual_seed(n)
                nets[n] = fresh().state_dict()
                if n < 350:
                    torch.save({**nets[n], "v.0.weight": nets[n]["v.0.weight"][:, :-1]} if n == 100 else nets[n], run / f"snap_{n:06d}.pt")
            gaps = [(150, 230)]                     # (went back to 150 at update 230: 175-225 are dropped)
            want = [75, 100, 125, 150, 250, 275, 300, 325, 350][-8:]
            f = av.make(run, nets[350], 350, gaps, fresh, ts.save_atomic)
            self.assertEqual((f, sorted(p.name for p in f.parent.iterdir())), (run / "averaged/avg_000350.pt", ["avg_000350.pt"]))
            got = torch.load(f, weights_only=True)
            fresh().load_state_dict(got)
            nets[100]["v.0.weight"][:, -1] = 0
            for k, v in got.items():
                mean = torch.stack([nets[n][k].double() for n in want]).mean(0)
                self.assertTrue(torch.allclose(v.double(), mean, atol=1e-6), k)
            # (--hold-to recent: the pull's network becomes the newest averaged copy, none from after the update asked about or dropped)
            pull = net_for({"net": nets[25]}).requires_grad_(False)
            self.assertIsNone(av.into_newest(pull, run, gaps, 349))
            self.assertIsNone(av.into_newest(pull, run, [(325, 360)], 400))
            self.assertTrue(all(torch.equal(v, nets[25][k]) for k, v in pull.state_dict().items()))
            self.assertEqual(av.into_newest(pull, run, gaps, 350), f)
            self.assertTrue(all(torch.equal(v, got[k]) for k, v in pull.state_dict().items()))
            # after a roll back it goes on from the snapshot returned to, and never reaches far back for old ones
            for n in (325, 500, 550, 575, 600, 775, 800):
                (Path(d) / f"snap_{n:06d}.pt").touch()
            self.assertEqual([av.number(p) for p in av.members(d, 800, [(625, 690), (575, 790)])], [500, 550, 575, 800])
            same = av.average([nets[350]] * 8)
            self.assertTrue(all(torch.equal(same[k], nets[350][k]) for k in same))
            with self.assertRaises(ValueError):
                av.average([nets[350], {**nets[350], "v.0.weight": nets[350]["v.0.weight"][:, :-1]}])
            # the exam: 350 plays as its average, 325 (without one) as itself, both under their own names
            torch.save(nets[350], run / "snap_000350.pt")
            stop, asked = threading.Event(), []

            def exam(player, opponent, *a, **k):
                asked.append((player, k["partial"].name))
                if len(asked) == 2:
                    stop.set()
                return {"player": player, "opponent": opponent, "decks": "human:all", "score": .5}
            for how in ("split0.1", ""):
                stop.clear()
                asked.clear()
                (run / "exam.jsonl").unlink(missing_ok=True)
                with mock.patch.object(ex, "exam", exam):
                    ex.watch_run(run, [], stop, "human:all", 4, 1, opponent="heuristic", since=lambda: 320, report=lambda r: None, pick=how)
                rows = [json.loads(x) for x in (run / "exam.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([Path(x.split("@")[0]).name for x, _ in asked], ["avg_000350.pt", "snap_000325.pt"])
                self.assertEqual([(Path(r["player"]).name, r.get("averaged")) for r in rows], [("snap_000350.pt", True), ("snap_000325.pt", None)])
                self.assertEqual(ex.scored(run), {"snap_000350.pt", "snap_000325.pt"})
            stop.clear()
            with mock.patch.object(ex, "exam", lambda player, *a, **k: asked.append((player, "")) or {"player": player, "score": .5}):
                ex.yardstick(run, [], stop, "human_copy.pt", "human:held", 4, 1, 50, log=ex.HELD_LOG, pick="split0.1")
            row = json.loads((run / ex.HELD_LOG).read_text(encoding="utf-8"))
            self.assertEqual((Path(asked[-1][0].split("@")[0]).name, Path(row["player"]).name, row["averaged"]), ("avg_000350.pt", "snap_000350.pt", True))
            # a half-done exam of the plain snapshot is never gone on with as the averaged one
            self.assertNotEqual(ex.partial_key(str(av.plays_as(run / "snap_000350.pt")), "o", "d", 4, True), ex.partial_key("snap_000350.pt", "o", "d", 4, True))
            # the pass: the snapshot is kept to train on from, its averaged copy is who the next stage plays
            (run / "log.jsonl").write_text(json.dumps({"note": "stage 2 passed (snap_000350.pt: 66.0% against x); the last stage", "passed": "2", "at_update": 351}) + "\n", encoding="utf-8")
            self.assertEqual([p.name for p in ts.keep_milestones(run)], ["x_stage2_passed_snap000350.pt"])
            self.assertEqual((ts.stage_winner(run, "2").name, ts.stage_opponent(run, "2").name), ("x_stage2_passed_snap000350.pt", "x_stage2_passed_snap000350_averaged.pt"))
            ts.stage_opponent(run, "2").unlink()
            self.assertEqual(ts.stage_opponent(run, "2").name, "x_stage2_passed_snap000350.pt")

    def test_the_averaged_copy_plays_its_snapshot(self):
        """--avg-match-every: the averaged copy against the snapshot itself, every two decks twice and other decks each time; the newest
        1,200 battles count, only a proof swaps it in, once, and nothing from before a swap or a roll back counts towards the next."""
        import random
        import threading
        import rl.averaged as av
        import rl.exam as ex
        with tempfile.TemporaryDirectory() as d:
            run, stop, asked = Path(d), threading.Event(), []
            (run / "averaged").mkdir()
            for n in (1100, 1200, 1225):
                (run / f"snap_{n:06d}.pt").touch()
            (run / "averaged/avg_001200.pt").touch()
            (run / "averaged/avg_001225.pt").touch()

            def games(player, opponent, decks, todo, workers, pipes, stop, progress, balanced, on_row):
                asked.append((Path(player.split("@")[0]).name, Path(opponent.split("@")[0]).name, list(todo), balanced))
                rows = [{"game": g, "deck": "a", "opp_deck": "b", "won": g % 4 != 1, "lost": g % 4 == 1, "draw": False} for g in todo]
                for r in rows:
                    on_row(r)
                return rows
            go = lambda: ex.yardstick(run, [], stop, "", "human:all", 8, 1, 100, chunk=4, log=av.MATCH_LOG, pick="split0.1", against_itself=True)  # noqa: E731
            with mock.patch.object(ex, "_run_games", games):
                self.assertEqual([go(), go(), go()], [True, True, False])       # (1100 has no averaged copy: no match)
            self.assertEqual(asked, [("avg_001200.pt", "snap_001200.pt", list(range(96, 100)), True),
                                     ("avg_001200.pt", "snap_001200.pt", list(range(100, 104)), True)])
            row = json.loads((run / av.MATCH_LOG).read_text(encoding="utf-8"))
            self.assertEqual((Path(row["player"]).name, row["score"], row["pairs"]), ("snap_001200.pt", .75, [4, 3.0, 2.5]))

            def matches(by):
                (run / av.MATCH_LOG).write_text("".join(json.dumps({"player": f"x/snap_{n:06d}.pt", "pairs": [200, 200 * s, 200 * (s * s + .1)]})
                                                        + "\n" for n, s in by.items()) + '{"player": "cut sh', encoding="utf-8")
            matches({1200: .6, 1300: .6})                                       # (two matches prove nothing, however good)
            self.assertFalse(av.judge(run)["better"])
            matches({1200: .56, 1300: .56, 1400: .56})
            j = av.judge(run)
            self.assertTrue(j["better"] and j["battles"] == 1200 and abs(j["score"] - .56) < 1e-9 and .52 < j["need"] < .54, j)
            seen = [None]
            p, _ = ts.swap_due(run, 1410, 0, seen)
            self.assertEqual((p.name, ts.swap_due(run, 1411, 0, seen)), ("avg_001225.pt", None))        # (one look at each result)
            self.assertIsNone(ts.swap_due(run, 1410, 1210, [None]))             # (only 1400 is later than 200 updates after that swap)
            self.assertEqual(av.judge(run, [], 1210)["matches"], 0)
            self.assertEqual(av.judge(run, [(1250, 1350)])["matches"], 2)       # (1300 was dropped by a roll back)
            with (run / av.MATCH_LOG).open("a", encoding="utf-8") as f:         # (a whole match of today's counts alone, good or bad)
                f.write("\n" + json.dumps({"player": "x/snap_001500.pt", "pairs": [600, 300, 210]}) + "\n")
            self.assertEqual([av.judge(run)[k] for k in ("matches", "battles", "score", "better")], [1, 1200, .5, False])
            matches({1200: .5, 1300: .52, 1400: .5})
            self.assertIsNone(ts.swap_due(run, 1410, 0, [None]))
            (run / av.MATCH_LOG).unlink()
            self.assertEqual((av.judge(run)["battles"], ts.swap_due(run, 1410, 0, [None])), (0, None))

    def test_training_waits_while_the_averaged_match_plays(self):
        """The whole match is played ahead of its snapshot's exam and training stands still only while it is; a match that fails, or an
        exam thread that died, doesn't hold training up (user 2026-12-29)."""
        import re
        import textwrap
        import threading
        import time
        import rl.exam as ex
        order, stop, on, held = [], threading.Event(), threading.Event(), []
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "averaged").mkdir()
            (run / "snap_001500.pt").touch()
            (run / "averaged/avg_001500.pt").touch()

            def play(player, opponent, decks, games, workers, **kw):
                order.append((Path(player.split("@")[0]).name, games, kw.get("limit"), on.is_set()))
                if len(order) == 1:                                             # (it breaks once: training goes on, then it plays)
                    raise RuntimeError("a broken engine")
                if len(order) == 3:
                    stop.set()
                    raise ex.ExamStopped
                time.sleep(.3)
                return {"player": player, "opponent": opponent, "decks": decks, "games": games, "score": .5, "wins": 1, "losses": 1, "draws": 0}
            src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
            body = textwrap.dedent("        def avg_match(" + src.split("        def avg_match(", 1)[1].split("\n        def ", 1)[0])
            a = type("A", (), {"avg_match_every": 300, "avg_match_games": 1200, "exam_workers": 14})
            space = {"a": a, "run": run, "exam_pipes": [], "exam_stop": stop, "swapped_at": [1169], "REACH": 200, "match_on": on,
                     "exam_pick_now": lambda: "split0.1"}
            exec(body, space)

            def loop():
                while not stop.is_set():
                    try:
                        ex.watch_run(run, [], stop, "human:all", 600, 14, opponent="human.pt", pick="split0.1", ahead=space["avg_match"])
                    except RuntimeError:
                        held.append(on.is_set())
            with mock.patch.object(ex, "exam", play), mock.patch.object(ex, "pairs_of", lambda p: [600, 300, 210]):
                th = threading.Thread(target=loop, daemon=True)
                th.start()
                t = time.time()
                while len(order) < 2 and time.time() - t < 10:
                    time.sleep(.01)
                waited = ts.wait_while(on, th, .01)
                th.join(10)
            self.assertEqual(order, [("avg_001500.pt", 1200, 1200, True)] * 2 + [("avg_001500.pt", 600, None, False)])
            self.assertEqual((held, .1 < waited < 5), ([False], True))
        self.assertEqual(ts.wait_while(on, th), 0)
        on.set()
        self.assertLess(ts.wait_while(on, th, .01), 1)                          # (its thread is gone: nobody would clear it)
        loop_top = src[src.index("        for it in range(start, start + a.iterations):"):]
        self.assertRegex(loop_top, re.compile(r"wait_while\(match_on, exam_thread\).*?t_prev \+ waited, None.*?swap_due\(", re.S))

    def test_the_last_exams_skip_dropped_snapshots(self):
        """A roll back's dropped snapshots don't count in the average a stage passes on: the trainer's own list and what the viewer gets."""
        import re
        import textwrap
        import viewer
        from rl.lineage import dropped
        back = lambda at, frm: {"note": "network rolled back", "rolled_back": f"rollback_snap_{frm:06d}.pt", "at_update": at, "from_update": frm}   # noqa: E731
        old = {"note": "network rolled back", "rolled_back": "snap_000010.pt", "at_update": 20}      # (an old note: no from_update)
        exam = lambda n, s: {"player": f"runs/x/snap_{n:06d}.pt", "opponent": "o", "decks": "human:", "by_matchup": {"a vs b": s}, "score": s}      # noqa: E731
        src = (ROOT / "examples" / "train_selfplay.py").read_text(encoding="utf-8")
        body = "    def stage_exams(" + src.split("    def stage_exams(", 1)[1].split("\n    def ", 1)[0]
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (old, back(690, 625), back(790, 575))), encoding="utf-8")
            (run / "exam.jsonl").write_text("".join(json.dumps(exam(n, n / 1000)) + "\n" for n in (10, 15, 20, 550, 575, 600, 625, 650, 700, 775, 800)), encoding="utf-8")
            space = {"json": json, "re": re, "run": run, "cur": {"since": 0}, "log_lines": ts.log_lines, "deck_scores": ts.deck_scores}
            exec(textwrap.dedent(body), space)
            self.assertEqual(sorted(space["stage_exams"](800, "o", "human:")), [10, 550, 575, 800])
            self.assertEqual(len(space["stage_exams"](800, "o", "human:", every_line=True)), 11)
            stats = viewer.RunStats(run)
            stats._read_log()
        self.assertEqual(stats.gaps, [(10, 20), (625, 690), (575, 790)])
        self.assertEqual([n for n in (575, 576, 790, 791) if dropped(n, stats.gaps)], [576, 790])
        self.assertIn("(d.gaps || []).some(([a, at]) => a < snapOf(e) && snapOf(e) <= at)",
                      (ROOT / "tools" / "viewer.html").read_text(encoding="utf-8"))

    def test_share_of_battles(self):
        """--human-share: that share of the battles is between two human decks, none held back; the rest are the stage's
        families; and an exam's fixed games never have any."""
        from rl.decks import HUMAN_LABEL, DeckStage, human_decks
        from rl.exam import draw_decks
        held = {frozenset(d.cards) for d in human_decks(CARDS, "held")}
        st = DeckStage.parse("families", CARDS)
        plain = [draw_decks(st, g, g % 2, True) for g in range(50)]
        st.human = (DeckStage.parse("human:train", CARDS), 0.75)
        rng, n = random.Random(0), 0
        for i in range(2000):
            a, b = st.sample(rng, i % 2)
            self.assertEqual(a.label == HUMAN_LABEL, b.label == HUMAN_LABEL)
            n += a.label == HUMAN_LABEL
            self.assertFalse({frozenset(a.cards), frozenset(b.cards)} & held)
        self.assertTrue(0.70 < n / 2000 < 0.80)
        st.human = (st.human[0], 1.0)                       # (--human-share 1, user 2026-12-27: no family is left)
        self.assertEqual({d.label for i in range(2000) for d in st.sample(rng, i % 2)}, {HUMAN_LABEL})
        self.assertEqual(plain, [draw_decks(st, g, g % 2, True) for g in range(50)])
        only = DeckStage.parse("human:held", CARDS)
        self.assertTrue(all(frozenset(d.cards) in held for g in range(100) for d in draw_decks(only, g, g % 2)))


class Floor(unittest.TestCase):
    """--ent with --ent-floor in run5's learning step."""

    def change(self, floor, micro=0, updates=2, **kw):
        net = tiny(2)
        segs = segments(net)
        a = settings(ent=0.0 if floor is None else 5.0, ent_floor=floor, micro=micro, **kw)
        out = learn(net, segs, a, updates=updates, adam=False, lr=0.05)[0]
        return net.state_dict(), out[5], out[6]

    def test_above_the_floor_nothing_changes(self):
        """Choices more varied than the floor: every weight exactly as without the setting, and the log says 0 pushed."""
        plain, _, off = self.change(None)
        same, ent, on = self.change(0.001)
        self.assertGreater(ent, 0.001)
        self.assertEqual((off, on), (0.0, 0.0))
        self.assertTrue(all(torch.equal(plain[k], same[k]) for k in plain))

    def test_below_the_floor_it_pushes(self):
        plain, ent0, _ = self.change(None)
        pushed, ent1, on = self.change(9.0)
        self.assertGreater(on, 0.9)                 # (all but the first minibatch ever)
        self.assertGreater(ent1, ent0)
        by_piece, _, _ = self.change(9.0, micro=5)  # (in pieces: the same push)
        self.assertLess(max(float((pushed[k].float() - by_piece[k].float()).abs().max()) for k in pushed), 1e-4)


class Layers(unittest.TestCase):
    def test_run3s_layers_are_measured_where_run5_has_them(self):
        """The units on their tiles and the game's numbers for units and cards: measured, and the network left as it was."""
        net = tiny(4)
        obs, mask = rows(24)
        before = {k: v.clone() for k, v in net.state_dict().items()}
        bufs = net.stats_unit_real.clone(), net.stats_card_real.clone()
        with torch.no_grad():
            want = net(tens(obs), torch.as_tensor(mask))[0]
        got = ts.input_use(net, tens(obs), torch.as_tensor(mask))
        for k in ("use_unit_tiles", "use_board_layers", "use_unit_stats", "use_card_stats"):
            self.assertGreater(got[k], 0, k)
        moved, top = ts.unit_attn_effect(net, tens(obs), torch.as_tensor(mask))
        self.assertGreater(moved, 0)
        self.assertLessEqual(top, 1)
        self.assertFalse(net.units_apart)
        alone = {k: v.copy() for k, v in obs.items()}               # (one unit has no other to look at: nothing changes)
        for k in ("units", "unit_ids", "unit_fx", "unit_bits", "unit_state"):
            alone[k][:, 1:] = 0
        self.assertLess(ts.unit_attn_effect(net, tens(alone), torch.as_tensor(mask))[0], 1e-5)
        for part in (net.put, net.board):
            self.assertNotIn("forward", vars(part))
        self.assertEqual([k for k in got if "use_attention" in k], [])      # (one layer only: none to leave out)
        big = SymNet(net.unit_emb.weight.shape[0] - 1, net.card_emb.weight.shape[0] - 1, "half")
        layers = big.blocks
        got = ts.input_use(big, tens(obs), torch.as_tensor(mask))
        each = [got.pop(f"use_attention_{i}") for i in range(1, 5)]          # (each of the four skipped alone)
        self.assertGreater(min(each + [got.pop("use_attention_all")]), 0)
        self.assertEqual((len(set(each)), [k for k in got if "use_attention_" in k]), (4, []))
        self.assertIs(big.blocks, layers)
        self.assertTrue(torch.equal(bufs[0], net.stats_unit_real) and torch.equal(bufs[1], net.stats_card_real))
        self.assertTrue(all(torch.equal(v, net.state_dict()[k]) for k, v in before.items()))
        with torch.no_grad():
            self.assertTrue(torch.equal(want, net(tens(obs), torch.as_tensor(mask))[0]))

    def test_measured_in_pieces_gives_the_same_numbers(self):
        """The Layers numbers with MEASURE_PIECE rows at a time are the ones of all rows at once (2026-12-27)."""
        from unittest import mock
        net = tiny(4)
        obs, mask = rows(24)
        t, m = tens(obs), torch.as_tensor(mask)
        act = torch.as_tensor([int(np.flatnonzero(r)[-1 if i % 2 else 0]) for i, r in enumerate(mask)])
        def measured(piece):
            sizes, real = [], net.forward
            def seen(o, k):
                sizes.append(len(k))
                return real(o, k)
            with mock.patch.object(ts, "MEASURE_PIECE", piece), mock.patch.object(net, "forward", seen):
                torch.manual_seed(5)
                return {**ts.input_use(net, t, m, act=act), "attn": ts.unit_attn_effect(net, t, m)}, max(sizes)
        import types
        turn = lambda k, n: ts.measure_piece(types.SimpleNamespace(measure_piece=k, measure_every=4, _measure_n=n))   # noqa: E731
        self.assertEqual([turn(-128, n) for n in (0, 4, 8, 12)], [0, 128, 0, 128])   # (below zero: turn about)
        self.assertEqual([turn(128, n) for n in (0, 4)] + [turn(0, 4)], [128, 128, 0])
        said, a = [], settings(measure_piece=-7, epochs=1)              # (through a real update, and into the log's row)
        for _ in range(2):
            learn(net, segments(net, 24), a)
            said.append((a._times["measure_piece"], ts.MEASURE_PIECE, a._input_use is not None))
        ts.MEASURE_PIECE = 0
        self.assertEqual(said, [(0, 0, True), (7, 7, True)])
        (whole, most), (pieces, piece) = measured(0), measured(7)
        self.assertEqual((most, piece), (24, 7))
        flat = lambda d: {k + str(i): x for k, v in d.items() for i, x in enumerate(v.values() if isinstance(v, dict) else v if isinstance(v, tuple) else [v])}   # noqa: E731
        a, b = flat(whole), flat(pieces)
        self.assertEqual(a.keys(), b.keys())
        for k in a:
            self.assertAlmostEqual(a[k], b[k], delta=2e-4, msg=k)


class Abilities(unittest.TestCase):
    # the unit that carries each card's button, read from the game for all 26 (2026-12-25, watch/button_units.py)
    UNITS = {'Balloon': 'BalloonHero',
             'BarbLog': 'BarbLogBarbarianHero',
             'Berserker': 'BerserkerHero',
             'Bowler': 'BowlerHero',
             'DarkPrince': 'DarkPrinceHero',
             'ElectroWizard': 'ElectroWizardHero',
             'Giant': 'GiantHero',
             'Goblins': 'GoblinHero_Flag_Building',
             'IceGolemite': 'IceGolemiteHero',
             'IceWizard': 'IceWizardHero',
             'Knight': 'KnightHero',
             'EliteArcher': 'EliteArcherHero',
             'MegaMinion': 'MegaMinionHero',
             'MiniPekka': 'MiniPekkaHero',
             'Musketeer': 'MusketeerHero',
             'Tombstone': 'TombstoneHero_Monster_Passive',
             'Valkyrie': 'ValkyrieHero',
             'Wizard': 'WizardHero',
             'ArcherQueen': 'ArcherQueen',
             'BossBandit': 'BossBandit',
             'Goblinstein': 'goblinstein_doctor',
             'GoldenKnight': 'GoldenKnight',
             'LittlePrince': 'LittlePrince',
             'MightyMiner': 'MightyMiner',
             'Monk': 'Monk',
             'SkeletonKing': 'SkeletonKing'}

    def test_each_press_counts_for_its_card(self):
        from rl import decks as D
        champs = D.to_internal(CARDS, list(D.CHAMPIONS))
        heroes = D.to_internal(CARDS, sorted({c for f in D.LIST_FORMS.values() for c in f.get("hero", ())}))
        self.assertEqual(set(self.UNITS), set(champs) | set(heroes))      # (a new one in the decks: read its unit first)
        for c, unit in self.UNITS.items():
            key = c if c in champs else "hero:" + c
            other = "Monk" if c != "Monk" else "ArcherQueen"
            got = ts.ability_counts([c, other, "Zap"], {c} if c in heroes else (), [unit, unit])
            self.assertEqual(got, {key: 2, other: 0}, c)
        self.assertEqual(ts.ability_counts(["Knight", "Zap"], (), []), {})              # (not in a hero slot: no ability)
        self.assertEqual(ts.ability_counts(["Monk", "Knight"], {"Knight"}, ["Strange"]), {"Monk": 0, "hero:Knight": 0, "?": 1})


class SidePredictions(unittest.TestCase):
    """--aux-damage / --aux-dealt and --aux-next / --aux-where / --aux-when on the symmetrical network (2026-12-27): guesses
    kept beside it (rl.learn.SideGuess)."""
    ALL = ("dmg", "dealt", "next", "where", "when")

    @staticmethod
    def batch(n=48, lost=None, seed=0):
        """segments() with the health lost after each decision; lost: a function of the decisions' numbers."""
        segs = segments(tiny(0), n, seed)
        rng = np.random.default_rng(seed)
        for s in segs:
            k = len(s["act"])
            x = lost(s["obs"]["scalars"].astype(np.float32)) if lost else rng.random(k)
            s["dmg"], s["dealt"] = x.astype(np.float32), rng.random(k).astype(np.float32)
            s["dmg"][::5] = s["dealt"][1::7] = np.nan           # (their 30 s ran past the batch's end)
            for key, n_, kind in (("nxt", 40, np.int16), ("nwhere", ts.WHERE_N, np.int8), ("nwhen", ts.WHEN_N, np.int8)):
                s[key] = rng.integers(-1, n_, k).astype(kind)   # (the opponent's next play: -1 none)
        return segs

    @staticmethod
    def side(net, names=("dmg", "dealt"), seed=None):
        from rl.learn import SideGuess
        size = {"dmg": 1, "dealt": 1, "next": len(net.card_emb.weight), "where": ts.WHERE_N, "when": ts.WHEN_N}
        g = SideGuess(net.d, {k: size[k] for k in names})
        if seed is not None:                    # (as after some learning: they pull on the network from the first step)
            torch.manual_seed(seed)
            for p in g.parameters():
                if p.dim() > 1:
                    torch.nn.init.normal_(p, std=0.3)
        return g

    def on(self, side, **kw):
        return settings(**{**dict(aux_damage=1.0, aux_dealt=1.0, aux_next=1.0, aux_where=1.0, aux_when=1.0, _side=side), **kw})

    def test_off_changes_nothing_and_a_fresh_guess_pulls_on_nothing(self):
        segs, start = self.batch(), tiny(0)
        nets = [copy.deepcopy(start) for _ in range(3)]
        learn(nets[0], segs, settings(minibatch=48, epochs=1), lr=0.1, adam=False)
        learn(nets[1], segs, self.on(None, minibatch=48, epochs=1), lr=0.1, adam=False)
        g = self.side(start, self.ALL)
        learn(nets[2], segs, self.on(g, minibatch=48, epochs=1), lr=0.1, adam=False)       # (one step: the guesses are still 0)
        for k, v in nets[0].state_dict().items():
            self.assertTrue(torch.equal(v, nets[1].state_dict()[k]), k)
            self.assertLess(float((v - nets[2].state_dict()[k]).abs().max()), 1e-6, k)
        self.assertTrue(all(bool(p.any()) for p in g.parameters()))                         # (they learned)
        self.assertIsNone(nets[2].keep_z)
        copy.deepcopy(nets[2])

    def test_the_step_is_the_loss_worked_out_by_hand(self):
        """The network's step with the guesses less its step without them = the gradient of the mean squared miss (the
        opponent's next play: the mean cross-entropy) over the decisions that have a target; in pieces as in one."""
        segs, start = self.batch(), tiny(0)
        kw = dict(minibatch=48, epochs=1)
        for piece in (0, 10):
            for names in (("dmg",), ("dealt",), ("next",), ("where",), ("when",), self.ALL):
                g = self.side(start, names, 3)
                want, by_hand = copy.deepcopy(start), 0.0
                obs = tens({k: np.concatenate([s["obs"][k] for s in segs]) for k in segs[0]["obs"]})
                mask = torch.as_tensor(np.unpackbits(np.concatenate([s["mask"] for s in segs]), axis=1)[:, :N_ACTIONS].astype(bool))
                want.keep_z = z = []
                want(obs, mask)
                want.keep_z = None
                for k, w in (("dmg", 0.7), ("dealt", 0.4)):
                    if k in names:
                        t = torch.as_tensor(np.concatenate([s[k] for s in segs]))
                        ok = ~torch.isnan(t)
                        by_hand = by_hand + w * (g.heads[k](z[0]).squeeze(-1)[ok] - t[ok]).pow(2).mean()
                for k, key, w in (("next", "nxt", 0.3), ("where", "nwhere", 0.2), ("when", "nwhen", 0.1)):
                    if k in names:
                        t = torch.as_tensor(np.concatenate([s[key] for s in segs]).astype(np.int64))
                        x = g.heads[k](z[0])
                        if k == "where":
                            x = torch.cat([x + g.lane(z[1]), x - g.lane(z[1])], 1)
                        by_hand = by_hand - w * torch.log_softmax(x, 1)[t >= 0, t[t >= 0]].mean()
                by_hand.backward()
                got = []
                clip = torch.nn.utils.clip_grad_norm_
                try:                                            # (unclipped: clipped steps don't add up)
                    torch.nn.utils.clip_grad_norm_ = lambda ps, m: clip(ps, 1e9)
                    for side in (None, copy.deepcopy(g)):
                        net = copy.deepcopy(start)
                        learn(net, segs, self.on(side, aux_damage=0.7, aux_dealt=0.4, aux_next=0.3, aux_where=0.2, aux_when=0.1,
                                                 micro=piece, **kw), lr=1.0, adam=False)
                        got.append(net)
                finally:
                    torch.nn.utils.clip_grad_norm_ = clip
                moved = 0.0
                for (k, a), b, w in zip(got[0].named_parameters(), got[1].parameters(), want.parameters()):
                    grad = torch.zeros_like(a) if w.grad is None else w.grad
                    self.assertLess(float((a - b - grad).detach().abs().max()), 1e-4 + 1e-3 * float(grad.abs().max()), (k, names, piece))
                    moved = max(moved, float(grad.abs().max()))
                self.assertGreater(moved, 1e-3)

    def test_it_learns_and_says_so(self):
        """What can be read off the inputs is learned (with half precision too), and the log's numbers show it."""
        lost = lambda x: 0.5 * x[:, 11]                                         # noqa: E731
        whole = None
        for half, updates in ((0, 60), (2, 4)):                 # (half precision is slow on the processor: its first updates)
            net = tiny(0)
            segs, side = self.batch(48, lost), self.side(net, ("dmg",))
            segs = [{**s, "obs": {**s["obs"], "scalars": s["obs"]["scalars"].copy()}} for s in segs]
            rng = np.random.default_rng(4)
            for s in segs:                      # (its own towers' share: spread out)
                s["obs"]["scalars"][:, 11] = rng.random(len(s["act"]))
                s["dmg"] = np.where(np.isnan(s["dmg"]), np.nan, lost(s["obs"]["scalars"])).astype(np.float32)
            a = self.on(side, aux_dealt=0.0, half=half, half_audit=0, minibatch=24, epochs=1, measure_every=1000)
            seen = []
            np.random.seed(0)
            torch.manual_seed(0)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3)
            for _ in range(updates):
                ts.sym_update(net, opt, segs, a, N_ACTIONS)
                seen.append(a._times["aux_dmg_r2"])
                if len(seen) == 1:              # (measured on the first update only here)
                    self.assertIn("damage", a._times["grad_parts"])
                    self.assertAlmostEqual(sum(v[1] for v in a._times["grad_parts"].values()), 1.0, delta=0.01)
            if half:
                for x, y in zip(seen, whole):
                    self.assertAlmostEqual(x, y, delta=0.01)
            else:
                whole = seen
                self.assertGreater(seen[-1], 0.5, seen[::8])
                self.assertLess(seen[0], 0.1)
            self.assertAlmostEqual(a._times["aux_dmg_n"], np.mean([(~np.isnan(s["dmg"])).mean() for s in segs]), places=3)
            self.assertNotIn("aux_dealt_r2", a._times)
            json.dumps(a._times)

    def test_the_opponents_next_play_is_learned(self):
        """Its card, where (the lane too: the summary alone is the same for a flipped battle) and when, learned from what
        shows in the inputs; the log says how often each is right, beside always guessing the commonest answer."""
        from rl.mirror import UNIT_X
        net = tiny(0)
        segs, side = self.batch(48), self.side(net, ("next", "where", "when"))
        segs = [{**s, "obs": {k: v.copy() for k, v in s["obs"].items()}} for s in segs]
        rng = np.random.default_rng(4)
        for s in segs:
            k = len(s["act"])
            many, left = rng.integers(0, 3, k), rng.integers(0, 2, k)
            s["obs"]["scalars"][:, 11] = many / 2                       # (which card, how deep and when: off one number)
            s["obs"]["units"][:, :, UNIT_X] = np.where(s["obs"]["unit_ids"] > 0, np.where(left, 0.2, 0.8)[:, None], 0)
            s["nxt"], s["nwhere"], s["nwhen"] = many * 5, 3 * (1 - left) + many, many + 1
            s["nxt"][::5] = -1
        a = self.on(side, half=0, minibatch=24, epochs=1, measure_every=1000)
        np.random.seed(0)
        torch.manual_seed(0)
        opt, seen = torch.optim.Adam(net.parameters(), lr=1e-3), []
        for _ in range(60):
            ts.sym_update(net, opt, segs, a, N_ACTIONS)
            seen.append([a._times[f"aux_{k}_acc"] for k in ("next", "where", "when")])
            if len(seen) == 1:
                self.assertLessEqual({"next_play", "next_where", "next_when"}, set(a._times["grad_parts"]))
        for k, x in zip(("next", "where", "when"), seen[-1]):
            self.assertGreater(x, 0.85, (k, seen[::10]))
        t = np.concatenate([s["nxt"] for s in segs])
        self.assertAlmostEqual(a._times["aux_next_n"], (t >= 0).mean(), places=3)
        self.assertAlmostEqual(a._times["aux_next_base"], np.bincount(t[t >= 0]).max() / (t >= 0).sum(), places=3)
        self.assertAlmostEqual(a._times["aux_next_play"], (t[t >= 0] > 0).mean(), places=3)
        json.dumps(a._times)

    def test_a_flipped_battle_gets_the_flipped_guess(self):
        """Flipped left-right: the same card and time, and the other lane at the same depth."""
        from rl.mirror import mirror_obs
        net, segs = tiny(0), self.batch()
        g = self.side(net, self.ALL, 5)
        obs = tens({k: np.concatenate([s["obs"][k] for s in segs]) for k in segs[0]["obs"]})
        got = []
        for o in (obs, {**obs, **mirror_obs(obs)}):
            net.keep_z = z = []
            with torch.no_grad():
                net(o, None)
                got.append({k: g.guess(k, *z) for k in self.ALL})
            net.keep_z = None
        lanes = got[1]["where"][:, [3, 4, 5, 0, 1, 2]]
        for k in self.ALL:
            self.assertLess(float((got[0][k] - (lanes if k == "where" else got[1][k])).abs().max()), 1e-3, k)
        self.assertGreater(float((got[0]["where"] - got[1]["where"]).abs().max()), 0.05)      # (it does tell the lanes apart)

    def test_a_batch_saved_when_asked(self):
        """<run>/save_batch.txt: whole pieces up to that many decisions, the network and the guesses before learning; once."""
        net, segs = tiny(0), self.batch()
        g = self.side(net, self.ALL, 1)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(ts.save_batch(tmp, segs, 7, net, g))
            (Path(tmp) / "save_batch.txt").write_text("20", encoding="utf-8")       # (pieces of 16: two of them)
            f = ts.save_batch(tmp, segs, 7, net, g)
            self.assertIsNone(ts.save_batch(tmp, segs, 8, net, g))
            got = torch.load(f, weights_only=False)
        self.assertEqual((got["it"], len(got["segs"])), (7, 2))
        self.assertTrue(alike(net, net_for(got)))
        for a, b in zip(got["segs"], segs):
            self.assertEqual(set(a), set(b))
            self.assertTrue(all(np.array_equal(a["obs"][k], b["obs"][k]) for k in b["obs"]))
        learn(net_for(got), got["segs"], self.on(self.side(net, self.ALL).resume(got["side"])))      # (what it is for)

    def test_no_targets_and_only_the_win_estimate(self):
        segs, net = self.batch(), tiny(0)
        for s in segs:
            s["dmg"][:] = np.nan
            s["nxt"][:] = s["nwhere"][:] = -1
        g = self.side(net, self.ALL, seed=1)
        a = self.on(g)
        learn(net, segs, a)
        self.assertTrue(all(torch.isfinite(p).all() for p in [*net.parameters(), *g.parameters()]))
        self.assertFalse({"aux_dmg_r2", "aux_next_acc", "aux_where_acc"} & set(a._times))
        before = copy.deepcopy(g.state_dict())
        learn(net, segs, self.on(g, _value_first=True))         # (--value-first: they wait too)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in g.state_dict().items()))
        for key in ("dmg", "dealt", "nxt", "nwhere", "nwhen"):          # (targets that never came are an error, not silence)
            with self.assertRaises(KeyError):
                learn(net, [{k: v for k, v in s.items() if k != key} for s in segs], a)

    def test_targets_of_both_sides_with_forced_moments(self):
        """What the workers write down (--both-sides, --skip-forced): each side's decisions get the health its own and the
        other's towers lose in the 30 s after them, and the other side's next play - its card and its area in their
        own view (within 10 s) and how soon - whatever moments without a choice lie between."""
        from rl.engine import ARENA_H, ARENA_W
        share = lambda side, sec: max(0.0, 1 - (0.004 if side else 0.01) * sec)          # noqa: E731
        end, now = 100, [0]
        b = types.SimpleNamespace(tower_fraction=lambda t: share(t, now[0]), towers=[1], crashed=False, played=[[], []], sent=[[], []],
                                  tick=0, abilities=[[], []])
        deck = types.SimpleNamespace(label="x", source="x")
        env = types.SimpleNamespace(battle=b, decks=[deck, deck], enc=types.SimpleNamespace(
            vocab=types.SimpleNamespace(card_id={"Knight": 7, "Hog": 9}), view_x=lambda t, x: ARENA_W - x if t else x,
            view_y=lambda t, y: ARENA_H - y if t else y))
        # (side 0's Knight behind its own left princess tower, side 1's Hog at the bridge on side 0's right: both at second 50)
        plays, at = [("Knight", 3000, 5000), ("Hog", 15000, 17000)], 50
        area = [3 * 1 + 1, 3 * 1 + 0]                   # (as the OTHER side sees it: 0 sees the Hog, 1 the Knight, turned round)
        seen = lambda sec: [{"scalars": np.array([0.0] * 11 + [share(t, sec), share(1 - t, sec)], np.float32)} for t in (0, 1)]      # noqa: E731
        s, had = {"env": env}, ts._W.get("keep")
        ts._W["keep"] = ("scalars",)
        try:
            recs, asked = [ts._new_record(), ts._new_record()], [[], []]
            for sec in range(end):
                s["obs"], s["info"], b.tick = seen(sec), [{"t_ms": sec * 1000}] * 2, sec * 20
                now[0] = sec + 1
                n_had = [len(p) for p in b.played]
                if sec == at:
                    for t, (card, x, y) in enumerate(plays):
                        b.played[t].append((b.tick, card, 3))
                        b.sent[t].append((b.tick, card, x, y, False))
                for t in (0, 1):
                    free = (sec + t) % 3 != 0           # (the others: one possible move, not written down)
                    if free:
                        asked[t].append(sec)
                    ts._record(s, recs[t], t, (0, 0.0, 0.0) if free else None, [np.ones(8, bool)] * 2, [0.0, 0.0], sec == end - 1,
                               [{"t_ms": (sec + 1) * 1000}] * 2, (b.tick, n_had, [0, 0]))
        finally:
            ts._W.pop("keep") if had is None else ts._W.__setitem__("keep", had)
        for t in (0, 1):
            tr = recs[t]["traj"]
            self.assertEqual(len(tr["dmg"]), len(asked[t]))
            for sec, mine, other in zip(asked[t], tr["dmg"], tr["dealt"]):
                to = min(sec + 30, end)
                self.assertAlmostEqual(mine, share(t, sec) - share(t, to), places=5)
                self.assertAlmostEqual(other, share(1 - t, sec) - share(1 - t, to), places=5)
            for sec, *got in zip(asked[t], tr["nxt"], tr["nwhere"], tr["nwhen"]):
                to = at - sec if sec <= at else 99
                want = [(9, 7)[t] if to <= 10 else 0 if sec < end - 10 else -1, area[t] if to < 10 else -1,
                        sum(to >= x for x in (1, 2, 5, 10)) if to < 99 or sec < end - 10 else -1]
                self.assertEqual(got, want, (t, sec))
            self.assertFalse(any(recs[t][k] for k in ("dmg_wait", "dealt_wait", "nxt_wait", "ww_wait")))

    def test_kept_beside_the_network(self):
        """The trainer's file carries the guesses and still opens as the same network; one added later leaves the other as it was."""
        from rl.learn import SideGuess
        net = tiny(0)
        g = self.side(net, seed=2)
        learn(net, self.batch(), self.on(g))
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"net": net.state_dict(), "iteration": 3, "side": g.saved()}, Path(tmp) / "t.pt")
            st = torch.load(Path(tmp) / "t.pt", weights_only=False)
        self.assertTrue(alike(net, net_for(st)) and list(net.state_dict()) == list(tiny(0).state_dict()))
        again = SideGuess(net.d, ("dmg", "dealt")).resume(st["side"])
        self.assertTrue(all(torch.equal(v, again.state_dict()[k]) for k, v in g.state_dict().items()))
        self.assertEqual(len(again.opt.state), 4)
        one = SideGuess(net.d, ("dealt",)).resume(st["side"])
        more = self.side(net, self.ALL).resume(st["side"])                  # (2026-12-27: three added beside the damage ones)
        for new in (one, more):                 # (each goes on with its own weights and its own optimizer's history)
            self.assertTrue(torch.equal(new.heads["dealt"].weight, g.heads["dealt"].weight))
            for x in ("weight", "bias"):
                was, now = (o.opt.state[getattr(o.heads["dealt"], x)] for o in (g, new))
                self.assertTrue(all(torch.equal(v, now[k]) for k, v in was.items()))
        self.assertEqual((len(one.opt.state), len(more.opt.state)), (2, 4))
        self.assertFalse(bool(more.heads["next"].weight.any() or more.lane.weight.any()))
        learn(net, self.batch(), self.on(more))                             # (and learns on)
        self.assertEqual(len(more.opt.state), 11)
        self.assertFalse(bool(SideGuess(net.d, ("dmg",)).resume(None).heads["dmg"].weight.any()))

    def test_other_answers_start_anew(self):
        """A guess whose answers changed (the next card 5 s ahead instead of 10) starts at 0 with no history; the others go on where
        they were (2026-12-27: it kept its old layer at 641, wrong at once). A file from before this was kept: 10 s."""
        from rl.learn import SideGuess
        net = tiny(0)
        g = self.side(net, self.ALL)
        learn(net, self.batch(), self.on(g))
        sizes = {k: h.out_features * (2 if k == "where" else 1) for k, h in g.heads.items()}
        for kept, now, new in ((10000, 5000, True), (5000, 5000, False), (None, 5000, True), (None, 10000, False)):
            g.means = {"next": kept}
            st = g.saved()
            if kept is None:
                del st["means"]
            to = SideGuess(net.d, sizes, {"next": now}).resume(st)
            self.assertEqual(not to.heads["next"].weight.any(), new, (kept, now))
            self.assertEqual(to.heads["next"].weight in to.opt.state, not new)
            self.assertEqual(to.saved()["means"], {"next": now})
            for k, v in g.state_dict().items():
                if not k.startswith("heads.next."):
                    self.assertTrue(torch.equal(v, to.state_dict()[k]), k)
            learn(net, self.batch(), self.on(to))               # (and learns on)
        # asked for by name (--roll-back-anew): those at 0, the rest untouched
        had = {k: v.clone() for k, v in to.state_dict().items()}
        to.start_anew(["next", "where"])
        for k, v in to.state_dict().items():
            zero = k.startswith(("heads.next.", "heads.where.", "lane."))
            self.assertTrue(not v.any() if zero else torch.equal(v, had[k]), k)
        self.assertEqual(len(to.opt.state), 6)
        learn(net, self.batch(), self.on(to))
        self.assertTrue(bool(to.heads["next"].weight.any()))


class Start(unittest.TestCase):
    def test_refused_settings(self):
        """A setting the symmetrical network's learning step doesn't do is refused, not ignored: each loss the old step has
        a setting for is on sym_refuses' list."""
        a = ts.make_parser().parse_args([])
        self.assertEqual(ts.sym_refuses(a), [])
        for name in ("card_floor", "ability_floor", "calm_tile_coef", "save_floor", "big_floor_coef", "xbow_floor", "spell_aim_coef",
                     "mirror", "sym", "canon", "agree", "teach",
                     "graph_learn", "core", "new_layer_boost"):
            b = copy.copy(a)
            self.assertTrue(hasattr(b, name), name)
            setattr(b, name, 7)
            self.assertEqual(ts.sym_refuses(b), ["--" + name.replace("_", "-")])

    def test_constant_entropy_bonus_is_refused(self):
        a = ts.make_parser().parse_args(["--ent", "0.01", "--ent-floor", "0.55"])
        self.assertEqual(ts.sym_refuses(a), [])
        self.assertEqual(ts.sym_refuses(ts.make_parser().parse_args(["--ent", "0.01", "--ent-floor", "none"])), ["--ent-floor none"])

    def test_deck_changes_are_run3s(self):
        from rl.decks import DECK_CHANGES, changes_in
        self.assertEqual(changes_in("run3"), DECK_CHANGES)
        self.assertEqual(changes_in("run5"), [])


class GpuSpy(unittest.TestCase):
    def test_every_way_to_the_graphics_card_is_noted(self):
        """The restart's checks run only the tests on the card that asked for it (tools/gpu_spy.py): each way of asking, using it or
        starting a process that could is noted for its own test, a plain test has nothing, and in doubt all of them run on it."""
        import subprocess
        import gpu_spy
        code = """
import os, sys, unittest
sys.path.insert(0, sys.argv.pop(1))
import gpu_spy
gpu_spy.install(sys.argv.pop(1))
import torch
class T(unittest.TestCase):
    def test_plain(self): torch.nn.Linear(2, 2)(torch.ones(1, 2)).sum().backward()
    def test_asks(self): torch.cuda.is_available()
    def test_optimizer(self):
        p = torch.nn.Parameter(torch.ones(2)); o = torch.optim.Adam([p]); p.sum().backward(); o.step()
    def test_counts(self): torch.cuda.device_count()
    def test_skips(self):
        if not torch.cuda.is_available(): self.skipTest("no card")
    def test_moves(self): self.assertRaises(Exception, lambda: torch.ones(1).cuda())
    def test_to(self): self.assertRaises(Exception, lambda: torch.ones(1).to("cuda"))
    def test_made_there(self): self.assertRaises(Exception, lambda: torch.ones(1, device="cuda"))
    def test_net(self): self.assertRaises(Exception, lambda: torch.nn.Linear(2, 2).to("cuda"))
    def test_process(self):
        import subprocess
        subprocess.run([sys.executable, "-I", "-c", "pass"])
    def test_worker(self):
        import multiprocessing as mp
        p = mp.get_context("spawn").Process(target=os.getpid)
        p.start(); p.join()
if __name__ == "__main__":
    unittest.main()
"""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "t.py").write_text(code, encoding="utf-8")
            r = subprocess.run([sys.executable, "-I", str(Path(d) / "t.py"), str(ROOT / "tools"), str(Path(d) / "notes")],
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, capture_output=True, text=True)
            self.assertIn("Ran 11 tests", r.stderr, r.stderr[-2000:])
            self.assertIn("OK", r.stderr, r.stderr[-2000:])
            notes = gpu_spy.read(Path(d) / "notes")
        names = [k for k in notes if k != "import"]
        self.assertEqual((len(names), notes["import"]), (11, []))
        self.assertEqual(sorted(k for k in names if not notes[k]), ["T.test_optimizer", "T.test_plain"])
        self.assertEqual(set(gpu_spy.needs_gpu(notes, names)), set(names) - {"T.test_optimizer", "T.test_plain"})
        self.assertEqual(gpu_spy.needs_gpu(notes, ["T.test_plain", "T.test_new"]), ["T.test_new"])     # (without a note: on the card)
        self.assertEqual(gpu_spy.needs_gpu({}, names), names)
        self.assertEqual(gpu_spy.needs_gpu({**notes, "import": ["asked"]}, names), names)


if __name__ == "__main__":
    unittest.main()
