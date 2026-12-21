"""tools/search_lessons.py (the search-lessons pilot): its small pieces, no battles, no graphics card."""
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import search_lessons as sl  # noqa: E402


def row(game, audit):
    return {"game": game, "won": True, "draw": False, "audit": audit}


class Bank(unittest.TestCase):
    def test_only_twice_beaten_moves_teach(self):
        rows = [row(4, [
            {"i": 0, "net": 20, "c": [3, 0.1, 1.0]},                        # not flagged: steady
            {"i": 1, "net": 20, "t": [30, 0.2, 3.0, 0.15, 2.5], "ts": 0.95},  # flagged and confirmed: a lesson
            {"i": 2, "net": 20, "t": [30, 0.2, 3.0, -0.1, -1.0]},           # flagged, not confirmed: neither
            {"i": 3, "net": 20, "t": [30, 0.2, 3.0, 0.15, None]},           # second look had no standard error
            {"net": 20, "c": [3, 0.2, 3.0, 0.2, 3.0]},                      # no kept inputs: skipped
            {"i": 4, "net": 20, "c": [3, 0.2, 5.0, 0.2, 2.6], "t": [31, 0.1, 0.5]},
        ])]
        lessons, steady = sl.bank(rows, 2.0)
        self.assertEqual([(x["i"], x["kind"], x["best"]) for x in lessons], [(1, "t", 30), (4, "c", 3)])
        self.assertEqual(lessons[0]["sure"], 0.95)
        self.assertEqual(lessons[1]["z"], 2.6)                              # (the weaker of the two looks)
        self.assertEqual(steady, [(4, 0)])

    def test_which_way_a_lesson_pushes(self):
        from rl.search import MOVE_GROUPS
        at = {name: lo for name, lo, _ in MOVE_GROUPS}
        c = lambda net, best: {"kind": "c", "net": at[net], "best": at[best]}
        self.assertEqual(sl.direction(c("wait", "card0")), "play")
        self.assertEqual(sl.direction(c("save", "card3")), "play")
        self.assertEqual(sl.direction(c("wait", "ability")), "play")
        self.assertEqual(sl.direction(c("card1", "wait")), "hold")
        self.assertEqual(sl.direction(c("ability", "save")), "hold")
        self.assertEqual(sl.direction(c("card0", "card2")), "other")
        self.assertEqual(sl.direction(c("wait", "save")), "other")
        self.assertEqual(sl.direction({"kind": "t", "net": at["card0"], "best": at["card0"] + 5}), "tile")

    def test_balance_leaves_as_many_play_as_hold_lessons(self):
        from rl.search import MOVE_GROUPS
        at = {name: lo for name, lo, _ in MOVE_GROUPS}
        mk = lambda n, net, best, kind="c": [{"kind": kind, "net": at[net], "best": at[best], "i": k, "tag": net + best} for k in range(n)]
        many = mk(28, "wait", "card0") + mk(2, "card1", "wait") + mk(3, "card0", "card0", "t") + mk(4, "card0", "card2")
        got = sl.balance(many)
        count = lambda xs: {d: sum(sl.direction(x) == d for x in xs) for d in ("play", "hold", "other", "tile")}
        self.assertEqual(count(many), {"play": 28, "hold": 2, "other": 4, "tile": 3})
        self.assertEqual(count(got), {"play": 2, "hold": 2, "other": 4, "tile": 3})
        self.assertEqual(got, [x for x in many if x in got])                # (the order kept)
        self.assertEqual(got, sl.balance(many))                             # (the same part every time)
        back = mk(2, "wait", "card0") + mk(9, "card1", "wait")              # (the other side the bigger one)
        self.assertEqual(count(sl.balance(back)), {"play": 2, "hold": 2, "other": 0, "tile": 0})
        even = mk(3, "wait", "card0") + mk(3, "card1", "wait")
        self.assertEqual(sl.balance(even), even)
        self.assertEqual(sl.balance(mk(5, "wait", "card0")), [])            # (nothing to pair them with)

    def test_a_higher_bar_teaches_less(self):
        rows = [row(1, [{"i": 0, "net": 20, "t": [30, 0.2, 3.0, 0.15, 2.5]}])]
        self.assertEqual(len(sl.bank(rows, 3.0)[0]), 0)

    def test_held_back_games_are_a_stable_tenth(self):
        held = [g for g in range(2000) if sl.held_back(g)]
        self.assertTrue(150 < len(held) < 250, len(held))
        self.assertEqual(held, [g for g in range(2000) if sl.held_back(g)])

    def test_a_smaller_share_of_the_games_sits_inside_a_bigger_one(self):
        quarter = {g for g in range(4000) if sl.in_share(g, 0.25)}
        half = {g for g in range(4000) if sl.in_share(g, 0.5)}
        self.assertTrue(quarter < half)
        self.assertTrue(850 < len(quarter) < 1150 and 1850 < len(half) < 2150, (len(quarter), len(half)))
        self.assertTrue(all(sl.in_share(g, 1.0) for g in range(50)))
        # which games are held back has nothing to do with it: a share holds its tenth of them too
        held = sum(sl.held_back(g) for g in quarter) / len(quarter)
        self.assertTrue(0.06 < held < 0.14, held)

    def test_comparison_rows_are_one_run_only(self):
        """The report compares shares trained with the newest full run's settings and lessons - an
        older run's rows (another learning rate, fewer games) never sit beside it."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            self.assertEqual(sl.curve_rows(out), [])
            rows = [{"share": 1.0, "key": [2.0, 5e-5, 100], "held": 0.1},
                    {"share": 0.25, "key": [2.0, 5e-5, 100], "held": 0.2},
                    {"share": 1.0, "key": [2.0, 2e-5, 300], "held": 0.5},
                    {"share": 0.5, "key": [2.0, 2e-5, 300], "held": 0.3},
                    {"share": 0.5, "key": [2.0, 2e-5, 300], "held": 0.4}]
            (out / "curve.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            self.assertEqual([(r["share"], r["held"]) for r in sl.curve_rows(out)], [(0.5, 0.4), (1.0, 0.5)])

    def test_spans(self):
        from rl.env import ABILITY, CELLS, PLAY_BASE
        self.assertEqual(sl.spans({"kind": "t", "best": PLAY_BASE + 5, "net": PLAY_BASE + 9}),
                         (PLAY_BASE + 5, PLAY_BASE + 6, PLAY_BASE + 9, PLAY_BASE + 10))
        # another kind of move: all waits against all of the second card's tiles
        self.assertEqual(sl.spans({"kind": "c", "best": 2, "net": PLAY_BASE + CELLS + 7}),
                         (0, ABILITY, PLAY_BASE + CELLS, PLAY_BASE + 2 * CELLS))


class Loss(unittest.TestCase):
    def test_pair_loss_rests_at_its_target(self):
        import torch
        q = 0.8
        at = torch.tensor([math.log(q / (1 - q))], requires_grad=True)
        loss = sl.pair_loss(at, q)
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertAlmostEqual(float(at.grad), 0.0, places=6)               # (there: no push either way)
        below = torch.tensor([-2.0], requires_grad=True)
        sl.pair_loss(below, q).backward()
        self.assertLess(float(below.grad), 0)                               # (the search's move is to gain)
        past = torch.tensor([6.0], requires_grad=True)
        sl.pair_loss(past, q).backward()
        self.assertGreater(float(past.grad), 0)                             # (past the target: pulled back)

    def test_mean_se(self):
        m, se = sl.mean_se([1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(m, 0.5)
        self.assertAlmostEqual(se, math.sqrt((4 * 0.25 / 3) / 4))


class Sure(unittest.TestCase):
    def test_false_confidence_table(self):
        rows = [row(1, [
            {"i": 0, "net": 20, "c": [3, 0.1, 1.0], "cs": 0.95},
            {"i": 1, "net": 20, "c": [3, 0.2, 3.0, 0.2, 3.0], "cs": 0.97},
            {"i": 2, "net": 20, "c": [3, 0.2, 3.0, -0.2, -3.0], "cs": 0.4},
            {"i": 3, "net": 20, "t": [30, 0.2, 3.0, 0.2, 3.0]},             # how sure: not known - left out
        ])]
        t = sl.sure_table(rows)
        self.assertEqual(t["c"]["sure"], [2, 1, 1])
        self.assertEqual(t["c"]["unsure"], [1, 1, 0])
        self.assertEqual(t["t"]["sure"], [0, 0, 0])


class Files(unittest.TestCase):
    def test_rows_survive_a_cut_line_and_repeats(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "audit.jsonl"
            p.write_text(json.dumps(row(3, [])) + "\n" + json.dumps(row(3, [])) + "\n" + '{"game": 5, "aud', encoding="utf-8")
            self.assertEqual([r["game"] for r in sl.read_rows(p)], [3])

    def test_folder_from_another_move_list_is_refused(self):
        """A folder whose searches were saved under another list of moves (the pilot's: before the
        ability's save-up, no count in its settings) is refused, not read one place off."""
        import json
        import tempfile
        from rl.env import N_ACTIONS
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "settings.json").write_text(json.dumps({"snapshot": "x.pt"}), encoding="utf-8")
            if N_ACTIONS == sl.MOVES_BEFORE_ABILITY_SAVE:
                self.assertEqual(sl.same_moves(out)["snapshot"], "x.pt")
            else:
                with self.assertRaises(SystemExit) as e:
                    sl.same_moves(out)
                self.assertIn("no longer line up", str(e.exception))
                with self.assertRaises(SystemExit):
                    sl.load_inputs(out, [(0, 0)])
            (out / "settings.json").write_text(json.dumps({"snapshot": "x.pt", "n_actions": N_ACTIONS}), encoding="utf-8")
            self.assertEqual(sl.same_moves(out)["n_actions"], N_ACTIONS)
            (out / "settings.json").write_text(json.dumps({"snapshot": "x.pt", "n_actions": N_ACTIONS + 1}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                sl.same_moves(out)

    def test_kept_inputs_come_back_as_saved(self):
        """A worker keeps what the network saw at each judged decision and writes it when the game ends;
        load_inputs returns the rows asked for, in the order asked."""
        import numpy as np
        from rl.env import N_ACTIONS
        from rl.search import TileSearch
        seen = []

        def judge(env, team, obs, mask, a, choice, search, confirm=8):
            if a == 99:
                return None                                                 # (nothing judged: nothing kept)
            choice._sureness([1], 1)
            return {"c": [3, 0.1, 1.0], "net": a}

        def game(g):
            rows = []
            for n, a in enumerate((7, 99, 8)):
                obs = {"grid": np.full((2, 3), g * 10 + n, np.float16), "units": np.arange(4, dtype=np.int64) + n}
                mask = np.zeros(N_ACTIONS, bool)
                mask[n] = True
                j = fake._judge(None, 0, obs, mask, a, stub, None, 8)
                obs["grid"][:] = -1                                         # (the env reuses its arrays: a copy was kept)
                if j is not None:
                    rows.append(j)
            seen.append(g)
            return {"game": g, "audit": rows}

        fake = types.SimpleNamespace(_judge=judge, _game=game)
        stub = types.SimpleNamespace(_sureness=lambda acts, own, top=None: 0.25)
        keep = TileSearch._sureness
        try:
            TileSearch._sureness = lambda self, acts, own, top=None: 0.75
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                (out / "obs").mkdir()
                # (a folder says which list of moves its inputs are numbered by: same_moves)
                (out / "settings.json").write_text(json.dumps({"n_actions": N_ACTIONS}), encoding="utf-8")
                sl.keep_inputs(fake, out / "obs")
                stub._sureness = lambda acts, own, top=None: TileSearch._sureness(stub, acts, own, top)
                r5, r6 = fake._game(5), fake._game(6)
                self.assertEqual([j["i"] for j in r5["audit"]], [0, 1])
                self.assertEqual(r5["audit"][0]["cs"], 0.75)
                self.assertFalse(list((out / "obs").glob("*.tmp.npz")))
                obs, mask = sl.load_inputs(out, [(6, 1), (5, 0), (6, 0)])
                self.assertEqual(obs["grid"][:, 0, 0].tolist(), [62.0, 50.0, 60.0])   # (decision 2 of game 6 is its row 1)
                self.assertEqual(obs["grid"].dtype, np.float16)
                self.assertEqual(obs["units"][0].tolist(), [2, 3, 4, 5])
                self.assertEqual(np.flatnonzero(mask[0]).tolist(), [2])
                self.assertEqual(mask.shape, (3, N_ACTIONS))
        finally:
            TileSearch._sureness = keep


class Gate(unittest.TestCase):
    def test_a_trainer_that_cannot_be_ruled_out_counts_as_running(self):
        import psutil
        me = os.getpid()
        procs = [types.SimpleNamespace(info={"pid": 111111, "name": "python.exe", "cmdline": None}),
                 types.SimpleNamespace(info={"pid": 222222, "name": "python.exe", "cmdline": ["python", "examples/train_selfplay.py"]}),
                 types.SimpleNamespace(info={"pid": 333333, "name": "python.exe", "cmdline": ["python", "tools/viewer.py"]}),
                 types.SimpleNamespace(info={"pid": 444444, "name": "chrome.exe", "cmdline": None}),
                 types.SimpleNamespace(info={"pid": me, "name": "python.exe", "cmdline": ["python", "train_selfplay.py"]})]
        keep = psutil.process_iter
        try:
            psutil.process_iter = lambda attrs=None: iter(procs)
            got = sl.trainers_running()
        finally:
            psutil.process_iter = keep
        self.assertEqual(len(got), 2, got)
        self.assertIn("111111", got[0])
        self.assertIn("222222", got[1])
        with self.assertRaises(SystemExit):
            psutil.process_iter = lambda attrs=None: iter(procs)
            try:
                sl.need_gpu_free(False)
            finally:
                psutil.process_iter = keep


class Watch(unittest.TestCase):
    """watch/pilot_watch.py: every way the pilot can end gets its own line; nothing old counts."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / "watch"))
        import pilot_watch
        self.w = pilot_watch
        self.d = tempfile.TemporaryDirectory()
        self.out = Path(self.d.name)

    def tearDown(self):
        self.d.cleanup()

    def say(self, began, now, seen=False):
        return self.w.verdict(self.out, began, now, seen, 15, 25)

    def test_endings(self):
        import time as _t
        t = _t.time()
        self.assertEqual(self.say(t, t + 60), (None, False))                       # not there yet: wait
        self.assertTrue(self.say(t, t + 16 * 60)[0].startswith("never started"))
        (self.out / "report.txt").write_text("old", encoding="utf-8")
        self.assertEqual(self.say(t + 3600, t + 3660), (None, False))             # an old report is no ending
        self.assertTrue(self.say(t - 5, t + 60)[0].startswith("done"))
        (self.out / "running.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        self.assertEqual(self.say(t - 5, t + 60), (None, True))                    # running: the old report waits
        self.assertTrue(self.say(t - 5, t + 26 * 60)[0].startswith("stalled"))
        (self.out / "running.json").write_text(json.dumps({"pid": 4194000}), encoding="utf-8")
        self.assertTrue(self.say(t - 5, t + 60)[0].startswith("died"))
        (self.out / "running.json").unlink()
        (self.out / "report.txt").unlink()
        self.assertTrue(self.say(t - 5, t + 60, seen=True)[0].startswith("died"))  # gone without a report
        (self.out / "failed.txt").write_text("12-19 collect: RuntimeError: exam worker 3: its process ended\n", encoding="utf-8")
        line = self.say(t - 5, t + 60, seen=True)[0]
        self.assertTrue(line.startswith("failed") and "exam worker 3" in line, line)


if __name__ == "__main__":
    unittest.main()
