"""tools/run_tests.py --resume (tools/passed.py): a check that stopped or failed goes on from there, and nothing that could have
changed is left out. On a small pretend project. python -I tests/test_checks.py"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

A = '''import json, os, subprocess, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT)]
RAN = Path(os.environ["RAN"])
def ran(t): (RAN / f"{time.time_ns()}_{t}").write_text("")
import rl.one
class Plain(unittest.TestCase):
    def test_own(self): ran("own"); self.assertEqual(1, 1)
    def test_other(self): ran("other"); self.assertEqual(rl.one.X, 1)
class Page(unittest.TestCase):
    def test_page(self): ran("page"); self.assertTrue((ROOT / "tools/page.js").read_text())
class Starts(unittest.TestCase):
    def test_program(self): ran("program"); subprocess.run([sys.executable, "-I", "-c", "0"], check=True)
class Skips(unittest.TestCase):
    @unittest.skipUnless((ROOT.parent / "there").exists(), "no data")
    def test_data(self): ran("data")
if __name__ == "__main__": unittest.main()
'''
B = '''import os, sys, time, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT)]
RAN = Path(os.environ["RAN"])
def ran(t): (RAN / f"{time.time_ns()}_{t}").write_text("")
class Late(unittest.TestCase):
    def test_late(self):
        ran("late"); import rl.two; self.assertEqual(rl.two.Y, 1)
if __name__ == "__main__": unittest.main()
'''


class Resume(unittest.TestCase):
    def setUp(self):
        self.top = Path(tempfile.mkdtemp(prefix="resume_"))
        self.addCleanup(shutil.rmtree, self.top, True)
        self.p = self.top / "project"
        for d in ("rl", "examples", "tests", "tools"):
            (self.p / d).mkdir(parents=True)
        for n in ("passed.py", "run_tests.py"):
            shutil.copy(ROOT / "tools" / n, self.p / "tools")
        for n, t in {"rl/__init__.py": "", "rl/one.py": "X = 1\n", "rl/two.py": "Y = 1\n", "rl/cards.json": "{}", "tools/page.js": "page",
                     "tools/apart.py": "", "tests/test_a.py": A, "tests/test_b.py": B}.items():
            (self.p / n).write_text(t, encoding="utf-8")

    def go(self, *more, wait=True):
        """-> (whether it said OK, the tests that really ran, in order)"""
        shutil.rmtree(self.top / "ran", True)
        (self.top / "ran").mkdir()
        env = {**os.environ, "RAN": str(self.top / "ran"), "TEMP": str(self.top), "TMP": str(self.top)}
        env.pop("ROYALE_GPU_SPY", None)
        p = subprocess.Popen([sys.executable, "-I", str(self.p / "tools/run_tests.py"), "--workers", "2", *more, "tests/test_a.py", "tests/test_b.py"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        if not wait:
            return p
        self.out = p.communicate(timeout=60)[0]
        return p.returncode == 0, [f.name.split("_", 1)[1] for f in sorted((self.top / "ran").iterdir())]

    def change(self, file, old, new):
        f = self.p / file
        t = f.read_text(encoding="utf-8")
        self.assertEqual(t.count(old), 1)
        f.write_text(t.replace(old, new), encoding="utf-8")

    def runs(self, want, ok=True):
        good, got = self.go("--resume")
        self.assertEqual((good, sorted(got)), (ok, sorted(want)), self.out)
        return got

    ALL = ["own", "other", "page", "program", "late"]

    def test_only_what_a_change_touches_runs_again(self):
        self.runs(self.ALL)
        self.runs([])                                                   # (nothing changed; the skipped one is still asked)
        self.assertEqual(sorted(self.go()[1]), sorted(self.ALL))        # (without --resume: everything, as ever)
        self.change("tests/test_a.py", "assertEqual(1, 1)", "assertEqual(2, 2)")
        self.runs(["own", "program"])                                   # (one that starts a program depends on everything)
        self.change("tools/page.js", "page", "new page")
        self.runs(["page", "program"])
        self.change("rl/two.py", "Y = 1", "Y = 1 ")
        self.runs(["late", "program"])
        (self.p / "tools/apart.py").write_text("Z = 1")
        self.runs(["program"])
        self.change("rl/one.py", "X = 1", "X = 1 ")
        self.runs(["own", "other", "page", "program"])                  # (loaded with the file: every test in it)

    def test_what_every_test_depends_on(self):
        self.runs(self.ALL)
        (self.p / "rl/cards.json").write_text('{"a": 1}')
        self.runs(self.ALL)
        (self.p / "examples/new.py").write_text("")
        self.runs(self.ALL)
        self.change("tests/test_b.py", "def ran(t):", "def ran(t, u=0):")
        self.runs(["late", "program"])
        (self.top / "there").write_text("")
        self.runs(["data"])                                             # (it was skipped: a skip is not a pass)
        self.runs([])
        s = self.p / "watch/logs/tests_passed.json"
        d = json.loads(s.read_text(encoding="utf-8"))
        s.write_text(json.dumps({k: {**v, "time": v["time"] - 13 * 3600} for k, v in d.items()}))
        self.runs([*self.ALL, "data"])                                  # (too long ago)
        s.write_text("cut off {")
        self.runs([*self.ALL, "data"])

    def test_the_failed_one_runs_first_and_alone_while_it_fails(self):
        self.change("rl/two.py", "Y = 1", "Y = 2")
        self.runs(self.ALL, ok=False)
        self.runs(["late"], ok=False)
        self.change("tests/test_a.py", "assertEqual(1, 1)", "assertEqual(2, 2)")
        self.runs(["late"], ok=False)
        self.change("rl/two.py", "Y = 2", "Y = 1")
        self.assertEqual(self.runs(["late", "own", "program"])[0], "late")
        self.runs([])

    def test_a_failure_outside_the_tests_keeps_none(self):
        self.change("tests/test_b.py", "class Late(unittest.TestCase):", "class Late(unittest.TestCase):\n    @classmethod\n    def tearDownClass(cls): raise OSError('x')")
        self.runs(self.ALL, ok=False)
        self.runs(["late"], ok=False)

    def test_stopped_halfway_it_goes_on_and_a_change_while_it_ran_counts(self):
        self.change("tests/test_b.py", 'ran("late");', 'ran("late"); time.sleep(6 if (ROOT / "tools/slow").exists() else 0);')
        (self.p / "tools/slow").write_text("")
        p = self.go("--resume", wait=False)
        s, t0 = self.p / "watch/logs/tests_passed.json", time.time()
        while time.time() - t0 < 20 and not (s.exists() and len(json.loads(s.read_text(encoding="utf-8"))) >= 4):
            time.sleep(0.2)
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True) if os.name == "nt" else p.kill()
        p.wait()
        p.stdout.close()
        (self.p / "tools/slow").unlink()
        self.runs(["late"])
        self.change("tests/test_b.py", 'self.assertEqual(rl.two.Y, 1)', 'self.assertEqual(rl.two.Y, 1); (ROOT / "tools/page.js").write_text(str(time.time()))')
        self.runs(["late", "program"])                                  # (it changes the code itself: not known what passed)
        self.assertIn("late", self.go("--resume")[1])


if __name__ == "__main__":
    unittest.main()
