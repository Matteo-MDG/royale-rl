"""Which tests needn't run again (tools/run_tests.py --resume; user 2026-12-28: a stopped or failed check starts again from there,
not from the beginning). Each test that passes is kept with a fingerprint of what it depends on, and is left out only while all of
that is the same:
  - itself, and everything in its file that isn't another test
  - every file of ours that was opened or loaded while it, or another test of its class, ran (seen by Python's own audit events)
  - always: rl/*.json, the game engine's programs, which code files there are
  - the whole code when it started another program or listed a folder of ours (what that did can't be seen from here)
Kept for MAX_AGE_H hours. A failed or skipped test is never kept. Unknown, unreadable or changed while it ran: it runs."""
import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(*ROOT.parts[:ROOT.parts.index(".claude")]) if ".claude" in ROOT.parts else ROOT       # (a worktree's passes count there too)
STORE = MAIN / "watch/logs/tests_passed.json"
MAX_AGE_H = 12
DIRS = ("rl", "examples", "tests", "tools")
SUFFIXES = {".py", ".json", ".js", ".html", ".cpp", ".h", ".txt"}
SKIP = re.compile(r"(__pycache__|\.durations\.json$|backend_local\.json$|\.bak|^tools/parity/|^tools/engine/|/\.venv/)")
ENGINE = ("crengine_tcp", "crengine_zyg", "crconnect_tcp", "crconnect")
STARTS = ("subprocess.Popen", "_winapi.CreateProcess", "os.system", "os.startfile", "os.posix_spawn", "os.spawn", "os.exec", "os.fork")
LISTS = ("os.listdir", "os.scandir")


# ---- in the process that runs the tests: python -I tools/passed.py NOTES tests/test_x.py -v ... (the file as it runs alone)
def watch(notes: Path):
    """One line for each test in `notes`: its result, the files it opened, whether it depends on everything."""
    import unittest
    root, code = str(ROOT).lower() + os.sep, tuple(str(ROOT / d).lower() for d in DIRS)
    box = {"files": set(), "all": ""}
    first = dict(box, files=set())          # (loading the file itself: every test's)
    state = {"now": first}

    def hook(event, args):
        now = state["now"]
        if event == "open":
            p = args[0]
            if isinstance(p, (str, bytes, os.PathLike)):
                p = os.path.abspath(os.fsdecode(p))
                if p.lower().startswith(root):
                    now["files"].add(p[len(root):].replace(os.sep, "/"))
        elif event in STARTS:
            now["all"] = "started a program"
        elif event in LISTS and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0])).lower()
            # (Python lists a folder itself to find a module in it: not something the test reads)
            if p.startswith(code) and "importlib" not in sys._getframe(1).f_code.co_filename:
                now["all"] = "listed a folder"
    sys.addaudithook(hook)
    out = open(notes, "a", encoding="utf-8")
    run = unittest.TestCase.run

    def source(f):
        m = re.match(r"(.*)__pycache__/([^/]+)\.cpython-\d+(?:\.opt-\d)?\.pyc(?:\.\d+)?$", f)
        return m[1] + m[2] + ".py" if m else f

    def told(self, result=None):
        between = state["now"]              # (its class's setUp, or the last one's tear-down: both classes get it)
        state["now"] = mine = {"files": set(), "all": ""}
        count = lambda: [len(getattr(result, k, ())) for k in ("failures", "errors", "skipped", "expectedFailures", "unexpectedSuccesses")]   # noqa: E731
        was = count()
        try:
            return run(self, result)
        finally:
            state["now"] = {"files": set(), "all": ""}
            now = count()
            got = "skipped" if now[2] > was[2] else "failed" if now != was else "ok"
            loaded = {os.path.abspath(m.__file__)[len(root):].replace(os.sep, "/") for m in list(sys.modules.values())
                      if isinstance(getattr(m, "__file__", None), str) and os.path.abspath(m.__file__).lower().startswith(root)}
            files = sorted({source(f) for f in mine["files"] | first["files"] | loaded})
            out.write(json.dumps({"test": self.id().split(".", 1)[1], "result": got if result is not None else "failed", "files": files,
                                  "all": mine["all"] or first["all"], "between": [sorted(source(f) for f in between["files"]), between["all"]]
                                  if between is not first else [[], ""]}) + "\n")
            out.flush()
    unittest.TestCase.run = told


# ---- what a test depends on
class Code:
    """The code as it is now."""

    def __init__(self, root: Path = ROOT):
        self.root, self.sums, self.parts = Path(root), {}, {}
        self.names = sorted(p.relative_to(root).as_posix() for d in DIRS for p in (self.root / d).rglob("*")
                            if p.suffix in SUFFIXES and not SKIP.search(p.relative_to(root).as_posix()) and p.is_file())
        self.marks = self._marks()
        main = MAIN if self.root == ROOT else self.root
        always = [main / "tools/parity/host" / n for n in ENGINE] + sorted((self.root / "rl").glob("*.json"))
        self.always = hashlib.sha256("\n".join(self.names + [self._sum(p) for p in always]).encode()).hexdigest()

    def _marks(self):
        return {n: ((s := (self.root / n).stat()).st_size, s.st_mtime_ns) for n in self.names}

    def same(self) -> bool:
        """Nothing was changed since this was made."""
        try:
            return self._marks() == self.marks
        except OSError:
            return False

    @staticmethod
    def _sum(p: Path) -> str:
        if not p.is_file():
            return "none"
        if p.stat().st_size > 50e6:             # (big data: by size and time)
            return f"{p.stat().st_size} {p.stat().st_mtime_ns}"
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    def sum(self, rel: str) -> str:
        if rel not in self.sums:
            self.sums[rel] = self._sum(self.root / rel)
        return self.sums[rel]

    def own(self, file: str, test: str) -> str:
        """The test itself and its file without the other tests (but for those it, or what is left, speaks of)."""
        if file not in self.parts:
            text = (self.root / file).read_text(encoding="utf-8")
            lines, tests = text.splitlines(), {}
            for c in ast.parse(text).body:
                if isinstance(c, ast.ClassDef):
                    for t in c.body:
                        if isinstance(t, ast.FunctionDef) and t.name.startswith("test"):
                            a = min([t.lineno, *(d.lineno for d in t.decorator_list)]) - 1
                            tests[f"{c.name}.{t.name}"] = "\n".join(lines[a:t.end_lineno])
                            lines[a:t.end_lineno] = [None] * (t.end_lineno - a)
            self.parts[file] = "\n".join(x for x in lines if x is not None), tests
        rest, tests = self.parts[file]
        text = rest + "\0" + tests[test]
        more = [s for n, s in sorted(tests.items()) if n != test and re.search(rf"\b{n.split('.')[1]}\b", text)]
        return hashlib.sha256("\0".join([text, *more]).encode()).hexdigest()

    def key(self, file: str, test: str, files, everything) -> str:
        files = set(files) | set(self.names) if everything else set(files) - {file}
        return hashlib.sha256("\n".join([self.always, self.own(file, test), *(f"{f} {self.sum(f)}" for f in sorted(files))]).encode()).hexdigest()


def load() -> dict:
    try:
        d = json.loads(STORE.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def keep(new: dict):
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({**load(), **new}), encoding="utf-8")
    os.replace(tmp, STORE)


def results(code: Code, file: str, notes: Path) -> dict:
    """{"file::test": what is kept of it} from what a process noted so far. A class's tests share the files any of them opened."""
    rows = [json.loads(x) for x in notes.read_text(encoding="utf-8").splitlines(True) if x.endswith("\n")] if notes.exists() else []
    cls = lambda r: r["test"].split(".")[0]                 # noqa: E731
    files, all_ = {}, {}
    for i, r in enumerate(rows):
        files.setdefault(cls(r), set()).update(r["files"])
        for c in {cls(r), cls(rows[i - 1]) if i else cls(r)}:
            files.setdefault(c, set()).update(r["between"][0])
            all_[c] = all_.get(c) or r["between"][1]
    out = {}
    for r in rows:
        if r["result"] == "skipped":
            continue
        dep, every = sorted(files[cls(r)]), r["all"] or all_.get(cls(r)) or ""
        out[f"{file}::{r['test']}"] = {"ok": r["result"] == "ok", "time": time.time(), "all": every, "files": dep,
                                       "key": code.key(file, r["test"], dep, every) if r["result"] == "ok" else ""}
    return out


def split(code: Code, ids: list) -> tuple:
    """(file, test) pairs -> (those that failed last time, the others that must run, those that passed on what is there now)."""
    was, failed, run, passed = load(), [], [], []
    for f, t in ids:
        r = was.get(f"{f}::{t}")
        try:
            if r and not r["ok"]:
                failed.append((f, t))
            elif r and time.time() - r["time"] < MAX_AGE_H * 3600 and r["key"] == code.key(f, t, r["files"], r["all"]):
                passed.append((f, t))
            else:
                run.append((f, t))
        except (KeyError, TypeError, OSError):
            run.append((f, t))
    return failed, run, passed


if __name__ == "__main__":
    # (the test file takes this program's place, as when it runs alone; what watches it is a second copy under its own name)
    import importlib.util
    _spec = importlib.util.spec_from_file_location("royale_passed", str(Path(__file__).resolve()))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _notes, _file = Path(sys.argv[1]), str(Path(sys.argv[2]).resolve())
    sys.argv = [_file, *sys.argv[3:]]
    _src = compile(Path(_file).read_bytes(), _file, "exec")
    _mod.watch(_notes)
    _here = globals()
    for _k in [k for k in _here if not k.startswith("__") and k not in ("_file", "_src", "_here")]:
        del _here[_k]
    __file__, __doc__ = _file, None
    del _here
    exec(_src)
