"""Run the test files' tests split over several processes at once: every test runs exactly as it does
alone (`python -I tests/test_rl.py Class.test_name`), only side by side.

The tests are shared out by how long each took last time (tests/.durations.json, written after every
run; a test not timed yet counts as the median), longest first to the least loaded process, so the
processes finish close together. Each process gets an equal share of the CPU's threads (torch would
otherwise give each one all of them). Every process's full output is kept in a folder printed at
the end; the failures are printed in full.

usage: python -I tools/run_tests.py [--workers 4] [--gpu] [names...]
  names: test files, classes or tests to run (as unittest takes them: Encoding, Encoding.test_slot_scorer);
  none: every test of tests/test_rl.py, tests/test_decks.py and tests/test_search_lessons.py
  --gpu: let the tests see the GPU (default: hidden, CUDA_VISIBLE_DEVICES=-1, as the usual CPU run)
  --resume: go on where the last such run stopped or failed: the tests that failed first (and no others while one of them still
  does), then those that haven't passed on what is there now; the rest are left out (tools/passed.py says what counts)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ("tests/test_rl.py", "tests/test_decks.py", "tests/test_search_lessons.py", "tests/test_run5.py", "tests/test_deck_names.py")
TIMES = ROOT / "tests" / ".durations.json"
DURATION = re.compile(r"^\s*([\d.]+)s\s+\S+\s+\((?:__main__\.)?([\w.]+)\)")


def test_ids(file: str, names: list[str]) -> list[str]:
    """The test ids (Class.test_name) of `file`, only those under `names` when given."""
    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT))
    mod = __import__(Path(file).stem)
    out = []

    def walk(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                walk(t)
            else:
                out.append(t.id().split(".", 1)[1])          # (drop the module name)
    walk(unittest.TestLoader().loadTestsFromModule(mod))
    if names:
        out = [i for i in out if any(i == n or i.startswith(n + ".") for n in names)]
    return out


def share_out(ids: list[tuple[str, str]], times: dict, n: int) -> list[list[tuple[str, str]]]:
    """(file, id) pairs over n processes, longest first to the least loaded."""
    known = [times[f"{f}::{i}"] for f, i in ids if f"{f}::{i}" in times]
    guess = statistics.median(known) if known else 1.0
    cost = lambda x: times.get(f"{x[0]}::{x[1]}", guess)     # noqa: E731
    buckets = [[0.0, []] for _ in range(n)]
    for x in sorted(ids, key=cost, reverse=True):
        b = min(buckets, key=lambda b: b[0])
        b[0] += cost(x)
        b[1].append(x)
    return [b[1] for b in buckets if b[1]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="let the tests see the GPU")
    ap.add_argument("--resume", action="store_true", help="only what hasn't passed on this code yet, what failed first")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    files = [n for n in a.names if n.endswith(".py")] or list(FILES)
    names = [n for n in a.names if not n.endswith(".py")]
    ids = [(f, i) for f in files for i in test_ids(f, names)]
    if not ids:
        raise SystemExit("no tests found")
    a.code = None
    if a.resume and a.gpu:
        raise SystemExit("--resume is for the run without the graphics card")
    if not a.resume:
        sys.exit(0 if play(ids, a) else 1)
    sys.path.insert(0, str(ROOT / "tools"))
    import passed
    a.code = passed.Code()
    failed, others, done = passed.split(a.code, ids)
    print(f"{len(done)} of {len(ids)} tests passed before on what they use, {len(failed)} failed last time, {len(others)} others to run", flush=True)
    if spy := os.environ.get("ROYALE_GPU_SPY"):          # (what tools/gpu_spy.py noted of those that are left out)
        Path(spy).mkdir(parents=True, exist_ok=True)
        was = passed.load()
        (Path(spy) / "kept.json").write_text(json.dumps({t: was[f"{f}::{t}"]["gpu"] for f, t in done if "gpu" in was[f"{f}::{t}"]}), encoding="utf-8")
    for part, what in ((failed, "those that failed last time"), (others, "the others")):
        if part:
            print(f"{what}:", flush=True)
            if not play(part, a):
                sys.exit(1)
    print(f"all {len(ids)} tests have passed: {len(done)} before, {len(failed) + len(others)} now -> OK", flush=True)


def note(a, procs, final=False):
    """--resume: keep what has passed so far, so that a run stopped halfway loses nothing."""
    import passed
    for p in procs:
        if "proc" not in p or p.get("kept") == "all" or not p["notes"].exists():
            continue
        size = p["notes"].stat().st_size
        if not final and size == p.get("kept"):
            continue
        if not a.code.same():                   # (changed while they ran: which code passed isn't known)
            if not a.__dict__.get("told"):
                a.told = True
                print("  the code was changed while the tests ran: from here on none is kept", flush=True)
            return
        new = passed.results(a.code, p["f"], p["notes"])
        if spy := os.environ.get("ROYALE_GPU_SPY"):
            f = Path(spy) / f"{p['proc'].pid}.json"
            try:
                got = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            except ValueError:
                got = {}
            for k in new:
                if (t := k.split("::")[1]) in got:
                    new[k]["gpu"] = sorted(set(got[t]) | set(got.get("import", [])))
        if final and p["proc"].returncode != 0 and all(x["ok"] for x in new.values()):
            new = {k: {**x, "ok": False, "key": ""} for k, x in new.items()}      # (it failed outside its tests: none of them counts)
        passed.keep(new)
        p["kept"] = "all" if final else size


def play(ids, a) -> bool:
    """Run (file, test) pairs. -> whether every one went well."""
    times = json.loads(TIMES.read_text(encoding="utf-8")) if TIMES.exists() else {}
    groups = share_out(ids, times, max(1, min(a.workers, len(ids))))
    threads = max(1, (os.cpu_count() or 4) // len(groups))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONWARNINGS="ignore")
    if not a.gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    out_dir = Path(tempfile.mkdtemp(prefix="royale_tests_"))
    t0 = time.time()
    procs = []
    for k, grp in enumerate(groups):
        by_file = {}
        for f, i in grp:
            by_file.setdefault(f, []).append(i)
        for f, tests in by_file.items():
            log = out_dir / f"worker{k}_{Path(f).stem}.log"
            notes = log.with_suffix(".notes")
            cmd = [sys.executable, "-I", *([str(ROOT / "tools/passed.py"), str(notes)] if a.code else []), str(ROOT / f), "-v", "--durations", "0", *tests]
            procs.append({"k": k, "f": f, "n": len(tests), "log": log, "cmd": cmd, "notes": notes})
    # (a worker's files one after another, the workers side by side)
    running = {}
    queue = {k: [p for p in procs if p["k"] == k] for k in range(len(groups))}
    print(f"{len(ids)} tests over {len(groups)} processes ({threads} CPU threads each); logs in {out_dir}", flush=True)

    def launch(k):
        if queue[k]:
            p = queue[k].pop(0)
            p["fh"] = open(p["log"], "w", encoding="utf-8", errors="replace")
            p["proc"] = subprocess.Popen(p["cmd"], cwd=ROOT, env=env, stdout=p["fh"], stderr=subprocess.STDOUT)
            p["t0"] = time.time()
            running[k] = p
        else:
            running.pop(k, None)
    for k in queue:
        launch(k)
    while running:
        time.sleep(1)
        if a.code:
            note(a, procs)
        for k, p in list(running.items()):
            if p["proc"].poll() is not None:
                p["fh"].close()
                p["secs"] = time.time() - p["t0"]
                print(f"  process {k + 1}: {p['n']} tests of {p['f']} done in {p['secs']:.0f} s "
                      f"({'ok' if p['proc'].returncode == 0 else 'FAILED'})", flush=True)
                launch(k)
    if a.code:
        note(a, procs, final=True)
    wall = time.time() - t0
    ran = fail = err = skip = 0
    bad = []
    for p in procs:
        text = p["log"].read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^Ran (\d+) tests?", text, re.M)
        ran += int(m.group(1)) if m else 0
        tail = re.search(r"^(OK|FAILED)(?: \((.*)\))?\s*$", text, re.M)
        counts = dict(re.findall(r"(\w+)=(\d+)", tail.group(2) or "")) if tail else {}
        fail += int(counts.get("failures", 0))
        err += int(counts.get("errors", 0))
        skip += int(counts.get("skipped", 0))
        if not tail or tail.group(1) != "OK" or p["proc"].returncode != 0:
            bad.append(p)
            if not tail:
                err += 1
        for line in text.splitlines():
            d = DURATION.match(line)
            if d:
                times[f"{p['f']}::{d.group(2)}"] = round(float(d.group(1)), 3)
    TIMES.write_text(json.dumps(dict(sorted(times.items())), indent=0), encoding="utf-8")
    for p in bad:
        text = p["log"].read_text(encoding="utf-8", errors="replace")
        blocks = re.findall(r"^={20,}\n(?:FAIL|ERROR):.*?(?=^={20,}\n|^-{20,}\nRan |^Slowest test durations)", text, re.M | re.S)
        print(f"\n---- process {p['k'] + 1} ({p['f']}): {p['log']}")
        print("".join(blocks) if blocks else text[-3000:])
    print(f"\nRan {ran} tests in {wall:.0f} s ({wall / 60:.1f} min): {ran - fail - err - skip} passed, {fail} failed, "
          f"{err} errors, {skip} skipped -> {'OK' if not bad else 'FAILED'}")
    return not bad


if __name__ == "__main__":
    main()
