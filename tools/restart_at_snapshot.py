"""Queue a training restart: wait for the run's next x00/x50 snapshot (or, with --after-exam, for the
running exam to land), then stop the trainer, copy changed files in and start the new command, so
every update up to the following snapshot has the change and that snapshot's exam measures it in
full (user 2026-12-10). Run it in a terminal tab of its own: the new trainer then lives there.

    python -I tools/restart_at_snapshot.py --cmd-file plan/start_command.txt \
        --copy-from <dev copy> --files examples/train_selfplay.py tests/test_rl.py
    python -I tools/restart_at_snapshot.py --cmd-file ... --now         # stop and start right away
    python -I tools/restart_at_snapshot.py --cmd-file ... --dry-run     # only say what it would do

Every restart goes through here, --now included, never a stop by hand and a start after: this runs
in its tab before anything stops, so a tab that can't open stops nothing (2026-12-11: training was
stopped twice by hand and then its new tab was refused - down 3 and 11 minutes). Nothing is ever
undone: if the --check fails (after its one retry), or the new trainer crashes after it started,
training stays STOPPED with the new files in place (user 2026-12-19 for a crash; 2026-12-20 for a
failed check: "if it fails to restart training under the new code it doesnt resume on the old code
and you just fix whatever went wrong to restart again under the new code"), the files they replaced
are kept (runs/<run>/restart_backup/<time>/, watch/backups/swap_<time>/), and watch/after_restart.py
reports it. Fix what failed and restart with the new code.

The start command is read from a file (one line, shell quoting), so this process's own command line
never holds "train_selfplay.py" and tools/stop_training.py finds only the trainer. Exam-code changes
(rl/exam.py CODE_FILES) go with --after-exam: a restart mid-exam would throw that exam's games away.
Changes no longer wait for an x00/x50 snapshot (user 2026-12-13: it delayed too much): --now for
anything that doesn't touch exam code, --after-exam (restarts as soon as the running exam lands) for
what does. Waiting for the next snapshot (no flag) is still there if it's ever wanted."""
import argparse
import json
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


EARLY_S = 600           # a new start that crashes sooner than this is reported as the new code's crash
CLEAN_EXITS = (0, 130, -2, 3221225786)     # (finished, or stopped with Ctrl-C)


def trainer_cmd():
    """The running trainer's command line (a list), or None."""
    import psutil
    mine = {psutil.Process().pid} | {q.pid for q in psutil.Process().parents()}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            c = p.info["cmdline"] or []
            if p.info["pid"] not in mine and "python" in (p.info["name"] or "").lower() and any(
                    x.endswith("train_selfplay.py") for x in c) and not is_restart_tool(c):
                return list(c)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def is_restart_tool(cmdline) -> bool:
    """Whether a command line is this tool's (another copy waiting in its own tab): it names
    train_selfplay.py in its --files, so it would pass for the trainer (2026-12-12)."""
    return any(x.endswith("restart_at_snapshot.py") for x in cmdline)


# (the training program's own logs, in watch/logs/ since 2026-12-17: runs/ holds only the runs and the kept
# snapshots, user. They were in watch/logs/ from 2026-12-14 and loose in runs/ before)
LOG_DIR = ROOT / "watch" / "logs"
EXITS_LOG, CHECK_LOG, CRASH_LOG = LOG_DIR / "trainer_exits.log", LOG_DIR / "restart_checks.log", LOG_DIR / "last_crash.txt"


def gather_old_logs(root=ROOT) -> list:
    """Logs still written to an old place - runs/ (before 2026-12-14) or watch/logs/ (to 2026-12-17), by
    a trainer or a copy of this tool started back then - moved into watch/logs/: the two logs' lines added
    to the end of the new ones, a crash report that is newer replacing the one there. -> the names moved."""
    new_dir, moved = root / "watch" / "logs", []
    new_dir.mkdir(parents=True, exist_ok=True)
    for old_dir, name in [(d, n) for d in (root / "runs", root / "runs" / "logs")
                          for n in ("trainer_exits.log", "restart_checks.log", "last_crash.txt")]:
        old, new = old_dir / name, new_dir / name
        if not old.is_file():
            continue
        try:
            if name.endswith(".log"):
                with open(new, "a", encoding="utf-8") as f:
                    f.write(old.read_text(encoding="utf-8", errors="replace"))
                old.unlink()
            elif not new.exists() or old.stat().st_mtime >= new.stat().st_mtime:
                old.replace(new)
            else:
                old.unlink()
            moved.append(name)
        except OSError:
            pass
    return moved


EXIT_MEANING = {0: "ended cleanly: finished, or stopped with Ctrl-C / the stop tool", 1: "a Python error or a stop with a reason (watch/logs/last_crash.txt)",
                130: "Ctrl-C", -2: "Ctrl-C", 3221225786: "Ctrl-C / its window closed",
                3221225477: "crashed in native code (access violation)",
                3221226505: "crashed in native code (fast fail)"}


def record_exit(code, secs, log=None):
    """Every trainer exit, one line in watch/logs/trainer_exits.log: when, its exit code and what it means,
    how long it ran, the last update logged. (2026-12-13: training stopped at 12:57 and nothing said
    why - the tab it ran in was cleared by the next restart.)"""
    if not log:
        gather_old_logs()                               # (a crash report the trainer left in runs/)
    log = Path(log) if log else EXITS_LOG
    try:
        last = last_update(ROOT / "runs" / RUN_NAME[0])
    except (OSError, SystemExit):
        last = "?"
    line = (f"{time.strftime('%Y-%m-%d %I:%M:%S %p')}  exit {code} "
            f"({EXIT_MEANING.get(code, 'crashed or was killed')}) after {secs:.0f} s; last update {last}")
    print(line, flush=True)
    try:
        with open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    return line


RUN_NAME = ["run3"]


def run_trainer(cmd) -> int:
    """Start `cmd` in this tab and wait for it; Ctrl-C reaches it as in its own tab. -> its exit
    code, or None when it could not be run at all."""
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, cwd=ROOT)
    except OSError as e:
        print(f"{time.strftime('%I:%M:%S %p')} the new start failed to run: {e}", flush=True)
        return None
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:                       # (the trainer gets the Ctrl-C too and stops itself)
            continue
    record_exit(code, time.time() - t0)
    if code not in CLEAN_EXITS and time.time() - t0 < EARLY_S:
        print(f"{time.strftime('%I:%M:%S %p')} the new start crashed with {code} after {time.time() - t0:.0f} s: "
              f"training is STOPPED with the new files in place - fix the crash and restart with the fix "
              f"(its error: watch/logs/last_crash.txt)", flush=True)
    return code


def has_console() -> bool:
    """Whether this process has a console window: the trainer it starts shares it, and only then can
    tools/stop_training.py's Ctrl-C reach that trainer. A background shell (Claude's Bash tool) gives
    none (2026-12-19: two trainers started that way ignored the stop - one ran on 9 minutes past it
    and the restart gave up)."""
    import ctypes
    try:
        return bool(ctypes.windll.kernel32.GetConsoleWindow())
    except (AttributeError, OSError):
        return True                                     # (not Windows: Ctrl-C goes by signal)


def trainer_running() -> bool:
    """Whether a training process (examples/train_selfplay.py) other than this one is running."""
    import psutil
    mine = {psutil.Process().pid}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in mine or "python" not in (p.info["name"] or "").lower():
                continue
            c = p.info["cmdline"] or []
            if any(x.endswith("train_selfplay.py") for x in c) and not is_restart_tool(c):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def snapshot_every(run: Path) -> int:
    """Updates between the run's snapshots (each one examined): from the settings its trainer saved at
    its last start (runs/<run>/settings_now.json, since 2026-12-14), else 50 - every start before."""
    try:
        return max(1, int(json.loads((run / "settings_now.json").read_text(encoding="utf-8"))["snapshot_every"]))
    except (OSError, ValueError, KeyError, TypeError):
        return 50


def last_update(run: Path) -> int:
    if not (run / "log.jsonl").exists():
        return 0                                        # (a new run's first start)
    with open(run / "log.jsonl", "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 3_000_000))
        tail = f.read().decode("utf-8", "replace").splitlines()[1:]
    for line in reversed(tail):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row.get("it"), int):
            return row["it"]
    raise SystemExit("no update found in the log")


def exams_landed(run: Path) -> int:
    """How many exam results the run has (rows of exam.jsonl)."""
    try:
        with open(run / "exam.jsonl", "rb") as f:
            return sum(1 for ln in f if ln.strip())
    except OSError:
        return 0


def unrehearsed(src: Path, files: list) -> str:
    """Why the files about to go in were not rehearsed (watch/rehearse.py passed every test on exactly this code), "" if they were.
    (2026-12-28: training was stopped for code of which only the nearest tests had run, and one of the others failed.)"""
    try:
        sys.path.insert(0, str(ROOT / "watch"))
        import code_stamp
        stamp, why = code_stamp.usable(ROOT, {f: src / f for f in files})
    except Exception as e:                                  # noqa: BLE001 (can't tell: not rehearsed)
        return f"{type(e).__name__}: {e}"
    return "" if stamp and "suite" in stamp.get("passed", []) else why if not stamp else "the rehearsal didn't run the test suite"


def run_check(check: str) -> bool:
    """--check: the command, run with training stopped and the new files in; a failure is tried
    once more (one GPU stream test has failed now and then). -> whether it passed. Everything it
    prints also goes to watch/logs/restart_checks.log (2026-12-13: a failed check's reason scrolled out of
    the terminal tab under the restarted trainer's output and was lost)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECK_LOG, "a", encoding="utf-8") as logf:
        def say(line):
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()
        for attempt in (1, 2):
            say(f"{time.strftime('%Y-%m-%d %I:%M:%S %p')} check {attempt}: {check}")
            try:
                proc = subprocess.Popen(shlex.split(check), cwd=ROOT, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace")
                end = time.time() + 900
                for line in proc.stdout:
                    say(line.rstrip("\n"))
                    if time.time() > end:
                        proc.kill()
                        raise subprocess.TimeoutExpired(check, 900)
                r = proc.wait()
                if r == 0:
                    say(f"{time.strftime('%I:%M:%S %p')} check passed")
                    return True
                say(f"{time.strftime('%I:%M:%S %p')} check failed (exit {r})")   # (timed like a pass: watchers wait for "(AM|PM) check (passed|failed)")
            except (OSError, subprocess.TimeoutExpired) as e:
                say(f"{time.strftime('%I:%M:%S %p')} check failed ({type(e).__name__}: {e})")
    print(f"(the check's whole output: {CHECK_LOG})", flush=True)
    return False


def queue_reminder() -> str:
    """The queue's items (plan/queue.json), with a reminder that whatever this restart put live leaves
    it now (user 2026-12-13: mirror training stayed on it after going live, reworded to "watch it")."""
    try:
        q = json.loads((ROOT / "plan" / "queue.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    items = [it.get("what", "") for g in q.get("groups", []) for it in g.get("items", [])]
    if not items:
        return ""
    return ("queue (take off any item this restart put live):\n" +
            "".join(f"  - {w[:90]}\n" for w in items))


def exam_running(run: Path) -> bool:
    try:
        # (a running exam's progress has no "waiting" key: only the wait for the next snapshot does.
        # Until 2026-12-12 a missing key counted as waiting, so a running exam looked like none)
        return not json.loads((run / "exam_now.json").read_text(encoding="utf-8")).get("waiting", False)
    except (OSError, ValueError):
        return False


def main() -> int:
    gather_old_logs()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="run3")
    ap.add_argument("--cmd-file", required=True, help="a file holding the start command (one line)")
    ap.add_argument("--copy-from", default="", help="the dev copy the files come from")
    ap.add_argument("--files", nargs="*", default=[], help="paths relative to the repository")
    ap.add_argument("--after-exam", action="store_true",
                    help="wait for the running exam to land instead (its result in exam.jsonl: the next exam may "
                         "start at once, so the exam showing as running is no sign)")
    ap.add_argument("--check", default="",
                    help="a command run after training stops and the files are copied in, before the start (e.g. "
                         "GPU tests, which can't run beside training); failing twice leaves training STOPPED with the "
                         "new files in place, to be fixed and restarted")
    ap.add_argument("--now", action="store_true",
                    help="stop and start right away (a running exam is called off and picked up again later)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--unrehearsed", action="store_true",
                    help="stop a running training for --files that no rehearsal passed and no --check will test")
    a = ap.parse_args()
    # (user 2026-12-21: "in general when theres a pause to training that will result in a big change dont
    # automatically start it back up" - a chain that would start training on its own after such a pause is
    # held by watch/hold_restart.json {"why": ..., "since": ...}; only a restart the user asked for removes it)
    hold = ROOT / "watch" / "hold_restart.json"
    if hold.exists() and not a.dry_run:
        try:
            why = json.loads(hold.read_text(encoding="utf-8")).get("why", "")
        except ValueError:
            why = "(its file can't be read)"
        print(f"RESTART HELD by {hold.relative_to(ROOT)}: {why}. Nothing stopped, nothing started; training "
              "stays as it is until the user says to restart (then remove the file and run this again).", flush=True)
        return 1
    if not a.dry_run and not has_console():
        raise SystemExit("no console window here: a trainer started from this process could not be stopped with "
                         "Ctrl-C (tools/stop_training.py). Run this in a terminal tab. Nothing stopped, nothing started.")
    RUN_NAME[0] = a.run
    run = ROOT / "runs" / a.run
    cmd = shlex.split(Path(a.cmd_file).read_text(encoding="utf-8").strip())
    if not any(c.endswith("train_selfplay.py") for c in cmd):
        raise SystemExit("the start command does not run examples/train_selfplay.py")
    src = Path(a.copy_from) if a.copy_from else None
    for f in a.files:
        if src is None or not (src / f).is_file():
            raise SystemExit(f"missing {f} in --copy-from")
    if a.files and not a.unrehearsed and trainer_running():
        why = unrehearsed(src, a.files)
        if why:
            # (user 2026-12-28: the checks never run beside training, they slow it down: the restart runs them, training stopped)
            if not a.check:
                raise SystemExit(f"these files are not rehearsed ({why}) and there is no --check to test them with training stopped. "
                                 "Nothing stopped, nothing started. (--unrehearsed goes ahead without)")
            print(f"not rehearsed ({why}): --check tests these files once training has stopped", flush=True)
    it = last_update(run)
    snap = None
    if a.now:
        what = "nothing (--now)" + (": the running exam is called off and picked up again later" if exam_running(run) else "")
    elif a.after_exam:
        what = "the running exam to land" if exam_running(run) else "nothing (no exam running)"
    else:
        every = snapshot_every(run)
        nxt = (it // every + 1) * every
        snap = run / f"snap_{nxt:06d}.pt"
        what = f"{snap.name} (now at update {it})"
    print(f"waiting for {what}; then stop, copy {len(a.files)} file(s), " + (f"check ({a.check}), " if a.check else "") +
          f"start:\n  {cmd}", flush=True)
    if a.dry_run:
        return 0
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # (the Ctrl-C sent to the old trainer is not ours)
    if a.now:
        pass
    elif snap is None:
        if exam_running(run):
            landed = exams_landed(run)
            while exams_landed(run) <= landed:
                time.sleep(5)
    if snap is not None and not a.now:
        while not snap.exists():
            time.sleep(2)
        size = -1
        while snap.stat().st_size != size:              # (written in full)
            size = snap.stat().st_size
            time.sleep(1)
    print(f"{time.strftime('%I:%M:%S %p')} ready: stopping training", flush=True)
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "stop_training.py")], cwd=ROOT)
    # (what counts is that the trainer is gone, not what the stop tool said: on 2026-12-11 it stopped
    # training, then failed on a print, and this started nothing)
    deadline = time.time() + 240
    while trainer_running() and time.time() < deadline:
        time.sleep(2)
    if trainer_running():
        raise SystemExit(f"training still running (stop tool exit {r.returncode}): nothing copied, nothing started")
    if r.returncode != 0:
        print(f"(the stop tool exited {r.returncode}, but training has stopped: going on)", flush=True)
    backup = run / "restart_backup" / time.strftime("%Y%m%d_%H%M%S")
    for f in a.files:
        if (ROOT / f).is_file():
            (backup / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, backup / f)
        shutil.copyfile(src / f, ROOT / f)
        print(f"copied {f}", flush=True)
    kept = f"the files they replaced: {backup} (and watch/backups/swap_<time>/ for a pending swap)"
    if a.check and not run_check(a.check):
        print(f"{time.strftime('%I:%M:%S %p')} NOT STARTED: the check failed - training is STOPPED with the new files "
              f"in place; fix what failed and restart with the new code ({kept})", flush=True)
        return 1
    print(f"{time.strftime('%I:%M:%S %p')} starting", flush=True)
    print(queue_reminder(), end="", flush=True)
    code = run_trainer(cmd)                             # (a crash once started undoes nothing: run_trainer)
    if code is None:
        print(f"{time.strftime('%I:%M:%S %p')} NOT STARTED: the new command could not run - training is STOPPED with "
              f"the new files in place; fix it and restart ({kept})", flush=True)
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
