"""Queue a training restart: wait for the run's next x00/x50 snapshot (or, with --after-exam, for the
running exam to land), then stop the trainer, copy changed files in and start the new command, so
every update up to the following snapshot has the change and that snapshot's exam measures it in
full (user 2026-12-10). Run it in a terminal tab of its own: the new trainer then lives there.

    python -I tools/restart_at_snapshot.py --cmd-file plan/start_command.txt \
        --copy-from <dev copy> --files examples/train_selfplay.py tests/test_rl.py
    python -I tools/restart_at_snapshot.py --cmd-file ... --dry-run     # only say what it would do

The start command is read from a file (one line, shell quoting), so this process's own command line
never holds "train_selfplay.py" and tools/stop_training.py finds only the trainer. Exam-code changes
(rl/exam.py CODE_FILES) go with --after-exam: a restart mid-exam would throw that exam's games away."""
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


def trainer_running() -> bool:
    """Whether a training process (examples/train_selfplay.py) other than this one is running."""
    import psutil
    mine = {psutil.Process().pid}
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] in mine or "python" not in (p.info["name"] or "").lower():
                continue
            if any(c.endswith("train_selfplay.py") for c in p.info["cmdline"] or []):
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def last_update(run: Path) -> int:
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


def exam_running(run: Path) -> bool:
    try:
        return not json.loads((run / "exam_now.json").read_text(encoding="utf-8")).get("waiting", True)
    except (OSError, ValueError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="run3")
    ap.add_argument("--cmd-file", required=True, help="a file holding the start command (one line)")
    ap.add_argument("--copy-from", default="", help="the dev copy the files come from")
    ap.add_argument("--files", nargs="*", default=[], help="paths relative to the repository")
    ap.add_argument("--after-exam", action="store_true", help="wait for the running exam to land instead")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run = ROOT / "runs" / a.run
    cmd = shlex.split(Path(a.cmd_file).read_text(encoding="utf-8").strip())
    if not any(c.endswith("train_selfplay.py") for c in cmd):
        raise SystemExit("the start command does not run examples/train_selfplay.py")
    src = Path(a.copy_from) if a.copy_from else None
    for f in a.files:
        if src is None or not (src / f).is_file():
            raise SystemExit(f"missing {f} in --copy-from")
    it = last_update(run)
    snap = None
    if a.after_exam:
        what = "the running exam to land" if exam_running(run) else "nothing (no exam running)"
    else:
        nxt = (it // 50 + 1) * 50
        snap = run / f"snap_{nxt:06d}.pt"
        what = f"{snap.name} (now at update {it})"
    print(f"waiting for {what}; then stop, copy {len(a.files)} file(s), start:\n  {cmd}", flush=True)
    if a.dry_run:
        return 0
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # (the Ctrl-C sent to the old trainer is not ours)
    if snap is None:
        while exam_running(run):
            time.sleep(5)
    else:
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
    for f in a.files:
        shutil.copyfile(src / f, ROOT / f)
        print(f"copied {f}", flush=True)
    print(f"{time.strftime('%I:%M:%S %p')} starting", flush=True)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        return subprocess.call(cmd, cwd=ROOT)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
