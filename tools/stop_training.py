"""Stop a running training cleanly from anywhere (another chat, another terminal): sends a real
Ctrl-C to the training's console window, exactly as pressing Ctrl-C in it would. The trainer then
finishes the way it always does ("stopped by the user; resume with the same command"): its exam
is called off and picked up again next time, workers and battle engines are shut down.

    python -I tools/stop_training.py            # find it, stop it, wait until it has exited
    python -I tools/stop_training.py --dry-run  # only show what would be stopped

Only Windows. The trainer is found by its command line (--match, default train_selfplay.py; the
workers it starts don't carry that name)."""
import argparse
import ctypes
import sys
import time

import psutil

CTRL_C_EVENT = 0


def find(match: str) -> list:
    me = psutil.Process().pid
    # (and whatever started this one: tools/restart_at_snapshot.py names train_selfplay.py in its
    # own --files, and on 2026-12-10 that made two matches and stopped nothing)
    mine = {me} | {q.pid for q in psutil.Process().parents()}
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "ppid"]):
        try:
            cmd = p.info["cmdline"] or []
            if p.info["pid"] in mine or not p.info["name"] or "python" not in p.info["name"].lower():
                continue
            # (nor any restart tool: one waiting in another tab names train_selfplay.py in its --files
            # too, and its trainer, its child, would then be dropped below as a launcher's copy)
            if any(match in c for c in cmd) and not any(c.endswith("restart_at_snapshot.py") for c in cmd):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    # a python launcher can show up as the parent with the same command line: keep the top one
    pids = {p.pid for p in out}
    return [p for p in out if p.info["ppid"] not in pids]


def send_ctrl_c(pid: int) -> None:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.FreeConsole()                                     # (leave our own console, if any)
    if not k.AttachConsole(pid):
        raise OSError(f"can't attach to process {pid}'s console (error {ctypes.get_last_error()})")
    try:
        k.SetConsoleCtrlHandler(None, True)             # this script ignores the Ctrl-C it sends
        if not k.GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0):   # 0: every process on that console
            raise OSError(f"sending Ctrl-C failed (error {ctypes.get_last_error()})")
        time.sleep(1.0)                                 # (delivered before we let go of the console)
    finally:
        k.FreeConsole()
        # back to the console we were started from: run inside a terminal (tools/restart_at_snapshot.py)
        # its window was let go above, and the next print failed (2026-12-11: training stopped, the
        # restart reported a failure and started nothing)
        k.AttachConsole(ctypes.c_uint32(-1).value)      # (ATTACH_PARENT_PROCESS; fails harmlessly without one)
        for name in ("stdout", "stderr"):
            try:
                setattr(sys, name, open("CONOUT$", "w", encoding="utf-8", errors="replace")
                        if getattr(sys, name).isatty() else getattr(sys, name))
            except OSError:
                pass


def say(text: str) -> None:
    """print, where a lost console never turns a stop that worked into a failure"""
    try:
        print(text, flush=True)
    except OSError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--match", default="train_selfplay.py", help="text in the trainer's command line")
    ap.add_argument("--wait", type=float, default=180, help="seconds to wait for it to exit")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    found = find(a.match)
    if not found:
        print(f"no running process with '{a.match}' in its command line")
        return 1
    if len(found) > 1:
        print("more than one match, stopping nothing:")
        for p in found:
            print(f"  {p.pid}: {' '.join(p.info['cmdline'])[:160]}")
        return 2
    p = found[0]
    print(f"training: process {p.pid}: {' '.join(p.info['cmdline'])[:160]}")
    if a.dry_run:
        return 0
    send_ctrl_c(p.pid)
    say("Ctrl-C sent; waiting for it to finish...")
    try:
        p.wait(a.wait)
    except psutil.TimeoutExpired:
        say(f"still running after {a.wait:.0f} s (it may be finishing an update; check its window)")
        return 3
    say("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
