"""Which tests ever ask for the graphics card. Under ROYALE_GPU_SPY=<folder> a test file (tests/test_run5.py) notes, for each
test, whether it asked if there is one (torch.cuda.is_available / device_count), used it, or started another process (which could);
the answers stay the real ones. A test that did none of these does exactly the same with the card in sight, so the restart's checks
need it only once, without the card, and run just the others on it (watch/restart_checks.py; user 2026-12-28)."""
import json
import os
import sys
import unittest
from pathlib import Path

# torch's optimizers ask at every step, only to refuse a step recorded as a CUDA graph with the wrong setting: no graph is being
# recorded without a card in use, and then the answer changes nothing
HARMLESS = ("_accelerator_graph_capture_health_check",)


def install(folder) -> dict:
    """Start noting -> {"Class.test": [what it did]}, also written to <folder>/<process id>.json after every test. What happens
    before the first test (imports) stands under "import"."""
    import multiprocessing.process
    import subprocess

    import torch
    seen, now = {"import": []}, ["import"]

    def note(what):
        if what not in seen[now[0]]:
            seen[now[0]].append(what)

    def watched(owner, name, what):
        real = getattr(owner, name)

        def stand_in(*a, **k):
            if sys._getframe(1).f_code.co_name not in HARMLESS:
                note(what)
            return real(*a, **k)
        setattr(owner, name, stand_in)
    watched(torch.cuda, "is_available", "asked")
    watched(torch.cuda, "device_count", "asked")
    watched(torch.cuda, "_lazy_init", "used")            # (every way onto the card goes through it)
    watched(subprocess.Popen, "__init__", "process")
    watched(multiprocessing.process.BaseProcess, "start", "process")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{os.getpid()}.json"
    run = unittest.TestCase.run

    def noted(self, result=None):
        now[0] = self.id().split(".", 1)[1]
        seen[now[0]] = []
        try:
            return run(self, result)
        finally:
            now[0] = "import"                            # (between tests: nobody's)
            out.write_text(json.dumps(seen), encoding="utf-8")
    unittest.TestCase.run = noted
    return seen


def read(folder) -> dict:
    """All processes' notes in one; "import" holds what any of them did outside a test."""
    all_ = {"import": []}
    for p in Path(folder).glob("*.json"):
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            all_[k] = sorted(set(all_.get(k, [])) | set(v))
    return all_


def needs_gpu(notes: dict, tests: list) -> list:
    """Those of `tests` ("Class.test") to run on the card: every one that did anything noted or has no note, and all of them when
    something outside the tests asked."""
    if not notes or notes.get("import", ["?"]):
        return list(tests)
    return [t for t in tests if notes.get(t, ["?"])]


if __name__ == "__main__":
    print(json.dumps(read(sys.argv[1]), indent=1))
