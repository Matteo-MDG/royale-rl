"""Room in the PC's memory for the learning step (Windows; does nothing elsewhere).

Windows promises programs only as much memory as RAM and page file hold together. It makes the page file bigger when an
ordinary request doesn't fit, but the graphics driver's requests can fail before that: the trainer then crashes with "CUDA
error: out of memory" however empty the card is (2026-12-22 twice, 12-25). The learning step asks for ~3 GB within seconds.
So between two updates the trainer holds a block that big, asked for at a calm moment and never written to (it takes no RAM,
only the promise), and lets go of it right before it learns."""
from __future__ import annotations

import ctypes
import sys

ROOM_GB = 3.5                   # held between updates (the learning step took 2.4-3.0 GB more, 2026-12-25)
SPARE_GB = 1.0                  # left free beside it for everybody else
LOW_GB = 1.0                    # an update that left less than this gets a warning


class _Status(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in
                ("ram", "ram_free", "commit", "commit_free", "virtual", "virtual_free", "ext")]


def _kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    return k


def free_gb():
    """How much memory Windows can still promise (GB; None elsewhere)."""
    if sys.platform != "win32":
        return None
    s = _Status(size=ctypes.sizeof(_Status))
    return round(s.commit_free / 1e9, 2) if _kernel().GlobalMemoryStatusEx(ctypes.byref(s)) else None


class Room:
    def __init__(self, gb: float = ROOM_GB, spare: float = SPARE_GB):
        self.gb, self.spare, self.at = gb, spare, None

    def _ask(self, gb: float):
        return _kernel().VirtualAlloc(None, int(gb * 1e9), 0x3000, 4)       # (reserve + commit, read / write; all or nothing)

    def _give(self, at):
        _kernel().VirtualFree(at, 0, 0x8000)

    def hold(self) -> bool:
        """Take the block (the page file grows for it if it must). False: there is no room for it even so."""
        if sys.platform != "win32" or self.at:
            return True
        at = self._ask(self.gb + self.spare)                    # (the spare part first with it, so that it is left over)
        if at:
            self._give(at)
            self.at = self._ask(self.gb)
        return bool(self.at)

    def drop(self) -> None:
        if self.at:
            self._give(self.at)
            self.at = None
