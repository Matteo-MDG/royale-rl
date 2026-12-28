"""Which snapshots the run dropped: every roll back leaves the ones between the snapshot it went back to and the
update it happened at behind. One rule for the trainer's stage pass, the viewer and the exam reports (user 2026-12-28:
the last 3 exams' average skips them). Imports nothing heavy: the viewer reads it too."""
import json
import re


def gap_of(row: dict):
    """(the snapshot it went back to, the update it happened at) of a log row that is a roll back's note, else None."""
    if not row.get("rolled_back") or row.get("at_update") is None:
        return None
    frm = row.get("from_update")
    if frm is None:                         # (notes before 2026-12-04 name only the file)
        m = re.search(r"snap_?0*(\d+)", str(row["rolled_back"]))
        if not m:
            return None
        frm = m.group(1)
    return int(frm), int(row["at_update"])


def gaps_in(lines) -> list:
    """Every roll back's gap_of in a log's lines."""
    out = []
    for ln in lines:
        if '"rolled_back"' in ln and '"note"' in ln:
            try:
                g = gap_of(json.loads(ln))
            except ValueError:
                continue
            if g:
                out.append(g)
    return out


def dropped(snap: int, gaps) -> bool:
    """Whether snapshot `snap` (saved after update snap - 1) was left behind by one of the roll backs."""
    return any(a < snap <= at for a, at in gaps)
