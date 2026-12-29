"""The averaged copy of a snapshot (user 2026-12-28): the last LAST snapshots the run kept, their weights averaged into one AI.
Learning wanders a little from snapshot to snapshot; in the average much of that cancels out (2,400 battles: 57.3% against its
snapshots' 54.9%). It is what plays whenever the AI isn't training - exams, matches, the phone. Training goes on from the plain
snapshot, which knows nothing of it. <run>/averaged/avg_NNNNNN.pt beside <run>/snap_NNNNNN.pt: an ordinary saved AI.

Imports torch only when it averages: the exam, which only asks for the file, reads this too."""
import re
from pathlib import Path

LAST = 8
REACH = 200                 # (and no further back than this many updates of training that was kept: old files are thinned out, so right
                            # after a roll back "the last 8" of run5 at 800 would have been 325, 500 and 800)


def number(p) -> int:
    return int(re.search(r"snap_?0*(\d+)", Path(p).name).group(1))


def file_of(snap) -> Path:
    """Where a snapshot's averaged copy is, whether there is one or not."""
    snap = Path(snap)
    return snap.parent / "averaged" / f"avg_{number(snap):06d}.pt"


def plays_as(snap):
    """The file that plays for a snapshot: its averaged copy, or itself when it has none (from before there were any)."""
    f = file_of(snap)
    return f if f.exists() else Path(snap)


def members(run, upto: int, gaps, last: int = LAST) -> list:
    """The run's last `last` snapshots up to number `upto`, oldest first, without those a roll back dropped (gaps: rl.lineage), and
    none from more than REACH updates of kept training before `upto`."""
    from .lineage import dropped
    back, n = {}, 0                             # (each update up to `upto`: how much kept training lies between)
    for u in range(upto, -1, -1):
        back[u] = n
        n += not dropped(u, gaps)
    kept = [p for p in Path(run).glob("snap_*.pt")
            if number(p) <= upto and not dropped(number(p), gaps) and back[number(p)] <= REACH]
    return sorted(kept, key=number)[-last:]


def average(states: list) -> dict:
    """Saved AIs of the same shapes averaged, weight by weight; what isn't a number with decimals is the newest one's."""
    import torch
    new = states[-1]
    for s in states:
        if s.keys() != new.keys() or any(s[k].shape != new[k].shape for k in new):
            raise ValueError("the snapshots to average don't have the same layers")
    return {k: (sum(s[k].double() for s in states) / len(states)).to(v.dtype) if v.is_floating_point() else v.clone()
            for k, v in new.items()}


def make(run, now: dict, upto: int, gaps, fresh, save, last: int = LAST) -> Path:
    """Writes the averaged copy of snapshot `upto`, whose weights are `now` (it isn't saved yet: the exam looks for snapshots, and
    must find the copy already there). fresh(): an empty network, which reads an older snapshot into today's shapes. save(obj, path)."""
    import torch
    states = []
    for p in members(run, upto - 1, gaps, last - 1):
        net = fresh()
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        states.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    out = file_of(Path(run) / f"snap_{upto:06d}.pt")
    out.parent.mkdir(exist_ok=True)
    save(average(states + [now]), out)
    return out
