"""The averaged copy of a snapshot (user 2026-12-28): the last LAST snapshots the run kept, their weights averaged into one AI.
Learning wanders a little from snapshot to snapshot; in the average much of that cancels out (2,400 battles: 57.3% against its
snapshots' 54.9%). It is what plays whenever the AI isn't training - exams, matches, the phone. Training goes on from the plain
snapshot, which knows nothing of it. <run>/averaged/avg_NNNNNN.pt beside <run>/snap_NNNNNN.pt: an ordinary saved AI.

Is it better? (--avg-match-every, user 2026-12-28: "test every now and then and auto swap it in if its proven better") Now and then
the averaged copy of a snapshot plays the snapshot itself, every two decks twice with the players changing places (avg_match.jsonl),
while training waits: the whole match at once, on the newest AI, judged by itself (user 2026-12-29: "in case averaging helped at one
of the updates but didnt later or vice versa"). When it proves the averaged one better, training goes on from the newest averaged copy
(a swap); the next match is of a snapshot REACH updates later or more, whose average no longer holds anything from before the swap.

Imports torch only when it averages: the exam, which only asks for the file, reads this too."""
import json
import re
from pathlib import Path

LAST = 8
REACH = 200                 # (and no further back than this many updates of training that was kept: old files are thinned out, so right
                            # after a roll back "the last 8" of run5 at 800 would have been 325, 500 and 800)


MATCH_LOG = "avg_match.jsonl"
SURE = 2.4                  # (standard errors above 50% a proof takes: an average that is no better passes a match 1 time in 100)
WHOLE = 1200                # (battles a proof takes, the newest ones: one match, or as many of the 400-battle ones of before 2026-12-29)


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


def counted(pairs: list) -> list:
    """Of the matches' "pairs", oldest first, the ones that count: the newest, and older ones only until there are WHOLE battles."""
    n = 0
    for i in range(len(pairs) - 1, -1, -1):
        n += 2 * pairs[i][0]
        if n >= WHOLE:
            return pairs[i:]
    return pairs


def judge(run, gaps=(), swapped: int = 0) -> dict:
    """What the newest WHOLE battles say: {"matches", "battles", "score", "need": the score that would be a proof, "better"}. Only those of
    snapshots the run kept and from REACH updates after the last swap on (made at update `swapped`; 0: none yet)."""
    from .lineage import dropped
    f, rows = Path(run) / MATCH_LOG, {}
    for ln in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        try:
            e = json.loads(ln)
            n = number(e["player"])
            if e.get("pairs") and not dropped(n, gaps) and (not swapped or n > swapped + REACH):
                rows[n] = e["pairs"]
        except (ValueError, KeyError, AttributeError):
            continue                                # (a line cut short)
    last = counted([rows[n] for n in sorted(rows)])
    k, s, q = (sum(p[i] for p in last) for i in range(3))       # (pairs of battles, their mean scores added up, those squared)
    if k < 2:
        return {"matches": len(last), "battles": 2 * k, "score": s / k if k else None, "need": None, "better": False}
    score, var = s / k, max(q / k - (s / k) ** 2, 1e-4) * k / (k - 1)
    need = 0.5 + SURE * (var / k) ** 0.5
    return {"matches": len(last), "battles": 2 * k, "score": score, "need": need, "better": 2 * k >= WHOLE and score > need}


def newest(run, gaps=(), upto: int = 10 ** 9):
    """The newest averaged copy of a snapshot the run kept, or None."""
    from .lineage import dropped
    every = [(int(p.stem[4:]), p) for p in (Path(run) / "averaged").glob("avg_*.pt")]
    every = [(n, p) for n, p in every if n <= upto and not dropped(n, gaps)]
    return max(every)[1] if every else None


def into_newest(net, run, gaps, upto: int):
    """Puts the newest averaged copy up to snapshot `upto` into `net` (--hold-to recent) and returns its file, or None (net as it was)."""
    import torch
    f = newest(run, gaps, upto)
    if f is not None:
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return f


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
