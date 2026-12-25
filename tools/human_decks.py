"""rl/human_decks.json: the decks people play, from the recorded human games (one line of json a game, *.jsonl.gz), for
training battles (rl/decks.py DeckStage "human:train" and "human:held").
  python tools/human_decks.py <folder of games> [--min 5]
  python tools/human_decks.py --hold-back          (only choose again which of the file's decks are kept out of training)
One entry per set of 8 cards seen at least --min times: how often it was played, and its forms (evolutions, heroes) and
tower troop as most played. Decks the game's own rules refuse are left out. No players, no games: only decks and counts.
The last number of an entry is 1 for the decks kept out of training (hold_back)."""
import argparse
import collections
import gzip
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "rl" / "human_decks.json"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower().replace(".", "").replace("'", "")).strip("-")


def one(f):
    n = collections.Counter()
    for line in gzip.open(f, "rt", encoding="utf-8"):
        for s in json.loads(line)["sides"]:
            n[tuple(sorted(k for k, _ in s["deck"])), s["tower"][0]] += 1
    return n


HOLD_BACK = 0.05                        # this share of the decks is kept out of training
SHARED = 5                              # each shares at most this many cards with any other deck, or with one of our own lists


def hold_back(names: list, decks: list) -> list:
    """Which decks (lists of indexes into names) are kept out of training, for the exam on decks it never trains with: 0 or 1
    for each. Only decks unlike every other: picked at random, 84% of them (by how often they are drawn) had a deck with 7 of
    their 8 cards in training (user, 2026-12-25). Among those the choice goes by the cards alone, so it is always the same."""
    import hashlib

    import numpy as np
    from rl.cards import CardTable
    from rl.decks import LISTS, to_internal
    has = np.zeros((len(decks), len(names)), np.float32)
    for i, at in enumerate(decks):
        has[i, at] = 1
    data = CardTable()
    ours = np.array([[c in cs for c in names] for cs in (set(to_internal(data, x)) for x in LISTS.values())], np.float32)
    shared = has @ has.T
    np.fill_diagonal(shared, 0)
    alone = np.flatnonzero((shared.max(1) <= SHARED) & ((has @ ours.T).max(1) <= SHARED))
    code = lambda i: hashlib.sha1("|".join(sorted(names[k] for k in decks[i])).encode()).hexdigest()          # noqa: E731
    out = set(sorted(alone.tolist(), key=code)[:round(HOLD_BACK * len(decks))])
    return [int(i in out) for i in range(len(decks))]


def write(names, towers, rows) -> None:
    held = hold_back(names, [r[1] for r in rows])
    rows = [[*r[:4], h] for r, h in zip(rows, held)]
    OUT.write_text('{"cards": ' + json.dumps(names) + ',\n"towers": ' + json.dumps(towers) + ',\n"decks": [\n'
                   + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n]}\n", encoding="utf-8")
    print(f"{sum(held)} of {len(rows)} decks kept out of training ({sum(r[0] for r in rows if r[4]) / sum(r[0] for r in rows):.1%} of the games)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", nargs="?")
    ap.add_argument("--hold-back", action="store_true")
    ap.add_argument("--min", type=int, default=5)
    a = ap.parse_args()
    if a.hold_back:
        d = json.loads(OUT.read_text(encoding="utf-8"))
        return write(d["cards"], d["towers"], d["decks"])
    if not a.games:
        ap.error("the folder of games, or --hold-back")
    from rl.cards import CardTable
    from rl.decks import DeckError, TOWER_TROOPS, special_slots_ok, validate
    data = CardTable()
    name = {slug(v["display_name"]): k for k, v in json.loads((ROOT / "rl/cards.json").read_text(encoding="utf-8")).items()}
    tower = {slug(k): k for k in TOWER_TROOPS}
    seen = collections.Counter()
    files = sorted(Path(a.games).glob("*.jsonl.gz"))
    assert files, f"no games in {a.games}"
    with ProcessPoolExecutor(4) as ex:
        for n in ex.map(one, files):
            seen += n
    decks, why = {}, collections.Counter()
    for (keys, tw), n in seen.items():
        forms = {}
        cards = []
        for k in keys:
            for end, mark in (("-ev1", "e"), ("-hero", "h"), ("", None)):
                if k.endswith(end):
                    c = name.get(k[:len(k) - len(end)])
                    break
            cards.append(c)
            if mark:
                forms[c] = mark
        if None in cards or tw not in tower:
            why["a card or tower troop we don't have"] += n
            continue
        decks.setdefault(tuple(sorted(cards)), collections.Counter())[tuple(sorted(forms.items())), tower[tw]] += n
    out = []
    for cards, versions in decks.items():
        total = sum(versions.values())
        if total < a.min:
            why["seen too rarely"] += total
            continue
        for (forms, tw), _ in versions.most_common():
            try:
                validate(data, list(cards))
                ok = special_slots_ok(data, list(cards), [c for c, m in forms if m == "e"], [c for c, m in forms if m == "h"])
            except DeckError:
                ok = False
            if ok:
                out.append((total, cards, dict(forms), tw))
                break
        else:
            why["breaks the deck rules"] += total
    out.sort(key=lambda x: (-x[0], x[1]))
    names, towers = sorted({c for _, cs, _, _ in out for c in cs}), list(TOWER_TROOPS)
    at = {c: i for i, c in enumerate(names)}
    rows = [[n, [at[c] for c in cs], "".join(f.get(c, "-") for c in cs), towers.index(tw)] for n, cs, f, tw in out]
    write(names, towers, rows)
    print(f"{len(rows)} decks, {sum(r[0] for r in rows)} of {sum(seen.values())} played; left out: {dict(why)}")


if __name__ == "__main__":
    main()
