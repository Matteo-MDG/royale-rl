"""Collect real decks from the official Clash Royale API (developer.clashroyale.com).

Two outputs in data/decks/:
  ladder.json   - decks from top-ladder players' battle logs
  regular.json  - decks from ordinary matches spread across trophy ranges

How "regular" sampling works: clans are searched by trophy score band, their members'
battle logs are read, and every opponent seen is queued too (snowball sampling). Each
deck is credited to the trophy bucket of the player using it, and crawling stops once
every bucket has enough decks, so low and mid trophy ranges are represented, not just
the top.

Only decks, trophies, game mode and outcome are written. Player names and tags are
used in memory to crawl and are never saved.

Usage (key from https://developer.clashroyale.com, bound to your IP):
    set CLASH_ROYALE_API_KEY=...            (PowerShell: $env:CLASH_ROYALE_API_KEY="...")
    python -I tools/fetch_decks.py --per-bucket 300 --ladder 200
    python -I tools/fetch_decks.py --seed-tag #YOURTAG     (optional extra crawl seeds)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.clashroyale.com/v1"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "decks"
BUCKETS = [(0, 1500), (1500, 3000), (3000, 4500), (4500, 6000), (6000, 7500), (7500, 9000), (9000, 99999)]
PVP_TYPES = {"PvP", "pathOfLegend", "casual1v1", "challenge", "tournament", "riverRacePvP", "trail"}


class Api:
    def __init__(self, key: str, delay: float = 0.12):
        self.key, self.delay = key, delay

    def get(self, path: str, **params):
        url = API + path + (("?" + urllib.parse.urlencode(params)) if params else "")
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.key}",
                                                   "Accept": "application/json"})
        for attempt in range(5):
            time.sleep(self.delay)
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 429:                       # rate limited: back off
                    time.sleep(2 ** attempt)
                    continue
                if e.code in (403,):
                    raise SystemExit("403 from the API: check the key and that it allows this IP") from e
                if e.code == 404:
                    return None
                raise
            except urllib.error.URLError:
                time.sleep(2 ** attempt)
        return None


def enc(tag: str) -> str:
    return urllib.parse.quote(tag if tag.startswith("#") else "#" + tag, safe="")


def bucket_of(trophies) -> int | None:
    if trophies is None:
        return None
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= trophies < hi:
            return i
    return None


def decks_from_battle(b: dict):
    """Yield (card_names, trophies, mode, won, opponent_tags) for each side of a 1v1 battle."""
    if b.get("type") not in PVP_TYPES:
        return
    team, opp = b.get("team") or [], b.get("opponent") or []
    if len(team) != 1 or len(opp) != 1:
        return                                          # skip 2v2
    for me, them in ((team[0], opp[0]), (opp[0], team[0])):
        cards = [c.get("name") for c in me.get("cards", []) if c.get("name")]
        if len(cards) != 8:
            continue
        won = (me.get("crowns") or 0) > (them.get("crowns") or 0)
        yield sorted(cards), me.get("startingTrophies"), b.get("type"), won, them.get("tag")


class Collector:
    def __init__(self):
        self.decks = collections.defaultdict(lambda: {"count": 0, "wins": 0, "trophies": 0, "modes": collections.Counter()})

    def add(self, key, cards, trophies, mode, won):
        d = self.decks[key]
        d["cards"] = cards
        d["count"] += 1
        d["wins"] += int(won)
        d["trophies"] += trophies or 0
        d["modes"][mode] += 1

    def dump(self, path: Path, meta: dict):
        rows = []
        for (bucket, _), d in self.decks.items():
            rows.append({"cards": d["cards"], "count": d["count"], "win_rate": round(d["wins"] / d["count"], 3),
                         "trophies": round(d["trophies"] / d["count"]), "bucket": bucket,
                         "modes": dict(d["modes"])})
        rows.sort(key=lambda r: -r["count"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"meta": meta, "decks": rows}, indent=1), encoding="utf-8")
        return len(rows)


def crawl_regular(api: Api, per_bucket: int, seeds: list[str], max_requests: int, log=print):
    col = Collector()
    per = collections.Counter()
    queue, seen = collections.deque(seeds), set(seeds)
    # seed every trophy band through the clan search
    for lo, hi in BUCKETS:
        res = api.get("/clans", minScore=max(lo * 20, 1), limit=10) if lo else api.get("/clans", minMembers=20, limit=10)
        for clan in (res or {}).get("items", [])[:5]:
            members = api.get(f"/clans/{enc(clan['tag'])}/members") or {}
            for m in members.get("items", [])[:10]:
                if m["tag"] not in seen and bucket_of(m.get("trophies")) is not None:
                    seen.add(m["tag"])
                    queue.append(m["tag"])
    requests = 0
    while queue and requests < max_requests and min(per[i] for i in range(len(BUCKETS))) < per_bucket:
        tag = queue.popleft()
        log_ = api.get(f"/players/{enc(tag)}/battlelog")
        requests += 1
        for battle in log_ or []:
            for cards, trophies, mode, won, opp_tag in decks_from_battle(battle):
                bk = bucket_of(trophies)
                if bk is None:
                    continue
                if per[bk] < per_bucket:
                    col.add((bk, tuple(cards)), cards, trophies, mode, won)
                    per[bk] += 1
                if opp_tag and opp_tag not in seen:
                    seen.add(opp_tag)
                    queue.append(opp_tag)
        if requests % 50 == 0:
            log(f"  {requests} battle logs read, decks per bucket: {dict(sorted(per.items()))}")
    return col, per


def crawl_ladder(api: Api, n_players: int, log=print):
    col = Collector()
    players = []
    for path in ("/locations/global/pathoflegend/players", "/locations/global/rankings/players"):
        res = api.get(path, limit=n_players)
        if res and res.get("items"):
            players = res["items"]
            break
    if not players:
        log("  no ranking endpoint answered; skipping ladder decks")
        return col
    for i, p in enumerate(players[:n_players]):
        for battle in api.get(f"/players/{enc(p['tag'])}/battlelog") or []:
            for cards, trophies, mode, won, _ in decks_from_battle(battle):
                col.add(("top", tuple(cards)), cards, trophies, mode, won)
        if (i + 1) % 50 == 0:
            log(f"  {i + 1} top players read")
    return col


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-bucket", type=int, default=300, help="target decks per trophy bucket (regular)")
    ap.add_argument("--ladder", type=int, default=200, help="top players to read (0 = skip)")
    ap.add_argument("--max-requests", type=int, default=5000)
    ap.add_argument("--seed-tag", action="append", default=[], help="extra player tag to start crawling from")
    args = ap.parse_args(argv)
    key = os.environ.get("CLASH_ROYALE_API_KEY")
    if not key:
        sys.exit("set CLASH_ROYALE_API_KEY first (see the docstring)")
    api = Api(key)
    meta = {"fetched": time.strftime("%Y-%m-%d"), "buckets": BUCKETS}
    if args.ladder:
        print("ladder decks ...")
        n = crawl_ladder(api, args.ladder).dump(OUT_DIR / "ladder.json", meta | {"source": "top ladder"})
        print(f"  wrote {n} distinct decks to data/decks/ladder.json")
    print("regular decks across trophy ranges ...")
    col, per = crawl_regular(api, args.per_bucket, [t if t.startswith("#") else "#" + t for t in args.seed_tag],
                             args.max_requests)
    n = col.dump(OUT_DIR / "regular.json", meta | {"source": "regular matches", "per_bucket": dict(per)})
    print(f"  wrote {n} distinct decks to data/decks/regular.json  (per bucket: {dict(sorted(per.items()))})")


if __name__ == "__main__":
    main()
