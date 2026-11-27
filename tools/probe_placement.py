"""Measure where cards can be played, on the battle backend, and write rl/placement.json.

    python -I tools/probe_placement.py                 (about 5 minutes with 6 processes)
    python -I tools/probe_placement.py --edges         (then: partly placeable tiles, ~1 minute)

For each map, one card is tried on every tile of the 32x18 board (in the player's own view,
row 0 = its back row) with unlimited elixir. A tile is
  '#'  taken, and the unit appeared there
  'm'  taken, but the unit was put somewhere else (e.g. a troop asked for on the enemy side
       lands on the own front row)
  '.'  refused by the backend (the play is answered with a non-zero check code)
Maps, for each team:
  troop      Knight, all towers standing
  building   X-Bow, all towers standing
  pocket     Knight, both enemy princess towers down (they are knocked down with Rockets first)
The action mask (rl/env.py Encoder.placement) reads these maps; spells can go anywhere.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.engine import ARENA_H, EngineBattle, Player, backend_cmd  # noqa: E402

H, W, TILE = 32, 18, 1000
OUT = ROOT / "rl" / "placement.json"
OTHER = ["Archer", "Fireball", "Cannon", "Minions", "Giant", "Zap", "Musketeer", "Knight"]
# visit tiles spread out, so a building just placed doesn't sit on the next tiles tried
ORDER = sorted(((r, c) for r in range(H) for c in range(W)), key=lambda t: (t[0] % 4, t[1] % 4, t[0], t[1]))


class Tap:
    """The backend's output, keeping the check code of each play."""

    def __init__(self, f):
        self.f, self.codes = f, []

    def __iter__(self):
        return self

    def __next__(self):
        ln = self.f.readline()
        if not ln:
            raise StopIteration
        if ln.startswith("# cmd validate"):
            self.codes.append(int(ln.split()[3]))
        return ln


class ProbeBattle(EngineBattle):
    """A battle with unlimited elixir ("elixir 1")."""

    def __init__(self, deck0, deck1, seed=1):
        self.decks = (list(deck0), list(deck1))
        self.max_ticks = 20000
        self.proc = subprocess.Popen(backend_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.tick, self.over, self.crashed = 0, False, False
        self.players = [Player(), Player()]
        self.units, self.towers, self.tower_max, self.plays, self.refused = [], [], [], [], []
        self.sent, self.fx_target, self.dig_target = [[], []], {}, {}
        self.pending, self.played, self.holds, self.effects = [[], []], [[], []], [[], []], []
        lines = [f"seed {seed}", "elixir 1"]
        for t in (0, 1):
            lines.append(f"deck{t} " + ",".join(c.replace(" ", "+") for c in self.decks[t]))
        lines.append("run 0")
        self._send(lines)
        self.proc.stdout = Tap(self.proc.stdout)
        self._read()
        self.tower_max = [u.max_hp for u in self.towers]


def arena_y(team, row):
    y = row * TILE + TILE // 2
    return y if team == 0 else ARENA_H - y


class Prober:
    def __init__(self, team, card, deck, seed):
        self.team, self.card = team, card
        decks = (deck, OTHER) if team == 0 else (OTHER, deck)
        self.b = ProbeBattle(*decks, seed=seed)
        self.b.advance(100 - self.b.tick)

    def enemy_towers(self):
        e = 1 - self.team
        return self.b.towers[3 * e:3 * e + 3]

    def play(self, card, x, y):
        self.b._send([f"at {self.b.tick} play {self.team} {card.replace(' ', '+')} {x} {y}"])

    def bring(self, card):
        """Play other cards out of the way until `card` is in hand."""
        b = self.b
        for _ in range(120):
            if b.over:
                return False
            hand = b.players[self.team].hand
            if card in hand:
                return True
            other = next((h for h in hand if h not in ("-", "", card)), None)
            if other:
                self.play(other, 9000, arena_y(self.team, 0))
            b.advance(3)
        return False

    def attempt(self, r, c, fx=0.5, fy=0.5):
        for _ in range(6):                  # other codes than 0 / 19 were temporary (plays in flight)
            res = self.attempt1(r, c, fx, fy)
            if res is None or res["v"] in (0, 19):
                return res
            self.b.advance(10)
        return res

    def attempt1(self, r, c, fx=0.5, fy=0.5):
        """Play at (fx, fy) inside tile (r, c) of the player's view (0.5, 0.5 = its centre)."""
        b, t = self.b, self.team
        if not self.bring(self.card):
            return None
        b.proc.stdout.codes.clear()
        idx0, ids0 = list(b.players[t].idx), {u.id for u in b.units}
        x = int(c * TILE + fx * TILE)
        vy = int(r * TILE + fy * TILE)
        y = vy if t == 0 else ARENA_H - vy
        self.play(self.card, x, y)
        b.advance(1)
        if b.over:
            return None
        v = b.proc.stdout.codes[0] if b.proc.stdout.codes else -1
        if v != 0:
            return {"v": v}
        for _ in range(30):
            if b.players[t].idx != idx0:
                break
            b.advance(1)
            if b.over:
                return None
        else:
            return {"v": 0, "pos": None}
        for _ in range(15):
            new = [u for u in b.units if u.team == t and u.id not in ids0]
            if new:
                u = min(new, key=lambda u: math.hypot(u.x - x, u.y - y))
                return {"v": 0, "pos": [u.x, u.y], "d": math.hypot(u.x - x, u.y - y) / TILE}
            b.advance(1)
            if b.over:
                return None
        return {"v": 0, "pos": None}

    def knock_down_princesses(self):
        b = self.b
        for _ in range(400):
            if b.over or all(tw.hp <= 0 for tw in self.enemy_towers()[1:]):
                return not b.over
            for tw in self.enemy_towers()[1:]:
                if tw.hp > 0 and self.bring("Rocket"):
                    self.play("Rocket", tw.x, tw.y)
                    b.advance(1)
            b.advance(2)
        return False


def run(job):
    name, team, card, pocket = job
    t0 = time.time()
    tiles = [t for t in ORDER if not pocket or t[0] >= 15]
    out, p, seed = {}, None, 1
    while tiles and seed < 60:
        fresh = p is None or p.b.over or (not pocket and any(tw.hp <= 0 for tw in p.enemy_towers()))
        if fresh:
            if p is not None:
                p.b.close()
            p = Prober(team, card, [card, "Rocket"] * 4 if pocket else [card] * 8, seed)
            seed += 1
            if pocket and not p.knock_down_princesses():
                continue
        r, c = tiles[0]
        try:
            res = p.attempt(r, c)
        except OSError:
            p.b.over = True
            continue
        if res is None or (not pocket and any(tw.hp <= 0 for tw in p.enemy_towers())):
            continue
        out[(r, c)] = res
        tiles.pop(0)
    if p is not None:
        p.b.close()
    grid = []
    for r in range(H):
        row = ""
        for c in range(W):
            res = out.get((r, c))
            if res is None:
                row += "?"
            elif res["v"] != 0:
                row += "."
            elif res.get("pos") is None or res["d"] <= 1.6:
                row += "#"
            else:
                row += "m"
        grid.append(row)
    return name, team, grid, round(time.time() - t0, 1)


# points inside a tile tried when its centre is refused (fractions of a tile, the player's view)
INSETS = [(0.2, 0.5), (0.8, 0.5), (0.5, 0.2), (0.5, 0.8), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)]


def run_edges(job):
    """Refused tiles next to placeable ones: is part of the tile placeable? -> {"r,c": [fx, fy]}"""
    team, tiles = job
    out, p, seed = {}, None, 1
    todo = list(tiles)
    while todo and seed < 40:
        if p is None or p.b.over or any(tw.hp <= 0 for tw in p.enemy_towers()):
            if p is not None:
                p.b.close()
            p = Prober(team, "Knight", ["Knight"] * 8, seed)
            seed += 1
        r, c = todo[0]
        found, broke = None, False
        for fx, fy in INSETS:
            try:
                res = p.attempt(r, c, fx, fy)
            except OSError:
                p.b.over = True
                broke = True
                break
            if res is None:
                broke = True
                break
            if res["v"] == 0 and res.get("pos") is not None:
                px, py = res["pos"]
                vy = py if team == 0 else ARENA_H - py
                if int(px // TILE) == c and int(vy // TILE) == r:       # it landed inside this tile
                    found = [fx, fy]
                    break
        if broke:
            continue
        if found:
            out[f"{r},{c}"] = found
        todo.pop(0)
    if p is not None:
        p.b.close()
    return team, out


def edge_tiles(rows: list[str]) -> list:
    """Refused tiles of a troop map (row 0 = back row) with a placeable 4-neighbour."""
    out = []
    for r in range(H):
        for c in range(W):
            if rows[r][c] != ".":
                continue
            near = [(r + dr, c + dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= r + dr < H and 0 <= c + dc < W]
            if any(rows[a][b] == "#" for a, b in near):
                out.append((r, c))
    return out


def main_edges():
    """Add "edges" (partly placeable tiles) to an existing rl/placement.json."""
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    jobs = []
    for team in (0, 1):
        rows = doc[f"team{team}"]["troop"][::-1]
        tiles = edge_tiles(rows)
        for k in range(3):                          # three processes per team
            jobs.append((team, tiles[k::3]))
    found = {"team0": {}, "team1": {}}
    with Pool(6) as pool:
        for team, out in pool.imap_unordered(run_edges, jobs):
            found[f"team{team}"].update(out)
    for t in ("team0", "team1"):
        doc[t]["edges"] = dict(sorted(found[t].items(), key=lambda kv: tuple(map(int, kv[0].split(",")))))
        print(t, "partly placeable tiles:", doc[t]["edges"])
    doc["about_edges"] = ("edges: tiles whose centre is refused but a point inside them is taken for a troop that lands "
                          "in the tile: \"row,col\" -> [fx, fy], that point as fractions of the tile (player's view)")
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT)


def main():
    jobs = [(name, team, card, pocket) for team in (0, 1)
            for name, card, pocket in (("troop", "Knight", False), ("building", "Xbow", False), ("pocket", "Knight", True))]
    maps = {"team0": {}, "team1": {}}
    with Pool(6) as pool:
        for name, team, grid, secs in pool.imap_unordered(run, jobs):
            maps[f"team{team}"][name] = grid
            print(f"team {team} {name}: {secs} s", flush=True)
    doc = {"about": "Measured by tools/probe_placement.py. Rows in the player's own view (row 0 = its back row, "
                    "printed last below), columns = arena columns. '#' taken there, 'm' taken but moved, '.' refused.",
           **{t: {k: maps[t][k][::-1] for k in ("troop", "building", "pocket")} for t in ("team0", "team1")}}
    OUT.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main_edges() if "--edges" in sys.argv else main()
