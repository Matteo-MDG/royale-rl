"""The one-time search test (user 2026-12-15): does searching at play time win more?

One snapshot plays the frozen stage-7 AI on the same games four ways ("arms"), both sides picking
as in the stage exams (@split0.1):

    plain    the network alone
    tile     + the tile search on every card it plays (rl/search.py TileSearch: its 8 likeliest
             tiles + 2 random ones, 4 copies each, 9 s on; a random tile only when clearly better)
    choice   + the move-choice search (ChoiceSearch: wait, save up, the ability or each card in hand,
             4 copies each, 15 s on) at every decision where a card or the ability can be used
    both     choice first, then the tile search places the card it plays

The same game number is the same battle start in every arm (seed, decks, side), so each arm is
compared with plain game by game (paired), which halves the noise of comparing two scores. The
games are one per deck pairing of the 27 families, spread evenly (balanced exam numbering). Arms
take turns in chunks, so a stop at any point leaves every arm with about the same games; each game
is written as it ends (experiments/search_test/<arm>.jsonl) and a rerun picks up where it stopped.

Run it with training stopped (it uses the whole PC and the GPU):

    python -I tools/search_test.py runs/run3/snap_029000.pt
    python -I tools/search_test.py --report            the results so far, no games played
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiments" / "search_test"
FROZEN = ROOT / "runs" / "snapshots" / "run3_stage7_passed_snap025450.pt"
TILE = "k8,c4,h180,p1,r2,z1,t4"          # (rl/search.py SearchConfig settings)
CHOICE = "c4,h300,z1,t4"


def families() -> str:
    """The stage exams' deck spec (the newest exam's, runs/run3/exam.jsonl)."""
    with (ROOT / "runs" / "run3" / "exam.jsonl").open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 200_000))
        last = [json.loads(ln) for ln in f.read().decode("utf-8", "replace").splitlines()[1:] if ln.startswith("{")][-1]
    return last["decks"]


def game_numbers(n_decks: int, games: int) -> list[int]:
    """`games` balanced-exam game numbers spread over all n*n deck pairings: pairing p is games 2p
    and 2p+1 (the examined deck at the bottom / top), the side alternating from pairing to pairing."""
    pairs = n_decks * n_decks
    picks = sorted({min(pairs - 1, int(i * pairs / games)) for i in range(games)})
    return [2 * p + (p % 2) for p in picks]


def score(r: dict) -> float:
    return 1.0 if r["won"] else 0.5 if r["draw"] else 0.0


def load(arm: str) -> dict[int, dict]:
    p = OUT / f"{arm}.jsonl"
    rows = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except ValueError:
                continue                            # (a line cut short when it was stopped)
            rows.setdefault(r["game"], r)
    return rows


SETTINGS_CLASH = 3                              # (exit code: never retried, nothing crashed)


def report(arms: list[str]) -> str:
    got = {a: load(a) for a in arms}
    out = []
    for a in arms:
        rows = list(got[a].values())
        if not rows:
            out.append(f"{a:7s} no games yet")
            continue
        s = sum(score(r) for r in rows) / len(rows)
        line = f"{a:7s} {len(rows):4d} games  {100 * s:5.1f}%  {sum(r['secs_wall'] for r in rows) / len(rows):6.0f} s/game"
        for k in ("search", "choice"):
            st = {}
            for r in rows:
                for kk, v in (r.get(k) or {}).items():
                    st[kk] = st.get(kk, 0) + v
            if st.get("searched"):
                line += (f"  {k}: {st['searched'] / len(rows):.0f}/game, moved {100 * st['moved'] / st['searched']:.0f}%,"
                         f" held back {100 * st.get('held', 0) / st['searched']:.0f}%, {st['seconds'] / st['searched']:.1f} s each")
                if st.get("stale"):
                    line += f", copies with a stale move {100 * st['stale'] / max(1, st.get('copies', 0)):.1f}%"
        lv = {}
        for r in rows:
            for kk, v in (r.get("live") or {}).items():
                lv[kk] = lv.get(kk, 0) + v
        if lv.get("searches"):
            line += (f"  live: {lv['searches'] / len(rows):.0f} thinking pauses/game, {lv['think_ticks'] / lv['searches'] / 20:.2f} s each, "
                     f"move no longer legal when ready {lv['late_illegal']}"
                     + (f", waits already over {lv['wait_over']}" if lv.get("wait_over") else "")
                     + (f", searches thrown away {lv['dropped']}" if lv.get("dropped") else "")
                     + (f", short waits not searched {lv['short']}" if lv.get("short") else "")
                     + (f", searches done early (held) {lv['early']}, late {lv['late']}" if lv.get("early") or lv.get("late") else "")
                     + (f", wanted card -> wait / save-up / ability {lv['card_to_wait']}, the other way {lv['wait_to_card']}"
                        if "card_to_wait" in lv else "")
                     + (f", one-batch decisions {lv['mix_batch'] / len(rows):.0f}/game" if lv.get("mix_batch") else ""))
        tg = {}
        for r in rows:
            for kk, v in (r.get("search") or {}).items():
                tg[kk] = tg.get(kk, 0) + v
        if tg.get("together"):
            n = tg["together"]
            line += (f"  together: {n / len(rows):.0f} batches/game, {tg['together_s'] / n:.1f} s each; another card's "
                     f"own tile search after {100 * tg.get('extra', 0) / n:.0f}% of them ({tg.get('extra_s', 0) / max(1, tg.get('extra', 0)):.1f} s each); "
                     f"{(tg['together_s'] + tg.get('extra_s', 0)) / n:.1f} s a searched decision in all")
        ah = {}
        for r in rows:
            for kk, v in (r.get("ahead") or {}).items():
                ah[kk] = ah.get(kk, 0) + v
        if ah.get("plans"):
            n = ah["plans"]
            line += (f"  ahead: {n / len(rows):.0f} plans/game ({100 * ah['moment'] / n:.0f}% aimed at a card becoming "
                     f"affordable), used {100 * ah['used'] / n:.0f}% (changed the move "
                     f"{100 * ah['changed'] / max(1, ah['used']):.0f}% of those; ended a wait {ah.get('woke', 0) / len(rows):.0f}/game); not used: opponent played "
                     f"{100 * ah['stale_opp'] / n:.0f}%, it played itself {100 * ah['stale_own'] / n:.0f}%, elixir off "
                     f"{100 * ah['stale_elixir'] / n:.0f}%, said wait while it waited {100 * ah.get('kept_waiting', 0) / n:.0f}%, "
                     f"no decision then {100 * ah['missed'] / n:.0f}%, illegal "
                     f"{100 * ah['illegal'] / n:.0f}%")
        out.append(line)
    base = got.get("plain", {})
    for a in arms:
        if a == "plain":
            continue
        common = sorted(set(base) & set(got[a]))
        if len(common) < 2:
            continue
        d = [score(got[a][g]) - score(base[g]) for g in common]
        m = sum(d) / len(d)
        se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
        out.append(f"{a} vs plain on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                   f"{100 * (m + 1.96 * se):+.1f})")
    for am, lv in (("aim", "live"), ("aim_tile", "live_tile"), ("aim_choice", "live_choice"),
                   ("trim", "live"), ("trim_choice", "live_choice"), ("aimtrim", "live"), ("aimtrim_choice", "live_choice"),
                   ("event", "live"), ("event_choice", "live_choice"), ("tog", "live"), ("all", "live"),
                   ("gate_live", "live"), ("gate_all", "all")):
        common = sorted(set(got.get(am, {})) & set(got.get(lv, {})))
        if len(common) >= 2:
            d = [score(got[am][g]) - score(got[lv][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            out.append(f"{am} vs {lv} on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): what " + ("searching from where the battle will be"
                       if am.startswith("aim_") or am == "aim" else "taking the thinking time off waits" if am.startswith("trim")
                       else "throwing a search away when the opponent plays a card" if am.startswith("event")
                       else "both searches in one batch" if am == "tog" else "all of it together" if am == "all"
                       else "skipping searches when the network is sure" if am.startswith("gate")
                       else "both of those") + " gives")
    for lv, paused in (("live", "both"), ("live_tile", "tile"), ("live_choice", "choice"),
                       ("aim", "both"), ("aim_tile", "tile"), ("aim_choice", "choice"),
                       ("trim", "both"), ("trim_choice", "choice"), ("aimtrim", "both"), ("aimtrim_choice", "choice"),
                       ("event", "both"), ("event_choice", "choice"), ("tog", "both"), ("all", "both"),
                       ("gate", "both"), ("conf", "both")):
        if not {lv, paused} <= set(arms):
            continue
        common = sorted(set(got[lv]) & set(got[paused]))
        if len(common) >= 2:
            d = [score(got[lv][g]) - score(got[paused][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            out.append(f"{lv} vs {paused} on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): what the battle going on during searches costs")
    if {"together", "both"} <= set(arms):
        common = sorted(set(got["together"]) & set(got["both"]))
        if len(common) >= 2:
            d = [score(got["together"][g]) - score(got["both"][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            out.append(f"together vs both on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): what one batch for both searches costs")
    if {"ahead", "both"} <= set(arms):
        common = sorted(set(got["ahead"]) & set(got["both"]))
        if len(common) >= 2:
            d = [score(got["ahead"][g]) - score(got["both"][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            out.append(f"ahead vs both on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): what searching ahead (live-game timing) gives up")
    for x, y, what in (("allc", "live_choice", "wait vs play alone with every timing option, against none"),
                       ("allc", "choice", "wait vs play alone with every timing option, against paused"),
                       ("all_noaim", "all", "leaving look-ahead out of everything"),
                       ("all_notrim", "all", "leaving trimmed waits out of everything"),
                       ("all_noevent", "all", "leaving thrown-away searches out of everything"),
                       ("all_notog", "all", "leaving the one batch out of everything"),
                       ("final", "tog", "look-ahead on top of the one batch"),
                       ("final", "all", "the chosen setup against everything on"),
                       ("final_short", "final", "skipping the search when the network wants a wait shorter than its thinking time"),
                       ("final_gate", "final", "skipping searches when the network is sure, on the chosen setup"),
                       ("final_gate_short", "final_short", "skipping searches when the network is sure, on the chosen setup"),
                       ("live", "both", "what the delay costs with no fixes"),
                       ("fix_seq", "live", "every fix, searches one after the other, against none"),
                       ("fix_tog", "live", "every fix, one batch, against none"),
                       ("fix_tog", "fix_seq", "one batch against one after the other"),
                       ("fix_mix", "fix_seq", "one batch only for a wanted card, against one after the other"),
                       ("mix_noskip", "fix_mix", "mixed with every decision searched, against skipping the sure ones"),
                       ("mix_noskip", "live", "mixed with every decision searched, against no fixes"),
                       ("mix_noskip", "both", "what the delay still costs, mixed, every decision searched"),
                       ("fix_gate", "fix_seq", "the fitted gate against the 0.9 sureness cut (in turn)"),
                       ("fix_gate", "fix_mix", "the fitted gate against the 0.9 sureness cut (mixed)"),
                       ("fix_gate", "live", "every fix with the gate, against none"),
                       ("fix_gate", "both", "what the delay still costs with the gate"),
                       ("fix_mix", "fix_tog", "one batch only for a wanted card, against always one batch"),
                       ("fix_mix", "live", "every fix, mixed, against none"),
                       ("fix_mix", "both", "what the delay still costs with every fix, mixed"),
                       ("fix_seq", "both", "what the delay still costs with every fix, one after the other"),
                       ("fix_tog", "both", "what the delay still costs with every fix, one batch"),
                       ("sharp_me", "both", "our side's picks in the copies sharpened (split 0.1)"),
                       ("sharp_both", "both", "both sides' picks in the copies sharpened (split 0.1)"),
                       ("sharp_both", "sharp_me", "the opponent's picks sharpened too"),
                       ("vary_fixed", "vary_none", "every fix, search times varying, look-ahead aimed at the average"),
                       ("vary_roll", "vary_fixed", "look-ahead aimed with the rolling estimate instead of the average"),
                       ("vary_roll", "vary_none", "every fix with the rolling estimate, against none"),
                       ("vary_avg", "vary_fixed", "the rolling average against the fixed average"),
                       ("final", "vary_avg", "the whole final setup (gate, mixed, rolling average, half) against the rolling average alone"),
                       ("final", "vary_none", "the whole final setup against no fixes"),
                       ("final", "both", "what varying real search times still cost with the whole final setup"),
                       ("final_r", "final", "the short-wait skip on the rolling average instead of the fixed time"),
                       ("final_nogate", "final_r", "the final setup with the gate off (searching every decision)"),
                       ("final_nogate", "final", "the gate off, against the first final run (fixed skip)"),
                       ("final_e", "final_r", "stale-search throwing added to the final setup"),
                       ("final_we", "final_r", "trimmed waits and stale-search throwing added to the final setup"),
                       ("final_we", "final_e", "trimmed waits on top of stale-search throwing"),
                       ("final_we", "both", "what real search times still cost, with them added"),
                       ("final_tile", "tile", "what real search times cost the tile search alone, with the final setup's fixes"),
                       ("final_choice", "choice", "what real search times cost wait vs play alone, with the final setup's fixes"),
                       ("final_tile_e", "final_tile", "stale-search throwing added to the tile search alone"),
                       ("final_choice_e", "final_choice", "stale-search throwing added to wait vs play alone"),
                       ("final_tile_we", "final_tile_e", "trimmed waits on top, tile search alone"),
                       ("final_choice_we", "final_choice_e", "trimmed waits on top, wait vs play alone"),
                       ("final_choice_we", "final_choice", "all three fixes, wait vs play alone"),
                       ("allc_again", "allc", "the 12-16 all-three-fixes run again"),
                       ("allc_gate", "allc", "all three fixes + the gate"),
                       ("allc_skip", "allc", "all three fixes + the short-wait skip"),
                       ("allc_vary", "allc", "all three fixes + drawn delays"),
                       ("allc_again", "live_choice", "all three fixes again, against none"),
                       ("final_tile", "plain", "the tile search alone in real time against no search"),
                       ("final_choice", "plain", "wait vs play alone in real time against no search"),
                       ("final", "final_tile", "adding wait vs play to the tile search, in real time"),
                       ("final", "final_choice", "adding the tile search to wait vs play, in real time"),
                       ("vary_avg", "vary_roll", "the rolling average against the rolling 85% time"),
                       ("vary_avg", "vary_none", "every fix with the rolling average, against none"),
                       ("vary_avg", "both", "what varying real search times still cost with the rolling average"),
                       ("vary_none", "both", "what varying real search times cost with no fixes"),
                       ("vary_roll", "both", "what varying real search times still cost with every fix")):
        common = sorted(set(got.get(x, {})) & set(got.get(y, {})))
        if len(common) >= 2:
            d = [score(got[x][g]) - score(got[y][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((v - m) ** 2 for v in d) / (len(d) - 1) / len(d))
            out.append(f"{x} vs {y} on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): {what}")
    if {"tile", "both"} <= set(arms):
        common = sorted(set(got["tile"]) & set(got["both"]))
        if len(common) >= 2:
            d = [score(got["both"][g]) - score(got["tile"][g]) for g in common]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            out.append(f"both vs tile on {len(common)} same games: {100 * m:+.1f} pts (95% {100 * (m - 1.96 * se):+.1f} to "
                       f"{100 * (m + 1.96 * se):+.1f}): what the move-choice search adds on top")
    for arm in arms:                            # (how sure the network was, and how often the search changed its move)
        for k, name in (("choice_sure", "wait vs play"), ("search_sure", "tile")):
            h = {}
            for r in got[arm].values():
                for kk, v in (r.get(k) or {}).items():
                    h[kk] = h.get(kk, 0) + v
            if not h.get("n") and not h.get("skip"):
                continue
            cells = [f"{i / 10:.1f}+: {h.get(f'cf{i}', 0)} ({100 * h.get(f'cm{i}', 0) / max(1, h.get(f'cf{i}', 0)):.0f}%)"
                     for i in range(10) if h.get(f"cf{i}")]
            out.append(f"{arm} {name}: {h.get('skip', 0)} skipped as sure, {h.get('n', 0)} searched - by how sure, searches "
                       f"(changed the move): " + ", ".join(cells))
    return "\n".join(out)


def gate_levels(arm: str = "conf", most: float = 0.10, least: int = 20) -> tuple[float, float]:
    """The sureness levels to skip at, from an arm's notes (sure_table): for each search, the lowest
    tenth t (0.5 to 0.9) at which the searches with the network at least t sure changed its move at
    most `most` of the time, over at least `least` of them; 0 (never skipped) if none."""
    rows = load(arm).values()
    res = []
    for k in ("choice_sure", "search_sure"):
        h = {}
        for r in rows:
            for kk, v in (r.get(k) or {}).items():
                h[kk] = h.get(kk, 0) + v
        lvl = 0.0
        for t in range(5, 10):
            n = sum(h.get(f"cf{i}", 0) for i in range(t, 10))
            m = sum(h.get(f"cm{i}", 0) for i in range(t, 10))
            if n >= least and m <= most * n:
                lvl = t / 10
                break
        res.append(lvl)
    return res[0], res[1]


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", nargs="?", help="the snapshot tested (runs/run3/snap_NNNNNN.pt)")
    ap.add_argument("--games", type=int, default=400, help="games per arm (one per deck pairing, spread)")
    ap.add_argument("--arms", default="plain,tile,choice,both")
    ap.add_argument("--chunk", type=int, default=32, help="games an arm plays before the next arm's turn")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--opponent", default=str(FROZEN),
                    help="the opponent's snapshot, or \"royalefish:<its model's path>\" (RoyaleFish at full strength)")
    ap.add_argument("--decks", default="",
                    help="the decks, as an exam's (default: the 27 families); \"vs:ours|.../theirs|...\" against RoyaleFish")
    ap.add_argument("--report", action="store_true", help="print the results so far and stop")
    ap.add_argument("--tile", default=TILE, help="the tile search's settings (rl/search.py SearchConfig)")
    ap.add_argument("--choice", default=CHOICE, help="the move-choice search's settings")
    ap.add_argument("--out", default=str(OUT), help="where the games are written (a smoke test: elsewhere)")
    ap.add_argument("--pick", default="split0.1",
                    help="how the tested snapshot picks its moves (rl/pick.py: split0.1, t0.3, ...); the opponent "
                         "stays at split0.1")
    ap.add_argument("--lead", type=int, default=55,
                    help="arm 'ahead': ticks its searches start before the moment (20 a second; solo: ~2.5 s of search)")
    ap.add_argument("--live-c", type=int, default=18, help="arm 'live': ticks a wait-vs-play search takes (solo 12-15: 0.9 s)")
    ap.add_argument("--live-t", type=int, default=32, help="arm 'live': ticks a tile search takes (solo 12-15: 1.6 s)")
    ap.add_argument("--live-b", type=int, default=0,
                    help="arms final_gate*/fix_tog: ticks a batch of both searches takes (0: the longer of --live-c / --live-t)")
    ap.add_argument("--vary-tog", action="store_true",
                    help="arms vary_fixed / vary_roll: both searches in one batch (else one after the other)")
    ap.add_argument("--fix-short", action="store_true",
                    help="arms fix_*: also skip the search when the network wants a wait shorter than its thinking time")
    ap.add_argument("--gate-levels", default="",
                    help="print the levels to skip at (wait vs play, tile) from that arm's notes, e.g. conf")
    ap.add_argument("--gate-c", type=float, default=0.0,
                    help="arms gate*: wait vs play skipped when the network is this sure (0: always searched)")
    ap.add_argument("--gate-t", type=float, default=0.0,
                    help="arms gate*: the tile search skipped when the network is this sure (0: always searched)")
    ap.add_argument("--other-side", action="store_true",
                    help="play the other seat of each deck pairing (game 2p+1-(p%%2)): with the first run, both seats")
    ap.add_argument("--first", type=int, default=0,
                    help="play only the first N of the --games numbers (the games the full test played first: "
                         "a follow-up check on the same battle starts)")
    ap.add_argument("--record", action="store_true",
                    help="write each battle for the viewer: <out>/viewer/<arm>/live (tools/viewer.py --run "
                         "<out>/viewer/<arm> --port 8766), every one kept (~1.3 MB a battle)")
    ap.add_argument("--after", type=int, default=0,
                    help="skip the first N of the --games numbers (a set apart from the test's games, e.g. to fit the "
                         "search gate on: tools/fit_search_gate.py)")
    ap.add_argument("--gate-mix", action="store_true",
                    help="arm fix_gate: one batch when the network wants a card (+together:mix), else in turn")
    ap.add_argument("--retry", type=int, default=5,
                    help="reruns after a crash (a GPU driver reset killed it at 7:00 AM 2026-12-15); "
                         "each crash is noted in <out>/crashes.log")
    a = ap.parse_args(argv)
    if a.snapshot and not a.report:
        # (guard, 12-17: --games 338 on 13 decks played 169 - one game per deck pairing - with no word)
        n_decks = len((a.decks or families()).partition(":")[2].partition("/")[0].split("|"))
        if a.games > n_decks * n_decks:
            print(f"--games {a.games}: these {n_decks} decks have {n_decks * n_decks} pairings, one game each (the "
                  f"side alternating from pairing to pairing): at most {n_decks * n_decks} games", file=sys.stderr)
            sys.exit(SETTINGS_CLASH)            # (a refusal: never retried)
    if a.retry > 0 and a.snapshot and not a.report:
        import subprocess
        args = list(sys.argv[1:] if argv is None else argv) + ["--retry", "0"]
        for n in range(a.retry + 1):
            code = subprocess.call([sys.executable, "-I", str(Path(__file__).resolve())] + args)
            if code == 0:
                return
            if code == SETTINGS_CLASH:
                sys.exit(code)                  # (a refusal, not a crash: retrying can't help)
            note = f"{time.strftime('%Y-%m-%d %I:%M %p')} crashed (exit code {code}), run {n + 1} of {a.retry + 1}"
            print(note, flush=True)
            Path(a.out).mkdir(parents=True, exist_ok=True)
            with (Path(a.out) / "crashes.log").open("a", encoding="utf-8") as f:
                f.write(note + "\n")
            time.sleep(60)  # (let the driver settle before the GPU is used again)
        sys.exit(f"gave up after {a.retry + 1} crashes: see {Path(a.out) / 'crashes.log'}")
    OUT = Path(a.out)
    arms = a.arms.split(",")
    tile, choice = "+search:" + a.tile, "+choice:" + a.choice
    specs = {"plain": "", "tile": tile, "choice": choice, "both": choice + tile}
    if "live" in arms:                          # (both searches, the battle going on while they run: solo timing)
        specs["live"] = choice + tile + f"+live:c{a.live_c},t{a.live_t}"
    if "live_tile" in arms:                     # (each search alone, the battle going on while it runs: user 12-15)
        specs["live_tile"] = tile + f"+live:t{a.live_t}"
    if "live_choice" in arms:
        specs["live_choice"] = choice + f"+live:c{a.live_c}"
    # (the live arms with the searches looking ahead from where the battle will be when their move
    # lands: user 2026-12-15, "+live:...,a1" in rl/exam.py)
    if "aim" in arms:
        specs["aim"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},a1"
    if "aim_tile" in arms:
        specs["aim_tile"] = tile + f"+live:t{a.live_t},a1"
    if "aim_choice" in arms:
        specs["aim_choice"] = choice + f"+live:c{a.live_c},a1"
    # (the live arms with a searched wait counting from when its search began - the thinking time
    # taken off it: user 2026-12-16, "+live:...,w1"; "aimtrim": with the look-ahead as well)
    if "trim" in arms:
        specs["trim"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},w1"
    if "trim_choice" in arms:
        specs["trim_choice"] = choice + f"+live:c{a.live_c},w1"
    if "aimtrim" in arms:
        specs["aimtrim"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},a1,w1"
    if "aimtrim_choice" in arms:
        specs["aimtrim_choice"] = choice + f"+live:c{a.live_c},a1,w1"
    # (user 2026-12-16: a search thrown away when the opponent plays a card while it thinks, "e1";
    # "tog": both searches in one batch, so a card play waits for the longer of the two, not both;
    # "all": everything - one batch, look-ahead, trimmed waits, thrown-away searches)
    # (user 2026-12-16: search only when the network isn't sure. "conf" = "both", noting how sure the
    # network was at each search and whether the search changed its move; "gate*": the searches
    # skipped at --gate-c / --gate-t - paused, live, and live with every timing option)
    gc = f",q{a.gate_c:g}" if a.gate_c > 0 else ""
    gt = f",q{a.gate_t:g}" if a.gate_t > 0 else ""
    if "conf" in arms:
        specs["conf"] = choice + tile
    if "gate" in arms:
        specs["gate"] = choice + gc + tile + gt
    if "gate_live" in arms:
        specs["gate_live"] = choice + gc + tile + gt + f"+live:c{a.live_c},t{a.live_t}"
    if "gate_all" in arms:
        specs["gate_all"] = choice + gc + tile + gt + f"+together:+live:c{a.live_c},t{a.live_t},a1,w1,e1"
    if "event" in arms:
        specs["event"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},e1"
    if "event_choice" in arms:
        specs["event_choice"] = choice + f"+live:c{a.live_c},e1"
    if "tog" in arms:
        specs["tog"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t}"
    if "all" in arms:
        specs["all"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},a1,w1,e1"
    # (user 2026-12-16: does an option only help with the others on? "allc": wait vs play alone with
    # look-ahead, trimmed waits and thrown-away searches; "all_no*": "all" with one of its four left out)
    if "allc" in arms:
        specs["allc"] = choice + f"+live:c{a.live_c},a1,w1,e1"
    if "allc_again" in arms:                    # (12-17 user: the 12-16 84.4% run again - luck or real?)
        specs["allc_again"] = choice + f"+live:c{a.live_c},a1,w1,e1"
    # (12-17 user: which final-setup part cancels the three fixes' gain - one added to allc at a time)
    if "allc_gate" in arms:
        specs["allc_gate"] = choice + ",G1" + f"+live:c{a.live_c},a1,w1,e1"
    if "allc_skip" in arms:
        specs["allc_skip"] = choice + f"+live:c{a.live_c},a1,w1,e1,s1"
    if "allc_vary" in arms:                     # (drawn delays, look-ahead aimed by the rolling average as in the final setup)
        specs["allc_vary"] = choice + f"+live:c{a.live_c},a1,w1,e1,v1,r1"
    if "all_noaim" in arms:
        specs["all_noaim"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},w1,e1"
    if "all_notrim" in arms:
        specs["all_notrim"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},a1,e1"
    if "all_noevent" in arms:
        specs["all_noevent"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},a1,w1"
    if "all_notog" in arms:
        specs["all_notog"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},a1,w1,e1"
    # (user 2026-12-16: "final" = the chosen setup, one batch + look-ahead (trimmed waits and thrown-away
    # searches off); "final_short": the search skipped when the network wants a wait shorter than its thinking time)
    if "final" in arms:
        specs["final"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},a1"
    if "final_short" in arms:
        specs["final_short"] = choice + tile + f"+together:+live:c{a.live_c},t{a.live_t},a1,s1"
    # (user 2026-12-16: "final_gate*": the chosen setup with the searches skipped when the network is sure
    # (--gate-c / --gate-t); "fix_seq" / "fix_tog": every kept fix - look-ahead, the sure skip, the
    # short-wait skip with --fix-short - at the measured thinking times (--live-c/t/b), the searches one
    # after the other / in one batch; the baseline at those times is "live")
    lb = f",b{a.live_b}" if a.live_b > 0 else ""
    fs = ",s1" if a.fix_short else ""
    fs2 = ",s2" if a.fix_short else ""            # (12-17: the skip on the rolling guesses - the final_r/e/we arms)
    if "final_gate" in arms:
        specs["final_gate"] = choice + gc + tile + gt + f"+together:+live:c{a.live_c},t{a.live_t}{lb},a1"
    if "final_gate_short" in arms:
        specs["final_gate_short"] = choice + gc + tile + gt + f"+together:+live:c{a.live_c},t{a.live_t}{lb},a1,s1"
    if "fix_seq" in arms:
        specs["fix_seq"] = choice + gc + tile + gt + f"+live:c{a.live_c},t{a.live_t},a1{fs}"
    if "fix_tog" in arms:
        specs["fix_tog"] = choice + gc + tile + gt + f"+together:+live:c{a.live_c},t{a.live_t}{lb},a1{fs}"
    if "gatelog" in arms:                       # (user 2026-12-16: every search logged, paused - the gate's data)
        specs["gatelog"] = choice + ",L1" + tile + ",L1"
    if "fix_gate" in arms:                      # (the fixes with the fitted gate instead of the 0.9 cut)
        gm = "+together:mix" if a.gate_mix else ""
        specs["fix_gate"] = choice + ",G1" + tile + ",G1" + f"{gm}+live:c{a.live_c},t{a.live_t}{lb if gm else ''},a1{fs}"
    if "mix_noskip" in arms:                    # (user 2026-12-16 7:25 PM: mixed, no 0.9 sureness skip - a single live game)
        specs["mix_noskip"] = choice + tile + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs}"
    if "fix_mix" in arms:                       # (user 2026-12-16: one batch only when the network wants a card)
        specs["fix_mix"] = choice + gc + tile + gt + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs}"
    # (solo timing as a real game would search: with 2 helper processes, rl/search_pool.py; 12-15:
    # tile 1.07 -> 0.62 s, wait vs play 0.68 -> 0.50 s)
    if "both_p2" in arms:
        specs["both_p2"] = choice + tile + "+procs:2"
    if "together_p2" in arms:
        specs["together_p2"] = choice + tile + "+together:+procs:2"
    # (user 2026-12-16: the copies' picks sharpened as real play picks - split 0.1 for card and tile -
    # for our side only ("sharp_me") or both sides ("sharp_both"); paused, both searches, vs "both")
    if "sharp_me" in arms:
        specs["sharp_me"] = choice + ",m0.1" + tile + ",m0.1"
    if "sharp_both" in arms:
        specs["sharp_both"] = choice + ",m0.1,o0.1" + tile + ",m0.1,o0.1"
    # (user 2026-12-16: each search's thinking time drawn from measured ones, ROYALE_THINK_TIMES - "vary_none":
    # no fixes; "vary_fixed": every kept fix, look-ahead aimed at the average times (--live-c/t/b);
    # "vary_roll": the same aimed with the rolling estimate, rl/think_clock.py)
    vt, vb = ("+together:", lb) if a.vary_tog else ("", "")
    if "vary_none" in arms:
        specs["vary_none"] = choice + tile + f"+live:c{a.live_c},t{a.live_t},v1"
    if "vary_fixed" in arms:
        specs["vary_fixed"] = choice + gc + tile + gt + f"{vt}+live:c{a.live_c},t{a.live_t}{vb},a1{fs},v1"
    if "final" in arms:                         # (user 2026-12-16 9:45 PM: everything kept, together)
        specs["final"] = choice + ",G1" + tile + ",G1" + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs},v1,r1"
    if "final_r" in arms:                       # (12-17: "final" again after the short-wait skip went on the rolling average)
        specs["final_r"] = choice + ",G1" + tile + ",G1" + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs2},v1,r1"
    if "final_nogate" in arms:                  # (12-17 user: the final setup with the gate off for both searches - vs final_r)
        specs["final_nogate"] = choice + tile + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs2},v1,r1"
    if "final_e" in arms:                       # (12-17: + stale-search throwing only - trimmed waits double-count with look-ahead)
        specs["final_e"] = choice + ",G1" + tile + ",G1" + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs2},v1,r1,e1"
    if "final_we" in arms:                      # (user 12-17 ~2:45 AM: + trimmed waits and stale-search throwing -
        # wait vs play alone with look-ahead + both: 84.4% at 0.5 s, each alone ~73%)
        specs["final_we"] = choice + ",G1" + tile + ",G1" + f"+together:mix+live:c{a.live_c},t{a.live_t}{lb},a1{fs2},v1,r1,w1,e1"
    if "final_tile" in arms:                    # (user 12-16 ~11:55 PM: the final setup with one search alone)
        specs["final_tile"] = tile + ",G1" + f"+live:t{a.live_t},a1{fs},v1,r1"
    for x_, w_ in (("e", ",e1"), ("we", ",w1,e1")):  # (12-17: each search alone + stale-search throwing / + trimmed waits)
        if f"final_tile_{x_}" in arms:
            specs[f"final_tile_{x_}"] = tile + ",G1" + f"+live:t{a.live_t},a1{fs},v1,r1{w_}"
        if f"final_choice_{x_}" in arms:
            specs[f"final_choice_{x_}"] = choice + ",G1" + f"+live:c{a.live_c},a1{fs},v1,r1{w_}"
    if "final_choice" in arms:
        specs["final_choice"] = choice + ",G1" + f"+live:c{a.live_c},a1{fs},v1,r1"
    if "vary_avg" in arms:                      # (12-16 7 PM: the rolling estimate aimed at the average of the last 100)
        specs["vary_avg"] = choice + gc + tile + gt + f"{vt}+live:c{a.live_c},t{a.live_t}{vb},a1{fs},v1,r1"
    if "vary_roll" in arms:
        specs["vary_roll"] = choice + gc + tile + gt + f"{vt}+live:c{a.live_c},t{a.live_t}{vb},a1{fs},v1,r1"
    if "together" in arms:                      # (both searches in one batch of copies: rl/search.choose_together)
        specs["together"] = choice + tile + "+together:"
    if "ahead" in arms:                         # (both searches, run ahead of the moments a card becomes affordable: rl/ahead.py)
        specs["ahead"] = choice + tile + f"+ahead:L{a.lead}"
    if a.report:
        print(report(arms))
        return
    if a.gate_levels:
        print(*gate_levels(a.gate_levels))
        return
    if not a.snapshot:
        ap.error("give the snapshot to test, or --report")
    from rl.exam import _run_games
    decks = a.decks or families()
    # (the decks the tested player draws from: "vs:" names both sides', its own first)
    numbers = game_numbers(len(decks.partition(":")[2].partition("/")[0].split("|")), a.games)
    if a.other_side:                              # (12-17: the same pairings, the tested player in the other seat)
        numbers = [n ^ 1 for n in numbers]
    # (RoyaleFish picks its moves its own way: no pick after its name)
    opponent = a.opponent if a.opponent.startswith("royalefish:") else a.opponent + "@split0.1"
    if a.after:
        numbers = numbers[a.after:]
    if a.first:
        numbers = numbers[:a.first]
    OUT.mkdir(parents=True, exist_ok=True)
    meta = OUT / "settings.json"
    want = {"snapshot": str(Path(a.snapshot).resolve()), "opponent": a.opponent, "decks": decks, "specs": specs}
    if a.pick != "split0.1":
        want["pick"] = a.pick                     # (older test folders, all split0.1, have no "pick")
    if meta.exists():
        # (a folder keeps its arms: a new arm may join it; an arm already there must keep its spec,
        # and the rest - snapshot, opponent, decks, pick - must match. 12-15: adding an arm was
        # refused, and the refusal was retried as a crash 6 times)
        have = json.loads(meta.read_text(encoding="utf-8"))
        clash = [k for k in want if k != "specs" and have.get(k) != want[k]] + [k for k in ("pick",) if k in have and k not in want]
        clash += [f"arm {k}" for k, v in want["specs"].items() if k in have.get("specs", {}) and have["specs"][k] != v]
        if clash:
            print(f"{OUT} holds a test with other settings ({meta}: {', '.join(clash)}): move it away first", file=sys.stderr)
            sys.exit(SETTINGS_CLASH)
        want["specs"] = have.get("specs", {}) | want["specs"]
    meta.write_text(json.dumps(want, indent=1), encoding="utf-8")
    while True:
        played = False
        for arm in arms:
            have = load(arm)
            todo = [g for g in numbers if g not in have][:a.chunk]
            if not todo:
                continue
            played = True
            t0 = time.time()
            with (OUT / f"{arm}.jsonl").open("a", encoding="utf-8") as f:
                def keep(r, f=f, t=[t0]):
                    now = time.time()
                    # (wall seconds per game: the chunk's time shared out as its games end)
                    f.write(json.dumps(r | {"secs_wall": round((now - t[0]) * min(a.workers, len(todo)), 1)}) + "\n")
                    f.flush()
                    t[0] = now
                if a.record:                    # (the workers this starts write their battles there)
                    os.environ["EXAM_RECORD"] = str(OUT / "viewer" / arm / "live")
                _run_games(str(Path(a.snapshot).resolve()) + "@" + a.pick + specs[arm], opponent, decks,
                           todo, a.workers, balanced=True, on_row=keep)
            print(time.strftime("%I:%M %p"), f"{arm}: {len(todo)} games in {time.time() - t0:.0f} s", flush=True)
            print(report(arms), flush=True)
        if not played:
            break
    print("done")


if __name__ == "__main__":
    main()
