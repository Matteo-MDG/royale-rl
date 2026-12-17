"""Fit the when-to-search gate (rl/search_gate.py, user 2026-12-16) on logged searches: the "slog" of an
exam run with "L1" (tools/search_test.py arm gatelog, paused, every search done).

Per kind of search (tile / choice): a linear guess of the gain (the win chance the search's pick adds over
the network's move; 0 when it keeps it) from the decision's features, fit on half the games (ridge), judged
on the other half. The cut: the most searches skipped while the gain kept stays at least what the fixed
sureness cut (q0.9) keeps - same quality, fewer searches. Writes the gate file.
python -I tools/fit_search_gate.py <run.jsonl> <out gate.json>"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from rl.search_gate import FEATURES  # noqa: E402


MIN = 200


def load(path):
    by_kind = {"tile": [], "choice": []}
    for i, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        for kind, entries in (r.get("slog") or {}).items():
            for e in entries:
                if e.get("g") is not None:
                    by_kind[kind].append((i, e["f"], max(0.0, e["g"]), e["c"]))
    return by_kind


def fit(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return mu, sd, w, float(y.mean())


def guess(m, X):
    mu, sd, w, b = m
    return np.maximum(0.0, b + ((X - mu) / sd) @ w)


def main():
    global MIN
    src, out = sys.argv[1], sys.argv[2]
    MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 200     # (fewest logged searches per kind to fit on)
    data = load(src)
    res = {"features": list(FEATURES), "kinds": {}, "source": src}
    for kind, rows in data.items():
        if len(rows) < MIN:
            raise SystemExit(f"{kind}: only {len(rows)} logged searches - too few to fit")
        g = np.array([r[0] for r in rows])
        X = np.array([r[1] for r in rows], float)
        y = np.array([r[2] for r in rows], float)
        conf = np.array([-1.0 if r[3] is None else r[3] for r in rows])
        tr, va = (g % 2 == 0), (g % 2 == 1)              # (games apart: fit on one half, judge on the other)
        if tr.sum() < 20 or va.sum() < 20:               # (12-16: one game left a half empty - alternate searches then)
            idx = np.arange(len(g))
            tr, va = (idx % 2 == 0), (idx % 2 == 1)
            print(f"   ({kind}: too few games to split by game - alternate searches split instead)")
        m = fit(X[tr], y[tr])
        p = guess(m, X[va])
        yv, cv = y[va], conf[va]
        tot = yv.sum()
        q_skip = cv >= 0.9
        q_kept = yv[~q_skip].sum() / tot
        corr = float(np.corrcoef(p, yv)[0, 1]) if p.std() > 0 else 0.0
        best = None
        for cut in np.unique(np.quantile(p, np.linspace(0, 0.95, 96))):
            sk = p < cut
            kept = yv[~sk].sum() / tot
            if kept >= q_kept - 1e-12 and (best is None or sk.mean() > best[1]):
                best = (float(cut), float(sk.mean()), float(kept))
        if best is None:
            best = (0.0, 0.0, 1.0)
        print(f"{kind}: {len(rows)} searches ({tr.sum()} fit / {va.sum()} judged), gain per search {yv.mean():.4f}, "
              f"guess vs real gain correlation {corr:.2f}")
        print(f"   sureness cut 0.9: skips {100 * q_skip.mean():.0f}% of searches, keeps {100 * q_kept:.0f}% of the gain")
        print(f"   fitted gate:      skips {100 * best[1]:.0f}% of searches, keeps {100 * best[2]:.0f}% of the gain (cut {best[0]:.4f})")
        order = np.argsort(-np.abs(m[2]))[:5]
        print("   strongest features: " + ", ".join(f"{FEATURES[i]} {m[2][i]:+.4f}" for i in order))
        res["kinds"][kind] = {"mu": m[0].tolist(), "sd": m[1].tolist(), "w": m[2].tolist(), "b": m[3], "cut": best[0],
                              "judged": {"searches": int(va.sum()), "skip": best[1], "gain_kept": best[2],
                                         "q09_skip": float(q_skip.mean()), "q09_gain_kept": float(q_kept), "corr": corr}}
    # (the guard, user 2026-12-16: which network these searches were made by - the run's settings.json snapshot)
    from pathlib import Path
    from rl.search_gate import net_id
    st = Path(src).with_name("settings.json")
    snap = json.loads(st.read_text(encoding="utf-8")).get("snapshot") if st.is_file() else None
    res["net"] = net_id(snap) if snap else None
    print(f"fit on network: {res['net']['file'] if res['net'] else 'UNKNOWN (no settings.json snapshot next to the log)'}")
    json.dump(res, open(out, "w"), indent=1)
    print(f"gate written: {out}")


if __name__ == "__main__":
    main()
