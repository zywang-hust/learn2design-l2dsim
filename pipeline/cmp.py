"""Paired comparison of arms at matched wall-clock cutoffs (best verified feasible loss so far).

  python experiments/cmp.py results/experiments/TRX/X0 results/experiments/TRX/X1 ...  [--t 300,600,900,1800]
An arm is a path prefix: files <prefix>_<tid>.json (trnewton/trx output: hist checkpoints 'plain'; pipeline output: 'curve').
The first arm is the reference; per arm: mean, paired mean diff vs reference, its standard error, wins / ties / losses.
"""
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="+")
ap.add_argument("--t", default="300,600,900,1800")
ap.add_argument("--tids", default="", help="regex filter on tid")
a = ap.parse_args()
T = [float(v) for v in a.t.split(",")]


def curve(r):
    if "curve" in r:
        return [(t, v) for t, v in r["curve"]]
    pts = []
    for h in r["hist"]:
        if "plain" in h:
            v = [p for p in h["plain"] if p is not None]
            if v:
                pts.append((h["t"], min(v)))
    if r.get("final_plain") is not None:
        pts.append((r["secs"], r["final_plain"]))
    return pts


def at(c, t):
    v = [y for x, y in c if x <= t + 1e-6]
    return min(v) if v else np.nan


import re
data = {}
for arm in a.arms:
    d = {}
    for f in glob.glob(arm + "_*.json"):
        tid = f[len(arm) + 1:-5]
        if tid.endswith((".tr", ".starts")) or (a.tids and not re.search(a.tids, tid)):
            continue
        try:
            r = json.load(open(f))
        except Exception:
            continue
        d[tid] = curve(r)
    data[arm] = d
ref = a.arms[0]
common = sorted(set.intersection(*[set(d) for d in data.values()]))
print(f"{len(common)} common tids: {' '.join(common)}")
for t in T:
    print(f"--- t <= {t:g}s")
    R = np.array([at(data[ref][k], t) for k in common])
    for arm in a.arms:
        X = np.array([at(data[arm][k], t) for k in common])
        dd = X - R
        ok = np.isfinite(dd)
        se = dd[ok].std(ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan
        w, l = int((dd[ok] < -1e-4).sum()), int((dd[ok] > 1e-4).sum())
        print(f"{os.path.basename(arm):>14}: mean {np.nanmean(X):+.4f}  diff {np.nanmean(dd):+.4f} +- {se:.4f}  W/T/L {w}/{ok.sum() - w - l}/{l}")
if len(common) <= 40:
    print("--- per tid at", T[-1])
    for k in common:
        print(f"{k:>8}: " + "  ".join(f"{at(data[arm][k], T[-1]):+.4f}" for arm in a.arms))
