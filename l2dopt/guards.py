"""Guards shared by pipeline.py, bootstrap.py and the refiners (trx2 / trx2_dev / trx3 / trx3_f1 / trnewton): degenerate
slots, out-of-memory batch shrinking, history lookups and checkpoint writes, transfer valuation.

On the normal path every helper gives the numbers of the code it replaced; it only changes what happens when a slot,
a batch or a topology is degenerate.
"""
import bisect, json, os, sys, traceback
import numpy as np


# ------------------------------------------------------------------ refiners: degenerate slots
def slot_error(log, what, k):
    log(f"  slot {k}: {what} failed, slot skipped:\n" + traceback.format_exc())


def empty_steps(R):
    """TR steps with no free coordinate: zero for every radius (the trial is the point itself, so it is rejected and
    the slot converges / hops)"""
    return np.zeros((len(R), 0))


def guard_solve(solve, log, n, R):
    """solve(b) -> (k, free, g, H, lam, steps, radii); a slot whose TR step fails (e.g. eigh of a NaN Hessian) gets
    zero steps instead of ending the run"""
    def g(b):
        try:
            return solve(b)
        except Exception:
            slot_error(log, "TR step", b[0])
            return b[0], np.zeros(n, bool), np.zeros(0), np.zeros((0, 0)), np.zeros(0), empty_steps(R), R
    return g


class LoopGuard:
    """backstop of a refiner main loop: log the traceback, clear the caller's caches, give up after `limit` failing
    iterations in a row (the final save still runs)"""
    def __init__(self, log, limit=5):
        self.log, self.limit, self.n, self.last = log, limit, 0, None

    def failed(self, it, *caches):
        self.n = self.n + 1 if self.last == it - 1 else 1
        self.last = it
        self.log(f"  ITERATION {it} FAILED ({self.n} in a row):\n" + traceback.format_exc())
        for c in caches:
            c.clear()
        return self.n >= self.limit


def lasers_on(x, PI, PHI):
    """False when every laser power is (numerically) off; True when the topology has no optimisable laser"""
    return not len(PI) or bool(np.isfinite(x[PI]).all() and x[PI].max() > 1e-6 * PHI.max())


def cap_label(s, head=48, tail=96):
    """hop / clone lineages append '+h<it>' / '+c<it>' forever: keep the source and the latest hops"""
    if len(s) <= head + tail + 16:
        return s
    return f"{s[:head]}..[{s.count('+h') + s.count('+c')} hops]..{s[-tail:]}"


class History:
    """FH: (it, F) appended in non-decreasing it; last(lo, hi) = the F of the last entry with lo <= it <= hi, i.e.
    `[f for i, f in FH if lo <= i <= hi][-1]` by bisection instead of a scan of the whole run"""
    def __init__(self):
        self.its, self.fs = [], []

    def append(self, item):
        self.its.append(item[0]); self.fs.append(item[1])

    def last(self, lo, hi):
        j = bisect.bisect_right(self.its, hi) - 1
        return self.fs[j] if j >= 0 and self.its[j] >= lo else None


class AppendDump:
    """json.dump(out, path) for a dict whose lists out[key] only grow (an entry is final once it is not the last one):
    entries are serialised once, so a checkpoint costs O(new entries). Same bytes as json.dump."""
    def __init__(self, *keys):
        self.cache = {k: [] for k in keys}

    def dump(self, out, path):
        o, parts = dict(out), {}
        for key, C in self.cache.items():
            L = out[key]
            C += [json.dumps(e) for e in L[len(C):len(L) - 1]]
            parts[key] = "[" + ", ".join(C + [json.dumps(e) for e in L[len(C):]]) + "]"
            o[key] = f"@@{key}@@"
        s = json.dumps(o)
        for key, p in parts.items():
            s = s.replace(json.dumps(f"@@{key}@@"), p, 1)
        with open(path + ".tmp", "w") as f:
            f.write(s)
        os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ out of device memory: halve the batch, redo the chunk
class Shrink:
    """per-name batch size, halved on a device OOM. The batch only sets the padding of a vmapped computation, so the
    values are the same; it stays at the configured size wherever that fits."""
    B = {}

    @classmethod
    def chunks(cls, name, B, N, fn, min_B=8, log=None):
        """fn(i, k, b) over consecutive chunks (rows i:i+k, padded to b) covering range(N)"""
        i = 0
        while i < N:
            b = min(B, cls.B.get(name, B))
            k = min(b, N - i)
            try:
                fn(i, k, b)
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e) or b <= min_B:
                    raise
                cls.B[name] = b // 2
                (log or (lambda *s: print(*s, file=sys.stderr, flush=True)))(
                    f"  out of device memory at batch {b} ({name}): retrying with {b // 2}")
                continue
            i += k


# ------------------------------------------------------------------ transfer valuation (pipeline.py, bootstrap.py)
def nan_inf(v):
    """scores: a NaN (degenerate point) ranks last, like an infeasible one"""
    v = np.asarray(v, float)
    return np.where(np.isnan(v), np.inf, v)


def fill_transfers(X, sp):
    """missing transferred parameters: 0 for periodic ones, else the lower bound"""
    from .space import PER
    return np.clip(np.where(np.isnan(X), np.where(sp.kind == PER, 0.0, sp.lo)[None], X), sp.lo, sp.hi)


def rescaled(ev, X, PI, lo, hi):
    """score of every row as is and with the lasers scaled so the worst power ratio sits on its limit (no laser above
    its cap). ev(X) -> (score, worst ratio). Returns the best score per row and its row."""
    s, r = ev(X)
    s = nan_inf(s)
    if not len(PI):
        return s, X
    cap = hi[PI].min() / np.maximum(X[:, PI].max(1), 1e-300)
    sc = np.minimum(1 / np.maximum(r, 1e-300), cap) * (1 - 1e-9)
    f = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)              # all lasers off / NaN powers: as is
    X2 = X.copy(); X2[:, PI] *= f[:, None]; X2 = np.clip(X2, lo, hi)
    s2 = nan_inf(ev(X2)[0])
    return np.minimum(s, s2), np.where((s2 < s)[:, None], X2, X)
