"""End-to-end pipeline, one topology, one wall-clock budget (everything timed: transfer, compile, halving, refine).

  python experiments/pipeline.py h1-01 --out results/h1-01.json      # defaults = the frozen E43 configuration

1. pools (diverse rule): for each "name:per:thr", donors with own loss < thr, the best `per` per donor topology, plus
   the target's own designs, x 8 symmetry frames; missing parameters at the lower bound; every transfer valued as is
   and with the lasers scaled onto the power limit (the better feasible counts); the best `ntop` per pool; starts
   shared by several pools descend once.
2. successive halving: all pools in one batch, scale-aware Adam (lr 0.1, penalty at 0.999 of the thresholds),
   stage 0 = every start for 300 steps, then the best K of *each pool* go on (plan); delta by GPU probes (probe.py),
   bisection once, tracking every 2 blocks.
3. merge: the best k distinct endpoints over all pools.
4. trust-region Newton (trx2.py refine, subprocess) until the budget is used; every 300 iterations the points are
   re-verified (exact rescale + plain simulator) and the best verified point per start is kept.
The time curve (best verified feasible sensitivity_loss vs wall clock since start) is written to --out.
"""
import argparse, json, os, subprocess, sys, time
T0 = time.time()
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", ""):     # halves compile time, same kernel speed
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0").strip()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multiprocessing
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pipeline.probe import Probes
from l2dopt import guards as _G
_G.Shrink.B.clear()          # submission.py runs this file in-process once per task: batch sizes start from the configured ones

ap = argparse.ArgumentParser()
ap.add_argument("tid")
ap.add_argument("--lib", default="data/donors/l2dsim-donors-11569.npz")
ap.add_argument("--budget", type=float, default=1200)
ap.add_argument("--pools", default="dx:10:0,d1:3:0.1", help="name:per:thr,...")
ap.add_argument("--ntop", type=int, default=4096, help="starts per pool (best transferred score)")
ap.add_argument("--plan", default="128:1000,32:2000,16:4000", help="per-pool K:steps after stage 0 (all starts, --steps0)")
ap.add_argument("--steps0", type=int, default=300)
ap.add_argument("--k", type=int, default=6, help="endpoints refined by trust-region Newton")
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--select", default="loss", help="refine starts: loss = the best k distinct halving endpoints; "
                "g = among the best --cand distinct endpoints, the k with the highest optical gain G (E24)")
ap.add_argument("--cand", type=int, default=16)
ap.add_argument("--out", required=True)
ap.add_argument("--starts-out", help="optional path for the selected fixed starts")
ap.add_argument("--reserve", type=int, default=0, help="extra distinct endpoints written after the k refine starts (trx2 --pool)")
ap.add_argument("--tr-script", default="pipeline/refine.py", help="trust-region Newton refiner script")
ap.add_argument("--tr-args", default="--vscan 1 --clone 0.021:0.01:0.03:300:1:3 --bnd 2 --gmin 1e-15 --fdh 1e-4 --clonefix 1 --hop 0.3:30:200:1e-6:1",
                help="extra refine arguments (one string); defaults match the final submission configuration")
a = ap.parse_args()
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if a.lib and not os.path.isabs(a.lib):                 # repo-relative, so the script runs from any cwd
    a.lib = os.path.join(W, a.lib)
S = json.load(open(f"{W}/data/specs/{a.tid}.json"))
spec, pairs, topo = S["problem_spec"], S["pairs"], S["problem_spec"]["params"]["topology"]
lo, hi = (np.asarray(b, float) for b in S["bounds"])
POOLS = [(p.split(":")[0], int(p.split(":")[1]), float(p.split(":")[2])) for p in a.pools.split(",")]
log = lambda *s: print(f"[{time.time() - T0:7.1f}s]", *s, flush=True)
curve = []          # (t, best verified feasible score, stage)


def note(v, stage):
    b = min([c[1] for c in curve] + [np.inf])
    if v < b:
        curve.append((time.time() - T0, float(v), stage))


def transfer_chunk(ids):
    from l2dopt.donors import Library
    from l2dopt import symmetry as sym
    L = Library(*([a.lib] if a.lib else []))
    coupled = {p[0][0]: p for p in pairs if isinstance(p[0], (list, tuple))}
    cache, out = {}, []
    for d in ids:
        dp = L.pairs(d, coupled)
        key0 = (str(L.topo[d]), tuple(map(str, dp)))
        for g in range(8):
            k = key0 + (g,)
            if k not in cache:
                cache[k] = sym.build_transfer(L.topo[d], dp, g, topo, pairs)
            out.append(sym.apply_transfer(cache[k], L.x(d)))
    return np.stack(out)


if __name__ != "__main__":
    sys.exit()
# ---------------------------------------------------------------- 1. donors and transfers (CPU, before jax)
from l2dopt.donors import Library
L = Library(*([a.lib] if a.lib else []))
T = np.asarray(L.topo)
own = np.where(T == topo)[0]
pool_donors = {}
for name, per, thr in POOLS:
    sel = []
    for tp in np.unique(T[L.loss < thr]):
        ids = np.where((T == tp) & (L.loss < thr))[0]
        sel.extend(ids[np.argsort(L.loss[ids])[:per]])
    sel.extend(own[np.argsort(L.loss[own])[:per]])
    pool_donors[name] = np.unique(sel)
ids = np.unique(np.concatenate(list(pool_donors.values())))
# fork: the workers need the parsed args (spawn / forkserver re-run this script, which exits when not __main__)
with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as ex:
    X = np.concatenate(list(ex.map(transfer_chunk, [c for c in np.array_split(ids, a.workers * 4) if len(c)])))
donor = np.repeat(ids, 8)
log(f"{a.tid} {topo}: own designs in library {len(own)}; donors {len(ids)} -> {len(X)} transfers; "
    + "  ".join(f"{k}: {len(v)} donors" for k, v in pool_donors.items()))

# ---------------------------------------------------------------- 2. value transfers
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import l2dsim
from l2dsim.core import HARD, SOFT, DET
from l2dsim.model import squashed_relu_penalty
from l2dopt.space import Space, PER
sp = Space(pairs, (lo, hi))
n = sp.n
sim = l2dsim.build(spec, pairs)
PI = np.array([i for i, p in enumerate(sp.props) if p == "power"], dtype=int)
X = _G.fill_transfers(X, sp)


def ev(x):
    _, aux = sim.loss_and_aux(x)
    pv = aux["power_values"]
    r = jnp.maximum(jnp.maximum(jnp.max(pv["hard"]) / HARD, jnp.max(pv["soft"]) / SOFT), jnp.max(pv["detector"]) / DET)
    return jnp.where(aux["is_feasible"], aux["sensitivity_loss"], jnp.inf), r


evb = jax.jit(jax.vmap(ev))


def batched(f, Z, B=2048, name="ev"):
    """f over rows of Z in batches of B (padded with the last row); B halves on a device OOM (same values)"""
    outs = []

    def chunk(i, k, b):
        zb = Z[i:i + k]
        if k < b:
            zb = np.concatenate([zb, np.repeat(zb[-1:], b - k, 0)])
        outs.append([np.asarray(t)[:k] for t in f(jnp.asarray(zb))])
    _G.Shrink.chunks(name, B, len(Z), chunk, log=log)
    return [np.concatenate([o[j] for o in outs]) for j in range(len(outs[0]))]


sv, Xb = _G.rescaled(lambda X_: batched(evb, X_), X, PI, lo, hi)
mem = []
for pi, (name, per, thr) in enumerate(POOLS):
    m = np.where(np.isin(donor, pool_donors[name]))[0]
    m = m[np.argsort(sv[m], kind="stable")][:a.ntop]
    mem.append(m)
    log(f"pool {name}: {len(m)} starts, best transferred {sv[m].min():.4f}, feasible {np.isfinite(sv[m]).mean():.2f}")
# a start can be in several pools; it is descended once (Adam is deterministic, so a duplicate would only repeat it)
uidx = np.unique(np.concatenate(mem))
Xs = Xb[uidx]
pos = np.full(len(X), len(X))
for m in mem:
    pos[m] = np.minimum(pos[m], np.arange(len(m)))
rank = pos[uidx]                    # best transferred-score rank over the pools (ntop replay: a smaller ntop keeps rank < ntop)
member = np.stack([np.isin(uidx, m) for m in mem], 1)          # (starts, pools)
log(f"{len(uidx)} distinct starts over {sum(map(len, mem))} pool slots")
note(np.min(sv), "transfer")

# ---------------------------------------------------------------- 3. successive halving (all pools in one batch)
GRID = np.logspace(-10, np.log10(0.3), 12)
TOL, LR, BLOCK = 0.01, 0.1, 100


def fz(z):
    _, aux = sim.loss_and_aux(sp.to_x(z))
    pv = aux["power_values"]
    pen = sum(jnp.sum(squashed_relu_penalty(pv[k], th * (1 - 1e-3))) for k, th in (("hard", HARD), ("soft", SOFT), ("detector", DET)))
    l = aux["sensitivity_loss"] + pen
    s = jnp.where(aux["is_feasible"], aux["sensitivity_loss"], jnp.inf)
    return jnp.where(jnp.isfinite(l), l, 1e3), s


val = jax.jit(jax.vmap(fz))


PR = Probes(fz, sp.project, n, GRID)        # perturbations built on the GPU (experiments/probe.py); same deltas as before


def measure_bisect(Z):
    return PR.bisect(Z, batched(val, Z, 4096, "val")[0], TOL)


def track(Z, D):
    return PR.track(Z, D, batched(val, Z, 4096, "val")[0], TOL)


g1 = jax.vmap(jax.value_and_grad(lambda w, z0, d: fz(z0 + d * w), has_aux=True))


@jax.jit
def run(z0, d):
    def step(c, t):
        w, m, v, bs, bz = c
        (l, s), g = g1(w, z0, d)
        g = jnp.where(jnp.isfinite(g), g, 0)
        z = jax.vmap(sp.project)(z0 + d * w)
        imp = s < bs
        bs = jnp.where(imp, s, bs); bz = jnp.where(imp[:, None], z, bz)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        w = w - LR * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-30)
        return (w, m, v, bs, bz), None
    w0 = jnp.zeros_like(z0)
    c = (w0, w0, w0, jnp.full(z0.shape[0], jnp.inf), z0)
    c, _ = jax.lax.scan(step, c, jnp.arange(1, BLOCK + 1, dtype=jnp.float64))
    w, _, _, bs, bz = c
    return jax.vmap(sp.project)(z0 + d * w), bs, bz


def run_all(Z, D):
    """one block on all points: the big stage-0 chunk, then the next power of two >= len(Z) (a 32-point stage padded to
    256 costs 8x per step; one compile per stage size is ~6 s)"""
    C = a.chunk if len(Z) > 256 else max(16, 1 << (len(Z) - 1).bit_length())
    outs = []

    def chunk(i, k, C):
        zb, db = Z[i:i + k], D[i:i + k]
        if k < C:
            zb = np.concatenate([zb, np.repeat(zb[-1:], C - k, 0)]); db = np.concatenate([db, np.repeat(db[-1:], C - k, 0)])
        o = run(jnp.asarray(zb), jnp.asarray(db))
        outs.append([np.asarray(t)[:k] for t in o])
    _G.Shrink.chunks("run", C, len(Z), chunk, log=log)       # C halves on a device OOM (same values)
    return [np.concatenate([o[j] for o in outs]) for j in range(3)]


Z = sp.to_z(Xs)
best = _G.nan_inf(batched(val, Z, 4096, "val")[1])
bestz = Z.copy()
plan = [(None, a.steps0)] + [tuple(map(int, s.split(":"))) for s in a.plan.split(",")]
th = dict(measure=0.0, descent=0.0)
cut = None          # (stage, block) where the halving stopped for the budget
for si, (K, steps) in enumerate(plan):
    if cut:
        break
    if si > 0:
        keep = np.unique(np.concatenate([np.where(member[:, p])[0][np.argsort(best[member[:, p]], kind="stable")[:K]]
                                         for p in range(len(POOLS))]))
        Z, best, bestz, member, D, rank = Z[keep], best[keep], bestz[keep], member[keep], D[keep], rank[keep]
    for b in range(steps // BLOCK):
        if a.budget > 0 and (si, b) != (0, 0) and time.time() - T0 > a.budget - 135:    # leave the refine 2 min
            cut = (si, b)
            log(f"budget: halving stopped at stage {si} block {b}")
            break
        t = time.time()
        if si == 0 and b == 0:
            D = measure_bisect(Z)
        elif b % 2 == 0:
            D = track(Z, D)
        th["measure"] += time.time() - t; t = time.time()
        Zn, bs, bz = run_all(Z, D)
        th["descent"] += time.time() - t
        Z = Zn
        imp = bs < best
        best = np.where(imp, bs, best); bestz = np.where(imp[:, None], bz, bestz)
        note(best.min(), f"halving{si}")
    log(f"stage {si} ({len(Z)} pts, {steps} steps): best per pool "
        + "  ".join(f"{POOLS[p][0]} {best[member[:, p]].min():.4f}" for p in range(len(POOLS)))
        + f"  (measure {th['measure']:.0f}s descent {th['descent']:.0f}s)")
t_halving = time.time() - T0

# ---------------------------------------------------------------- 4. merge: best k distinct endpoints
@jax.jit
def gain(x):
    """optical gain G = mean over frequencies of log10(|signal at the detector| / readout carrier amplitude); with Q the
    quantum noise in vacuum units, loss = const - G + Q (E24). Unbatched: the fused signal op mis-batches unbatched readouts."""
    md = sim.model
    cre, cim, vre, vim, csr, csi = md._aux(md.params(x))
    sr, si, _, _ = md._sig(vre, vim, csr, csi)
    sig = jnp.maximum(jnp.abs(jax.lax.complex(sr, si) / np.sqrt(2)), md.floor)
    return jnp.mean(jnp.log10(sig[:, 0] / jnp.sqrt(jnp.sum(csr[0] ** 2 + csi[0] ** 2))))



o = np.argsort(best)
sel = []
for i in o:
    if not np.isfinite(best[i]):
        break
    if all(abs(best[i] - best[j]) > 1e-4 for j in sel):
        sel.append(i)
    if len(sel) == (a.cand if a.select == "g" else a.k + a.reserve):
        break
if not sel:                         # no feasible endpoint at all: refine the best penalised ones
    sel = list(o[:a.k])
    log("no feasible halving endpoint: refining the first starts as they are")
if a.select == "g":
    G = np.array([float(gain(jnp.asarray(sp.to_x_np(bestz[i])))) for i in sel])
    log("candidates (loss, G): " + "  ".join(f"{best[i]:.4f}/{g:.3f}" for i, g in zip(sel, G)))
    sel = [sel[j] for j in np.argsort(-G)[:a.k]]
xs = [sp.to_x_np(bestz[i]).tolist() for i in sel]
labels = [f"{'+'.join(POOLS[p][0] for p in np.where(member[i])[0])}#{r_}:{best[i]:.4f}" for r_, i in enumerate(sel)]
log(f"halving done at {t_halving:.0f}s; refine starts: {labels}")
stf = a.starts_out or a.out.replace(".json", ".starts.json")
json.dump(dict(xs=xs, labels=labels), open(stf, "w"))
res = dict(tid=a.tid, topo=topo, lib=a.lib, pools=a.pools, ntop=a.ntop, plan=a.plan, k=a.k, budget=a.budget,
           own_in_lib=int(len(own)), t_halving=t_halving, halving_best={POOLS[p][0]: float(best[member[:, p]].min()) for p in range(len(POOLS))},
           oracle=S.get("oracle"), survivors=[[float(best[i]), int(rank[i])] for i in o if np.isfinite(best[i])])
if cut:
    res["halving_cut"] = list(cut)

# ---------------------------------------------------------------- 5. trust-region Newton (subprocess; its own functions to compile)
rem = a.budget - (time.time() - T0) - 15
tro = a.out.replace(".json", ".tr.json")
t_tr = time.time() - T0
if rem > 60:
    cmd = [sys.executable, "-u", f"{W}/{a.tr_script}", "refine", "--tid", a.tid, "--starts", stf, "--k", str(a.k),
           "--ckpt", "300", "--secs", str(rem), "--out", tro] + a.tr_args.split()
    subprocess.run(cmd, check=True)
    R = json.load(open(tro))
    for h in R["hist"]:
        if "plain" in h:
            v = [p for p in h["plain"] if p is not None]
            if v:
                note(min(v), "refine")
    if R["final_plain"] is not None:
        note(R["final_plain"], "refine")
    res.update(final=R["final_plain"], x=R["x"], tr_iters=R["iters"], tr_it_per_s=R["it_per_s"],
               tr_starts=[dict(src=s_["src"], start=s_["start"], final=s_["final_plain"]) for s_ in R["starts"]])
    # TR times are relative to its own start: shift the refine points of the curve
    curve = [(t if st != "refine" else t, v, st) for t, v, st in curve]
    tr_curve = []
    for h in R["hist"]:
        if "plain" in h:
            v = [p for p in h["plain"] if p is not None]
            if v:
                tr_curve.append((t_tr + h["t"], min(v)))
    res["tr_curve"] = tr_curve
else:
    res.update(final=float(best.min()), x=sp.to_x_np(bestz[o[0]]).tolist())
# merged curve: halving events + TR checkpoints (time-shifted)
pts = [(t, v) for t, v, st in curve if st != "refine"] + res.get("tr_curve", [])
if res.get("final") is not None and "tr_curve" in res:
    pts.append((time.time() - T0, res["final"]))
pts.sort()
cur, mono = np.inf, []
for t, v in pts:
    if v < cur:
        cur = v; mono.append((t, v))
res["curve"] = mono
res["final"] = min(cur, res["final"] if res["final"] is not None else np.inf)
res["at"] = {str(m): min([v for t, v in mono if t <= m * 60] + [np.inf]) for m in (5, 10, 15, 30, 60, 120, 240)}
res["secs"] = time.time() - T0
json.dump(res, open(a.out, "w"))
log(f"FINAL {a.tid}: {res['final']:.4f} (oracle {S.get('oracle')}); at min {res['at']}")
