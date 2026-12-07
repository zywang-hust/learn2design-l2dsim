# frozen copy of trx3.py at the ref commit after b8a3d39 (adaptive hop); ref-lane long/end-to-end runs use this file
"""trx3 (ref lane): trx2_dev.py + refiner experiments, all off by default (off = identical to trx2_dev.py / trx2.py).
  --hop RMIN:RMAX[:CITS:CTHR[:ADAPT]] : basin hopping (ADAPT=1: kick norm adapted, x2 when the child returns to its
                                 parent's minimum, x0.7 when it ends > 1e-3 worse, starting at sqrt(RMIN*RMAX)). A slot that converged (6 rejections) or crept (f improved < CTHR over the
                                 last CITS iterations; default 200:1e-6) is archived (verified, kept in the result) and
                                 restarted from the best point found so far (archive or moving slot) plus a random w kick of
                                 norm log-uniform in [RMIN, RMAX]. The run never stops early while time is left.
  --clonefix 1 : clone parents include converged slots (trx2 takes parents only from moving slots, so once the leaders
                 converge they are replaced by clones of a worse moving slot: B2G r1-10 / r3-02 / r3-10, E43 h1-30).
  --tol-adapt CITS:CTHR:FAC:MIN : per-start scale continuation. A slot that converged (6 rejections) or crept (f improved
                                 < CTHR over its last CITS iterations) gets its delta tolerance multiplied by FAC (down to MIN)
                                 and delta re-measured, instead of stopping: deep points have features far narrower than the
                                 w = 1 <-> 0.01-loss scale, the FD Hessian (h = 1e-3 w) straddles them and the TR stalls
                                 (r1-07 deep starts: tol 1e-4 unsticks all six slots at once). --hop then acts only at MIN.
  --trace FILE --trace-every N : JSONL, every N iterations per active start: f, |g|, nfree, lmin, nneg, Newton norm,
                                 and (radius, predicted, actual) of every trial step.

trx2_dev docstring:
trx2_dev: trx2.py + experimental speed switches, all off by default (off = identical to trx2.py).

  --hevery M --hnew 1 : full Hessian every M steps, newly free coordinates get only their own FD rows (1.65-1.95x it/s;
                        E44, 13 h1 problems: -0.043 at 300 s, +0.015 at 600 s, +0.008 at 1200 s vs E43; stale Hessian late in the run?).
  --g0b 8             : centre gradients padded to 8 rows instead of 128 (same numbers, 5.9 -> 1.7 ms/step).
  --sub R --subhist L : subspace Hessian between full rebuilds (1.72x it/s, r3 score unchanged; not run end to end).

The trx2.py docstring follows.
trx2: the production refiner

  --obj scale  : lasers scaled onto the power surface by a log-sum-exp(p * log ratio) max; --levels = p values.
  --obj barrier: no laser scaling; loss - mu * sum log(1 - r_i) over every power surface; --levels = mu values.
                 The level advances when every active start has >= --lvl-stall rejections or after --lvl-its iterations.
  --vscan 1    : verification also tries the raw / surrogate-scaled point and laser multipliers below the boundary.
  --clone FRAC:MARGIN:R:EVERY:KEEP:PROT : follow the winners (lagging starts replaced by perturbed clones of the leader).
  --pool / --plateau : reserve starts replace plateaued ones;  --revive : restart converged starts.
Current production arguments: docs/base_config.md.

Original trnewton.py docstring:
Trust-region Newton refinement of K starts until a wall-clock budget (step 4 of experiments/pipeline.py).

  python experiments/trnewton.py refine --tid r3-01 --starts data/starts/r3-01.json --k 6 --secs 900 --out X.json
  python experiments/trnewton.py check  --tid r3-01 --starts ...      FD Hessian (fused gradients) vs exact (reference HVP)
  python experiments/trnewton.py bench  --tid r3-01 --starts ...      per-component timings

Objective: plain loss with the lasers scaled in closed form onto the power constraint surface; TR in the scale-aware
w-coordinates (z = z0 + delta * w), radii tried in one batch, delta re-measured every --every iterations, every --ckpt
iterations each start is verified with the plain simulator and only verified points are kept.

  * Hessian (--hess fdfree, default) = central differences (h = --fdh in w) of the FUSED gradient on the free
    coordinates only (not at a bound, gradient not pushing out of it), all starts in batched calls. Against the exact
    forward-over-reverse Hessian (--hess exact, plain-JAX reference twin, 3x slower and a 100-200 s compile) the TR step
    differs by <= 3e-4 relative (see `check`). Profile and A/B in docs/performance.md.
  * --fp auto: one fixed-point step for the laser scale when every laser is optimised (powers are then exactly
    homogeneous), 3 otherwise (homodyne LO = fixed laser).
  * --gpu-tr: eigh + TR secular equation on the GPU in one jit (slower than the CPU path, which overlaps GPU work).
"""
import argparse, json, os, sys, time
from functools import partial
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
# no XLA autotuning (halves compile time, same run speed); set before jax import; L2D_AUTOTUNE=1 keeps it
if "xla_gpu_autotune_level" not in os.environ.get("XLA_FLAGS", "") and os.environ.get("L2D_AUTOTUNE", "0") != "1":
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0").strip()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import l2dsim
from l2dsim.core import H_PLANCK, F0, HARD, SOFT, DET
from l2dopt.space import Space, PER, LOGIT, LOG, LIN, LOGIT_SCALE
from l2dopt import guards as _G

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["check", "bench", "refine", "diag", "valley", "kink"])
ap.add_argument("--bnd", type=int, default=0, help="alg lane: 2 = one active set per start (union over radii; remembered until delta is re-measured, also drops those FD columns); 1 = per radius, fix at-bound coordinates whose TR step points out of the box and re-solve (bound-consistent TR step)")
ap.add_argument("--gmin", type=float, default=1e-10, help="alg lane: smallest delta on the bisection grid (trx2: 1e-10; grid density kept: --grid is per 9.5 decades)")
ap.add_argument("--dk", default="", help="diag: start indices")
ap.add_argument("--dh", type=float, default=0.1, help="diag: FD fraction for T[v,v]")
ap.add_argument("--tid", required=True)
ap.add_argument("--src")
ap.add_argument("--arm", default="w:0.1")
ap.add_argument("--eps", type=float, default=1e-3)
ap.add_argument("--p", type=float, default=5000.0)
ap.add_argument("--fp", default="auto", help="fixed-point steps for the laser scale (auto: 1 if all lasers optimised, else 3)")
ap.add_argument("--tol", type=float, default=0.01)
ap.add_argument("--grid", type=int, default=24)
ap.add_argument("--iters", type=int, default=10 ** 7)
ap.add_argument("--secs", type=float, default=1800)
ap.add_argument("--radii", default="0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30")
ap.add_argument("--official", action="store_true")
ap.add_argument("--srcs")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--starts")
ap.add_argument("--dmode", default="reuse", choices=["bisect", "reuse"])
ap.add_argument("--every", type=int, default=20)
ap.add_argument("--probe", type=int, default=0, help="delta by experiments/probe.py (GPU-built probes, only open intervals, "
                "-step only where +step did not hit; same result as measure_bisect)")
ap.add_argument("--ckpt", type=int, default=200)
ap.add_argument("--hess", default="fdfree", choices=["fdfree", "fd", "fwd", "exact"], help="fd: central differences of fused grads; "
                "fwd: forward differences; exact: reference forward-over-reverse (as trnewton.py)")
ap.add_argument("--fdh", type=float, default=1e-3, help="FD step in w units")
ap.add_argument("--sub", type=int, default=0, help="infra: after a full FD Hessian (every delta re-measure / --hevery), steps only re-measure H along the SUB eigendirections of largest |lambda| of the current H (+ unit vectors of newly free coordinates) by directional central differences (2 x (SUB + new) gradients); the rest of H is kept (0: off)")
ap.add_argument("--hnew", type=int, default=0, help="infra: a coordinate that became free gets FD rows for itself only (cached Hessian kept) instead of a fresh full FD Hessian (use with --hevery > 1)")
ap.add_argument("--subhist", type=int, default=0, help="infra --sub: also re-measure H along the last SUBHIST accepted steps and the current gradient (Krylov/secant-like subspace)")
ap.add_argument("--hop", default="", help="ref: RMIN:RMAX[:CITS:CTHR] basin hopping from the best point when a slot converges / creeps (see docstring)")
ap.add_argument("--tol-adapt", default="", help="ref: CITS:CTHR:FAC:MIN per-start delta-tolerance continuation (see docstring)")
ap.add_argument("--dtrack", type=int, default=0, help="ref: warm-started delta bisection (see measure_track)")
ap.add_argument("--clonefix", type=int, default=0, help="ref: clone parents may be converged slots")
ap.add_argument("--trace", default="", help="ref: JSONL trace of every trial step (see docstring)")
ap.add_argument("--trace-every", type=int, default=10)
ap.add_argument("--g0b", type=int, default=0, help="infra: centre gradients (<= G0B rows) in one chunk of G0B rows instead of 128 (0: off)")
ap.add_argument("--gb", type=int, default=2400, help="max points per batched gradient call")
ap.add_argument("--threads", type=int, default=0, help="thread pool for the per-start CPU eigh / TR (0: serial)")
ap.add_argument("--gpu-tr", type=int, default=0, help="eigh + TR steps on GPU in one jit")
ap.add_argument("--hevery", type=int, default=1, help="recompute H every HEVERY iterations (g every iteration)")
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--prof", default="", help="IT0:IT1 -> cudaProfilerStart/Stop around these iterations (nsys --capture-range=cudaProfilerApi)")
ap.add_argument("--out")
ap.add_argument("--obj", default="scale", choices=["scale", "barrier"])
ap.add_argument("--levels", default="", help="scale: p values; barrier: mu values (default: --p / 1e-4)")
ap.add_argument("--lvl-its", type=int, default=10 ** 9)
ap.add_argument("--beps", type=float, default=1e-6, help="barrier margin (relative); starts sit at the 1-eps verification margin, so beps << eps")
ap.add_argument("--lvl-stall", type=int, default=6)
ap.add_argument("--pool", type=int, default=0, help="reserve starts (after the best k) that replace retired ones")
ap.add_argument("--plateau", default="1500:1e-4", help="ITS:THR retire a non-leading start whose f improved < THR over ITS iterations")
ap.add_argument("--keep-lead", type=int, default=1)
ap.add_argument("--qn", default="none", choices=["none", "sr1", "bfgs"], help="update the cached Hessian with each accepted step (use with --hevery > 1)")
ap.add_argument("--vscan", type=int, default=0, help="1: verification also tries the raw / surrogate-scaled point and laser multipliers below the boundary; best feasible plain kept")
ap.add_argument("--fdfwd", type=int, default=0, help="1: forward FD Hessian columns (n+1 gradients, reuses the centre gradient)")
ap.add_argument("--clone", default="", help="FRAC:MARGIN:R[:EVERY[:KEEP[:PROT]]] (PROT best moving starts are never replaced) at FRAC*secs (then every EVERY s), every start with f > lead + MARGIN "
                "(or converged) and not among the KEEP best is retired and replaced by a clone of one of the KEEP best (round robin) perturbed by a random w of norm R")
ap.add_argument("--revive", default="", help="N:FROMX:R instead of converging after 6 rejections, restart the start up to N times in a row "
                "without 1e-4 progress: FROMX=1 re-enter from the verified point, R = random w kick norm; delta re-measured, H cache cleared")
a = ap.parse_args()
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(f"{W}/data/specs/{a.tid}.json"))
spec, pairs = S["problem_spec"], S["pairs"]
lo, hi = (np.asarray(b, float) for b in S["bounds"])
sp = Space(pairs, (lo, hi))
T0 = time.time()
log = lambda *s: print(f"[{time.time() - T0:7.1f}s]", *s, flush=True)
sim = l2dsim.build(spec, pairs)
m, C = sim.model, sim.model.C
n = sp.n
props = np.array(sp.props)
PI = np.where(props == "power")[0]
PHI = hi[PI]
PMASK = jnp.asarray(props == "power")
FIXED_LASER = bool((~C.isopt[C.laser_P]).any())
FP = (3 if FIXED_LASER else 1) if a.fp == "auto" else int(a.fp)
TM = dict(build=time.time() - T0)

J = {k: jnp.asarray(v) for k, v in dict(kind=sp.kind, period=sp.period, lo=lo, hi=hi).items()}


def to_x(z):
    k = J["kind"]
    per = J["period"] * (z - jnp.round(z))
    logit = 1.0 / (1.0 + jnp.exp(-LOGIT_SCALE * z))
    logv = J["lo"] * jnp.exp(z * jnp.log(jnp.where(k == LOG, J["hi"] / J["lo"], 2.0)))
    lin = J["lo"] + (J["hi"] - J["lo"]) * z
    return jnp.where(k == PER, per, jnp.where(k == LOGIT, logit, jnp.where(k == LOG, logv, lin)))


def vmap_safe(op):
    """The FFI ops are vmapped with vmap_method="expand_dims": an UNBATCHED operand gets a size-1 leading axis and the
    kernel then reads it as if it had the full batch -> garbage / illegal address. Under jax.vmap(jax.grad(f)) the
    cotangents of unused outputs (zeros) are unbatched (f only uses the carrier in the laser-scale fixed point, and not
    the carrier in the final run). Re-wrap the op so the backward broadcasts every cotangent against a batched residual
    (adding 0 * sum(first input) makes it batched under vmap and is exact otherwise)."""
    @jax.custom_vjp
    def f(*args):
        return op(*args)

    def fwd(*args):
        o, vjp = jax.vjp(op, *args)
        return o, (args[0], vjp)

    def bwd(res, ct):
        x0, vjp = res
        z = 0.0 * jnp.sum(x0)
        return vjp(tuple(c + z for c in ct))
    f.defvjp(fwd, bwd)
    return f


AUX, SIG = vmap_safe(m._aux), vmap_safe(m._sig)


def make_carrier_op(model):
    """The aux kernels with the table's frequency count patched to 1: carrier_fwd / carrier_bwd are unchanged (they never
    read nf), slots_fwd / slots_bwd do 1 frequency instead of 50. Same FFI targets, no kernel change. Used for the
    laser-scale fixed point, which only needs the carrier powers (the 49 other frequencies' slots were pure waste,
    forward and backward)."""
    import re
    from l2dsim.fused_aux import ops as AO
    hdr = open(os.path.join(AO._HERE, "aux_gen.h")).read()
    i_nf = int(re.search(r"#define A_NF (\d+)", hdr).group(1))
    tab, ftab, sz = AO.tables.build(model)
    tab = np.array(tab); tab[i_nf] = 1
    attrs = {k: np.int64(sz[k]) for k in ("npar", "ncs", "nfill", "nk", "m", "n")}
    attrs["nf"] = np.int64(1)
    N, nslot, n2, nch = sz["n"], sz["nslot"], sz["n2"], sz["nch"]
    ngs, nh = sz["ng"] - sz["ngc"], sz["nh"]
    f64 = jnp.float64

    def fwd_call(p):
        lead = p.shape[:-1]
        sd = lambda *k: jax.ShapeDtypeStruct(lead + k, f64)
        out = [sd(N), sd(N), sd(1, nslot), sd(1, nslot), sd(1, n2), sd(1, n2)]
        return tuple(jax.ffi.ffi_call("l2d_aux_fwd", out, vmap_method="expand_dims")(tab, ftab, p, **attrs))

    def bwd_call(p, cre, cim, ct):
        lead = p.shape[:-1]
        out = [jax.ShapeDtypeStruct(lead + k, f64) for k in ((sz["npar"],), (nch, ngs), (nch, 2 * nh))]
        return jax.ffi.ffi_call("l2d_aux_bwd", out, vmap_method="expand_dims")(tab, ftab, p, cre, cim, *ct, **attrs)[0]

    op = jax.custom_vjp(lambda p: fwd_call(p)[:2])

    def fwd(p):
        o = fwd_call(p)
        return o[:2], (p, o[0], o[1])

    def bwd(res, ct):
        p, cre, cim = res
        lead = p.shape[:-1]
        zb = 0.0 * jnp.sum(p)                         # batched under vmap (see vmap_safe), exact zero otherwise
        z = jnp.zeros(lead + (1, nslot), f64) + zb; zc = jnp.zeros(lead + (1, n2), f64) + zb
        return (bwd_call(p, cre, cim, (ct[0], ct[1], z, z, zc, zc)),)
    op.defvjp(fwd, bwd)
    return op


CARRIER = vmap_safe(make_carrier_op(m)) if os.environ.get("L2D_CARRIER", "1") == "1" else None


def run_fused(x):
    p = m.params(x)
    cre, cim, vre, vim, csr, csi = AUX(p)
    hard, soft, det = m.powers(cre, cim)
    sr, si, ure, uim = SIG(vre, vim, csr, csi)
    return p, hard, soft, det, sr, si, ure, uim


def powers_fused(x):
    cre, cim = (CARRIER(m.params(x)) if CARRIER is not None else AUX(m.params(x)))[:2]
    return m.powers(cre, cim)


def sens_loss(p, sr, si, ure, uim):
    sig = jnp.abs(jax.lax.complex(sr, si) / np.sqrt(2))
    sig = jnp.maximum(sig, m.floor)
    temp = m.quad(p, jax.lax.complex(ure, uim))
    q = jnp.abs(jnp.sqrt(2 * temp * H_PLANCK * F0 * 0.25))
    sens = jnp.sqrt(q ** 2 + (sig[:, 1] * 4e-9) ** 2 + (sig[:, 2] * m.f * 1e-8) ** 2) / sig[:, 0]
    return jnp.mean(jnp.log10(sens / m.ref))


def log_ratios(x, hard, soft, det):
    r = jnp.concatenate([hard / HARD, soft / SOFT, det / DET]) / (1 - a.eps)
    return jnp.log(jnp.maximum(jnp.concatenate([r, x[PI] / PHI]), 1e-300))


def make_f(run, powers, p_norm, fp):
    def f(z):
        x = to_x(z)
        off = PMASK & (x <= 1e-12)
        x = jnp.where(off, 1e-30, x)
        c = jnp.ones(())
        for _ in range(fp):
            xs = jnp.where(off, 1e-30, x * jnp.where(PMASK, c, 1.0))
            h, s, d = powers(xs)
            lr = log_ratios(xs, h, s, d)
            lm = jnp.max(lr) if p_norm is None else jax.nn.logsumexp(p_norm * lr) / p_norm
            c = c * jnp.exp(-lm)
        x1 = jnp.where(off, 1e-30, x * jnp.where(PMASK, c, 1.0))
        out = run(x1)
        return sens_loss(out[0], *out[4:]), c
    return f


def make_barrier(run, mu):
    def f(z):
        x = to_x(z)
        off = PMASK & (x <= 1e-12)
        x = jnp.where(off, 1e-30, x)
        out = run(x)
        r = jnp.concatenate([out[1] / HARD, out[2] / SOFT, out[3] / DET]) / (1 - a.beps)
        sl = 1.0 - r
        bar = -mu * jnp.sum(jnp.log(jnp.maximum(sl, 1e-300)))
        v = sens_loss(out[0], *out[4:]) + bar
        return jnp.where(jnp.all(sl > 0), v, jnp.inf), jnp.ones(())
    return f


LEVELS = [float(v) for v in a.levels.split(",")] if a.levels else [a.p if a.obj == "scale" else 1e-4]
if a.obj == "barrier":
    FP = 0
LV = dict(i=0)
_FL = [make_f(run_fused, powers_fused, p_, FP) if a.obj == "scale" else make_barrier(run_fused, p_) for p_ in LEVELS]
f_fus = _FL[0]


def safe(f):
    def g(z):
        v, c = f(z)
        return jnp.where(jnp.isfinite(v), v, 1e3), c
    return g


_VALS = [jax.jit(jax.vmap(safe(f_))) for f_ in _FL]
_GZ = [jax.vmap(jax.grad(lambda z, f_=f_: f_(z)[0])) for f_ in _FL]


def val(Z):
    return _VALS[LV["i"]](Z)


def batched(fn, Z, B=512):
    """all chunks dispatched before the first host transfer (one sync per call, not per chunk)"""
    outs = []
    for i in range(0, len(Z), B):
        zb = Z[i:i + B]; k = len(zb)
        if k < B:
            zb = np.concatenate([zb, np.repeat(zb[-1:], B - k, 0)])
        o = fn(jnp.asarray(zb))
        outs.append(((o if isinstance(o, tuple) else (o,)), k))
    out = None
    for o, k in outs:
        o = [np.asarray(t)[:k] for t in o]
        out = o if out is None else [np.concatenate([u, v]) for u, v in zip(out, o)]
    return out


# ------------------------------------------------------------------ derivatives in w at w = 0
_GCH = [jax.jit(lambda Zp, Dp, g_=g_: g_(Zp) * Dp) for g_ in _GZ]


def _gchunk(Zp, Dp):
    """w-gradients at a chunk of points z (rows), delta rows"""
    return _GCH[LV["i"]](Zp, Dp)


def _pad_rows(X, B):
    k = X.shape[0]
    if k == B:
        return X
    return jnp.concatenate([X, jnp.broadcast_to(X[-1:], (B - k,) + X.shape[1:])])


def grads_points(Zp, Dp):
    """many (z, delta) rows -> w-gradients, in fixed-size padded chunks (one compiled shape)"""
    N = Zp.shape[0]
    nch = -(-N // a.gb)
    B = _round_up(-(-N // nch))
    outs = []
    for i in range(0, N, B):
        zb, db = Zp[i:i + B], Dp[i:i + B]
        k = zb.shape[0]
        outs.append(_gchunk(_pad_rows(zb, B), _pad_rows(db, B))[:k])
    return outs[0] if len(outs) == 1 else jnp.concatenate(outs)


def _round_up(N):
    """pad sizes to a few buckets so K changes (converged starts) do not recompile"""
    for b in (8, 16, 32, 64, 128, 256, 512):
        if N <= b:
            return b
    return -(-N // 128) * 128


@partial(jax.jit, static_argnames=("central", "K"))
def _fd_assemble(Gw, h, K, central=True):
    M = (2 * n + 1) if central else (n + 1)
    G = Gw.reshape(K, M, n)
    g = G[:, 0]
    if central:
        Ht = (G[:, 1:n + 1] - G[:, n + 1:]) / (2 * h)       # Ht[k, i, :] = d g / d w_i
    else:
        Ht = (G[:, 1:n + 1] - g[:, None, :]) / h
    return g, 0.5 * (Ht + jnp.swapaxes(Ht, 1, 2))


def deriv_fd(Z, D, central=True, hess=True):
    """g (K, n) and H (K, n, n) in w coordinates (device arrays)"""
    K = Z.shape[0]
    Zj, Dj = jnp.asarray(Z), jnp.asarray(D)
    if not hess:
        return grads_points(Zj, Dj), None
    E = np.eye(n) * a.fdh
    Wp = np.concatenate([np.zeros((1, n)), E, -E]) if central else np.concatenate([np.zeros((1, n)), E])
    Zp = (Zj[:, None, :] + Dj[:, None, :] * jnp.asarray(Wp)[None]).reshape(-1, n)
    Dp = jnp.broadcast_to(Dj[:, None, :], (K, Wp.shape[0], n)).reshape(-1, n)
    Gw = grads_points(Zp, Dp)
    return _fd_assemble(Gw, a.fdh, K, central)


CH_BIG, CH_SMALL = 512, 128


def grads_np(Zp, Dp):
    """host rows -> host w-gradients; chunks of 512 then 128 (two compiled shapes), all dispatched before one sync"""
    N = len(Zp)
    if not N:
        return np.zeros((0, n))
    outs, i = [], 0
    while i < N:
        B = CH_BIG if N - i > 3 * CH_SMALL else CH_SMALL
        if a.g0b and N <= a.g0b:
            B = a.g0b
        zb, db = Zp[i:i + B], Dp[i:i + B]
        k = len(zb)
        if k < B:
            zb = np.concatenate([zb, np.repeat(zb[-1:], B - k, 0)]); db = np.concatenate([db, np.repeat(db[-1:], B - k, 0)])
        outs.append((_gchunk(jnp.asarray(zb), jnp.asarray(db)), k))
        i += B
    return np.concatenate([np.asarray(o)[:k] for o, k in outs])


BFIX = {}                                              # --bnd 2: per start, at-bound coordinates the TR step pushed out


def free_mask(z, g, k=None):
    fr = ~(at_bounds(z, np.nan_to_num(g)) | ~np.isfinite(g))
    if k is not None and k in BFIX:
        fr &= ~BFIX[k]
    return fr


def deriv_free(Z, D, act, G0=None):
    """--hess fdfree: g at the active starts, then central FD columns only for the free coordinates (not pinned at a
    bound by the gradient sign, not an off laser). Returns lists g_k (n,), free_k (n,) bool, H_k (nfree, nfree)."""
    if G0 is None:
        G0 = grads_np(Z[act], D[act])
    frees, rows_z, rows_d, cnt = [], [], [], []
    h = a.fdh
    for j, k in enumerate(act):
        fr = free_mask(Z[k], G0[j])
        idx = np.where(fr)[0]
        E = np.zeros((len(idx), n)); E[np.arange(len(idx)), idx] = h * D[k][idx]
        rows_z += [Z[k][None] + E, Z[k][None] - E]
        rows_d.append(np.broadcast_to(D[k], (2 * len(idx), n)))
        frees.append(fr); cnt.append(len(idx))
    Zp = np.concatenate([r for pair in zip(rows_z[0::2], rows_z[1::2]) for r in pair])
    Dp = np.concatenate(rows_d)
    Gw = grads_np(Zp, Dp)
    Hs, o = [], 0
    for j, c in enumerate(cnt):
        gp, gm = Gw[o:o + c], Gw[o + c:o + 2 * c]
        o += 2 * c
        Ht = (gp - gm)[:, frees[j]] / (2 * h)                # Ht[i, :] = d g_free / d w_i
        Hs.append(0.5 * (Ht + Ht.T))
    return G0, frees, Hs


class LazyGrads:
    """dispatch all gradient chunks of a row set at once (async); rows(a, b) blocks only on the chunks it needs, so the
    host can work on the first starts' Hessians while the GPU still computes the later ones"""
    def __init__(self, Zp, Dp):
        self.ch, i, N = [], 0, len(Zp)
        while i < N:
            B = CH_BIG if N - i > 3 * CH_SMALL else CH_SMALL
            zb, db = Zp[i:i + B], Dp[i:i + B]
            k = len(zb)
            if k < B:
                zb = np.concatenate([zb, np.repeat(zb[-1:], B - k, 0)]); db = np.concatenate([db, np.repeat(db[-1:], B - k, 0)])
            self.ch.append([i, k, _gchunk(jnp.asarray(zb), jnp.asarray(db))])
            i += B

    def rows(self, a, b):
        out = []
        for c in self.ch:
            i, k, v = c
            if i + k <= a or i >= b:
                continue
            if not isinstance(v, np.ndarray):
                c[2] = v = np.asarray(v)[:k]
            out.append(v[max(a - i, 0):min(b - i, k)])
        return np.concatenate(out) if out else np.zeros((0, n))


def deriv_free_iter(Z, D, ks, G0s):
    """generator over starts ks (g rows G0s): (k, free, Hff) as soon as that start's FD gradients are on the host"""
    h = a.fdh
    frees, rows_z, rows_d, cnt = [], [], [], []
    m_ = 1 if a.fdfwd else 2
    for k, g in zip(ks, G0s):
        fr = free_mask(Z[k], g, k)
        idx = np.where(fr)[0]
        E = np.zeros((len(idx), n)); E[np.arange(len(idx)), idx] = h * D[k][idx]
        rows_z += [Z[k][None] + E] if a.fdfwd else [Z[k][None] + E, Z[k][None] - E]
        rows_d.append(np.broadcast_to(D[k], (m_ * len(idx), n)))
        frees.append(fr); cnt.append(len(idx))
    if not ks:
        return
    L = LazyGrads(np.concatenate(rows_z), np.concatenate(rows_d))
    o = 0
    for j, c in enumerate(cnt):
        G = L.rows(o, o + m_ * c)
        o += m_ * c
        if a.fdfwd:
            Ht = (G - G0s[j][None, :])[:, frees[j]] / h
        else:
            Ht = (G[:c] - G[c:])[:, frees[j]] / (2 * h)
        yield ks[j], frees[j], 0.5 * (Ht + Ht.T)


# ------------------------------------------------------------------ exact Hessian (reference twin), check / --hess exact
_REF = {}


def ref_funcs():
    if _REF:
        return _REF
    from l2dsim import reference as R, sparse_lu
    from l2dsim.core import eval_forms
    solve_t = sparse_lu.make_solve_t(m._sp_plan)
    DG = (m._sp_plan.rows == m._sp_plan.cols).astype(np.float64)
    nf, n2 = m.f.shape[0], C.s_n

    def signal_xla(vre, vim, cr, ci):
        mre, mim = eval_forms(m._sp_forms, vre, vim)
        M = jax.lax.complex(mre + DG, mim)
        rre, rim = eval_forms(C.s_rhs, vre, vim)
        B = jax.lax.complex(rre, rim).reshape(nf, n2, 3)
        Wv = jnp.conj(solve_t(M, jnp.conj(jax.lax.complex(cr, ci))))
        sk = jnp.einsum("fn,fnk->fk", jnp.conj(Wv), B)
        ure, uim = eval_forms(C.noise_T, vre, vim, conj_poly=True, ext_re=jnp.real(Wv), ext_im=jnp.imag(Wv))
        return jnp.real(sk), jnp.imag(sk), ure, uim

    def run_ref(x):
        p = m.params(x)
        cre, cim, vre, vim, csr, csi = R.aux(m, p)
        hard, soft, det = m.powers(cre, cim)
        sr, si, ure, uim = signal_xla(vre, vim, csr, csi)
        return p, hard, soft, det, sr, si, ure, uim

    def powers_ref(x):
        cre, cim = R.carrier(m, m.params(x))
        return m.powers(cre, cim)

    f_ref = make_f(run_ref, powers_ref, a.p, 3)          # trnewton.py: always 3 steps
    fw = lambda w, z0, d: f_ref(z0 + d * w)[0]
    grad_K = jax.jit(jax.vmap(jax.grad(fw)))

    @jax.jit
    def hvp_K(Z0, D, V):
        def one(z0, d):
            g = lambda w: jax.grad(fw)(w, z0, d)
            return jax.vmap(lambda v: jax.jvp(g, (jnp.zeros_like(z0),), (v,))[1])(V)
        return jax.vmap(one)(Z0, D)

    def hessian_K(Z, D):
        I = np.eye(n)
        k = a.chunk
        rows = []
        for i in range(0, n, k):
            V = I[i:i + k]
            if len(V) < k:
                V = np.concatenate([V, np.zeros((k - len(V), n))])
            rows.append(np.asarray(hvp_K(jnp.asarray(Z), jnp.asarray(D), jnp.asarray(V))))
        return np.concatenate(rows, 1)[:, :n]
    _REF.update(f_ref=f_ref, grad_K=grad_K, hessian_K=hessian_K)
    return _REF


def deriv_exact(Z, D):
    R_ = ref_funcs()
    G = np.asarray(R_["grad_K"](jnp.zeros((len(Z), n)), jnp.asarray(Z), jnp.asarray(D)))
    H = R_["hessian_K"](Z, D)
    return G, 0.5 * (H + np.swapaxes(H, 1, 2))


# ------------------------------------------------------------------ delta
GRID = np.logspace(np.log10(a.gmin), np.log10(0.3), int(round(a.grid * (np.log10(0.3) - np.log10(a.gmin)) / (np.log10(0.3) + 10))))


def measure_bisect(Z, l0):
    K, G = len(Z), len(GRID)
    lo_ = np.full((K, n), -1); hi_ = np.full((K, n), G - 1)
    I = np.arange(n)
    while (hi_ - lo_ > 1).any():
        mid = (lo_ + hi_) // 2
        st = GRID[np.clip(mid, 0, G - 1)]
        E = np.zeros((K, n, 2, n))
        E[:, I, 0, I] = st; E[:, I, 1, I] = -st
        dl = batched(val, sp.project_np((Z[:, None, None] + E).reshape(-1, n)))[0].reshape(K, n, 2) - l0[:, None, None]
        tl = TOLK[:, None, None] if len(TOLK) == K else a.tol           # ref --tol-adapt: per-start tolerance
        hit = (np.where(np.isfinite(dl), dl, 1e9) > tl).any(2)
        act = hi_ - lo_ > 1
        hi_ = np.where(act & hit, mid, hi_); lo_ = np.where(act & ~hit, mid, lo_)
    return GRID[hi_]


from pipeline.probe import Probes                                # pipeline/probe.py: GPU-side probes, same deltas as measure_bisect
_PRB = [Probes(safe(f_), sp.project, n, GRID, B=512) for f_ in _FL] if a.probe else None


def _probe_hits(Z, l0, pairs_k, pairs_i, idx):
    """hit (loss rise > tol on either side) at the grid step idx for the (start, coordinate) pairs"""
    if not len(pairs_k):
        return np.zeros(0, bool)
    st = GRID[idx]
    P = np.repeat(Z[pairs_k], 2, 0)
    r = np.arange(len(pairs_k))
    P[2 * r, pairs_i] += st; P[2 * r + 1, pairs_i] -= st
    dl = batched(val, sp.project_np(P))[0].reshape(-1, 2) - l0[pairs_k][:, None]
    tl = TOLK[pairs_k][:, None] if len(TOLK) == len(Z) else a.tol
    return (np.where(np.isfinite(dl), dl, 1e9) > tl).any(1)


def measure_track(Z, l0, Dprev):
    """ref --dtrack: delta bisection warm-started at the previous delta: bracket [prev/2.5, prev] checked in one batch,
    coordinates whose bracket fails fall back to the full grid; only open intervals are evaluated"""
    K_, G = len(Z), len(GRID)
    ip = np.clip(np.searchsorted(GRID, Dprev * (1 - 1e-9)), 0, G - 1)
    lo_, hi_ = ip - 1, ip.copy()
    m1 = lo_ >= 0; m2 = hi_ < G - 1
    k1, i1 = np.where(m1); k2, i2 = np.where(m2)
    h = _probe_hits(Z, l0, np.concatenate([k1, k2]), np.concatenate([i1, i2]), np.concatenate([lo_[m1], hi_[m2]]))
    H1 = np.zeros((K_, n), bool); H1[k1, i1] = h[:len(k1)]
    H2 = np.ones((K_, n), bool); H2[k2, i2] = h[len(k1):]
    a1 = m1 & H1; a2 = m2 & ~H2 & ~a1
    hi_, lo_ = np.where(a1, lo_, hi_), np.where(a1, -1, lo_)
    lo_, hi_ = np.where(a2, hi_, lo_), np.where(a2, G - 1, hi_)
    T["n_track_fb"] = T.get("n_track_fb", 0) + int((a1 | a2).sum())
    while (hi_ - lo_ > 1).any():
        kk_, ii_ = np.where(hi_ - lo_ > 1)
        mid = (lo_[kk_, ii_] + hi_[kk_, ii_]) // 2
        hit = _probe_hits(Z, l0, kk_, ii_, mid)
        hi_[kk_[hit], ii_[hit]] = mid[hit]; lo_[kk_[~hit], ii_[~hit]] = mid[~hit]
    return GRID[hi_]


DLAST = {}


def measure_delta(Z, l0):
    if a.dtrack and not a.probe and "D" in DLAST and DLAST["D"].shape == Z.shape:
        D_ = measure_track(Z, l0, DLAST["D"])
        DLAST["D"] = D_
        return D_
    if a.dtrack and not a.probe:
        D_ = measure_bisect(Z, l0)
        DLAST["D"] = D_
        return D_
    return _PRB[LV["i"]].bisect(Z, l0, a.tol) if a.probe else measure_bisect(Z, l0)


def at_bounds(z, g):
    up = (sp.kind != PER) & (z >= sp.zhi - 1e-12)
    dn = (sp.kind != PER) & (z <= sp.zlo + 1e-12)
    fix = (up & (g < 0)) | (dn & (g > 0))
    fix |= (props == "power") & (z <= 1e-9)
    return fix


# ------------------------------------------------------------------ TR steps (CPU, as trnewton.py)
def tr_steps(lam, V, g, R):
    if not len(lam):                                  # no free coordinate: zero steps
        return _G.empty_steps(R)
    gv = V.T @ g
    lmin = lam.min()
    base = max(0.0, -lmin)
    nrm = lambda sg: np.linalg.norm(gv[None, :] / (lam[None, :] + sg[:, None]), axis=1)
    out = np.empty((len(R), len(g)))
    newton = -(V @ (gv / lam)) if lmin > 0 else None
    lo_ = np.full(len(R), base * (1 + 1e-12) + 1e-30)
    n_lo = nrm(lo_)
    hi_ = base + 1e-30 + np.linalg.norm(g) / R
    for _ in range(60):
        m_ = nrm(hi_) > R
        if not m_.any():
            break
        hi_ = np.where(m_, hi_ * 4, hi_)
    for _ in range(100):
        mid = np.sqrt(lo_ * hi_)
        big = nrm(mid) > R
        lo_ = np.where(big, mid, lo_); hi_ = np.where(big, hi_, mid)
        if (hi_ / lo_ < 1 + 1e-10).all():
            break
    for i, r in enumerate(R):
        if newton is not None and np.linalg.norm(newton) <= r:
            out[i] = newton
        elif n_lo[i] < r:
            s = -(V @ (gv / (lam + lo_[i])))
            out[i] = s + np.sqrt(max(r ** 2 - s @ s, 0.0)) * V[:, 0]
        else:
            out[i] = -(V @ (gv / (lam + hi_[i])))
    return out


def tr_bound(z, free, gf, Hf, lam, V, R, S=None, maxit=4):
    """alg lane (--bnd): per radius, coordinates sitting at a box bound whose TR step component points out of the box are
    fixed (the projection would clip them, so the model step is not the step taken) and the TR step re-solved on the rest;
    repeated until consistent. Eigendecompositions are cached per active set. Returns steps (len(R), nfree) and the count
    of radii that changed."""
    if S is None:
        S = tr_steps(lam, V, gf, R)
    fi = np.where(free)[0]
    nper = sp.kind[fi] != PER
    atU = nper & (z[fi] >= sp.zhi[fi] - 1e-12); atL = nper & (z[fi] <= sp.zlo[fi] + 1e-12)
    if not (atU.any() or atL.any()):
        return S, 0
    out, cache, nch = S.copy(), {}, 0
    for i, r in enumerate(R):
        s_ = S[i]; keep = np.ones(len(fi), bool)
        viol = (atU & (s_ > 0)) | (atL & (s_ < 0))
        it_ = 0
        while viol.any() and it_ < maxit:
            keep &= ~viol; key = keep.tobytes()
            if key not in cache:
                cache[key] = np.linalg.eigh(Hf[np.ix_(keep, keep)])
            l2, V2 = cache[key]
            s_ = np.zeros(len(fi)); s_[keep] = tr_steps(l2, V2, gf[keep], np.array([r]))[0]
            viol = keep & ((atU & (s_ > 0)) | (atL & (s_ < 0)))
            it_ += 1
        if it_:
            out[i] = s_; nch += 1
    return out, nch


def tr_bound_u(z, free, gf, Hf, R, S, maxit=3):
    """--bnd 2: one active set for all radii: every at-bound coordinate that the step of ANY radius pushes out of the box
    is fixed, the TR steps re-solved on the rest (one eigh per round). Returns steps, rounds, fixed coordinate indices."""
    fi = np.where(free)[0]
    nper = sp.kind[fi] != PER
    atU = nper & (z[fi] >= sp.zhi[fi] - 1e-12); atL = nper & (z[fi] <= sp.zlo[fi] + 1e-12)
    if not (atU.any() or atL.any()):
        return S, 0, fi[:0]
    keep, out, nr = np.ones(len(fi), bool), S, 0
    for _ in range(maxit):
        viol = keep & ((atU[None] & (out > 0)) | (atL[None] & (out < 0))).any(0)
        if not viol.any():
            break
        keep &= ~viol
        l2, V2 = np.linalg.eigh(Hf[np.ix_(keep, keep)])
        out = np.zeros((len(R), len(fi))); out[:, keep] = tr_steps(l2, V2, gf[keep], R)
        nr += 1
    return out, nr, fi[~keep]


# ------------------------------------------------------------------ TR steps on GPU, all starts and radii at once
@jax.jit
def tr_gpu(g, H, free, R):
    """g (K,n), H (K,n,n) symmetric, free (K,n) bool, R (K,r) radii -> steps S (K,r,n), predicted df (K,r), lmin (K,),
    nneg (K,). Fixed coordinates: zero row/col, g 0, diagonal = |H|_F (an eigenvalue above the spectrum, never the
    hard-case direction, and its eigenvector carries no gradient), so the free block is solved exactly."""
    fm = free.astype(H.dtype)
    Hm = H * fm[:, :, None] * fm[:, None, :]
    big = jnp.sqrt(jnp.sum(Hm ** 2, (1, 2))) + 1.0
    Hm = Hm + jax.vmap(jnp.diag)((1 - fm) * big[:, None])
    gm = g * fm
    lam, V = jnp.linalg.eigh(Hm)

    def one(lam, V, g, R, fm):
        gv = V.T @ g
        nfree = fm.sum()
        lmin = lam[0]
        base = jnp.maximum(0.0, -lmin)
        nrm = lambda sg: jnp.linalg.norm(gv[None, :] / (lam[None, :] + sg[:, None]), axis=1)
        newton = -(V @ (gv / lam))
        nn = jnp.linalg.norm(newton)
        lo_ = jnp.full(R.shape, base * (1 + 1e-12) + 1e-30)
        n_lo = nrm(lo_)
        hi0 = base + 1e-30 + jnp.linalg.norm(g) / R

        def grow(c):
            hi_, i = c
            return jnp.where(nrm(hi_) > R, hi_ * 4, hi_), i + 1
        hi_, _ = jax.lax.while_loop(lambda c: (c[1] < 60) & (nrm(c[0]) > R).any(), grow, (hi0, 0))

        def bis(c):
            lo_, hi_, i = c
            mid = jnp.sqrt(lo_ * hi_)
            bg = nrm(mid) > R
            return jnp.where(bg, mid, lo_), jnp.where(bg, hi_, mid), i + 1
        lo_, hi_, _ = jax.lax.while_loop(lambda c: (c[2] < 100) & ~(c[1] / c[0] < 1 + 1e-10).all(), bis, (lo_, hi_, 0))
        s_hi = -(V @ (gv[:, None] / (lam[:, None] + hi_[None, :]))).T
        s_lo = -(V @ (gv[:, None] / (lam[:, None] + lo_[None, :]))).T
        s_hard = s_lo + jnp.sqrt(jnp.maximum(R ** 2 - jnp.sum(s_lo ** 2, 1), 0.0))[:, None] * V[:, 0][None, :]
        use_newton = (lmin > 0) & (nn <= R)
        S = jnp.where(use_newton[:, None], newton[None, :], jnp.where((n_lo < R)[:, None], s_hard, s_hi))
        S = S * fm[None, :]
        pred = S @ g + 0.5 * jnp.einsum("ri,ri->r", S @ (V * lam[None, :]) @ V.T, S)
        return S, pred, lmin, jnp.sum(lam < 0)
    return jax.vmap(one)(lam, V, gm, R, fm)


# ------------------------------------------------------------------ scoring / verification
def load_x(src):
    J_ = json.load(open(src.replace("{tid}", a.tid)))
    return np.asarray(J_["best_x"][a.arm] if "best_x" in J_ else J_["x"], float)


LA = jax.jit(sim.loss_and_aux)


def plain_score(x):
    l, aux = LA(jnp.asarray(x))
    pv = aux["power_values"]
    rat = dict(hard=float(np.max(pv["hard"]) / HARD), soft=float(np.max(pv["soft"]) / SOFT) if np.size(pv["soft"]) else 0.0,
               det=float(np.max(pv["detector"]) / DET), laser=float(np.max(x[PI], initial=0.0) / 200.0))
    return float(aux["sensitivity_loss"]), bool(aux["is_feasible"]), rat


_OFF = []


def official_score(x):
    if not _OFF:
        from dfbench import Objective
        from dfbench.problems import UIFOProblem
        obj = Objective(UIFOProblem(size=3, topology=spec["params"]["topology"], n_frequencies=50), max_time=10 ** 6)
        obj.start_logging()
        assert json.loads(json.dumps(obj.optimization_pairs, default=list)) == json.loads(json.dumps(pairs)), "pair order differs"
        _OFF.append(jax.jit(obj.value_function_aux(unbounded=False)))
    l, aux = _OFF[0](jnp.asarray(x))
    return float(l), {k: float(np.max(v, initial=0.0)) for k, v in aux["power_values"].items()}, float(aux.get("penalty", np.nan))


PW = jax.jit(powers_fused)


def lasers_on(z):
    """False when every laser power is (numerically) off: such points break final_x's rescaling and are useless hop parents"""
    return _G.lasers_on(np.clip(np.asarray(to_x(jnp.asarray(sp.project_np(z)))), lo, hi), PI, PHI)


def final_x(z):
    x = np.asarray(to_x(jnp.asarray(sp.project_np(z))))
    x = np.clip(x, lo, hi)
    x0 = x.copy()
    c = 1.0
    for k in range(200):
        x = x0.copy(); x[PI] *= c
        h, s, d = (np.asarray(t) for t in PW(jnp.asarray(x)))
        r = max(h.max() / HARD, (s.max() / SOFT) if s.size else 0, d.max() / DET) / (1 - a.eps)
        r = max(r, x[PI].max() / PHI.min()) if len(PI) else r
        if not np.isfinite(r) or r <= 0:          # every laser off (a hop can land there): nothing to rescale
            break
        if abs(r - 1) < 1e-10 and k > 0:
            break
        c /= r
    if not np.isfinite(c) or c <= 0:
        c = 1.0; x = x0.copy()
    for _ in range(3000):                         # 0.999^3000 = 0.05; give up after that, the caller sees infeasible
        fe, rat = plain_score(np.clip(x, lo, hi))[1:]
        if fe or not all(np.isfinite(v) for v in rat.values()):
            break
        c *= 0.999; x = x0.copy(); x[PI] *= c
    if not a.vscan:
        return np.clip(x, lo, hi)
    cands = [np.clip(x, lo, hi), np.clip(x0, lo, hi)]
    try:
        cf = float(_VALS[LV["i"]](jnp.asarray(sp.project_np(z))[None])[1][0])
        xf_ = x0.copy(); xf_[PI] *= cf; cands.append(np.clip(xf_, lo, hi))
    except Exception:
        pass
    for m_ in (0.999, 0.997, 0.99, 0.97, 0.93, 0.85):
        xm = x0.copy(); xm[PI] *= c * m_; cands.append(np.clip(xm, lo, hi))
    best_, bx = np.inf, cands[0]
    for xc in cands:
        sc_, fe_, _ = plain_score(xc)
        if fe_ and sc_ < best_:
            best_, bx = sc_, xc
    return bx


# ------------------------------------------------------------------ starts
if a.starts:
    _S = json.load(open(a.starts))
    _xs, _labels = _S["xs"], _S["labels"]
elif a.srcs:
    _xs, _labels = [], []
    for src in a.srcs.split(","):
        try:
            _xs.append(load_x(src)); _labels.append(src.replace("{tid}", a.tid).split("/")[-1])
        except FileNotFoundError:
            pass
else:
    _xs, _labels = [load_x(a.src)], [a.src.split("/")[-1]]
cand = []
for xx, lb in zip(_xs, _labels):
    xx = np.asarray(xx, float)
    sc, fe, _ = plain_score(xx)
    cand.append((sc if fe else np.inf, lb, xx))
cand.sort(key=lambda c: c[0])
RESERVE = [c for c in cand[a.k:a.k + a.pool] if np.isfinite(c[0])]
cand = cand[:a.k]
RETIRED = []
K = len(cand)
TOLK = np.full(K, a.tol)                               # ref --tol-adapt: per-start delta tolerance
labels = [c[1] for c in cand]
Z = np.stack([sp.to_z(c[2]) for c in cand])
start_plain = np.array([c[0] for c in cand])
if a.obj == "barrier":                     # strictly inside every power surface: shrink the lasers until the barrier is finite
    for k in range(K):
        for _ in range(300):
            if batched(val, Z[k:k + 1])[0][0] < 1e3:
                break
            x_ = np.array(to_x(jnp.asarray(Z[k]))); x_[PI] *= 0.995; Z[k] = sp.to_z(np.clip(x_, lo, hi))
log(f"{a.tid} n={n} K={K} fp={FP} (fixed laser {FIXED_LASER}) hess={a.hess} h={a.fdh} gpu_tr={a.gpu_tr}")


def sync(x):
    jax.block_until_ready(x)
    return x


# ============================================================================ bench
if a.mode == "bench":
    def tm(fn, rep=5):
        fn(); t = time.time()
        for _ in range(rep):
            fn()
        return (time.time() - t) / rep
    t = time.time(); F = batched(val, Z)[0]; log(f"val compile {time.time() - t:.1f}s")
    t = time.time(); D = measure_bisect(Z, F); log(f"bisect (incl compile) {time.time() - t:.2f}s")
    log(f"bisect {tm(lambda: measure_bisect(Z, F), 2):.3f}s")
    t = time.time(); D2 = PROBES.bisect(Z, F, a.tol); log(f"probe bisect (incl compile) {time.time() - t:.2f}s; equal {np.array_equal(D, D2)}")
    log(f"probe bisect {tm(lambda: PROBES.bisect(Z, F, a.tol), 2):.3f}s")
    for B in (64, 256, 1024):
        ZZ = np.repeat(Z, B // K + 1, 0)[:B]
        t = time.time(); sync(val(jnp.asarray(ZZ))); tc = time.time() - t
        log(f"val B={B}: {tm(lambda: sync(val(jnp.asarray(ZZ)))) * 1e3:.2f} ms (compile {tc:.1f}s)")
    for B in (256, 1024, 2048):
        ZZ = jnp.asarray(np.repeat(Z, B // K + 1, 0)[:B]); DD = jnp.asarray(np.repeat(D, B // K + 1, 0)[:B])
        t = time.time(); sync(_gchunk(ZZ, DD)); tc = time.time() - t
        log(f"grad B={B}: {tm(lambda: sync(_gchunk(ZZ, DD))) * 1e3:.2f} ms (compile {tc:.1f}s)")
    t = time.time(); sync(deriv_fd(Z, D)); log(f"deriv_fd central first {time.time() - t:.1f}s")
    log(f"deriv_fd central {tm(lambda: sync(deriv_fd(Z, D))) * 1e3:.1f} ms")
    t = time.time(); sync(deriv_fd(Z, D, central=False)); log(f"deriv_fd fwd first {time.time() - t:.1f}s")
    log(f"deriv_fd fwd {tm(lambda: sync(deriv_fd(Z, D, central=False))) * 1e3:.1f} ms")
    g, H = deriv_fd(Z, D)
    gn = np.asarray(g)
    free = np.stack([~at_bounds(Z[k], gn[k]) for k in range(K)])
    rad0 = np.array([float(r) for r in a.radii.split(",")])
    RR = np.tile(np.concatenate([rad0, [0.3, 1, 3]]), (K, 1))
    t = time.time(); sync(tr_gpu(g, H, jnp.asarray(free), jnp.asarray(RR))); log(f"tr_gpu first {time.time() - t:.1f}s")
    log(f"tr_gpu {tm(lambda: sync(tr_gpu(g, H, jnp.asarray(free), jnp.asarray(RR)))) * 1e3:.1f} ms")
    Hn = np.asarray(H)

    def cpu_tr():
        for k in range(K):
            f_ = free[k]
            lam, V = np.linalg.eigh(Hn[k][np.ix_(f_, f_)])
            tr_steps(lam, V, gn[k][f_], RR[k])
    log(f"cpu eigh+tr {tm(cpu_tr, 3) * 1e3:.1f} ms")
    log(f"final_x x K {tm(lambda: [final_x(Z[k]) for k in range(K)], 1):.2f}s")
    act = list(range(K))
    t = time.time(); G0, frees, Hs = deriv_free(Z, D, act); log(f"deriv_free first {time.time() - t:.1f}s; free {[int(f.sum()) for f in frees]}")
    log(f"deriv_free {tm(lambda: deriv_free(Z, D, act)) * 1e3:.1f} ms")
    def cpu_free(pool=None):
        def one(j):
            lam, V = np.linalg.eigh(Hs[j]); return tr_steps(lam, V, G0[j][frees[j]], RR[j])
        return list(pool.map(one, act)) if pool else [one(j) for j in act]
    log(f"cpu eigh+tr free blocks serial {tm(cpu_free, 3) * 1e3:.1f} ms")
    from concurrent.futures import ThreadPoolExecutor
    for nt in (2, 3, 6):
        pool = ThreadPoolExecutor(nt)
        log(f"cpu eigh+tr free blocks {nt} threads {tm(lambda: cpu_free(pool), 3) * 1e3:.1f} ms")
    sys.exit()

# ============================================================================ check: FD vs exact
if a.mode == "check":
    F = batched(val, Z)[0]
    D = measure_bisect(Z, F)
    t = time.time(); Ge, He = deriv_exact(Z, D); log(f"exact H (incl compile) {time.time() - t:.1f}s")
    t = time.time(); Ge, He = deriv_exact(Z, D); log(f"exact H {time.time() - t:.2f}s")
    rad0 = np.array([float(r) for r in a.radii.split(",")])
    res = dict(tid=a.tid, n=n, K=K, cases=[])
    for mode, hs in (("central", (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)), ("fwd", (1e-3, 1e-4, 1e-5, 1e-6))):
        for h in hs:
            a.fdh = h
            t = time.time(); g, H = deriv_fd(Z, D, central=mode == "central"); sync(H); tt = time.time() - t
            g, H = np.asarray(g), np.asarray(H)
            for k in range(K):
                fr = ~(at_bounds(Z[k], np.nan_to_num(Ge[k])) | ~np.isfinite(Ge[k]) | ~np.isfinite(He[k]).all(0))
                he, hf = He[k][np.ix_(fr, fr)], H[k][np.ix_(fr, fr)]
                ge, gf = Ge[k][fr], g[k][fr]
                le, Ve = np.linalg.eigh(he); lf, Vf = np.linalg.eigh(hf)
                Se = tr_steps(le, Ve, ge, rad0); Sf = tr_steps(lf, Vf, gf, rad0)
                # value the TR trial points of both Hessians on the fused path
                tri = []
                for S_ in (Se, Sf):
                    for s_ in S_:
                        sv = np.zeros(n); sv[fr] = s_
                        tri.append(sp.project_np(Z[k] + sv * D[k]))
                ft = batched(val, np.array(tri), B=64)[0] - F[k]
                fe_, ff_ = ft[:len(rad0)], ft[len(rad0):]
                c = dict(mode=mode, h=h, k=k, t=tt, g_rel=float(np.linalg.norm(gf - ge) / np.linalg.norm(ge)),
                         H_rel=float(np.linalg.norm(hf - he) / np.linalg.norm(he)),
                         lmin_e=float(le[0]), lmin_f=float(lf[0]), lmax_e=float(le[-1]), lmax_f=float(lf[-1]),
                         nneg_e=int((le < 0).sum()), nneg_f=int((lf < 0).sum()),
                         best_df_exact=float(fe_.min()), best_df_fd=float(ff_.min()),
                         df_exact=fe_.tolist(), df_fd=ff_.tolist(),
                         step_rel=[float(np.linalg.norm(x_ - y_) / max(np.linalg.norm(x_), 1e-300)) for x_, y_ in zip(Se, Sf)])
                res["cases"].append(c)
                log(f"{mode} h={h:g} k={k} ({tt:.2f}s): |dg|/|g| {c['g_rel']:.1e} |dH|/|H| {c['H_rel']:.1e}  lmin {le[0]:+.3e}/{lf[0]:+.3e}"
                    f" lmax {le[-1]:.3e}/{lf[-1]:.3e} nneg {c['nneg_e']}/{c['nneg_f']}  best df exact {fe_.min():+.3e} fd {ff_.min():+.3e}"
                    f"  step rel {np.median(c['step_rel']):.1e}")
    if a.out:
        json.dump(res, open(a.out, "w"))
    sys.exit()

def _lr_at(z):
    x = to_x(z); off = PMASK & (x <= 1e-12); x = jnp.where(off, 1e-30, x); c = jnp.ones(())
    p_norm = LEVELS[0]
    for _ in range(FP):
        xs = jnp.where(off, 1e-30, x * jnp.where(PMASK, c, 1.0))
        lr = log_ratios(xs, *powers_fused(xs))
        c = c * jnp.exp(-jax.nn.logsumexp(p_norm * lr) / p_norm)
    xs = jnp.where(off, 1e-30, x * jnp.where(PMASK, c, 1.0))
    return log_ratios(xs, *powers_fused(xs))


LR_AT = jax.jit(_lr_at)
# ============================================================================ kink (ref lane): profile along the most negative eigenvector
if a.mode == "kink":
    F = batched(val, Z)[0].astype(float)
    D = measure_delta(Z, F)
    act = list(range(K)) if not a.dk else [int(v) for v in a.dk.split(",")]
    G0, frees, Hs = deriv_free(Z, D, act)
    TT = np.concatenate([-np.logspace(-1, -7, 13), [0.0], np.logspace(-7, -1, 13)])
    for j, k in enumerate(act):
        fr = frees[j]; g = G0[j][fr]; Hf = Hs[j]
        lam, V = np.linalg.eigh(Hf)
        fi = np.where(fr)[0]
        for which in (0, 1, len(lam) - 1):
            u = np.zeros(n); u[fr] = V[:, which]
            P = np.array([sp.project_np(Z[k] + t * u * D[k]) for t in TT])
            fv = batched(val, P)[0] - F[k]
            Gp = grads_np(P, np.repeat(D[k][None], len(P), 0)) @ u
            LR = np.array([np.sort(np.asarray(LR_AT(jnp.asarray(p_))))[-3:][::-1] for p_ in P])
            AM = [int(np.argmax(np.asarray(LR_AT(jnp.asarray(p_))))) for p_ in P]
            top = np.argsort(-np.abs(V[:, which]))[:5]
            log(f"=== start {k} f {F[k]:.6f} eig #{which} lam {lam[which]:+.3e} g.u {g @ V[:, which]:+.2e}; top comps " +
                " ".join(f"{pairs[fi[i]][0]}.{pairs[fi[i]][1]}:{V[i, which]:+.2f}" for i in top))
            for t, f_, gp, lr, am in zip(TT, fv, Gp, LR, AM):
                log(f"   t {t:+.1e}  df {f_:+.3e}  g.u {gp:+.3e}  lr top3 {lr[0]:+.3e} {lr[1]:+.3e} {lr[2]:+.3e} argmax {am}")
    sys.exit()

# ============================================================================ valley (ref lane): floor steps + stiff-subspace corrections
if a.mode == "valley":
    F = batched(val, Z)[0].astype(float)
    D = measure_delta(Z, F)
    act = list(range(K)) if not a.dk else [int(v) for v in a.dk.split(",")]
    G0, frees, Hs = deriv_free(Z, D, act)
    RD = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300])
    TAUS = (1e-1, 1e-2, 1e-3)
    NC = 4
    res = []
    for j, k in enumerate(act):
        fr = frees[j].copy(); g = G0[j][fr]; Hf = Hs[j]
        if not (np.isfinite(Hf).all() and np.isfinite(g).all()):
            continue
        lam, V = np.linalg.eigh(Hf)
        S = tr_steps(lam, V, g, RD)
        S, _, fx = tr_bound_u(Z[k], fr, g, Hf, RD, S)
        fi = np.where(fr)[0]; keep = ~np.isin(fi, fx)
        kf = np.zeros(n, bool); kf[fi[keep]] = True
        Hk = Hf[np.ix_(keep, keep)]; lk, Vk = np.linalg.eigh(Hk)
        def pt(sv_full):
            return sp.project_np(Z[k] + sv_full * D[k])
        Z1 = []
        for s_ in S:
            sv = np.zeros(n); sv[fr] = s_; Z1.append(pt(sv))
        Z1 = np.array(Z1)
        f0 = batched(val, Z1)[0] - F[k]
        out = dict(k=k, f=float(F[k]), R=RD.tolist(), plain=f0.tolist(), lam_top=lk[-12:].tolist(), corr={})
        log(f"=== start {k} f {F[k]:.6f} nfree {int(fr.sum())} fixed {len(fx)} |g| {np.linalg.norm(g):.2e}  lam top " + " ".join(f"{v:.1e}" for v in lk[-8:]))
        log("  plain TR  " + " ".join(f"{r:g}:{v:+.1e}" for r, v in zip(RD, f0)))
        for tau in TAUS:
            sel = lk > tau * lk.max()
            Vs, ls = Vk[:, sel], lk[sel]
            Zc = Z1.copy(); best = f0.copy(); traj = [f0.tolist()]
            for c in range(NC):
                Gc = grads_np(Zc, np.repeat(D[k][None], len(Zc), 0))
                for i in range(len(Zc)):
                    gk_ = np.nan_to_num(Gc[i][kf])
                    cw = -(Vs @ ((Vs.T @ gk_) / ls))
                    cv = np.zeros(n); cv[kf] = cw
                    Zc[i] = sp.project_np(Zc[i] + cv * D[k])
                fc = batched(val, Zc)[0] - F[k]
                traj.append(fc.tolist()); best = np.minimum(best, fc)
            out["corr"][str(tau)] = dict(nstiff=int(sel.sum()), traj=traj)
            log(f"  tau {tau:g} ({int(sel.sum())} stiff) after {NC} corr " + " ".join(f"{r:g}:{v:+.1e}" for r, v in zip(RD, traj[-1])))
            log(f"        best over corr          " + " ".join(f"{r:g}:{v:+.1e}" for r, v in zip(RD, best)))
        res.append(out)
    if a.out:
        json.dump(res, open(a.out, "w"))
    sys.exit()

# ============================================================================ diag (alg lane): model error along TR steps / eigendirections
if a.mode == "diag":
    F = batched(val, Z)[0].astype(float)
    D = measure_delta(Z, F)
    act = list(range(K)) if not a.dk else [int(v) for v in a.dk.split(",")]
    G0, frees, Hs = deriv_free(Z, D, act)
    RD = np.logspace(-3.5, 1, 19)
    res = []
    for j, k in enumerate(act):
        fr = frees[j]; g = G0[j][fr]; Hf = Hs[j]
        if not (np.isfinite(Hf).all() and np.isfinite(g).all()):
            log(f"start {k}: non-finite H, skip"); continue
        lam, V = np.linalg.eigh(Hf); gv = V.T @ g; nf = int(fr.sum())
        def pt(s, k=k, fr=fr):
            sv = np.zeros(n); sv[fr] = s; return sp.project_np(Z[k] + sv * D[k])
        log(f"  delta at the grid floor {GRID[0]:.0e}: {int((D[k] <= GRID[0]).sum())} coords " + str([pairs[i] for i in np.where(D[k] <= GRID[0])[0]][:6]))
        log(f"=== start {k} {labels[k]} f {F[k]:.6f} nfree {nf} |g| {np.linalg.norm(g):.2e} lam min {lam[0]:.2e} max {lam[-1]:.2e} nneg {(lam < 0).sum()}")
        q = np.quantile(np.abs(lam), [0, .1, .25, .5, .75, .9, 1]); log("  |lam| quantiles " + " ".join(f"{v:.1e}" for v in q))
        nl = np.abs(gv / lam); o_ = np.argsort(-nl)[:8]
        log("  largest Newton comps |gv/lam| (lam): " + " ".join(f"{nl[i]:.1e}({lam[i]:.1e})" for i in o_))
        lrv = np.asarray(LR_AT(jnp.asarray(Z[k]))); o_ = np.argsort(-lrv)[:6]
        log("  top log-ratios (idx:val): " + " ".join(f"{i}:{lrv[i]:+.2e}" for i in o_) + f"  gap12 {lrv[o_[0]] - lrv[o_[1]]:.2e}")
        S = tr_steps(lam, V, g, RD)
        # profile along the r=0.03 step and its reverse: kink test (slope left vs right)
        i3 = int(np.argmin(np.abs(RD - 0.03))); u = S[i3] / np.linalg.norm(S[i3])
        tp = np.array([-0.03, -0.01, -0.003, -0.001, -3e-4, -1e-4, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
        fp_ = batched(val, np.array([pt(t_ * u) for t_ in tp]))[0] - F[k]
        LRp = np.array([np.asarray(LR_AT(jnp.asarray(pt(t_ * u)))) for t_ in tp])
        log("  profile along u (t: df/t, argmax lr): " + " ".join(f"{t_:+.0e}:{d_ / t_:+.2e},{int(np.argmax(l_))}" for t_, d_, l_ in zip(tp, fp_, LRp)) + f"  g.u {g @ u:+.2e}")
        # attribution of the model error at the breaking radius: leave-one-coordinate-out
        fS = batched(val, np.array([pt(s_) for s_ in S]))[0] - F[k]
        mS = S @ g + 0.5 * np.einsum("ri,ij,rj->r", S, Hf, S)
        brk = [i for i in range(len(RD)) if fS[i] > 0.5 * mS[i]]
        ib = brk[0] if brk else len(RD) - 1
        sb = S[ib]; fi = np.where(fr)[0]
        rows = []
        for jj in range(nf):
            s2 = sb.copy(); s2[jj] = 0; rows.append(pt(s2))
        fl = batched(val, np.array(rows))[0] - F[k]
        ml = np.array([(lambda s2: s2 @ g + 0.5 * s2 @ Hf @ s2)(np.where(np.arange(nf) == jj, 0, sb)) for jj in range(nf)])
        cj = (fS[ib] - fl) - (mS[ib] - ml)
        o_ = np.argsort(-cj)[:6]
        log(f"  break r {RD[ib]:.1e}: pred {mS[ib]:.2e} actual {fS[ib]:.2e}; coords removing most model error:")
        for jj in o_:
            log(f"     {pairs[fi[jj]]} kind {sp.kind[fi[jj]]} s_j {sb[jj]:+.2e} D {D[k][fi[jj]]:.1e} z {Z[k][fi[jj]]:+.3e}  err share {cj[jj]:+.2e}  diag H {Hf[jj, jj]:.2e} g {g[jj]:+.1e}")
        Sb, nch = tr_bound(Z[k], fr, g, Hf, lam, V, RD, S)
        fB = batched(val, np.array([pt(s_) for s_ in Sb]))[0] - F[k]
        mB = Sb @ g + 0.5 * np.einsum("ri,ij,rj->r", Sb, Hf, Sb)
        fi_ = np.where(fr)[0]; nb = int(((sp.kind[fi_] != PER) & ((Z[k][fi_] >= sp.zhi[fi_] - 1e-12) | (Z[k][fi_] <= sp.zlo[fi_] + 1e-12))).sum())
        log(f"  BOUND: {nb} free coords at a bound, {nch} radii changed; best df plain {fS.min():.3e} (r {RD[np.argmin(fS)]:.1e}) -> bound-consistent {fB.min():.3e} (r {RD[np.argmin(fB)]:.1e})")
        Su, nr_, fx_ = tr_bound_u(Z[k], fr, g, Hf, RD, S)
        fU = batched(val, np.array([pt(s_) for s_ in Su]))[0] - F[k]
        ib_ = int(np.argmin(fB)); sv_ = np.zeros(n); sv_[fr] = Sb[ib_]; zn = Z[k] + sv_ * D[k]
        ncross = int(((sp.kind != PER) & ((zn > sp.zhi + 1e-12) | (zn < sp.zlo - 1e-12))).sum())
        log(f"    union active set: {nr_} rounds, {len(fx_)} fixed; best df {fU.min():.3e} (r {RD[np.argmin(fU)]:.1e}); per-radius best step crosses a bound in {ncross} coords")
        log("    per r (pred/actual): " + " ".join(f"{r_:.0e}:{a_:.1e}/{b_:.1e}" for r_, a_, b_ in zip(RD, mB, fB)))
        sig = np.array([-(s @ (g + Hf @ s)) / max(s @ s, 1e-300) for s in S])
        pred = S @ g + 0.5 * np.einsum("ri,ij,rj->r", S, Hf, S)
        h = a.dh
        rows = [pt(h * s) for s in S] + [pt(s) for s in S]
        Gr = grads_np(np.array(rows), np.repeat(D[k][None], len(rows), 0))[:, fr]
        Gh, G1 = Gr[:len(S)], Gr[len(S):]
        cand, info = [], []
        for i, s in enumerate(S):
            Tvv = 2 / h ** 2 * (Gh[i] - g - h * Hf @ s)
            inv = lambda b: V @ ((V.T @ b) / (lam + sig[i]))
            ag = -0.5 * inv(Tvv)
            asoc = -inv(G1[i] - g - Hf @ s)
            cand += [pt(s), pt(s + ag), pt(s + asoc), pt(s + 2 * asoc)]
            info.append((np.linalg.norm(ag) / np.linalg.norm(s), np.linalg.norm(asoc) / np.linalg.norm(s), s @ Tvv / 6))
        fv = batched(val, np.array(cand), B=64)[0].reshape(len(S), 4) - F[k]
        log("  r        |s|      sigma     pred       df(s)     T3/6      df(s+a_geo) |a|/|s|  df(s+soc)  df(s+2soc) |soc|/|s|")
        for i, r in enumerate(RD):
            log(f"  {r:8.1e} {np.linalg.norm(S[i]):8.1e} {sig[i]:9.2e} {pred[i]:10.3e} {fv[i,0]:10.3e} {info[i][2]:10.3e} {fv[i,1]:10.3e} {info[i][0]:8.2e} {fv[i,2]:10.3e} {fv[i,3]:10.3e} {info[i][1]:8.2e}")
        # per eigendirection validity of the quadratic model
        T_ = np.logspace(-3, 1, 9)
        rows = [pt(sg * t * V[:, i]) for i in range(nf) for sg in (1, -1) for t in T_]
        dv = batched(val, np.array(rows), B=128)[0].reshape(nf, 2, len(T_)) - F[k]
        tt = np.array([1, -1])[:, None] * T_[None]
        mdl = gv[:, None, None] * tt[None] + 0.5 * lam[:, None, None] * tt[None] ** 2
        err = np.abs(dv - mdl) / np.maximum(np.abs(mdl), 1e-12)
        ok = err <= 0.3
        tval = np.array([T_[np.argmax(~ok[i].all(0))] if (~ok[i].all(0)).any() else np.inf for i in range(nf)])
        for b0, b1 in ((-np.inf, 0), (0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, np.inf)):
            sel = (lam >= b0) & (lam < b1)
            if sel.any():
                log(f"  lam in [{b0:.0e},{b1:.0e}): {sel.sum():3d} dirs, first t with model err>30%: median {np.median(tval[sel]):.1e} min {tval[sel].min():.1e};"
                    f" |gv| med {np.median(np.abs(gv[sel])):.1e}")
        res.append(dict(k=k, f=float(F[k]), lam=lam.tolist(), gv=gv.tolist(), R=RD.tolist(), pred=pred.tolist(), df=fv.tolist(),
                        info=[list(map(float, x)) for x in info], tval=tval.tolist(), dv=dv.tolist()))
    if a.out:
        json.dump(res, open(a.out, "w"))
    sys.exit()

# ============================================================================ refine
POOL = None
if a.threads > 0:
    from concurrent.futures import ThreadPoolExecutor
    POOL = ThreadPoolExecutor(a.threads)
rad0 = np.array([float(r) for r in a.radii.split(",")])
t = time.time()
F = batched(val, Z)[0].astype(float)
TM["val_compile"] = time.time() - t
log(f"{K} starts: " + "  ".join(f"{l} plain {s_:.4f} f {f_:.4f}" for l, s_, f_ in zip(labels, start_plain, F)))
best_r = np.ones(K); stall = np.zeros(K, int); done = np.zeros(K, bool)
hist = [dict(it=0, t=time.time() - T0, f=F.tolist())]
T = dict(delta=0.0, deriv=0.0, eig=0.0, val=0.0, verify=0.0, first_deriv=0.0, n_hess=0, eig_overlap=0.0)
HC = {}                                                # fdfree Hessian cache per start: [it, free, Hff, (lam, V)]
t_loop = time.time()
BV = [(np.inf, None, None) for _ in range(K)]


_HDUMP = _G.AppendDump("hist")                       # checkpoints serialise only the new history


def save(final=False):
    t = time.time()
    res = []
    for k in range(K):
        try:
            xf = final_x(Z[k])
            sf, feas, rat = plain_score(xf)
            if feas and sf < BV[k][0]:
                BV[k] = (sf, xf, rat)
        except Exception:
            _G.slot_error(log, "verification", k)
        sf, xf, rat = BV[k]; feas = bool(np.isfinite(sf))
        r = dict(src=labels[k], start=float(start_plain[k]), final_f=float(F[k]), final_plain=sf, feasible=feas, ratios=rat,
                 x=None if xf is None else xf.tolist())
        if final and a.official and xf is not None:
            r["official"], r["official_powers"], _ = official_score(xf)
        res.append(r)
    T["verify"] += time.time() - t
    res = res + RETIRED
    if final:                                        # the final entry carries the verified scores
        hist[-1]["plain"] = [r_["final_plain"] for r_ in res]
    ok = [r for r in res if r["feasible"]]
    b = min(ok, key=lambda r: r["final_plain"]) if ok else None
    out = dict(tid=a.tid, method="trx", obj=a.obj, levels=LEVELS, hess=a.hess, fdh=a.fdh, fp=FP, dmode=a.dmode, every=a.every, K=K, iters=it,
               secs=time.time() - T0, it_per_s=it / max(time.time() - t_loop, 1e-9), timing=T, compile=TM,
               best_start=float(np.min(start_plain)),
               final_plain=b["final_plain"] if b else None, official=b.get("official") if b else None,
               x=b["x"] if b else None, starts=res, hist=hist, args=vars(a),
               e10=float(np.min(start_plain)), feasible=bool(b), hop=HP["stats"] if HP else None, tolk=TOLK.tolist(), n_tol=TA["n"] if TA else 0)
    if a.out:
        _HDUMP.dump(out, a.out)
    return out


it = 0
CL = None
if a.clone:
    _c = [float(v) for v in a.clone.split(":")]
    CL = dict(next=_c[0] * a.secs, margin=_c[1], r=_c[2], every=_c[3] if len(_c) > 3 else 0, keep=int(_c[4]) if len(_c) > 4 else 1, prot=int(_c[5]) if len(_c) > 5 else 1,
              rng=np.random.default_rng(0))
RV = None
if a.revive:
    _c = a.revive.split(":")
    RV = dict(max=int(_c[0]), from_x=int(_c[1]), r=float(_c[2]), n=np.zeros(K, int), f=np.full(K, np.inf), rng=np.random.default_rng(1))
PREV = {}
FH = _G.History()
LOADED = np.zeros(K, int)
DG = dict(acc=[])
D = None
Hc = None


def solve(b):
    k, g, free, Hf = b
    ok = np.isfinite(Hf).all()
    if not ok:                                   # non-finite FD column: drop those coordinates
        good = np.isfinite(Hf).all(0)
        fi = np.where(free)[0]
        free = free.copy(); free[fi[~good]] = False
        Hf = Hf[np.ix_(good, good)]
    gf = g[free]
    if ok and k in HC and HC[k][3] is not None and HC[k][2] is Hf:
        lam, V = HC[k][3]
    else:
        lam, V = np.linalg.eigh(Hf)
        if ok and k in HC and HC[k][2] is Hf:
            HC[k][3] = (lam, V)
    RR = np.unique(np.concatenate([rad0, best_r[k] * np.array([0.3, 1, 3])]))
    SS = tr_steps(lam, V, gf, RR)
    if TRACE is not None:
        NEWT[k] = float(np.linalg.norm((V.T @ gf) / lam)) if lam[0] > 0 else float("nan")
    if a.bnd == 1:
        SS, nch = tr_bound(Z[k], free, gf, Hf, lam, V, RR, SS)
        T["n_bnd"] = T.get("n_bnd", 0) + nch
    elif a.bnd >= 2:
        SS, nch, fx = tr_bound_u(Z[k], free, gf, Hf, RR, SS)
        T["n_bnd"] = T.get("n_bnd", 0) + nch
        if len(fx):
            BFIX.setdefault(k, np.zeros(n, bool))[fx] = True
    return k, free, gf, Hf, lam, SS, RR


solve = _G.guard_solve(solve, log, n, rad0)           # a failing slot gets zero steps instead of ending the run


SH = {}                                                # infra --subhist: per start, recent accepted steps in w


def sub_dirs(k, fr, g=None):
    """infra --sub: cached H embedded on the current free set fr (rows of newly free coordinates zero) and the directions
    to re-measure: the a.sub eigenvectors of largest |lambda| of the cached H (restricted, re-orthonormalised) plus the
    unit vectors of the newly free coordinates."""
    fo, Ho = HC[k][1], np.nan_to_num(HC[k][2])
    fi = np.where(fr)[0]
    inold = fo[fi]
    po = np.searchsorted(np.where(fo)[0], fi[inold])
    Hb = np.zeros((len(fi), len(fi)))
    Hb[np.ix_(inold, inold)] = Ho[np.ix_(po, po)]
    U = np.zeros((len(fi), 0))
    if a.sub > 0:
        ev = HC[k][3]
        if ev is None or len(ev[0]) != len(Ho):
            ev = np.linalg.eigh(0.5 * (Ho + Ho.T))
        lam, V = ev
        top = np.argsort(-np.abs(lam), kind="stable")[:a.sub]
        U = np.zeros((len(fi), len(top))); U[inold] = V[po][:, top]
        if a.subhist > 0:
            ex = [v[fi] for v in SH.get(k, [])[-a.subhist:]] + ([np.nan_to_num(g[fi])] if g is not None else [])
            if ex:
                X_ = np.stack(ex, 1); X_[~inold] = 0.0
                X_ = X_ / np.maximum(np.linalg.norm(X_, axis=0), 1e-300)
                U = np.concatenate([X_, U], 1)          # history first: kept by the rank filter
        U, _r = np.linalg.qr(U)
        U = U[:, np.abs(np.diag(_r)) > 1e-8 * max(np.abs(np.diag(_r)).max(), 1e-300)]
    newi = np.where(~inold)[0]
    En = np.zeros((len(fi), len(newi))); En[newi, np.arange(len(newi))] = 1.0
    return fr, Hb, np.concatenate([U, En], 1)


def sub_update(Hb, Q, Y):
    """H with its action on span(Q) replaced by the measured Y = H Q (Q orthonormal), symmetric:
    (I-P) Hb (I-P) + Y Q^T + Q Y^T - Q M Q^T, M = sym(Q^T Y)"""
    HQ = Hb @ Q
    R_ = Hb - HQ @ Q.T - Q @ HQ.T + Q @ (Q.T @ HQ) @ Q.T
    M = 0.5 * (Q.T @ Y + Y.T @ Q)
    H = R_ + Y @ Q.T + Q @ Y.T - Q @ M @ Q.T
    return 0.5 * (H + H.T)


TRACE = open(a.trace, "w") if a.trace else None
NEWT = {}
PROF = [int(v) for v in a.prof.split(":")] if a.prof else None
if PROF:
    import ctypes
    _cudart = ctypes.CDLL(os.path.join(os.path.dirname(jax.__file__), "..", "nvidia", "cu13", "lib", "libcudart.so.13"))
HP = None
if a.hop:
    _h = [float(v) for v in a.hop.split(":")]
    HP = dict(rmin=_h[0], rmax=_h[1], cits=int(_h[2]) if len(_h) > 2 else 200, cthr=_h[3] if len(_h) > 3 else 1e-6,
              adapt=int(_h[4]) if len(_h) > 4 else 0, R=float(np.sqrt(_h[0] * _h[1])),
              rng=np.random.default_rng(2), arch=[], par={}, stats=[])


TA = None
if a.tol_adapt:
    _t = a.tol_adapt.split(":")
    TA = dict(cits=int(_t[0]), cthr=float(_t[1]), fac=float(_t[2]), min=float(_t[3]), t0=np.zeros(K, int), n=0)


def tol_check(it):
    """--tol-adapt: converged / creeping slots get a finer delta scale instead of stopping"""
    global D
    ch = []
    for k in range(K):
        if TOLK[k] <= TA["min"] * (1 + 1e-9):
            continue
        t0 = max(LOADED[k], TA["t0"][k])
        old = FH.last(t0, it - TA["cits"])
        if done[k] or (old is not None and old[k] - F[k] < TA["cthr"]):
            ch.append(k)
    for k in ch:
        TOLK[k] = max(TOLK[k] * TA["fac"], TA["min"]); TA["t0"][k] = it; TA["n"] += 1
        log(f"  slot {k}: {'converged' if done[k] else 'creeping'} at f {F[k]:.6f} -> delta tol {TOLK[k]:.0e}")
        done[k] = False; stall[k] = 0; best_r[k] = 1.0; HC.pop(k, None); PREV.pop(k, None); BFIX.pop(k, None)
    if ch:
        D = None


def hop_check(it):
    """--hop: archive converged / creeping slots and restart them from the best point found so far plus a random kick"""
    global D
    conv = []
    for k in range(K):
        if TA is not None and TOLK[k] > TA["min"] * (1 + 1e-9):
            continue                                    # --tol-adapt first refines the scale
        old = FH.last(max(LOADED[k], TA["t0"][k] if TA else 0), it - HP["cits"])
        if done[k] or (old is not None and old[k] - F[k] < HP["cthr"]):
            conv.append(k)
    if not conv:
        return
    if D is None:
        D = measure_delta(Z, F)
    for k in conv:
        xf = final_x(Z[k]); sf, feas, rat = plain_score(xf)
        if feas and sf < BV[k][0]:
            BV[k] = (sf, xf, rat)
        RETIRED.append(dict(src=labels[k], start=float(start_plain[k]), final_f=float(F[k]), final_plain=BV[k][0],
                            feasible=bool(np.isfinite(BV[k][0])), ratios=BV[k][2], x=None if BV[k][1] is None else BV[k][1].tolist(),
                            retired_it=it, why="hop:" + ("done" if done[k] else "creep")))
        if lasers_on(Z[k]):                             # all-lasers-off points never become hop parents
            HP["arch"].append((float(F[k]), Z[k].copy(), np.asarray(D[k]).copy(), labels[k], float(start_plain[k]), float(TOLK[k])))
        if k in HP["par"]:
            fp_, R_, it0 = HP["par"].pop(k)
            HP["stats"].append(dict(R=R_, f_parent=fp_, f_child=float(F[k]), its=it - it0, t=time.time() - T0, why="done" if done[k] else "creep"))
            if HP["adapt"]:                             # back to the parent's minimum: kick harder; much worse: kick softer
                d_ = F[k] - fp_
                HP["R"] = float(np.clip(HP["R"] * (2.0 if abs(d_) < 1e-6 else (0.7 if d_ > 1e-3 else 1.0)), HP["rmin"], HP["rmax"]))
            log(f"  hop result slot {k}: R {R_:.3g} parent {fp_:.5f} -> {F[k]:.5f} ({F[k] - fp_:+.2e}) in {it - it0} its" + (f"; next R {HP['R']:.3g}" if HP["adapt"] else ""))
    for k in conv:
        cands = [c for c in HP["arch"]] + [(float(F[j]), Z[j], np.asarray(D[j]), labels[j], float(start_plain[j]), float(TOLK[j])) for j in range(K)
                                           if j not in conv and lasers_on(Z[j])]
        if not cands:                                   # nothing usable to hop from: leave the slot as it is
            continue
        fp_, zp_, dp_, lbp_, spp_, tlp_ = min(cands, key=lambda c: c[0])
        for _ in range(5):
            R_ = (float(np.clip(HP["R"] * np.exp(0.3 * HP["rng"].standard_normal()), HP["rmin"], HP["rmax"])) if HP["adapt"]
                  else float(np.exp(HP["rng"].uniform(np.log(HP["rmin"]), np.log(HP["rmax"])))))
            w_ = HP["rng"].standard_normal(n); w_ *= R_ / np.linalg.norm(w_)
            Z[k] = sp.project_np(zp_ + dp_ * w_)
            F[k] = float(batched(val, Z[k:k + 1])[0][0])
            if np.isfinite(F[k]) and F[k] < 1e2 and lasers_on(Z[k]):
                break
        else:                                           # 5 bad kicks (non-finite / all lasers off): restart at the parent itself
            Z[k] = zp_.copy(); F[k] = float(batched(val, Z[k:k + 1])[0][0]); R_ = 0.0
        log(f"  slot {k}: hop from {lbp_[-30:]} ({fp_:.5f}), |w| {R_:.3g} -> f {F[k]:.5f}")
        labels[k] = _G.cap_label(f"{lbp_}+h{it}"); start_plain[k] = spp_; TOLK[k] = tlp_
        HP["par"][k] = (fp_, R_, it)
        best_r[k] = 1.0; stall[k] = 0; done[k] = False
        BV[k] = (np.inf, None, None); HC.pop(k, None); PREV.pop(k, None); BFIX.pop(k, None); LOADED[k] = it
    D = None


_LG = _G.LoopGuard(log)
while it < a.iters and time.time() - T0 < a.secs and (HP is not None or TA is not None or not done.all()):
    it += 1
    try:
        if (HP is not None or TA is not None) and done.all():
            FH.append((it, F.copy()))
            if TA is not None:
                tol_check(it)
            if HP is not None:
                hop_check(it)
            if done.all():
                break
        if PROF and it == PROF[0]:
            sync(jnp.zeros(1)); _cudart.cudaProfilerStart(); _tp = time.time(); _tp0 = dict(T)
        if PROF and it == PROF[1]:
            sync(jnp.zeros(1)); _cudart.cudaProfilerStop()
            log(f"PROFILED its {PROF[0]}..{PROF[1] - 1}: wall {time.time() - _tp:.3f}s, " + " ".join(f"{k_} {T[k_] - _tp0[k_]:.3f}" for k_ in T))
        t = time.time()
        if D is None or a.dmode == "bisect" or it % a.every == 0:
            D = measure_delta(Z, F)
            Hc = None
            HC.clear()
            BFIX.clear()
            SH.clear()
        t1 = time.time(); T["delta"] += t1 - t
        act = [k for k in range(K) if not done[k]]
        blocks = None                                      # per active start: (k, g, free, Hff)
        outs = None
        if a.hess == "fdfree":
            G0 = grads_np(Z[act], D[act])
            gk = dict(zip(act, G0))
            need, sub = [], {}
            SUBQ = {}                                       # infra --sub: k -> (free, base H on free, Q directions)
            for j, k in enumerate(act):
                fr = free_mask(Z[k], G0[j], k)
                if HC.get(k) is None or it - HC[k][0] >= a.hevery:
                    need.append(k)                          # stale: fresh FD Hessian
                elif a.sub > 0 or (a.hnew and (fr & ~HC[k][1]).any()):
                    SUBQ[k] = sub_dirs(k, fr, G0[j])        # --sub: subspace re-measure; --hnew: rows of new free coordinates only
                elif (fr & ~HC[k][1]).any():
                    need.append(k)                          # a coordinate became free: fresh FD Hessian
                elif not np.array_equal(fr, HC[k][1]):      # free set shrank: the cached block restricted to it
                    keep = fr[HC[k][1]]
                    sub[k] = (fr, HC[k][2][np.ix_(keep, keep)])
            T["n_hess"] += len(need)
            if a.qn != "none":
                for k in act:
                    pv = PREV.get(k)
                    if k in need or k in sub or pv is None or pv[0] != it - 1 or k not in HC or not np.array_equal(pv[1], HC[k][1]):
                        continue
                    fr_ = pv[1]; s_ = pv[2]; y_ = gk[k][fr_] - pv[3]
                    if not np.isfinite(y_).all():
                        continue
                    H_ = HC[k][2]
                    if a.qn == "sr1":
                        r_ = y_ - H_ @ s_; den = r_ @ s_
                        if abs(den) > 1e-8 * np.linalg.norm(r_) * np.linalg.norm(s_):
                            HC[k][2] = H_ + np.outer(r_, r_) / den; HC[k][3] = None; T["n_qn"] = T.get("n_qn", 0) + 1
                    else:
                        ys = y_ @ s_; Hs = H_ @ s_; sHs = s_ @ Hs
                        if ys > 1e-12 and sHs > 1e-12:
                            HC[k][2] = H_ + np.outer(y_, y_) / ys - np.outer(Hs, Hs) / sHs; HC[k][3] = None; T["n_qn"] = T.get("n_qn", 0) + 1
            outs, te = [], 0.0
            LS = None
            if SUBQ:                                        # directional rows of every subspace start, one async batch
                rz, rd = [], []
                for k, (fr, Hb, Q) in SUBQ.items():
                    U = np.zeros((Q.shape[1], n)); U[:, fr] = Q.T
                    E = a.fdh * U * D[k][None]
                    rz += [Z[k][None] + E, Z[k][None] - E]; rd.append(np.broadcast_to(D[k], (2 * Q.shape[1], n)))
                LS = LazyGrads(np.concatenate(rz), np.concatenate(rd))
                T["n_sub"] = T.get("n_sub", 0) + len(SUBQ); T["n_sub_dirs"] = T.get("n_sub_dirs", 0) + sum(q[2].shape[1] for q in SUBQ.values())
            for k in act:                                   # cached Hessians first (no GPU wait)
                if k not in need and k not in SUBQ:
                    fr, Hf = sub.get(k, (HC[k][1], HC[k][2]))
                    tt = time.time(); outs.append(solve((k, gk[k], fr, Hf))); te += time.time() - tt
            o_ = 0
            for k, (fr, Hb, Q) in SUBQ.items():
                q_ = Q.shape[1]
                G_ = LS.rows(o_, o_ + 2 * q_); o_ += 2 * q_
                Y = ((G_[:q_] - G_[q_:])[:, fr] / (2 * a.fdh)).T          # nf x q: H Q
                Hf = sub_update(Hb, Q, Y)
                HC[k] = [HC[k][0], fr, Hf, None]
                tt = time.time(); outs.append(solve((k, gk[k], fr, Hf))); te += time.time() - tt
            for k, fr, Hf in deriv_free_iter(Z, D, need, [gk[k] for k in need]):
                HC[k] = [it, fr, Hf, None]
                tt = time.time(); outs.append(solve((k, gk[k], fr, Hf))); te += time.time() - tt
            T["eig_overlap"] += te
        elif a.hess == "exact":
            G, H = deriv_exact(Z, D)
            G, H = jnp.asarray(G), jnp.asarray(H)
        else:
            need_h = Hc is None or (it - Hc[0]) >= a.hevery
            G, H = deriv_fd(Z, D, central=a.hess == "fd", hess=need_h)
            if need_h:
                Hc = (it, H)
            else:
                H = Hc[1]
        if outs is None and a.gpu_tr:
            sync(H)
        t2 = time.time(); T["deriv"] += t2 - t1
        if it == 1:
            T["first_deriv"] = t2 - t1
        trials, meta = [], []
        STEPS = []
        if outs is None and a.gpu_tr:
            Gn = np.asarray(G)
            bad = ~np.isfinite(Gn) | ~np.isfinite(np.asarray(jnp.isfinite(H).all(1)))
            free = np.stack([~(at_bounds(Z[k], np.nan_to_num(Gn[k])) | bad[k]) for k in range(K)])
            RR = np.stack([np.concatenate([rad0, best_r[k] * np.array([0.3, 1, 3])]) for k in range(K)])
            S_, pred, lmin, nneg = (np.asarray(t_) for t_ in tr_gpu(jnp.nan_to_num(G), jnp.nan_to_num(H), jnp.asarray(free), jnp.asarray(RR)))
            for k in range(K):
                if done[k]:
                    continue
                for j in range(RR.shape[1]):
                    trials.append(sp.project_np(Z[k] + S_[k, j] * D[k]))
                    meta.append((k, RR[k, j], pred[k, j], lmin[k], np.linalg.norm(Gn[k][free[k]]), int(nneg[k])))
        else:
            if blocks is None and outs is None:
                Gn, Hn = np.asarray(G), np.asarray(H)
                blocks = []
                for k in act:
                    g, Hk = Gn[k], Hn[k]
                    bad = ~np.isfinite(g) | ~np.isfinite(Hk).all(0)
                    free = ~(at_bounds(Z[k], np.nan_to_num(g)) | bad)
                    blocks.append((k, g, free, Hk[np.ix_(free, free)]))

            if outs is None:
                outs = list(POOL.map(solve, blocks)) if POOL is not None else [solve(b) for b in blocks]
            for k, free, gf, Hf, lam, SS, RR in outs:
                for r, s_ in zip(RR, SS):
                    sv = np.zeros(n); sv[free] = s_
                    trials.append(sp.project_np(Z[k] + sv * D[k]))
                    meta.append((k, r, gf @ s_ + 0.5 * s_ @ Hf @ s_, lam.min(initial=np.inf), np.linalg.norm(gf), int((lam < 0).sum())))
                    STEPS.append((free, s_, gf))
        if len(STEPS) != len(meta):
            STEPS[:] = [None] * len(meta)
        t3 = time.time(); T["eig"] += t3 - t2
        ft = batched(val, np.array(trials), B=64 if len(trials) <= 64 else 128)[0]
        T["val"] += time.time() - t3
        kk = np.array([m_[0] for m_ in meta])
        if TRACE is not None and it % a.trace_every == 0:
            for k in range(K):
                idx = np.where(kk == k)[0]
                if done[k] or not len(idx):
                    continue
                m0 = meta[idx[0]]
                TRACE.write(json.dumps(dict(it=it, t=round(time.time() - T0, 2), k=k, f=float(F[k]), g=float(m0[4]), lmin=float(m0[3]), nneg=m0[5],
                                            nfree=int(STEPS[idx[0]][0].sum()) if STEPS[idx[0]] is not None else -1,
                                            nfix=int(BFIX[k].sum()) if k in BFIX else 0, newt=NEWT.get(k, float("nan")),
                                            r=[float(meta[j][1]) for j in idx], pred=[float(meta[j][2]) for j in idx],
                                            act=[float(ft[j] - F[k]) for j in idx])) + "\n")
            TRACE.flush()
        msg = []
        _acc = []
        for k in range(K):
            if done[k]:
                continue
            idx = np.where(kk == k)[0]
            j = idx[np.argmin(ft[idx])]
            if ft[j] < F[k] - 1e-12:
                msg.append(f"{k}:{ft[j]:.5f}(r{meta[j][1]:g})")
                _acc.append((k, float(meta[j][1]), float(meta[j][2]), float(ft[j] - F[k])))
                if a.subhist > 0:
                    SH.setdefault(k, []).append((trials[j] - Z[k]) / D[k]); SH[k] = SH[k][-a.subhist:]
                Z[k] = trials[j]; F[k] = ft[j]; best_r[k] = meta[j][1]; stall[k] = 0
                if STEPS[j] is not None:
                    PREV[k] = (it, STEPS[j][0], STEPS[j][1], STEPS[j][2])
            else:
                msg.append(f"{k}:rej |g| {meta[j][4]:.1e} lmin {meta[j][3]:.1e}")
                best_r[k] = max(best_r[k] * 0.1, 1e-5); stall[k] += 1
                if a.hevery > 1:
                    Hc = None                      # stale Hessian rejected: refresh
                    if k in HC and HC[k][0] < it:   # only a stale one; a fresh H at the same point would repeat
                        HC.pop(k, None)
                if stall[k] >= a.lvl_stall and LV["i"] < len(LEVELS) - 1:
                    pass
                elif stall[k] >= 6 and RV and RV["n"][k] < RV["max"]:
                    RV["n"][k] = 0 if F[k] < RV["f"][k] - 1e-4 else RV["n"][k] + 1
                    RV["f"][k] = F[k]
                    xf = final_x(Z[k]); sf, feas, rat = plain_score(xf)
                    if feas and sf < BV[k][0]:
                        BV[k] = (sf, xf, rat)
                    z_ = sp.to_z(xf) if (RV["from_x"] and feas) else Z[k].copy()
                    if RV["r"] > 0 and D is not None:
                        w_ = RV["rng"].standard_normal(n); w_ *= RV["r"] / np.linalg.norm(w_); z_ = z_ + np.asarray(D[k]) * w_
                    f_ = float(batched(val, z_[None])[0][0])
                    log(f"  start {k} ({labels[k]}) revive {RV['n'][k]}: f {F[k]:.5f} -> {f_:.5f} (plain {sf:.5f})")
                    if np.isfinite(f_):
                        Z[k] = z_; F[k] = f_
                    best_r[k] = 1.0; stall[k] = 0; HC.pop(k, None); PREV.pop(k, None); D = None
                elif stall[k] >= 6:
                    done[k] = True
                    log(f"  start {k} ({labels[k]}) converged: 6 rejections, f {F[k]:.5f}")
        DG["acc"] += _acc
        if LV["i"] < len(LEVELS) - 1 and (it - LV.get("it0", 0) >= a.lvl_its or all(stall[k] >= a.lvl_stall for k in range(K) if not done[k])):
            LV["i"] += 1; LV["it0"] = it
            F = batched(val, Z)[0].astype(float); D = None; HC.clear(); stall[:] = 0; best_r[:] = 1.0
            log(f"  level -> {LEVELS[LV['i']]:g} at it {it}; f {np.round(F, 5).tolist()}")
            hist.append(dict(it=it, t=time.time() - T0, f=F.tolist(), level=LEVELS[LV["i"]]))
        if it % 10 == 0:
            FH.append((it, F.copy()))
            PL_I, PL_T = a.plateau.split(":"); PL_I, PL_T = int(PL_I), float(PL_T)
            lead = int(np.argmin(np.where(done, np.inf, F)))
            for k in range(K):
                if not RESERVE:
                    break
                old = FH.last(LOADED[k], it - PL_I)
                plateau = (old is not None) and (old[k] - F[k] < PL_T) and not (a.keep_lead and k == lead)
                if done[k] or plateau:
                    xf = final_x(Z[k]); sf, feas, rat = plain_score(xf)
                    if feas and sf < BV[k][0]:
                        BV[k] = (sf, xf, rat)
                    RETIRED.append(dict(src=labels[k], start=float(start_plain[k]), final_f=float(F[k]), final_plain=BV[k][0],
                                        feasible=bool(np.isfinite(BV[k][0])), ratios=BV[k][2], x=None if BV[k][1] is None else BV[k][1].tolist(),
                                        retired_it=it, why="done" if done[k] else "plateau"))
                    sc_, lb_, xx_ = RESERVE.pop(0)
                    log(f"  slot {k}: retire {labels[k]} ({'done' if done[k] else 'plateau'}, f {F[k]:.5f}, best {BV[k][0]:.5f}) -> {lb_} ({sc_:.4f})")
                    Z[k] = sp.to_z(xx_); labels[k] = lb_; start_plain[k] = sc_
                    for _ in range(300 if a.obj == "barrier" else 0):
                        if batched(val, Z[k:k + 1])[0][0] < 1e3:
                            break
                        x_ = np.array(to_x(jnp.asarray(Z[k]))); x_[PI] *= 0.995; Z[k] = sp.to_z(np.clip(x_, lo, hi))
                    F[k] = float(batched(val, Z[k:k + 1])[0][0]); best_r[k] = 1.0; stall[k] = 0; done[k] = False
                    BV[k] = (np.inf, None, None); HC.pop(k, None); LOADED[k] = it; D = None
            if TA is not None:
                tol_check(it)
            if HP is not None:
                hop_check(it)
            if CL and time.time() - T0 >= CL["next"] and D is not None:
                CL["next"] = time.time() - T0 + CL["every"] if CL["every"] > 0 else np.inf
                ordr = [int(e) for e in np.argsort(F) if a.clonefix or not done[e]]   # parents: best still-moving starts (a converged leader's clones re-converge at once)
                EL = ordr[:CL["keep"]]; PR_ = ordr[:max(CL["prot"], CL["keep"])]; D_ = D; nc = 0
                for k in (range(K) if EL else []):
                    if k in PR_ or not (done[k] or F[k] > F[EL[0]] + CL["margin"]):
                        continue
                    lead = EL[nc % len(EL)]; nc += 1
                    xf = final_x(Z[k]); sf, feas, rat = plain_score(xf)
                    if feas and sf < BV[k][0]:
                        BV[k] = (sf, xf, rat)
                    RETIRED.append(dict(src=labels[k], start=float(start_plain[k]), final_f=float(F[k]), final_plain=BV[k][0],
                                        feasible=bool(np.isfinite(BV[k][0])), ratios=BV[k][2], x=None if BV[k][1] is None else BV[k][1].tolist(),
                                        retired_it=it, why="clone"))
                    w_ = CL["rng"].standard_normal(n); w_ *= CL["r"] / np.linalg.norm(w_)
                    Z[k] = Z[lead] + np.asarray(D_[lead]) * w_
                    log(f"  slot {k}: retire {labels[k]} (f {F[k]:.5f}, best {BV[k][0]:.5f}) -> clone of slot {lead} ({F[lead]:.5f}), |w| {CL['r']:g}")
                    labels[k] = _G.cap_label(f"{labels[lead]}+c{it}"); start_plain[k] = start_plain[lead]; TOLK[k] = TOLK[lead]
                    if TA is not None:
                        TA["t0"][k] = it
                    F[k] = float(batched(val, Z[k:k + 1])[0][0])
                    if not (np.isfinite(F[k]) and F[k] < 1e2):      # val maps non-finite to 1e3
                        Z[k] = Z[lead].copy(); F[k] = F[lead]
                    best_r[k] = 1.0; stall[k] = 0; done[k] = False
                    BV[k] = (np.inf, None, None); HC.pop(k, None); PREV.pop(k, None); LOADED[k] = it; D = None
            A_ = DG["acc"]; DG["acc"] = []
            hist.append(dict(it=it, t=time.time() - T0, f=F.tolist(), lvl=LV["i"],
                             acc=[[k_, r_, round(p_, 9), round(d_, 9)] for k_, r_, p_, d_ in A_]))
        if it % 50 == 0:
            el = time.time() - t_loop
            log(f"it {it} ({it / el:.2f} it/s; " + " ".join(f"{k_} {v:.0f}s" for k_, v in T.items()) + "): " + "  ".join(msg))
        if it % a.ckpt == 0:
            o = save()
            hist[-1]["plain"] = [r_["final_plain"] for r_ in o["starts"]]
            log(f"  checkpoint: plain {[round(r_['final_plain'], 5) for r_ in o['starts']]}")
    except Exception:                                  # backstop: re-measure, drop the caches, stop after 5 failures in a row
        D = None
        if _LG.failed(it, HC, BFIX, PREV, SH):
            break
hist.append(dict(it=it, t=time.time() - T0, f=F.tolist()))
o = save(final=True)
for r_ in o["starts"]:
    log(f"final {r_['src']}: start {r_['start']:.5f} -> plain {r_['final_plain']:.5f} feasible {r_['feasible']} official {r_.get('official')}")
log(f"BEST {a.tid}: {o['best_start']:.5f} -> {o['final_plain']} ; {it} its, {o['it_per_s']:.2f} it/s, timing {T}")
