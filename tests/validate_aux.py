"""Aux kernels (l2dsim/fused_aux) vs the plain-JAX reference (l2dsim/reference.py): values and VJPs on random,
corner and near-boundary points. "jitter" = the reference against itself at p (1 + 1e-15 N(0,1)), i.e. how far
roundoff alone moves each output (near-boundary points are ill-conditioned).

  python -m tools.validate.aux r3-01 r1-01 ... [--batch 32] [--voyager]
Prints per topology the worst relative error of every output / of the parameter bar, and NaN/inf pattern mismatches.
"""

# Allow direct file execution as well as `python -m tests.validate_aux`.
if not globals().get("__package__"):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import time

import numpy as np

from tests._common import load_spec
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import l2dsim
from l2dsim.api import frequencies
from l2dsim.core import compile_net
from l2dsim.model import Model
from l2dsim.netlist import voyager_net
from l2dsim import reference as R
from l2dsim.fused_aux.ops import make_aux_op
from l2dopt.space import Space

ap = argparse.ArgumentParser()
ap.add_argument("tids", nargs="*")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--voyager", action="store_true")
a = ap.parse_args()
NAMES = ("cre", "cim", "vre", "vim", "csr", "csi")


def compare(tag, m, P, mask):
    """P (B, npar) parameter points; mask (npar,) parameters whose bar the aux op forms."""
    op, ref = make_aux_op(m), (lambda p: R.aux(m, p))
    out = {}
    Pj = P * (1 + 1e-15 * np.random.default_rng(3).normal(size=P.shape))
    for name, f, PP in (("jax", ref, P), ("aux", op, P), ("jitter", ref, Pj)):
        t = time.time()
        out[name] = [np.asarray(o) for o in jax.block_until_ready(jax.jit(jax.vmap(f))(PP))]
        print(f"  {name}: compile+run {time.time() - t:.1f}s", flush=True)
    worst = 0.0
    for k, nm in enumerate(NAMES):
        x, y, xj = out["jax"][k], out["aux"][k], out["jitter"][k]
        fx, fy = np.isfinite(x), np.isfinite(y)
        bad = int((fx != fy).sum())
        sc = np.max(np.abs(np.where(fx, x, 0)), axis=tuple(range(1, x.ndim)), keepdims=True) + 1e-300
        ep = np.max(np.abs(np.where(fx & fy, x - y, 0)) / sc, axis=tuple(range(1, x.ndim)))   # per point
        e = ep.max()
        worst = max(worst, e)
        jp = np.max(np.abs(np.where(fx & np.isfinite(xj), x - xj, 0)) / sc, axis=tuple(range(1, x.ndim)))
        print(f"  value {nm:4s} rel {e:.2e} (corner {ep[:6].max():.1e} edge {ep[6:10].max():.1e} uniform "
              f"{ep[10:].max() if len(ep) > 10 else 0:.1e}; jitter edge {jp[6:10].max():.1e})  nonfinite jax/aux {int((~fx).sum())}/{int((~fy).sum())} "
              f"mismatch {bad}")
    rng = np.random.default_rng(1)
    cts = tuple(jnp.asarray(rng.normal(size=o.shape)) for o in out["jax"])
    vj = {}
    for name, f in (("jax", ref), ("aux", op)):
        lin = lambda p, f=f: sum(jnp.sum(o * c) for o, c in zip(jax.vmap(f)(p), cts))
        vj[name] = np.asarray(jax.block_until_ready(jax.jit(jax.grad(lin))(P)))[:, mask]
    x, y = vj["jax"], vj["aux"]
    fx, fy = np.isfinite(x), np.isfinite(y)
    sc = np.max(np.abs(np.where(fx, x, 0)), axis=1, keepdims=True) + 1e-300
    ep = np.max(np.abs(np.where(fx & fy, x - y, 0)) / sc, axis=1)
    e = ep.max()
    print(f"  vjp per point: corner {ep[:6].max():.1e} edge {ep[6:10].max():.1e} uniform "
          f"{ep[10:].max() if len(ep) > 10 else 0:.1e}")
    ee = np.abs(np.where(fx & fy, x - y, 0)) / (np.abs(np.where(fx, x, 0)) + 1e-9 * sc)
    print(f"  vjp p   rel {e:.2e}  elementwise(1e-9 floor) {ee.max():.2e}  nonfinite jax/aux "
          f"{int((~fx).sum())}/{int((~fy).sum())} mismatch {int((fx != fy).sum())}  [{mask.sum()} params]")
    print(f"{tag}: worst value rel {worst:.2e}, vjp rel {e:.2e}", flush=True)


def aux_mask(C):
    ok = np.zeros(len(C.pnames), bool)
    ok[np.concatenate([C.surf_refl, C.surf_tun, C.laser_P, C.mass_par, C.space_L])] = True
    ok[C.sig_amp_par[~C.sig_amp_sqrt]] = False
    return ok


for tid in a.tids:
    s = load_spec(tid)
    sim = l2dsim.build(s["problem_spec"], s["pairs"])
    m = sim.model
    sp = Space(s["pairs"], s["bounds"])
    rng = np.random.default_rng(0)
    B = a.batch
    U = rng.uniform(size=(B, sp.n))
    U[0], U[1] = 0.0, 1.0                                     # corners
    U[2:6] = rng.integers(0, 2, size=(4, sp.n))               # random corners
    U[6:10] = np.clip(rng.integers(0, 2, size=(4, sp.n)) + rng.choice([1e-9, -1e-9], size=(4, sp.n)), 0, 1)
    X = jnp.asarray(sp.lo + (sp.hi - sp.lo) * U)
    P = jax.vmap(m.params)(X)
    mask = aux_mask(m.C) & np.asarray(m.C.isopt)
    print(f"{tid}: npar {len(m.C.pnames)} nx {sp.n}", flush=True)
    compare(tid, m, P, mask)

if a.voyager:
    freqs = frequencies(50)
    m = Model(compile_net(voyager_net(), None), freqs, None, 1e-20)
    p0 = np.asarray(m.params(None))
    C = m.C
    rng = np.random.default_rng(2)
    P = np.repeat(p0[None], a.batch, 0)
    for k in range(1, a.batch):                               # perturb the parameters the aux op differentiates
        q = aux_mask(C)
        P[k, q] = p0[q] * (1 + 0.05 * rng.normal(size=q.sum()))
        P[k, C.surf_refl] = np.clip(P[k, C.surf_refl], 0, 1)
    print("voyager: npar", len(C.pnames), flush=True)
    compare("voyager", m, jnp.asarray(P), aux_mask(C))
