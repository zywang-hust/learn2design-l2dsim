"""Fused signal kernel vs the XLA path: values and VJPs on random points of one topology, plus timing.

  python -m tools.validate.fused r3-01 [--batch 32]
"""

# Allow direct file execution as well as `python -m tests.validate_fused`.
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
from l2dsim.core import eval_forms
from l2dsim import sparse_lu
from l2dsim import reference as R
from l2dsim.fused.ops import make_signal_op
from l2dopt.space import Space

ap = argparse.ArgumentParser()
ap.add_argument("tid")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--levels", type=int, default=12)
a = ap.parse_args()
s = load_spec(a.tid)
sim = l2dsim.build(s["problem_spec"], s["pairs"], levels=a.levels)
m, C = sim.model, sim.model.C
sp = Space(s["pairs"], s["bounds"])
op = make_signal_op(m)
solve_t = sparse_lu.make_solve_t(m._sp_plan)     # XLA reference (Model itself only uses the fused op)
print("sizes", op.sizes, flush=True)
n2, nf = C.s_n, m.f.shape[0]


def inputs(x):
    return R.aux(m, m.params(x))[2:]           # vre, vim, cr, ci from the plain-JAX reference of the aux op


def xla_path(vre, vim, cr, ci):
    mre, mim = eval_forms(m._sp_forms, vre, vim)
    dg = (m._sp_plan.rows == m._sp_plan.cols).astype(np.float64)
    M = jax.lax.complex(mre + dg, mim)
    rre, rim = eval_forms(C.s_rhs, vre, vim)
    B = jax.lax.complex(rre, rim).reshape(nf, n2, 3)
    W = jnp.conj(solve_t(M, jnp.conj(jax.lax.complex(cr, ci))))     # A^H W = cs
    sk = jnp.einsum("fn,fnk->fk", jnp.conj(W), B)
    ure, uim = eval_forms(C.noise_T, vre, vim, conj_poly=True, ext_re=jnp.real(W), ext_im=jnp.imag(W))
    return jnp.real(sk), jnp.imag(sk), ure, uim


rng = np.random.default_rng(0)
X = jnp.asarray(sp.lo + (sp.hi - sp.lo) * rng.uniform(size=(a.batch, sp.n)))
I = jax.jit(jax.vmap(inputs))(X)
outs = {}
for name, f in (("xla", xla_path), ("fused", op)):
    g = jax.jit(jax.vmap(f))
    t = time.time(); o = jax.block_until_ready(g(*I)); tc = time.time() - t
    outs[name] = o
    print(f"{name}: compile+run {tc:.1f}s", flush=True)
for k, nm in enumerate(("sr", "si", "ur", "ui")):
    x, y = np.asarray(outs["xla"][k]), np.asarray(outs["fused"][k])
    sc = np.max(np.abs(x)) + 1e-300
    print(f"value {nm}: max|diff| {np.max(np.abs(x - y)):.3e}  rel(to max) {np.max(np.abs(x - y)) / sc:.3e}  "
          f"max rel elementwise {np.max(np.abs(x - y) / (np.abs(x) + 1e-12 * sc)):.3e}")
# VJP against a random cotangent
cts = tuple(jnp.asarray(rng.normal(size=o.shape)) for o in outs["xla"])
vj = {}
for name, f in (("xla", xla_path), ("fused", op)):
    def lin(*args, f=f):
        return sum(jnp.sum(o * c) for o, c in zip(jax.vmap(f)(*args), cts))
    g = jax.jit(jax.grad(lin, argnums=(0, 1, 2, 3)))
    vj[name] = [np.asarray(v) for v in jax.block_until_ready(g(*I))]
for k, nm in enumerate(("vbar_r", "vbar_i", "csbar_r", "csbar_i")):
    x, y = vj["xla"][k], vj["fused"][k]
    print(f"vjp {nm}: max|diff| {np.max(np.abs(x - y)):.3e}  rel(to max) {np.max(np.abs(x - y)) / (np.max(np.abs(x)) + 1e-300):.3e}")


def tm(f, *args, n=50):
    jax.block_until_ready(f(*args))
    t = time.time()
    for _ in range(n):
        r = f(*args)
    jax.block_until_ready(r)
    return (time.time() - t) / n * 1e3


for name, f in (("xla", xla_path), ("fused", op)):
    fv = jax.jit(jax.vmap(f))
    def lin(*args, f=f):
        return sum(jnp.sum(o * c) for o, c in zip(jax.vmap(f)(*args), cts))
    fg = jax.jit(jax.value_and_grad(lin, argnums=(0, 1, 2, 3)))
    print(f"time {name}: fwd {tm(fv, *I):.3f} ms   fwd+vjp {tm(fg, *I):.3f} ms  (B={a.batch}, nf={nf})", flush=True)
