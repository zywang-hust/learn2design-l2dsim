"""Batching of the fused FFI ops (l2dsim/fused, l2dsim/fused_aux) and the table capacity checks.

  python [-O] -m tools.validate.batching [tid ...] [--batch 4]
Per topology, for the aux op (p -> carrier) and the signal op (slot values -> signal): vmap(grad(op(.)[0].sum()))
(the unused outputs' zero cotangents are unbatched) and jacrev at one point (unbatched residuals, batched cotangents),
both against a per-point loop. Then a table with a fake n2 = 600 must raise ValueError, also under python -O.
"""

# Allow direct file execution as well as `python -m tests.validate_batching`.
if not globals().get("__package__"):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse

import numpy as np

from tests._common import load_spec
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import l2dsim
from l2dsim.fused import ops as sig_ops
from l2dopt.space import Space

ap = argparse.ArgumentParser()
ap.add_argument("tids", nargs="*", default=["r3-01"])
ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()


def rel(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.max(np.abs(x - y)) / (np.max(np.abs(y)) + 1e-300))


def check(name, f, x, rows=8):
    """f: one point -> array. vmap(grad(sum f)) over the batch x and jacrev at x[0] (first `rows` rows) vs loops."""
    g = jax.jit(jax.grad(lambda z: f(z).sum()))
    e1 = rel(jax.jit(jax.vmap(jax.grad(lambda z: f(z).sum())))(x), np.stack([g(z) for z in x]))
    J = jax.jit(jax.jacrev(f))(x[0]).reshape(-1, *x.shape[1:])[:rows]
    row = jax.jit(jax.grad(lambda z, k: f(z).reshape(-1)[k]))
    e2 = rel(J, np.stack([row(x[0], k) for k in range(rows)]))
    ok = e1 < 1e-12 and e2 < 1e-12
    print(f"  {name}: vmap(grad) vs loop {e1:.1e}, jacrev vs loop {e2:.1e}  {'ok' if ok else 'FAIL'}", flush=True)
    return ok


ok = True
for tid in a.tids:
    s = load_spec(tid)
    m = l2dsim.build(s["problem_spec"], s["pairs"]).model
    sp = Space(s["pairs"], s["bounds"])
    X = jnp.asarray(sp.lo + (sp.hi - sp.lo) * np.random.default_rng(0).uniform(size=(a.batch, sp.n)))
    P = jax.vmap(m.params)(X)
    print(f"{tid}:", flush=True)
    ok &= check("aux", lambda p: m._aux(p)[0], P)
    _, _, vr, vi, cr, ci = jax.vmap(m._aux)(P)
    ok &= check("signal", lambda v: m._sig(v, vi[0], cr[0], ci[0])[0], vr)
    sz = sig_ops.tables.build(m)[2]
    try:
        sig_ops.tables.check(dict(sz, n2=600))
        print("  fake n2 = 600: no error  FAIL"); ok = False
    except ValueError as e:
        print(f"  fake n2 = 600 (python -O: {not __debug__}): ValueError: {e}  ok")
print("all ok" if ok else "FAILED")
raise SystemExit(0 if ok else 1)
