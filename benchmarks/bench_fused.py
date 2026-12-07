"""Fused signal op alone (fwd, fwd+vjp) on random inputs, for nsys / ncu (tools/profile/fused.sh, tools/profile/ablate.sh).

  python -m tools.bench.fused r3-01 [--batch 32] [--levels 12] [--iters 20]
"""

# Allow direct file execution as well as `python -m benchmarks.bench_fused`.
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
from l2dsim.fused.ops import make_signal_op


def signal_op_inputs(tid, batch=32, levels=12):
    """(model, fused signal op, its 4 inputs, 4 cotangents) at random values; batch x nf systems."""
    s = load_spec(tid)
    m = l2dsim.build(s["problem_spec"], s["pairs"], levels=levels).model
    op = make_signal_op(m)
    sz, S = op.sizes, (batch, m.f.shape[0])
    rng = np.random.default_rng(0)
    I = [jnp.asarray(rng.normal(size=S + (sz["nslot"],)) * 0.3) for _ in range(2)] + \
        [jnp.asarray(rng.normal(size=S + (sz["n2"],))) for _ in range(2)]
    cts = tuple(jnp.asarray(rng.normal(size=S + (k,))) for k in (3, 3, sz["nseg2"], sz["nseg2"]))
    return m, op, I, cts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tid")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    m, op, I, cts = signal_op_inputs(a.tid, a.batch, a.levels)
    fwd = jax.jit(op)
    vjp = jax.jit(lambda *x: jax.vjp(op, *x)[1](cts))
    for name, f in (("fwd", fwd), ("vjp", vjp)):
        jax.block_until_ready(f(*I))
        t = time.time()
        for _ in range(a.iters):
            r = f(*I)
        jax.block_until_ready(r)
        print(f"{name}: {(time.time() - t) / a.iters * 1e3:.3f} ms  (B={a.batch}, systems={a.batch * m.f.shape[0]})",
              flush=True)


if __name__ == "__main__":
    main()
