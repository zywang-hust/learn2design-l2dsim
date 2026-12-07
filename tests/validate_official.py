"""Check l2dsim against the official UIFO objective (dev only: imports the official stack).

For each topology seed: 4 uniform, 4 corner and 4 near-edge points plus 6 points along a short Adam trajectory
driven by l2dsim (realistic, lower-loss region). Compares loss, gradient, feasibility, NaN pattern and powers.
One JSON line per point into --out; per-topology table: tools/validate/summary.py.

  python -m tools.validate.official --oracle --out results/validation/oracle30.jsonl
"""

# Allow direct file execution as well as `python -m tests.validate_official`.
if not globals().get("__package__"):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, required=True, help="UIFOProblem topology_seed integers to check")
ap.add_argument("--nf", type=int, default=50)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=2000)
a = ap.parse_args()

import jax
import jax.numpy as jnp
import optax
from dfbench import Objective
from dfbench.problems import UIFOProblem
import l2dsim

seeds = list(a.seeds)


def pts(kind, k, lo, hi, rg):
    u = rg.uniform(0, 1, size=(k,) + lo.shape)
    if kind == "corner":
        cb = rg.uniform(size=u.shape) < 0.6
        u = np.where(cb, (rg.uniform(size=u.shape) < 0.5).astype(float), u)
    elif kind == "edge":
        e = 10 ** rg.uniform(-9, -3, size=u.shape)
        u = np.where(u < 0.5, e, 1 - e)
    return lo + (hi - lo) * u


out = open(a.out, "a")
for seed in seeds:
    t0 = time.time()
    prob = UIFOProblem(size=3, topology_seed=seed, n_frequencies=a.nf)
    obj = Objective(prob, max_time=10**6)
    obj.start_logging()
    fval = obj.value_function(unbounded=False)
    faux = obj.value_function_aux(unbounded=False)
    o_vg = jax.jit(jax.value_and_grad(fval))
    o_aux = jax.jit(faux)
    t1 = time.time()
    sim = l2dsim.build(obj.problem_spec, obj.optimization_pairs)
    t_build = time.time() - t1
    m_vg = jax.jit(jax.value_and_grad(sim.loss))
    m_aux = jax.jit(sim.loss_and_aux)
    lo, hi = (np.asarray(b) for b in prob.bounds)
    rg = np.random.default_rng(seed % 2**32)
    P = [("uniform", p) for p in pts("uniform", 4, lo, hi, rg)]
    P += [("corner", p) for p in pts("corner", 4, lo, hi, rg)]
    P += [("edge", p) for p in pts("edge", 4, lo, hi, rg)]
    # short Adam trajectory on l2dsim in sigmoid space (realistic region)
    bnd = jnp.asarray(np.stack([lo, hi]))

    def to_x(z):
        return bnd[0] + (bnd[1] - bnd[0]) * jax.nn.sigmoid(z)

    zl = jax.jit(jax.value_and_grad(lambda z: sim.loss(to_x(z))))
    opt = optax.adam(0.05)
    z = jnp.asarray(rg.normal(0, 1.0, size=lo.shape))
    st = opt.init(z)
    traj_every = max(a.steps // 6, 1)
    for k in range(a.steps + 1):
        v, g = zl(z)
        if k % traj_every == 0 and k > 0:
            P.append((f"traj{k}", np.asarray(to_x(z))))
        g = jnp.nan_to_num(g)
        upd, st = opt.update(g, st)
        z = z + upd
    for kind, x in P:
        xx = jnp.asarray(x)
        (vo, go), (vm, gm) = o_vg(xx), m_vg(xx)
        _, ao = o_aux(xx)
        _, am = m_aux(xx)
        go, gm = np.asarray(go), np.asarray(gm)
        fin = np.isfinite(go) & np.isfinite(gm)
        gerr = float(np.linalg.norm(gm[fin] - go[fin]) / (np.linalg.norm(go[fin]) + 1e-300))
        perr = max(float(np.max(np.abs(np.asarray(am["power_values"][k_]) - np.asarray(ao["power_values"][k_]))
                                / (np.abs(np.asarray(ao["power_values"][k_])) + 1e-30)))
                   for k_ in ("hard", "soft", "detector"))
        rec = dict(seed=seed, topo=prob.topology_string, kind=kind,
                   loss_off=float(vo), loss_mine=float(vm), absdiff=abs(float(vm) - float(vo)),
                   sens_off=float(ao["sensitivity_loss"]), sens_mine=float(am["sensitivity_loss"]),
                   grad_relerr=gerr, nan_off=int((~np.isfinite(go)).sum()), nan_mine=int((~np.isfinite(gm)).sum()),
                   nan_same=bool(np.array_equal(~np.isfinite(go), ~np.isfinite(gm))),
                   feas_off=bool(ao["is_feasible"]), feas_mine=bool(am["is_feasible"]), power_relerr=perr)
        out.write(json.dumps(rec) + "\n")
        out.flush()
    print(f"seed {seed} {prob.topology_string} n={lo.size} done in {time.time()-t0:.0f}s (l2dsim build {t_build:.1f}s)", flush=True)
    del prob, obj
    jax.clear_caches()
