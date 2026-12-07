"""Re-score pipeline endpoints with the official dfbench objective (unbounded=False) and l2dsim.

  python experiments/verify.py results/experiments/E22_r1-01.json ...   -> prints tid, l2dsim score, official loss, max power ratios
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import l2dsim
from dfbench import Objective
from dfbench.problems import UIFOProblem

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for f in sys.argv[1:]:
    r = json.load(open(f))
    S = json.load(open(f"{W}/data/specs/{r['tid']}.json"))
    x = jnp.asarray(r["x"])
    obj = Objective(UIFOProblem(size=3, topology=S["problem_spec"]["params"]["topology"], n_frequencies=50), max_time=10 ** 6)
    obj.start_logging()
    assert json.loads(json.dumps(obj.optimization_pairs, default=list)) == json.loads(json.dumps(S["pairs"])), "pair order"
    l, aux = jax.jit(obj.value_function_aux(unbounded=False))(x)
    pv = {k: float(np.max(v, initial=0.0)) for k, v in aux["power_values"].items()}      # no laser: no soft powers
    sim = l2dsim.build(S["problem_spec"], S["pairs"])
    lm, am = jax.jit(sim.loss_and_aux)(x)
    inb = bool(np.all((np.asarray(x) >= np.asarray(S["bounds"][0]) - 1e-12) & (np.asarray(x) <= np.asarray(S["bounds"][1]) + 1e-12)))
    print(f"{r['tid']}: pipeline {r['final']:.5f}  l2dsim {float(am['sensitivity_loss']):.5f} feasible {bool(am['is_feasible'])}  "
          f"official {float(l):.5f}  in-bounds {inb}  powers hard {pv['hard'] / 3.5e6:.5f} soft {pv['soft'] / 2e3:.5f} "
          f"det {pv['detector'] / 1e-2:.5f}  oracle {S.get('oracle')}", flush=True)
    out[r["tid"]] = dict(official=float(l), l2dsim=float(am["sensitivity_loss"]), feasible=bool(am["is_feasible"]), inb=inb)
print(json.dumps(out, indent=2), flush=True)
