"""Public entry point: build a simulator from public problem information."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .netlist import uifo_net, voyager_net
from .core import compile_net
from .model import Model, squashed_relu_penalty


def frequencies(n):
    return jnp.logspace(jnp.log10(20), jnp.log10(5000), n)


def reference_sensitivity(freqs, signal_floor):
    """Voyager sensitivity curve, the loss reference (computed by the same model)."""
    C = compile_net(voyager_net(), None)
    m = Model(C, freqs, None, signal_floor)
    return jax.jit(lambda: m.run(None)["sens"])()


class Sim:
    def __init__(self, model, n_params):
        self.model = model
        self.n_params = n_params
        self.loss = model.loss
        self.loss_and_aux = model.loss_and_aux
        self.run = model.run


def build(problem_spec, optimization_pairs, penalty_fn=None, levels=None):
    """Build a simulator from public problem information (call after start_logging).

    problem_spec: Objective.problem_spec (or its "params" dict).
    levels: sparse elimination levels of the signal system before the small dense LU.
    """
    if levels is None:  # $L2DSIM_LEVELS overrides the default depth (12; 18 is numerically identical and faster)
        import os
        levels = int(os.environ.get("L2DSIM_LEVELS", 12))
    sp = problem_spec.get("params", problem_spec)
    size = int(sp.get("size", 3))
    nf = int(sp.get("n_frequencies", 50))
    floor = float(sp.get("signal_floor", 1e-20))
    freqs = frequencies(nf)
    ref = reference_sensitivity(freqs, floor)
    C = compile_net(uifo_net(sp["topology"], size), optimization_pairs)
    model = Model(C, freqs, ref, floor, penalty_fn or squashed_relu_penalty, levels=levels)
    return Sim(model, len(optimization_pairs))
