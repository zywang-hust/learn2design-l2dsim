"""l2dsim: independent UIFO interferometer simulator (carrier, signal, quantum noise, loss).

    sim = l2dsim.build(problem_spec, optimization_pairs)
    sim.loss(x); sim.loss_and_aux(x)      # x in bounded (physical) units
"""
from .api import build  # noqa: F401
