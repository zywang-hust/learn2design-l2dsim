"""Search coordinates z <-> physical (bounded) parameters x.

Every coordinate is O(1) so one step size fits all:
  tuning, angle   periodic: x = P * wrap(z), z in period units (mirror and squeeze angle 180 deg,
                  beam splitter 180/cos45 deg). The loss is exactly periodic, so wrapping loses nothing.
  reflectivity    z = logit(x) / 10, clipped to the bounds (corner solutions sit at 1 - 1e-12).
  mass, length    z = log(x / lo) / log(hi / lo) in [0, 1].
  power, db       z = (x - lo) / (hi - lo) in [0, 1].
Non-periodic coordinates are projected back into their box after every step, so a parameter can sit
exactly on a bound and leave it again when the gradient points inward.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from .donors import split_pair

BS_PERIOD = 180.0 / np.cos(np.radians(45.0))
PER, LOGIT, LOG, LIN = 0, 1, 2, 3
LOGIT_SCALE = 10.0


class Space:
    def __init__(self, pairs, bounds):
        lo, hi = (np.asarray(b, np.float64) for b in bounds)
        n = len(pairs)
        kind = np.full(n, LIN)
        period = np.ones(n)
        for i, p in enumerate(pairs):
            comp, prop, _ = split_pair(p)
            if prop == "tuning":
                kind[i] = PER
                period[i] = BS_PERIOD if (comp.startswith("center") or comp.endswith("bhbs")) else 180.0
            elif prop == "angle":
                kind[i], period[i] = PER, 180.0
            elif prop == "reflectivity":
                kind[i] = LOGIT
            elif prop in ("mass", "length") and lo[i] > 0:
                kind[i] = LOG
        self.n, self.kind, self.period, self.lo, self.hi = n, kind, period, lo, hi
        self.props = [split_pair(p)[1] for p in pairs]
        lg = lambda v: np.log(v / (1 - v)) / LOGIT_SCALE
        zlo = np.where(kind == LOGIT, lg(np.clip(lo, 1e-15, 1 - 1e-15)), 0.0)
        zhi = np.where(kind == LOGIT, lg(np.clip(hi, 1e-15, 1 - 1e-15)), 1.0)
        zlo = np.where(kind == PER, -np.inf, zlo)
        zhi = np.where(kind == PER, np.inf, zhi)
        self.zlo, self.zhi = zlo, zhi
        self._j = {k: jnp.asarray(v) for k, v in
                   dict(kind=kind, period=period, lo=lo, hi=hi, zlo=zlo, zhi=zhi).items()}

    # jax, batched over leading dims
    def to_x(self, z):
        j = self._j
        k = j["kind"]
        per = j["period"] * (z - jnp.round(z))
        logit = 1.0 / (1.0 + jnp.exp(-LOGIT_SCALE * z))
        logv = j["lo"] * jnp.exp(z * jnp.log(jnp.where(k == LOG, j["hi"] / j["lo"], 2.0)))
        lin = j["lo"] + (j["hi"] - j["lo"]) * z
        x = jnp.where(k == PER, per, jnp.where(k == LOGIT, logit, jnp.where(k == LOG, logv, lin)))
        return jnp.clip(x, j["lo"], j["hi"])

    def to_x_np(self, z):
        """numpy twin of to_x (same formulas; agrees to rounding), for host-side logging of single points."""
        k, z = self.kind, np.asarray(z, np.float64)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            per = self.period * (z - np.round(z))
            logit = 1.0 / (1.0 + np.exp(-LOGIT_SCALE * z))
            logv = self.lo * np.exp(z * np.log(np.where(k == LOG, self.hi / self.lo, 2.0)))
            lin = self.lo + (self.hi - self.lo) * z
        x = np.where(k == PER, per, np.where(k == LOGIT, logit, np.where(k == LOG, logv, lin)))
        return np.clip(x, self.lo, self.hi)

    def project(self, z):
        j = self._j
        z = jnp.where(j["kind"] == PER, z - jnp.round(z), z)
        return jnp.clip(z, j["zlo"], j["zhi"])

    # numpy, for candidate construction, refinement trials and logging
    def project_np(self, z):
        z = np.where(self.kind == PER, z - np.round(z), z)
        return np.clip(z, self.zlo, self.zhi)

    def to_z(self, x):
        x = np.clip(np.asarray(x, np.float64), self.lo, self.hi)
        k = self.kind
        with np.errstate(divide="ignore", invalid="ignore"):
            per = x / self.period
            xc = np.clip(x, 1e-15, 1 - 1e-15)
            logit = np.log(xc / (1 - xc)) / LOGIT_SCALE
            logv = np.log(x / self.lo) / np.log(np.where(k == LOG, self.hi / self.lo, 2.0))
            lin = (x - self.lo) / (self.hi - self.lo)
        z = np.where(k == PER, per, np.where(k == LOGIT, logit, np.where(k == LOG, logv, lin)))
        z = np.where(k == PER, z - np.round(z), z)
        return np.clip(z, self.zlo, self.zhi)
