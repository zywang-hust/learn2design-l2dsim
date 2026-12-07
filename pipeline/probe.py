"""Per-coordinate scale (delta) probes with the perturbed points built on the GPU.

The device gets only (point, coordinate, signed step) triples per batch and forms z + step * e_i itself (building the
dense (K, n, 2, n) probe arrays on the host cost 2.3 GB per bisection round for 4224 starts). Used by pipeline.py and
bootstrap.py.

  P = Probes(fz, sp.project, n, grid)        # fz(z) -> (penalised loss, ...) for one point
  D = P.bisect(Z, l0, tol)                   # smallest grid step raising the loss by tol, per point and coordinate
  D = P.track(Z, D, l0, tol)                 # cheap update at delta * {1/3, 1, 3}
"""
import numpy as np
import jax, jax.numpy as jnp
from l2dopt.guards import Shrink


class Probes:
    def __init__(self, fz, project, n, grid, B=4096, top_first=False):
        self.n, self.grid, self.B, self.top_first = n, np.asarray(grid, float), B, top_first

        @jax.jit
        def probe(Z, pi, ci, st):
            zb = Z[pi] + jax.nn.one_hot(ci, n, dtype=Z.dtype) * st[:, None]
            return jax.vmap(lambda z: fz(project(z))[0])(zb)
        self._probe = probe

    def values(self, Z, pi, ci, st):
        """penalised loss at Z[pi] + st * e_ci (projected), host arrays in, host array out"""
        Zd = jnp.asarray(Z)
        out = np.empty(len(pi))

        def chunk(i, k, B):
            sl = slice(i, i + k)
            a, c, s = pi[sl], ci[sl], st[sl]
            if k < B:
                pad = B - k
                a, c, s = (np.concatenate([v, np.repeat(v[-1:], pad)]) for v in (a, c, s))
            out[i:i + k] = np.asarray(self._probe(Zd, jnp.asarray(a), jnp.asarray(c), jnp.asarray(s)))[:k]
        Shrink.chunks("probe", self.B, len(pi), chunk)          # B halves on a device OOM (same values)
        return out

    def hits(self, Z, l0, kk, ii, st, tol):
        """does a step of +st or -st along coordinate ii of point kk raise the loss by tol? The -st probe is only
        valued where +st did not hit (same answer, fewer values)."""
        def up(k, i, s):
            dl = self.values(Z, k, i, s) - l0[k]
            return np.where(np.isfinite(dl), dl, 1e9) > tol
        hit = up(kk, ii, st)
        m = ~hit
        if m.any():
            hit[m] = up(kk[m], ii[m], -st[m])
        return hit

    def bisect(self, Z, l0, tol):
        """smallest grid step (either sign) raising the loss by tol, by bisection over the grid levels"""
        K, n, G = len(Z), self.n, len(self.grid)
        lo_ = np.full((K, n), -1); hi_ = np.full((K, n), G - 1)        # invariant: no hit at <= lo_, hit (or top) at hi_
        if self.top_first:   # one probe at the top level settles the insensitive half; NOT exact where the loss is
            # non-monotone in the step (no hit at the top but a hit lower down): faster stage 0, slightly different deltas
            kk, ii = np.divmod(np.arange(K * n), n)
            hit = self.hits(Z, l0, kk, ii, np.full(K * n, self.grid[-1]), tol)
            lo_[kk[~hit], ii[~hit]] = G - 2
        while (hi_ - lo_ > 1).any():
            kk, ii = np.nonzero(hi_ - lo_ > 1)
            mid = (lo_[kk, ii] + hi_[kk, ii]) // 2
            hit = self.hits(Z, l0, kk, ii, self.grid[mid], tol)
            hi_[kk[hit], ii[hit]] = mid[hit]; lo_[kk[~hit], ii[~hit]] = mid[~hit]
        return self.grid[hi_]

    def track(self, Z, D, l0, tol):
        """cheap update of a known delta: probes at delta * {1/3, 1, 3}, both signs; new delta = smallest probe raising
        the loss by tol, else 3 delta (clipped to the grid). Probes in increasing step order, each point and coordinate
        stops at its first hit; a hit at 3 delta and no hit give the same answer, so that probe is never valued."""
        K, n = len(Z), self.n
        f = np.full((K, n), 3.0)
        kk, ii = np.divmod(np.arange(K * n), n)
        for F in (1 / 3, 1.0):
            hit = self.hits(Z, l0, kk, ii, D[kk, ii] * F, tol)
            f[kk[hit], ii[hit]] = F
            kk, ii = kk[~hit], ii[~hit]
            if not len(kk):
                break
        return np.clip(D * f, self.grid[0], self.grid[-1])
