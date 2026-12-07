"""JAX evaluation of a compiled netlist: carrier, signal (3 setups), quantum noise, loss."""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .fused.ops import make_signal_op
from .fused_aux.ops import make_aux_op
from .core import F0, H_PLANCK, HARD, SOFT, DET


def squashed_relu_penalty(value, threshold):
    relu = jnp.maximum(value / threshold - 1, 0)
    return relu / (1.0 + relu)


class Model:
    def __init__(self, C, frequencies, ref_sens=None, signal_floor=1e-20, penalty_fn=None, levels=12, carrier_levels=8):
        self.C = C
        self.f = jnp.asarray(frequencies, jnp.float64)
        self.ref = None if ref_sens is None else jnp.asarray(ref_sens)
        self.floor = float(max(signal_floor, 0.0))
        self.penalty_fn = penalty_fn or squashed_relu_penalty
        self.plan_stats = self._plan(levels, carrier_levels)
        self._aux = make_aux_op(self)       # carrier, signal slots, readout vector (l2dsim/fused_aux)
        self._sig = make_signal_op(self)    # signal systems and noise transfer (l2dsim/fused)

    def _plan(self, levels, carrier_levels):
        """Static-pattern sparse LU plans: signal (per frequency, fused kernel) and carrier (aux kernel) systems."""
        from . import sparse_lu
        from .core import Forms
        from .fused import ops as sig_ops
        from .fused_aux import ops as aux_ops
        C = self.C
        n2 = C.s_n
        P = np.zeros((n2, n2), bool)
        seg = np.unique(C.s_mat.seg)
        P[seg // n2, seg % n2] = True
        P[np.arange(n2), np.arange(n2)] = True
        # max_dense: more levels where `levels` leave a dense block larger than the kernel's (else the same plan)
        plan = sparse_lu.make_plan(P, levels=levels, max_dense=sig_ops.tables.MAXM)
        self._sp_plan = plan
        pos = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(plan.rows, plan.cols))}
        F = C.s_mat
        newseg = np.array([pos[(int(q) // n2, int(q) % n2)] for q in F.seg], np.int32)
        order = np.argsort(newseg, kind="stable")
        self._sp_forms = Forms(F.idx[order], F.cre[order], F.cim[order], newseg[order], None, len(plan.rows))
        # carrier: A z = r  <=>  (A^T)^{-T} r, so plan the transposed pattern (sparse_lu.make_solve_t convention)
        nk = C.c_nk
        Pc = np.zeros((nk, nk), bool)
        q = np.unique(C.c_mat.seg)
        Pc[q % nk, q // nk] = True                      # A^T
        Pc[np.arange(nk), np.arange(nk)] = True
        cplan = sparse_lu.make_plan(Pc, levels=carrier_levels, max_dense=aux_ops.tables.MAXM)
        self._c_plan = cplan
        cpos = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(cplan.rows, cplan.cols))}
        Fc = C.c_mat
        cseg = np.array([cpos[(int(q) % nk, int(q) // nk)] for q in Fc.seg], np.int32)
        order = np.argsort(cseg, kind="stable")
        self._c_forms = Forms(Fc.idx[order], Fc.cre[order], Fc.cim[order], cseg[order], None, len(cplan.rows))
        return plan.stats

    # ------------------------------------------------------------------ params
    def params(self, x):
        C = self.C
        if C.nx == 0:
            return jnp.asarray(C.pdefault)
        x = jnp.asarray(x, jnp.float64)
        return jnp.where(C.isopt, x[jnp.asarray(C.xsrc)], C.pdefault)

    def powers(self, cre, cim):
        C = self.C
        P = 0.5 * 1 * (cre ** 2 + cim ** 2)
        bs = P[C.pw_bs].reshape(-1, 8)
        lt, rb = jnp.max(bs[:, :4], 1), jnp.max(bs[:, 4:], 1)
        dom = lt > rb
        mi = P[C.pw_mirror].reshape(-1, 4)
        l_, r_ = jnp.max(mi[:, :2], 1), jnp.max(mi[:, 2:], 1)
        domm = l_ > r_
        hard = jnp.concatenate([jnp.where(dom, lt, rb), jnp.where(domm, l_, r_)])
        soft = jnp.concatenate([jnp.where(dom, rb, lt), jnp.where(domm, r_, l_), P[C.pw_iso]])
        det = P[C.det_idx]
        return hard, soft, det

    def noise_values(self, p):
        C = self.C
        loss = p[C.surf_loss]
        db, ang = p[C.sq_db], p[C.sq_ang]
        r = db / (20 * jnp.log10(jnp.e))
        ph = jnp.exp(1j * 2 * jnp.radians(ang))
        sqd = (1 / 2) * jnp.cosh(2 * r)
        sqo = (1 / 2) * jnp.sinh(2 * r) * ph
        return loss, sqd, sqo

    def run(self, x):
        """Everything: returns dict with sensitivities, noise, signals, powers."""
        S = jax.named_scope                 # scopes name the HLO ops per module (tools/kern_split.py)
        with S("params"):
            p = self.params(x)
        # aux kernels (l2dsim/fused_aux): carrier solve, signal slot values v (nf, nslot) and readout vector cs (nf, n2)
        with S("aux"):
            cre, cim, vre, vim, csr, csi = self._aux(p)
        with S("powers"):
            hard, soft, det = self.powers(cre, cim)
        # fused signal kernel (l2dsim/fused): per frequency one factorisation and one adjoint solve A^H W = cs give
        # all three setups s_k = (M^-H r)^H b_k and the quantum-noise transfer u (noise forms with ext W)
        with S("signal"):
            sr, si, ure, uim = self._sig(vre, vim, csr, csi)
        with S("noise"):
            sig = jnp.abs(jax.lax.complex(sr, si) / np.sqrt(2))
            if self.floor > 0:
                sig = jnp.maximum(sig, self.floor)
            u = jax.lax.complex(ure, uim)  # (F, nvars)
            temp = self.quad(p, u)
            noise = jnp.sqrt(2 * temp * 1 * H_PLANCK * F0 * 0.25)
            q = jnp.abs(noise)
            amplitude_noise = sig[:, 1] * 4e-9
            frequency_noise = (sig[:, 2] * self.f) * 1e-8
            sens = jnp.sqrt(q ** 2 + amplitude_noise ** 2 + frequency_noise ** 2) / sig[:, 0]
        return dict(sens=sens, noise=noise, sig=sig, hard=hard, soft=soft, det=det, cre=cre, cim=cim, temp=temp)

    def quad(self, p, u):
        """Re( u^H N u ) with N the source covariance (per frequency)."""
        C = self.C
        loss, sqd, sqo = self.noise_values(p)
        a = np.array([e[0] for e in C.noise_entries], np.int32)
        b = np.array([e[1] for e in C.noise_entries], np.int32)
        # one gather from [1/2, loss/2, sqd, sqo, conj(sqo)] (a per-entry stack costs ~100 kernels in the backward)
        nl, nq = loss.shape[0], sqd.shape[0]
        base = {"half": 0, "loss": 1, "sqd": 1 + nl, "sqo": 1 + nl + nq}
        sel = np.array([base.get(e[2], 1 + nl + 2 * nq) + (e[3] if e[2] != "half" else 0) for e in C.noise_entries],
                       np.int32)
        tab = jnp.concatenate([jnp.full(1, 0.5 + 0j), (loss / 2).astype(jnp.complex128),
                               sqd.astype(jnp.complex128), sqo, jnp.conj(sqo)])
        Nv = tab[sel]
        ur, ui = jnp.real(u), jnp.imag(u)
        ua = jax.lax.complex(ur[:, a], ui[:, a])
        ub = jax.lax.complex(ur[:, b], ui[:, b])
        return jnp.sum(jnp.real(jnp.conj(ua) * Nv[None, :] * ub), axis=-1)

    # -------------------------------------------------------------------- loss
    def loss_and_aux(self, x):
        r = self.run(x)
        with jax.named_scope("loss"):
            return self._loss(r)

    def _loss(self, r):
        sens_loss = jnp.mean(jnp.log10(r["sens"] / self.ref), axis=-1)
        fn = self.penalty_fn
        viol = jnp.concatenate([fn(r["hard"], HARD), fn(r["det"], DET), fn(r["soft"], SOFT)])
        pen = jnp.sum(viol)
        feas = jnp.all(r["hard"] <= HARD) & jnp.all(r["soft"] <= SOFT) & jnp.all(r["det"] <= DET)
        aux = dict(sensitivity_loss=sens_loss, penalty=pen, is_feasible=feas, violations=viol,
                   power_values=dict(hard=r["hard"][:, None], soft=r["soft"][:, None], detector=r["det"][:, None]))
        return sens_loss + pen, aux

    def loss(self, x):
        return self.loss_and_aux(x)[0]
