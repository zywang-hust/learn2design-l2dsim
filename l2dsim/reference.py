"""Plain-JAX reference of what the aux kernels (l2dsim/fused_aux) compute: carrier fields, signal slot values and the
readout vector of a Model. Test-only (tools/test_aux.py, tools/test_fused.py); Model.run never uses it.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from . import sparse_lu
from .core import C_LIGHT, X_SCALE, eval_forms, surface_coeffs, space_coeff, space_mod_coeff, optomech_coeffs, _cos_right


def _surf(m, p):
    C = m.C
    loss, refl, tun = p[C.surf_loss], p[C.surf_refl], p[C.surf_tun]
    alpha = jnp.where(C.surf_alpha >= 0, p[np.maximum(C.surf_alpha, 0)], 0.0)
    return loss, refl, tun, alpha


def carrier(m, p):
    """Full carrier field vector (reference index layout) as (re, im)."""
    C = m.C
    loss, refl, tun, alpha = _surf(m, p)
    rl, t, rr = surface_coeffs(loss, refl, tun, 0.0, alpha)
    surf = jnp.stack([rl, t, rr], -1).reshape(-1)
    P, ph = p[C.laser_P], p[C.laser_ph]
    E = jnp.sqrt(2 * P / 1) * jnp.exp(1j * jnp.radians(ph))
    vre, vim = C.cslots.assemble({"mone": jnp.array([-1.0 + 0j]), "surf": surf, "E": E})
    rre, rim = eval_forms(C.c_rhs, vre, vim)
    mre, mim = eval_forms(m._c_forms, vre, vim)
    dg = np.zeros(len(m._c_plan.rows))
    dg[m._c_plan.rows == m._c_plan.cols] = 1.0
    z = sparse_lu.make_solve_t(m._c_plan)(jax.lax.complex(mre + dg, mim), jax.lax.complex(rre, rim))
    ere = jnp.concatenate([jnp.real(z), jnp.ones(1)])
    eim = jnp.concatenate([jnp.imag(z), jnp.zeros(1)])
    return eval_forms(C.c_full, vre, vim, ext_re=ere, ext_im=eim)


def signal_slots(m, p, cre, cim):
    C = m.C
    f = m.f[:, None]
    nf = m.f.shape[0]
    cg = lambda idx: jax.lax.complex(cre[idx], cim[idx])
    loss, refl, tun, alpha = _surf(m, p)
    rl, t, rr = surface_coeffs(loss, refl, tun, f, alpha)
    surf_up = jnp.stack([rl, t, rr], -1).reshape(nf, -1)
    Lsp = p[C.space_L]
    sp_up = space_coeff(f, Lsp)
    sp_lo = jnp.conj(space_coeff(-f, Lsp))
    mass = p[C.mass_par]
    chi = (-(-1 / (mass * (2 * jnp.pi * f) ** 2))).astype(jnp.complex128)
    ms = C.mass_surf
    a_m = alpha[ms]
    fl = -(jnp.cos(jnp.radians(a_m)) / (C_LIGHT * X_SCALE))
    fr = _cos_right(a_m, 1.0, 1.0) / (C_LIGHT * X_SCALE)
    fj, fci, fleft = C.frc[:, 0], C.frc[:, 1], C.frc[:, 2].astype(bool)
    fv = jnp.where(fleft, fl[fj], fr[fj]).astype(jnp.complex128)
    frc_lo = -fv * cg(fci)
    frc_up = jnp.conj(frc_lo)
    oleft_all, oright_all = optomech_coeffs(f, tun[ms], refl[ms], loss[ms], a_m)
    oj, oci, oleft = C.opt[:, 0], C.opt[:, 2], C.opt[:, 3].astype(bool)
    ov = jnp.where(oleft, oleft_all[:, oj], oright_all[:, oj])
    opt_up = -ov * cg(oci)
    opt_lo = jnp.conj(opt_up)
    vals = {"mone": jnp.array([-1.0 + 0j]), "surf_up": surf_up, "surf_lo": jnp.conj(surf_up),
            "sp_up": sp_up, "sp_lo": sp_lo, "chi": chi,
            "frc_up": frc_up, "frc_lo": frc_lo, "opt_up": opt_up, "opt_lo": opt_lo}
    if C.smod.shape[0]:
        se, sci = C.smod[:, 1], C.smod[:, 2]
        Ls = Lsp[se]
        vals["smod_up"] = -space_mod_coeff(f, Ls) * cg(sci)
        vals["smod_lo"] = jnp.conj(-space_mod_coeff(-f, Ls) * cg(sci))
    else:
        vals["smod_up"] = vals["smod_lo"] = jnp.zeros((nf, 0), jnp.complex128)
    if C.lmod.shape[0]:
        eo = np.array([C.ep_out_of_laser[li] for li in C.lmod[:, 1]], np.int32)
        isf = C.lmod[:, 2].astype(bool)
        mup = jnp.where(isf, 1 * 0.5 / f, 1 * 0.5).astype(jnp.complex128)
        mlo = jnp.where(isf, 1 * 0.5 / (-f), 1 * 0.5).astype(jnp.complex128)
        vals["lmod_up"] = -mup * cg(eo)
        vals["lmod_lo"] = jnp.conj(-mlo * cg(eo))
    else:
        vals["lmod_up"] = vals["lmod_lo"] = jnp.zeros((nf, 0), jnp.complex128)
    amp = jnp.where(C.sig_amp_sqrt, jnp.sqrt(p[C.sig_amp_par]), p[C.sig_amp_par])
    vals["sig"] = amp * jnp.exp(1j * jnp.radians(p[C.sig_ph_par]))
    return C.sslots.assemble(vals, lead=(nf,))


def readout(m, cre, cim):
    """cs = sqrt2 * r (carrier at the detector outputs; homodyne: r = r_top - r_right), per frequency (re, im)."""
    C = m.C
    ndet, n2, nf = len(C.det_idx), C.s_n, m.f.shape[0]
    up, lo = np.zeros((ndet, n2)), np.zeros((ndet, n2))
    for d in range(ndet):
        up[d, C.det_up[d]] = 1.0
        lo[d, C.det_lo[d]] = 1.0
    cd = jax.lax.complex(cre[C.det_idx], cim[C.det_idx])
    sel = np.full(cd.shape, np.sqrt(2) + 0j)
    if C.homodyne is not None:
        sel[1] = sel[1] * np.exp(1j * np.radians(C.homodyne))
    cs = jnp.broadcast_to(((sel * cd) @ up + jnp.conj(sel * cd) @ lo)[None, :], (nf, n2))
    return jnp.real(cs), jnp.imag(cs)


def aux(m, p):
    """Same outputs as fused_aux.ops.make_aux_op(m)(p)."""
    cre, cim = carrier(m, p)
    vre, vim = signal_slots(m, p, cre, cim)
    return (cre, cim, vre, vim) + readout(m, cre, cim)
