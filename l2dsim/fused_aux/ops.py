"""JAX side of the aux kernels (auxkern.cu): carrier solve + signal slots + readout vector, and their VJP.

    op = make_aux_op(model)
    cre, cim, vre, vim, csr, csi = op(p)
      p (..., npar) parameter vector                      (... = vmapped points)
      cre/cim (..., N)        full carrier field vector     (Model.carrier)
      vre/vim (..., nf, nslot) signal slot values          (Model.signal_slots)
      csr/csi (..., nf, n2)   readout vector, same for every frequency (input of the fused signal op)
The VJP recomputes the carrier factorisation (cheaper than saving it) and returns the bar of p. Only reflectivity,
tuning, laser power, mass and length bars are formed (tables.build refuses to build if anything else is optimised; the
squeezer and loss parameters reach the gradient through the noise terms in JAX). Forward-mode autodiff is not
supported. Batching as in l2dsim/fused/ops.py: unbatched operands are broadcast (batch_bcast), sizes are checked in
the handlers. Laser power exactly 0: the bar is the true one-sided limit, +-inf, or 0 when the adjoint vanishes there
(not 0 * inf = nan); keeping lasers off the bound is the optimiser's job.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os

import numpy as np
import jax
import jax.numpy as jnp

from l2dsim.fused.ops import batch_bcast

_HERE = os.environ.get("L2D_AUX_DIR") or os.path.dirname(os.path.abspath(__file__))   # staging dir for tests
_spec = importlib.util.spec_from_file_location("l2dsim_aux_tables", os.path.join(_HERE, "tables.py"))
tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tables)
_LIB = []


def _register():
    if _LIB:
        return
    lib = ctypes.cdll.LoadLibrary(os.path.join(_HERE, "libl2daux.so"))
    if lib.l2d_aux_layout() != tables.layout_id():
        raise RuntimeError(f"{_HERE}/libl2daux.so is built for another table layout: rebuild")
    jax.ffi.register_ffi_target("l2d_aux_fwd", jax.ffi.pycapsule(lib.l2d_aux_fwd), platform="CUDA")
    jax.ffi.register_ffi_target("l2d_aux_bwd", jax.ffi.pycapsule(lib.l2d_aux_bwd), platform="CUDA")
    _LIB.append(lib)


def make_aux_op(model):
    _register()
    tab, ftab, sz = tables.build(model)
    attrs = {k: np.int64(sz[k]) for k in ("npar", "ncs", "nfill", "nk", "m", "n", "nf")}
    n, nf, nslot, n2, nch = sz["n"], sz["nf"], sz["nslot"], sz["n2"], sz["nch"]
    ngs, nh = sz["ng"] - sz["ngc"], sz["nh"]
    f64 = jnp.float64

    def _grid(lead):
        if int(np.prod(lead, dtype=np.int64)) > 65535:      # slots kernels launch dim3(nf, B): gridDim.y <= 65535
            raise ValueError(f"aux op: {int(np.prod(lead))} points in one call > 65535, split the batch")

    @batch_bcast
    def fwd_raw(p):
        lead = p.shape[:-1]
        _grid(lead)
        sd = lambda *k: jax.ShapeDtypeStruct(lead + k, f64)
        out = [sd(n), sd(n), sd(nf, nslot), sd(nf, nslot), sd(nf, n2), sd(nf, n2)]
        return tuple(jax.ffi.ffi_call("l2d_aux_fwd", out, vmap_method="expand_dims")(tab, ftab, p, **attrs))

    @batch_bcast
    def bwd_raw(p, cre, cim, cbr, cbi, vbr, vbi, csbr, csbi):
        lead = p.shape[:-1]
        _grid(lead)
        out = [jax.ShapeDtypeStruct(lead + k, f64) for k in ((sz["npar"],), (nch, ngs), (nch, 2 * nh))]
        return tuple(jax.ffi.ffi_call("l2d_aux_bwd", out, vmap_method="expand_dims")(
            tab, ftab, p, cre, cim, cbr, cbi, vbr, vbi, csbr, csbi, **attrs))

    def fwd_call(p):
        return fwd_raw(p)

    def bwd_call(p, cre, cim, ct):
        return bwd_raw(p, cre, cim, *ct)[0]

    op = jax.custom_vjp(fwd_call)

    def fwd(p):
        o = fwd_call(p)
        return o, (p, o[0], o[1])

    def bwd(res, ct):
        p, cre, cim = res
        return (bwd_call(p, cre, cim, ct),)

    op.defvjp(fwd, bwd)
    op.sizes = sz
    return op
