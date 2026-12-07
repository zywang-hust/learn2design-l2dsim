"""JAX side of the fused signal kernel: FFI registration and the differentiable op.

    op = make_signal_op(model)
    sr, si, ur, ui = op(vre, vim, csr, csi)
      vre/vim (..., nslot) signal slot values, csr/csi (..., n2) readout vector  (... = frequencies, vmapped points)
      s = sr + i si  (..., 3)   s_k = sum_n conj(W_n) B_nk with A^H W = cs  (three setups)
      u = ur + i ui  (..., nseg2) quantum-noise transfer (noise forms with ext W)
The forward also returns the factors, pivots, W, rhs forms and noise monomials as residuals, so the VJP (backward
kernels) only does the adjoint solve and the slot gradient. Forward-mode autodiff is not supported (the Hessian path
uses finite differences of gradients).

Batching: the kernels flatten every leading axis into one system index, so all operands must carry the same leading
shape. `batch_bcast` gives the raw FFI calls a vmap rule that broadcasts unbatched operands (e.g. the zero cotangent of
an unused output under vmap(grad), or the residuals under jacrev) instead of letting the kernel read past them; when
every operand is batched it is the plain call. The handlers also check every operand size and fail loudly.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os

import numpy as np
import jax
import jax.numpy as jnp
from jax import custom_batching

_HERE = os.environ.get("L2D_FUSED_DIR") or os.path.dirname(os.path.abspath(__file__))   # dev/fused for staging
_spec = importlib.util.spec_from_file_location("l2dsim_fused_tables", os.path.join(_HERE, "tables.py"))
tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tables)
_LIB = []


def _register():
    if _LIB:
        return
    lib = ctypes.cdll.LoadLibrary(os.path.join(_HERE, "libl2dsig.so"))
    if lib.l2d_layout() != tables.layout_id():
        raise RuntimeError(f"{_HERE}/libl2dsig.so is built for another table layout: rebuild")
    jax.ffi.register_ffi_target("l2d_sig_fwd", jax.ffi.pycapsule(lib.l2d_sig_fwd), platform="CUDA")
    jax.ffi.register_ffi_target("l2d_sig_bwd", jax.ffi.pycapsule(lib.l2d_sig_bwd), platform="CUDA")
    _LIB.append(lib)


def batch_bcast(call):
    """call(*arrays) -> tuple of arrays, with a vmap rule that broadcasts unbatched operands to the batch."""
    f = custom_batching.custom_vmap(call)

    @f.def_vmap
    def rule(axis_size, in_batched, *args):
        args = [a if b else jnp.broadcast_to(a, (axis_size,) + a.shape) for a, b in zip(args, in_batched)]
        out = f(*args)                       # again through f: nested vmaps get the same rule
        return out, tuple(True for _ in out)

    return f


def make_signal_op(model):
    _register()
    tab, ftab, sz = tables.build(model)
    attrs = dict(nfill=np.int64(sz["nfill"]), nslot=np.int64(sz["nslot"]), m=np.int64(sz["m"]),
                 n2=np.int64(sz["n2"]), npart=np.int64(sz["npart"]), nseg2=np.int64(sz["nseg2"]))
    nseg2, nslot, n2, nfill, nP, m = sz["nseg2"], sz["nslot"], sz["n2"], sz["nfill"], sz["nP"], sz["m"]
    f64 = jnp.float64

    @batch_bcast
    def fwd_call(vr, vi, cr, ci):
        lead = vr.shape[:-1]
        sd = lambda k, t=f64: jax.ShapeDtypeStruct(lead + (k,), t)
        out = [sd(3), sd(3), sd(nseg2), sd(nseg2),
               sd(2 * nfill), sd(6 * n2), sd(2 * nP), sd(2 * n2), sd(m, jnp.int32)]
        return tuple(jax.ffi.ffi_call("l2d_sig_fwd", out, vmap_method="expand_dims")(
            tab, ftab, vr, vi, cr, ci, **attrs))

    @batch_bcast
    def bwd_raw(vr, vi, Fr, pv, Br, Pr, Wr, sbr, sbi, ubr, ubi):
        lead = vr.shape[:-1]
        out = [jax.ShapeDtypeStruct(lead + (nslot,), f64)] * 2 + [jax.ShapeDtypeStruct(lead + (n2,), f64)] * 2
        return tuple(jax.ffi.ffi_call("l2d_sig_bwd", out, vmap_method="expand_dims")(
            tab, ftab, vr, vi, Fr, pv, Br, Pr, Wr, sbr, sbi, ubr, ubi, **attrs))

    def bwd_call(vr, vi, res, sbr, sbi, ubr, ubi):
        Fr, Br, Pr, Wr, pv = res
        return bwd_raw(vr, vi, Fr, pv, Br, Pr, Wr, sbr, sbi, ubr, ubi)

    def primal(vr, vi, cr, ci):
        return tuple(fwd_call(vr, vi, cr, ci)[:4])

    op = jax.custom_vjp(primal)

    def fwd(vr, vi, cr, ci):
        o = fwd_call(vr, vi, cr, ci)
        return tuple(o[:4]), (vr, vi, tuple(o[4:]))

    def bwd(res, ct):
        vr, vi, r = res
        return tuple(bwd_call(vr, vi, r, *ct))

    op.defvjp(fwd, bwd)
    op.sizes = sz
    return op
