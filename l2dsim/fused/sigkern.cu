// Fused signal kernels: one CTA = one (point, frequency) signal system.
//
// forward  = forms_kernel  : slots v -> A0 (initial matrix entries), B (rhs forms), P (noise monomials, conj)
//          + factor_kernel : A (filled pattern, in shared memory) -> in-place multilevel elimination -> pivoted dense
//                            LU -> y = A^{-T} conj(cs), W = conj(y) (A^H W = cs) -> s_k = sum_n conj(W_n) B_nk,
//                            u_g = sum_{i in g} P_i W[ext_i];  the factors, pivots, W, B, P are kept as residuals
// backward = bsolve_kernel : Wbar = B conj(sbar) + noise-ext terms, lam = A^{-1} Wbar (from the saved factors),
//                            csbar = lam
//          + grad_kernel   : Abar_ij = -W_i conj(lam_j), Bbar_nk = W_n sbar_k, slot gradient as a deterministic gather
//                            over each slot's monomial occurrences
// Complex cotangents use the real-pair convention (re + i im of the real cotangents), as l2dsim.core.eval_forms.
// All structure comes from the int32 / f64 tables built by tables.py (the same kernels for every topology).
// Residual / intermediate complex arrays are interleaved (re, im) doubles.
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"
#include "tables_gen.h"

namespace ffi = xla::ffi;

struct cplx { double r, i; };
__device__ __forceinline__ cplx mk(double r, double i) { return {r, i}; }
__device__ __forceinline__ cplx add(cplx a, cplx b) { return {a.r + b.r, a.i + b.i}; }
__device__ __forceinline__ cplx sub(cplx a, cplx b) { return {a.r - b.r, a.i - b.i}; }
__device__ __forceinline__ cplx mul(cplx a, cplx b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
__device__ __forceinline__ cplx cj(cplx a) { return {a.r, -a.i}; }
__device__ __forceinline__ cplx neg(cplx a) { return {-a.r, -a.i}; }
__device__ __forceinline__ cplx inv(cplx a) {
  const double rd = 1.0 / (a.r * a.r + a.i * a.i);
  return {a.r * rd, -a.i * rd};
}
__device__ __forceinline__ double cabs1(cplx a) { return fabs(a.r) + fabs(a.i); }
__device__ __forceinline__ cplx ldg2(const double* p, int64_t k) {
  double2 v = reinterpret_cast<const double2*>(p)[k];
  return {v.x, v.y};
}
__device__ __forceinline__ void stg2(double* p, int64_t k, cplx a) {
  reinterpret_cast<double2*>(p)[k] = make_double2(a.r, a.i);
}
__device__ __forceinline__ cplx shfl(cplx a, int src) {
  return {__shfl_sync(0xffffffff, a.r, src), __shfl_sync(0xffffffff, a.i, src)};
}

#ifdef L2D_PROF   // phase timestamps (clock64 relative to block start) of the first PROF_B blocks, tools/prof_phases.py
#define PROF_B 4096
__device__ long long g_prof[2][PROF_B][24];   // [kernel][block][0..9 phase stamps, 10..23 per-step sums]
#define PT(k, i) do { if (blockIdx.x < PROF_B && (threadIdx.x & 31) == 0) g_prof[k][blockIdx.x][i] = clock64(); } while (0)
#define PS_BEGIN long long ps_t = clock64()
#define PS(slot) do { if (blockIdx.x < PROF_B && (threadIdx.x & 31) == 0) { const long long c_ = clock64(); \
  atomicAdd((unsigned long long*)&g_prof[0][blockIdx.x][slot], (unsigned long long)(c_ - ps_t)); ps_t = c_; } } while (0)
#else
#define PT(k, i) do {} while (0)
#define PS_BEGIN do {} while (0)
#define PS(slot) do {} while (0)
#endif

#ifndef L2D_ABLATE   // timing only: bit n skips segment n (results are garbage), see tools/ablate.sh
#define L2D_ABLATE 0
#endif
#define SKIP(n) ((((unsigned long long)(L2D_ABLATE)) >> (n)) & 1)
#ifndef L2D_SMEM_PAD  // timing only: extra dynamic smem per block, to probe the occupancy sensitivity
#define L2D_SMEM_PAD 0
#endif

#define NT 256
#define NW (NT / 32)
#define SLOT_MASK ((1 << PK_SLOT) - 1)
// packed fields come from tables.py PACK (tables_gen.h); records are two uint64 words
static_assert(PK_OCC_META + PK_OCC_B + PK_OCC_B_BITS <= 64 && PK_OCC_A + PK_OCC_A_BITS <= PK_OCC_B,
              "occurrence meta does not fit its word");
static_assert(2 * PK_SLOT <= PK_OCC_META && 3 * PK_SLOT <= PK_MONO_DEG && PK_MONO_DEG + 4 <= PK_MONO_NEG &&
              5 * PK_SLOT <= 64, "monomial record fields overlap");

struct Tab {
  const int* t;
  const double* f;
  __device__ int h(int k) const { return t[k]; }
  __device__ const int* a(int k) const { return t + t[k]; }
  __device__ const double* fa(int k) const { return f + (int)f[k]; }
};

// value of monomial i of a form set: coef * prod(v[slots])
__device__ __forceinline__ cplx mono(const int* deg_ptr, const int* slot, const double* cr, const double* ci,
                                     const cplx* V, int i) {
  cplx p = mk(cr[i], ci[i]);
  for (int q = deg_ptr[i]; q < deg_ptr[i + 1]; ++q) p = mul(p, V[slot[q]]);
  return p;
}

// coef * prod_{d' != d} v[slots]
__device__ __forceinline__ cplx mono_wo(const int* deg_ptr, const int* slot, const double* cr, const double* ci,
                                        const cplx* V, int i, int d) {
  cplx p = mk(cr[i], ci[i]);
  int b = deg_ptr[i];
  for (int q = b; q < deg_ptr[i + 1]; ++q)
    if (q - b != d) p = mul(p, V[slot[q]]);
  return p;
}

// sum of the monomials of segment g
__device__ __forceinline__ cplx seg_sum(const int* seg_ptr, const int* deg_ptr, const int* slot, const double* cr,
                                        const double* ci, const cplx* V, int g) {
  cplx acc = mk(0, 0);
  for (int i = seg_ptr[g]; i < seg_ptr[g + 1]; ++i) acc = add(acc, mono(deg_ptr, slot, cr, ci, V, i));
  return acc;
}

__device__ void load_slots(int nslot, cplx* V, const double* vr, const double* vi, int64_t sys) {
  for (int q = threadIdx.x; q < nslot; q += NT) V[q] = mk(vr[sys * nslot + q], vi[sys * nslot + q]);
}

// ------------------------------------------------------------------------------------------------ forms
__global__ void __launch_bounds__(NT) forms_kernel(const int* tab, const double* ftab, const double* vr,
                                                   const double* vi, double* Fres, double* Bres, double* Pres) {
  extern __shared__ __align__(16) char smem[];
  Tab T{tab, ftab};
  const int64_t sys = blockIdx.x;
  const int nslot = T.h(H_NSLOT), nnz0 = T.h(H_NNZ0), n2 = T.h(H_N2), nP = T.h(H_NP), nfill = T.h(H_NFILL);
  cplx* V = reinterpret_cast<cplx*>(smem);
  load_slots(nslot, V, vr, vi, sys);
  __syncthreads();
  const int* uptr = T.a(H_OFF_UPTR);
  const int4* mrec = reinterpret_cast<const int4*>(T.a(H_OFF_MREC));
  const int nu = nnz0 + 3 * n2 + nP;
  for (int u = threadIdx.x; u < nu; u += NT) {
    const int ub = uptr[u], ue = uptr[u + 1] & 0x3fffffff;
    cplx acc = mk(0, 0);
    for (int i = ub & 0x3fffffff; i < ue; ++i) {
      const int4 r = mrec[i];
      const uint64_t lo = (uint32_t)r.x | (uint64_t)(uint32_t)r.y << 32;
      const uint64_t hi = (uint32_t)r.z | (uint64_t)(uint32_t)r.w << 32;
      const int deg = (hi >> PK_MONO_DEG) & 15;
      cplx p = mk(1, 0);
#pragma unroll
      for (int q = 0; q < 8; ++q)
        if (q < deg) p = mul(p, V[q < 5 ? (lo >> (PK_SLOT * q)) & SLOT_MASK : (hi >> (PK_SLOT * (q - 5))) & SLOT_MASK]);
      acc = (hi >> PK_MONO_NEG) & 1 ? sub(acc, p) : add(acc, p);
    }
    if (u < nnz0) {
      if (ub >> 30) acc.r += 1.0;                     // M = forms + I
      stg2(Fres, sys * nfill + u, acc);
    } else if (u < nnz0 + 3 * n2) {
      stg2(Bres, sys * 3 * n2 + u - nnz0, acc);
    } else {
      stg2(Pres, sys * nP + u - nnz0 - 3 * n2, cj(acc));
    }
  }
}

// ------------------------------------------------------------------------------------------------ factor / solves
struct Smem {
  cplx *F, *D, *z, *dinv, *x, *ud, *sc;
  double* red;
  int* piv;
};

__device__ Smem carve(char* base, const Tab& T) {
  const int nfill = T.h(H_NFILL), n2 = T.h(H_N2), m = T.h(H_M);
  Smem s;
  cplx* p = reinterpret_cast<cplx*>(base);
  s.F = p; p += nfill;
  s.D = s.F + T.h(H_DBASE);               // dense block: column-major (DX) until the LU, then row-major (RX)
  s.z = p; p += n2;
  s.dinv = p; p += n2;
  s.x = p; p += m;
  s.ud = p; p += m;                        // 1 / U_aa of the dense LU
  s.sc = p; p += 4;
  s.red = reinterpret_cast<double*>(p);   // 6 * NW doubles
  s.piv = reinterpret_cast<int*>(s.red + 6 * NW);
  return s;
}

static int64_t solve_smem(int64_t nfill, int64_t m, int64_t n2) {
  return 16 * (nfill + 2 * n2 + 2 * m + 4) + 8 * 6 * NW + 4 * m + L2D_SMEM_PAD;
}

// level boundaries in shared memory: 0 pivots, 1 elimination targets, 2 trans forward sweep, 3 plain forward sweep
struct Lev { int v[4][MAXLEV + 1]; };
__device__ void load_lev(const Tab& T, Lev& L) {
  const int nlev = T.h(H_NLEV);
  const int off[4] = {H_OFF_LEV_PIV, H_OFF_LEV_TGT, H_OFF_LEV_FT, H_OFF_LEV_F};
  for (int q = threadIdx.x; q < 4 * (nlev + 1); q += NT) L.v[q / (nlev + 1)][q % (nlev + 1)] = T.a(off[q / (nlev + 1)])[q % (nlev + 1)];
}

#define LO(x) ((x) & ((1 << PK_PK) - 1))
#define HI(x) ((unsigned)(x) >> PK_PK)

// in-place multilevel elimination of the sparse part; leaves dinv (pivot inverses by node) and the factors in F.
// A pivot's dinv is computed by the thread that finalises its diagonal, so each level needs one barrier.
__device__ void eliminate(const Tab& T, Smem& s, const Lev& L) {
  const int nlev = T.h(H_NLEV), npiv0 = T.h(H_NPIV0);
  const int* piv0 = T.a(H_OFF_PIV0);
  const int4* rec = reinterpret_cast<const int4*>(T.a(H_OFF_TGT_REC));
  const int2* ext = reinterpret_cast<const int2*>(T.a(H_OFF_TGT_EXT));
  for (int k = threadIdx.x; k < npiv0; k += NT) {
    const int q = piv0[k];
    s.dinv[LO(q)] = inv(s.F[HI(q)]);
  }
  __syncthreads();
  for (int l = 0; l < nlev; ++l) {
    for (int t = L.v[1][l] + threadIdx.x; t < L.v[1][l + 1]; t += NT) {
      const int4 r = rec[t];
      const int tp = LO(r.x), cnt = HI(r.x);
      cplx acc = s.F[tp];
      acc = sub(acc, mul(mul(s.F[LO(r.y)], s.F[HI(r.y)]), s.dinv[LO(r.z)]));
      for (int c = 0; c < cnt - 1; ++c) {
        const int2 e = ext[r.w + c];
        acc = sub(acc, mul(mul(s.F[LO(e.x)], s.F[HI(e.x)]), s.dinv[e.y]));
      }
      s.F[tp] = acc;
      if (HI(r.z)) s.dinv[HI(r.z) - 1] = inv(acc);
    }
    __syncthreads();
  }
}

#define BG 8   // lanes per pivot row in the back substitution
#define DW 4   // warps of the dense LU (named barrier 2); the other NW - DW warps run the sparse sweep meanwhile
static_assert((DW - 1) * 32 >= MAXM && 8 <= 6 * NW, "dense LU: warps 1.. hold the permutation, candidates in red");

// pivoted dense LU of the remainder D (LAPACK partial pivoting: cabs1, first max) by threads [0, DW * 32). D is
// column-major (DX). Rows stay in place: piv[j] = physical row of logical row j of P D = L U. Step k, lane <-> row
// position: warp 0 only updates column k + 1 and finds the next pivot (butterfly; every lane inverts its own
// candidates meanwhile), warps 1.. update columns k + 2.., store the multipliers of column k - 1 (nobody reads that
// column at step k) and the permutation for step k + 1. So warp 0's chain per step is short and a step needs one
// barrier.
#define DX(r, c) D[(c) * m + (r)]

__device__ __forceinline__ void argmax_first(double& nb, int& nj) {
  for (int o = 16; o > 0; o >>= 1) {                 // every lane ends with (max, first position)
    const double ob = __shfl_xor_sync(0xffffffff, nb, o);
    const int oj = __shfl_xor_sync(0xffffffff, nj, o);
    if (ob > nb || (ob == nb && oj < nj)) { nb = ob; nj = oj; }
  }
}

__device__ void dense_lu(Smem& s, int m) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int t2 = threadIdx.x - 32;                   // index within warps 1..DW-1
  cplx* D = s.D;
  double* cand = s.red;                              // [2][4]: cabs1, position, 1 / pivot (step parity)
  __shared__ int pb[2][MAXM];                        // permutation, double-buffered by step parity
  if (t2 >= 0 && t2 < m) pb[0][t2] = t2;
  if (warp == 0) {                                   // pivot of column 0
    double nb = -1.0; int nj = 0;
    for (int j = lane; j < m; j += 32)
      if (cabs1(DX(j, 0)) > nb) { nb = cabs1(DX(j, 0)); nj = j; }
    argmax_first(nb, nj);
    if (lane == 0) { const cplx iv = inv(DX(nj, 0)); cand[0] = nb; cand[1] = nj; cand[2] = iv.r; cand[3] = iv.i; }
  }
  asm volatile("bar.sync 2, %0;" ::"n"(DW * 32) : "memory");
  cplx dkp = mk(0, 0);
#ifdef L2D_PROF
  if (blockIdx.x < PROF_B && lane == 0) for (int q = 10; q < 24; ++q) g_prof[0][blockIdx.x][q] = 0;
  __syncwarp();
#endif
  PS_BEGIN;
  for (int k = 0; k < m; ++k) {
    const int* pc = pb[k & 1];
    const double* c = cand + (k & 1) * 4;
    const int p = (int)c[1];
    const cplx dk = mk(c[2], c[3]);
    const int R = pc[p];
    PS(10 + 4 * (warp > 0));
    const int j0 = k + 1 + lane, j1 = j0 + 32;
    const bool h0 = j0 < m, h1 = j1 < m;
    const int r0 = h0 ? pc[j0 == p ? k : j0] : 0, r1 = h1 ? pc[j1 == p ? k : j1] : 0;
    const cplx l0 = h0 ? mul(DX(r0, k), dk) : mk(0, 0), l1 = h1 ? mul(DX(r1, k), dk) : mk(0, 0);
    PS(11 + 4 * (warp > 0));
    if (warp == 0) {
      if (k + 1 < m) {                               // column k + 1, then the next pivot
        const cplx u = DX(R, k + 1);
        double nb = -1.0; int nj = 0;
        cplx i0 = mk(0, 0), i1 = mk(0, 0);
        if (h0) { const cplx v = sub(DX(r0, k + 1), mul(l0, u)); DX(r0, k + 1) = v; nb = cabs1(v); nj = j0; i0 = SKIP(4) ? v : inv(v); }
        if (h1) {
          const cplx v = sub(DX(r1, k + 1), mul(l1, u)); DX(r1, k + 1) = v; i1 = SKIP(4) ? v : inv(v);
          if (cabs1(v) > nb) { nb = cabs1(v); nj = j1; }
        }
        PS(12);
        if (SKIP(3)) nj = k + 1; else argmax_first(nb, nj);
        const int w = nj - k - 1;                    // winner: lane w & 31, second row if w >= 32
        const cplx iv = shfl(w >= 32 ? i1 : i0, w & 31);
        if (lane == 0) {
          double* cn = cand + ((k + 1) & 1) * 4;
          cn[0] = nb; cn[1] = nj; cn[2] = iv.r; cn[3] = iv.i;
        }
      }
    } else {
      if (t2 < m) pb[(k + 1) & 1][t2] = pc[t2 == k ? p : t2 == p ? k : t2];
      if (t2 == 0) s.ud[k] = dk;
      if (k > 0 && !SKIP(6))                         // multipliers of column k - 1 (rows at positions >= k)
        for (int j = k + t2; j < m; j += (DW - 1) * 32) { const int r = pc[j]; DX(r, k - 1) = mul(DX(r, k - 1), dkp); }
      for (int cc = k + 1 + warp; cc < m && !SKIP(5); cc += DW - 1) {
        const cplx u = DX(R, cc);
        if (h0) DX(r0, cc) = sub(DX(r0, cc), mul(l0, u));
        if (h1) DX(r1, cc) = sub(DX(r1, cc), mul(l1, u));
      }
    }
    PS(warp ? 16 : 13);
    dkp = dk;
    asm volatile("bar.sync 2, %0;" ::"n"(DW * 32) : "memory");
    PS(warp ? 17 : 18);
  }
  if (t2 >= 0 && t2 < m) s.piv[t2] = pb[m & 1][t2];
}

// after the LU: D to row-major (RX) for the triangular solves (lane <-> row: per-lane sequential access),
// all threads, in place by swapping (r, c) <-> (c, r) pairs
#define RX(r, c) D[(r) * m + (c)]
__device__ void dense_to_rows(Smem& s, int m) {
  cplx* D = s.D;
  for (int q = threadIdx.x; q < m * m; q += NT) {
    const int r = q / m, c = q % m;
    if (r < c) { const cplx a = DX(r, c); DX(r, c) = DX(c, r); DX(c, r) = a; }
  }
}

// dense block solve on s.x[0..m): D x = r (P D = L U, logical row j = physical row piv[j]) or D^T x = r;
// warp 0 only, x kept in registers
__device__ void dense_solve(Smem& s, int m, bool trans) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const cplx* D = s.D;
  const int j0 = lane, j1 = lane + 32;
  const int q0 = j0 < m ? s.piv[j0] : 0, q1 = j1 < m ? s.piv[j1] : 0;
  cplx x0 = mk(0, 0), x1 = mk(0, 0);
  if (!trans) {                                      // x <- P r
    if (j0 < m) x0 = s.x[q0];
    if (j1 < m) x1 = s.x[q1];
#pragma unroll 4
    for (int k = 0; k < m; ++k) {                    // L (unit lower), column-oriented
      cplx xk = shfl(k < 32 ? x0 : x1, k & 31);
      if (j0 > k && j0 < m) x0 = sub(x0, mul(RX(q0, k), xk));
      if (j1 > k && j1 < m) x1 = sub(x1, mul(RX(q1, k), xk));
    }
#pragma unroll 4
    for (int k = m - 1; k >= 0; --k) {               // U
      cplx xk = mul(shfl(k < 32 ? x0 : x1, k & 31), s.ud[k]);
      if (j0 == k) x0 = xk;
      if (j1 == k) x1 = xk;
      if (j0 < k) x0 = sub(x0, mul(RX(q0, k), xk));
      if (j1 < k) x1 = sub(x1, mul(RX(q1, k), xk));
    }
    if (j0 < m) s.x[j0] = x0;
    if (j1 < m) s.x[j1] = x1;
  } else {
    if (j0 < m) x0 = s.x[j0];
    if (j1 < m) x1 = s.x[j1];
#pragma unroll 4
    for (int k = 0; k < m; ++k) {                    // U^T (lower)
      const int qk = __shfl_sync(0xffffffff, k < 32 ? q0 : q1, k & 31);
      cplx xk = mul(shfl(k < 32 ? x0 : x1, k & 31), s.ud[k]);
      if (j0 == k) x0 = xk;
      if (j1 == k) x1 = xk;
      if (j0 > k && j0 < m) x0 = sub(x0, mul(RX(qk, j0), xk));
      if (j1 > k && j1 < m) x1 = sub(x1, mul(RX(qk, j1), xk));
    }
#pragma unroll 4
    for (int k = m - 1; k >= 0; --k) {               // L^T (unit upper)
      const int qk = __shfl_sync(0xffffffff, k < 32 ? q0 : q1, k & 31);
      cplx xk = shfl(k < 32 ? x0 : x1, k & 31);
      if (j0 < k) x0 = sub(x0, mul(RX(qk, j0), xk));
      if (j1 < k) x1 = sub(x1, mul(RX(qk, j1), xk));
    }
    __syncwarp();                                    // x <- P^T y
    if (j0 < m) s.x[q0] = x0;
    if (j1 < m) s.x[q1] = x1;
  }
  __syncwarp();
}

// barrier over threads [NT - nt, NT): the whole block, or the sweep warps (named barrier 1) while warps [0, DW) do the dense LU
template <int NTH>
__device__ __forceinline__ void bar() {
  if (NTH == NT) __syncthreads();
  else asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
}

// forward sweep over the sparse levels (z <- L^{-1} z or the U^T part), by threads [NT - NTH, NT)
template <int NTH>
__device__ void sweep_fwd(const Tab& T, Smem& s, const Lev& L, bool trans) {
  const int nlev = T.h(H_NLEV), tid = threadIdx.x - (NT - NTH);
  const int4* rec = reinterpret_cast<const int4*>(T.a(trans ? H_OFF_FT_REC : H_OFF_F_REC));
  const int* ext = T.a(trans ? H_OFF_FT_EXT : H_OFF_F_EXT);
  const int* lev = L.v[trans ? 2 : 3];
  for (int l = 0; l < nlev; ++l) {
    for (int t = lev[l] + tid; t < lev[l + 1]; t += NTH) {
      const int4 r = rec[t];
      const int i = LO(r.x), cnt = HI(r.x);
      cplx acc = s.z[i];
      acc = sub(acc, mul(mul(s.F[LO(r.y)], s.dinv[HI(r.y)]), s.z[HI(r.y)]));
      if (cnt > 1) acc = sub(acc, mul(mul(s.F[LO(r.z)], s.dinv[HI(r.z)]), s.z[HI(r.z)]));
      for (int c = 0; c < cnt - 2; ++c) {
        const int e = ext[r.w + c];
        acc = sub(acc, mul(mul(s.F[LO(e)], s.dinv[HI(e)]), s.z[HI(e)]));
      }
      s.z[i] = acc;
    }
    bar<NTH>();
  }
}

// after the forward sweep: dense block solve and back substitution over the levels (all threads)
__device__ void solve_rest(const Tab& T, Smem& s, const Lev& L, bool trans) {
  const int m = T.h(H_M), nlev = T.h(H_NLEV);
  const int* dn = T.a(H_OFF_DENSE_NODE);
  for (int a = threadIdx.x; a < m; a += NT) s.x[a] = s.z[dn[a]];
  __syncthreads();
  if (!SKIP(trans ? 9 : 13)) dense_solve(s, m, trans);
  __syncthreads();
  if (threadIdx.x == 0) PT(trans ? 0 : 1, trans ? 9 : 5);
  for (int a = threadIdx.x; a < m; a += NT) s.z[dn[a]] = s.x[a];
  __syncthreads();
  // back substitution, one pivot row per group of BG lanes (rows are short and few per level: split the chain)
  const int *bp = T.a(trans ? H_OFF_BT_PTR : H_OFF_B_PTR), *be = T.a(trans ? H_OFF_BT_ENT : H_OFF_B_ENT);
  const int* pivpk = T.a(H_OFF_PIVPK);
  const int g = threadIdx.x & (BG - 1);
  const unsigned gm = ((1u << BG) - 1) << (threadIdx.x & 31 & ~(BG - 1));
  for (int l = nlev - 1; l >= 0 && !SKIP(trans ? 10 : 14); --l) {
    for (int k = L.v[0][l] + threadIdx.x / BG; k < L.v[0][l + 1]; k += NT / BG) {
      cplx acc = mk(0, 0);
      for (int q = bp[k] + g; q < bp[k + 1]; q += BG) {
        const int e = be[q];
        acc = add(acc, mul(s.F[LO(e)], s.z[HI(e)]));
      }
      for (int o = BG / 2; o > 0; o >>= 1) {
        acc.r += __shfl_xor_sync(gm, acc.r, o);
        acc.i += __shfl_xor_sync(gm, acc.i, o);
      }
      if (g == 0) {
        const int p = LO(pivpk[k]);
        s.z[p] = mul(s.dinv[p], sub(s.z[p], acc));
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(NT) factor_kernel(const int* tab, const double* ftab, const double* csr,
                                                    const double* csi, double* Fres, const double* Bres,
                                                    const double* Pres, double* sr, double* si, double* ur,
                                                    double* ui, double* Wres, int* pivres) {
  extern __shared__ __align__(16) char smem[];
  Tab T{tab, ftab};
  const int64_t sys = blockIdx.x;
  const int n2 = T.h(H_N2), nseg2 = T.h(H_NSEG2), nfill = T.h(H_NFILL), nnz0 = T.h(H_NNZ0), m = T.h(H_M);
  const int nP = T.h(H_NP);
  __shared__ Lev L;
  Smem s = carve(smem, T);
  if (threadIdx.x == 0) PT(0, 0);
  load_lev(T, L);
  for (int e = threadIdx.x; e < nfill; e += NT) s.F[e] = mk(0, 0);
  for (int i = threadIdx.x; i < n2; i += NT) s.z[i] = mk(csr[sys * n2 + i], -csi[sys * n2 + i]);
  __syncthreads();
  const int* epos = T.a(H_OFF_EPOS);
  for (int e = threadIdx.x; e < nnz0 && !SKIP(0); e += NT) s.F[epos[e]] = ldg2(Fres, sys * nfill + e);
  __syncthreads();
  if (threadIdx.x == 0) PT(0, 1);
  if (!SKIP(1)) eliminate(T, s, L);
  if (threadIdx.x == 0) PT(0, 2);
  if (threadIdx.x < DW * 32) {               // overlapped with the sparse forward sweep of the adjoint solve
    if (!SKIP(2)) dense_lu(s, m);
    else if (threadIdx.x < m) s.piv[threadIdx.x] = threadIdx.x;
  } else if (!SKIP(7)) sweep_fwd<NT - DW * 32>(T, s, L, true);
  if (threadIdx.x == 0) PT(0, 3);
  if (threadIdx.x == DW * 32) PT(0, 4);
  __syncthreads();
  if (!SKIP(8)) dense_to_rows(s, m);
  __syncthreads();
  if (threadIdx.x == 0) PT(0, 5);
  solve_rest(T, s, L, true);                // z = A^{-T} conj(cs) = conj(W)
  if (threadIdx.x == 0) PT(0, 6);
  // s_k = sum_n conj(W_n) B_{n,k} = sum_n z_n B_{n,k}
  if (!SKIP(11)) {
    double acc[6] = {0, 0, 0, 0, 0, 0};
    for (int n = threadIdx.x; n < n2; n += NT) {
      cplx zn = s.z[n];
      for (int k = 0; k < 3; ++k) {
        cplx b = mul(zn, ldg2(Bres, sys * 3 * n2 + 3 * n + k));
        acc[2 * k] += b.r; acc[2 * k + 1] += b.i;
      }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int j = 0; j < 6; ++j) {
      double v = acc[j];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
      if (lane == 0) s.red[j * NW + warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < 6) {
      double v = 0;
      for (int w = 0; w < NW; ++w) v += s.red[threadIdx.x * NW + w];
      if (threadIdx.x % 2 == 0) sr[sys * 3 + threadIdx.x / 2] = v; else si[sys * 3 + threadIdx.x / 2] = v;
    }
  }
  // u_g = sum_{i in g} P_i W[ext_i],  P_i = conj(coef prod v)
  if (!SKIP(11)) {
    const int *seg_ptr = T.a(H_OFF_SEG_PTR2), *ext = T.a(H_OFF_EXT2);
    for (int g = threadIdx.x; g < nseg2; g += NT) {
      cplx acc = mk(0, 0);
      for (int i = seg_ptr[g]; i < seg_ptr[g + 1]; ++i) acc = add(acc, mul(ldg2(Pres, sys * nP + i), cj(s.z[ext[i]])));
      ur[sys * nseg2 + g] = acc.r; ui[sys * nseg2 + g] = acc.i;
    }
  }
  if (threadIdx.x == 0) PT(0, 7);
  // residuals
  if (!SKIP(12)) for (int e = threadIdx.x; e < nfill; e += NT) stg2(Fres, sys * nfill + e, s.F[e]);
  for (int i = threadIdx.x; i < n2; i += NT) stg2(Wres, sys * n2 + i, cj(s.z[i]));
  for (int a = threadIdx.x; a < m; a += NT) pivres[sys * m + a] = s.piv[a];
  if (threadIdx.x == 0) PT(0, 8);
}

__global__ void __launch_bounds__(NT) bsolve_kernel(const int* tab, const double* ftab, const double* Fres,
                                                    const int* pivres, const double* Bres, const double* Pres,
                                                    const double* sbr, const double* sbi, const double* ubr,
                                                    const double* ubi, double* cbr, double* cbi) {
  extern __shared__ __align__(16) char smem[];
  Tab T{tab, ftab};
  const int64_t sys = blockIdx.x;
  const int n2 = T.h(H_N2), nseg2 = T.h(H_NSEG2), nfill = T.h(H_NFILL), m = T.h(H_M), nP = T.h(H_NP);
  const int npiv = T.h(H_NPIV);
  __shared__ Lev L;
  Smem s = carve(smem, T);
  if (threadIdx.x == 0) PT(1, 0);
  load_lev(T, L);
  for (int e = threadIdx.x; e < nfill && !SKIP(15); e += NT) s.F[e] = ldg2(Fres, sys * nfill + e);
  for (int a = threadIdx.x; a < m; a += NT) s.piv[a] = pivres[sys * m + a];
  // Wbar_n = sum_k B_nk conj(sbar_k) + sum_{noise mono i with ext n} ubar_seg(i) conj(P_i)
  cplx sb[3];
  for (int k = 0; k < 3; ++k) sb[k] = mk(sbr[sys * 3 + k], sbi[sys * 3 + k]);
  const int *mseg2 = T.a(H_OFF_MSEG2), *ext_ptr = T.a(H_OFF_EXT_PTR), *ext_mono = T.a(H_OFF_EXT_MONO);
  for (int n = threadIdx.x; n < n2 && !SKIP(15); n += NT) {
    cplx acc = mk(0, 0);
    for (int k = 0; k < 3; ++k) acc = add(acc, mul(ldg2(Bres, sys * 3 * n2 + 3 * n + k), cj(sb[k])));
    for (int q = ext_ptr[n]; q < ext_ptr[n + 1]; ++q) {
      int i = ext_mono[q];
      cplx ub = mk(ubr[sys * nseg2 + mseg2[i]], ubi[sys * nseg2 + mseg2[i]]);
      acc = add(acc, mul(ub, cj(ldg2(Pres, sys * nP + i))));
    }
    s.z[n] = acc;
  }
  __syncthreads();
  if (threadIdx.x == 0) PT(1, 1);
  const int* pivpk = T.a(H_OFF_PIVPK);
  for (int k = threadIdx.x; k < npiv && !SKIP(17); k += NT) {
    const int q = pivpk[k];
    s.dinv[LO(q)] = inv(s.F[HI(q)]);
  }
  for (int a = threadIdx.x; a < m; a += NT) s.ud[a] = inv(s.D[s.piv[a] * m + a]);   // U_aa (residual D is row-major)
  __syncthreads();
  if (threadIdx.x == 0) PT(1, 2);
  if (!SKIP(16)) sweep_fwd<NT>(T, s, L, false);
  if (threadIdx.x == 0) PT(1, 3);
  solve_rest(T, s, L, false);               // z = lam = A^{-1} Wbar
  if (threadIdx.x == 0) PT(1, 4);
  for (int i = threadIdx.x; i < n2; i += NT) { cbr[sys * n2 + i] = s.z[i].r; cbi[sys * n2 + i] = s.z[i].i; }
}

// ------------------------------------------------------------------------------------------------ slot gradient
// One occurrence (monomial i of set k, factor position d, other slots o, sign c = +-1) adds G_i conj(c prod_o v_o)
// to its slot, with G = -W_row conj(lam_col) (set 0), W_n sbar_k (set 1), conj(ubar_g) W_ext (set 2).
__global__ void __launch_bounds__(NT, 4) grad_kernel(const int* tab, const double* ftab, const double* vr,
                                                     const double* vi, const double* Wres, const double* lr,
                                                     const double* li, const double* sbr, const double* sbi,
                                                     const double* ubr, const double* ubi, double* vbr,
                                                     double* vbi) {
  extern __shared__ __align__(16) char smem[];
  __shared__ int jd[ITEM + 1];
  Tab T{tab, ftab};
  const int64_t sys = blockIdx.x;
  const int n2 = T.h(H_N2), nslot = T.h(H_NSLOT), nseg2 = T.h(H_NSEG2), nitem = T.h(H_NITEM);
  const int nheavy = T.h(H_NHEAVY);
  cplx* V = reinterpret_cast<cplx*>(smem);
  cplx* W = V + nslot;
  cplx* L = W + n2;
  cplx* U = L + n2;                         // conj(ubar)
  cplx* part = U + nseg2;
  if (!SKIP(18)) load_slots(nslot, V, vr, vi, sys);
  for (int i = threadIdx.x; i < n2 && !SKIP(18); i += NT) {
    W[i] = ldg2(Wres, sys * n2 + i);
    L[i] = mk(lr[sys * n2 + i], -li[sys * n2 + i]);     // conj(lam)
  }
  for (int g = threadIdx.x; g < nseg2; g += NT) U[g] = mk(ubr[sys * nseg2 + g], -ubi[sys * nseg2 + g]);
  if (threadIdx.x <= ITEM) jd[threadIdx.x] = T.a(H_OFF_JD_PTR)[threadIdx.x];
  const cplx sb0 = mk(sbr[sys * 3], sbi[sys * 3]), sb1 = mk(sbr[sys * 3 + 1], sbi[sys * 3 + 1]);
  const cplx sb2 = mk(sbr[sys * 3 + 2], sbi[sys * 3 + 2]);
  __syncthreads();
  const int4* meta = reinterpret_cast<const int4*>(T.a(H_OFF_IT_META));
  const int4* occ = reinterpret_cast<const int4*>(T.a(H_OFF_OCC));
  for (int it = threadIdx.x; it < nitem; it += NT) {
    const int4 mt = meta[it];
    cplx acc = mk(0, 0);
#pragma unroll 4
    for (int j = 0; j < mt.y && !SKIP(20); ++j) {
      const int4 r = occ[jd[j] + it];
      const unsigned long long lo = (unsigned)r.x | (unsigned long long)(unsigned)r.y << 32;
      const unsigned long long hi = (unsigned)r.z | (unsigned long long)(unsigned)r.w << 32;
      const unsigned long long mt4 = hi >> PK_OCC_META;  // meta (tables.py PACK)
      const int cnt = mt4 & 7, set = (mt4 >> 4) & 3, a = (int)(mt4 >> PK_OCC_A) & ((1 << PK_OCC_A_BITS) - 1);
      const int b = (int)(mt4 >> PK_OCC_B);
      cplx p = cnt > 0 ? V[lo & SLOT_MASK] : mk(1, 0);
#pragma unroll
      for (int q = 1; q < 7; ++q)
        if (q < cnt && !SKIP(19)) p = mul(p, V[q < 5 ? (lo >> (PK_SLOT * q)) & SLOT_MASK : (hi >> (PK_SLOT * (q - 5))) & SLOT_MASK]);
      cplx G = set == 0 ? neg(mul(W[a], L[b])) : set == 1 ? mul(W[a], b == 0 ? sb0 : b == 1 ? sb1 : sb2)
                                                          : mul(U[b], W[a]);
      cplx t = mul(G, cj(p));
      acc = (mt4 & 8) ? sub(acc, t) : add(acc, t);
    }
    if (mt.z < 0) { vbr[sys * nslot + mt.x] = acc.r; vbi[sys * nslot + mt.x] = acc.i; }
    else part[mt.z] = acc;
  }
  __syncthreads();
  const int *hv_slot = T.a(H_OFF_HV_SLOT), *hv_ptr = T.a(H_OFF_HV_PTR);
  for (int h = threadIdx.x; h < nheavy; h += NT) {
    cplx acc = mk(0, 0);
    for (int q = hv_ptr[h]; q < hv_ptr[h + 1]; ++q) acc = add(acc, part[q]);
    vbr[sys * nslot + hv_slot[h]] = acc.r; vbi[sys * nslot + hv_slot[h]] = acc.i;
  }
}

// ------------------------------------------------------------------------------------------------ FFI
static ffi::Error launch_check(cudaError_t e) {
  if (e != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
  return ffi::Error::Success();
}

// every input holds S systems of `per` elements (per = 0: some multiple of S); ops.py broadcasts unbatched operands
struct Opnd { const char* name; size_t count; int64_t per; };
static ffi::Error size_check(int64_t S, std::initializer_list<Opnd> ops) {
  for (const Opnd& o : ops)
    if (o.per ? (int64_t)o.count != S * o.per : o.count % S)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                        std::string("l2d_sig: operand ") + o.name + " does not hold " + std::to_string(S) + " systems");
  return ffi::Error::Success();
}
#define L2D_TRY(x) do { ffi::Error e_ = (x); if (e_.failure()) return e_; } while (0)

static ffi::Error Fwd(cudaStream_t st, ffi::Buffer<ffi::S32> tab, ffi::Buffer<ffi::F64> ftab,
                      ffi::Buffer<ffi::F64> vr, ffi::Buffer<ffi::F64> vi, ffi::Buffer<ffi::F64> csr,
                      ffi::Buffer<ffi::F64> csi, ffi::ResultBuffer<ffi::F64> sr, ffi::ResultBuffer<ffi::F64> si,
                      ffi::ResultBuffer<ffi::F64> ur, ffi::ResultBuffer<ffi::F64> ui,
                      ffi::ResultBuffer<ffi::F64> Fres, ffi::ResultBuffer<ffi::F64> Bres,
                      ffi::ResultBuffer<ffi::F64> Pres, ffi::ResultBuffer<ffi::F64> Wres,
                      ffi::ResultBuffer<ffi::S32> pivres, int64_t nfill, int64_t nslot, int64_t m, int64_t n2,
                      int64_t npart, int64_t nseg2) {
  int64_t S = vr.element_count() / nslot;
  if (S == 0) return ffi::Error::Success();
  L2D_TRY(size_check(S, {{"vr", vr.element_count(), nslot}, {"vi", vi.element_count(), nslot},
                         {"csr", csr.element_count(), n2}, {"csi", csi.element_count(), n2}}));
  int64_t sm1 = 16 * nslot, sm2 = solve_smem(nfill, m, n2);
  L2D_TRY(launch_check(cudaFuncSetAttribute(forms_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1)));
  L2D_TRY(launch_check(cudaFuncSetAttribute(factor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm2)));
  const int* t = tab.typed_data();
  const double* f = ftab.typed_data();
  forms_kernel<<<S, NT, sm1, st>>>(t, f, vr.typed_data(), vi.typed_data(), Fres->typed_data(), Bres->typed_data(),
                                   Pres->typed_data());
  factor_kernel<<<S, NT, sm2, st>>>(t, f, csr.typed_data(), csi.typed_data(), Fres->typed_data(),
                                    Bres->typed_data(), Pres->typed_data(), sr->typed_data(), si->typed_data(),
                                    ur->typed_data(), ui->typed_data(), Wres->typed_data(), pivres->typed_data());
  return launch_check(cudaGetLastError());
}

static ffi::Error Bwd(cudaStream_t st, ffi::Buffer<ffi::S32> tab, ffi::Buffer<ffi::F64> ftab,
                      ffi::Buffer<ffi::F64> vr, ffi::Buffer<ffi::F64> vi, ffi::Buffer<ffi::F64> Fres,
                      ffi::Buffer<ffi::S32> pivres, ffi::Buffer<ffi::F64> Bres, ffi::Buffer<ffi::F64> Pres,
                      ffi::Buffer<ffi::F64> Wres, ffi::Buffer<ffi::F64> sbr, ffi::Buffer<ffi::F64> sbi,
                      ffi::Buffer<ffi::F64> ubr, ffi::Buffer<ffi::F64> ubi, ffi::ResultBuffer<ffi::F64> vbr,
                      ffi::ResultBuffer<ffi::F64> vbi, ffi::ResultBuffer<ffi::F64> cbr,
                      ffi::ResultBuffer<ffi::F64> cbi, int64_t nfill, int64_t nslot, int64_t m, int64_t n2,
                      int64_t npart, int64_t nseg2) {
  int64_t S = vr.element_count() / nslot;
  if (S == 0) return ffi::Error::Success();
  L2D_TRY(size_check(S, {{"vr", vr.element_count(), nslot}, {"vi", vi.element_count(), nslot},
                         {"Fres", Fres.element_count(), 2 * nfill}, {"pivres", pivres.element_count(), m},
                         {"Bres", Bres.element_count(), 6 * n2}, {"Pres", Pres.element_count(), 0},
                         {"Wres", Wres.element_count(), 2 * n2}, {"sbr", sbr.element_count(), 3},
                         {"sbi", sbi.element_count(), 3}, {"ubr", ubr.element_count(), nseg2},
                         {"ubi", ubi.element_count(), nseg2}}));
  int64_t sm3 = solve_smem(nfill, m, n2), sm4 = 16 * (nslot + 2 * n2 + nseg2 + npart);
  L2D_TRY(launch_check(cudaFuncSetAttribute(bsolve_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm3)));
  L2D_TRY(launch_check(cudaFuncSetAttribute(grad_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm4)));
  const int* t = tab.typed_data();
  const double* f = ftab.typed_data();
  bsolve_kernel<<<S, NT, sm3, st>>>(t, f, Fres.typed_data(), pivres.typed_data(), Bres.typed_data(),
                                    Pres.typed_data(), sbr.typed_data(), sbi.typed_data(), ubr.typed_data(),
                                    ubi.typed_data(), cbr->typed_data(), cbi->typed_data());
  grad_kernel<<<S, NT, sm4, st>>>(t, f, vr.typed_data(), vi.typed_data(), Wres.typed_data(), cbr->typed_data(),
                                  cbi->typed_data(), sbr.typed_data(), sbi.typed_data(), ubr.typed_data(),
                                  ubi.typed_data(), vbr->typed_data(), vbi->typed_data());
  return launch_check(cudaGetLastError());
}

extern "C" int l2d_layout() { return L2D_LAYOUT; }
#ifdef L2D_PROF
extern "C" int l2d_prof_read(long long* out) { return (int)cudaMemcpyFromSymbol(out, g_prof, sizeof(g_prof)); }
#endif

XLA_FFI_DEFINE_HANDLER_SYMBOL(l2d_sig_fwd, Fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>()
                                  .Attr<int64_t>("nfill")
                                  .Attr<int64_t>("nslot")
                                  .Attr<int64_t>("m")
                                  .Attr<int64_t>("n2")
                                  .Attr<int64_t>("npart")
                                  .Attr<int64_t>("nseg2"),
                              {ffi::Traits::kCmdBufferCompatible});   // only stream launches: capturable

XLA_FFI_DEFINE_HANDLER_SYMBOL(l2d_sig_bwd, Bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Attr<int64_t>("nfill")
                                  .Attr<int64_t>("nslot")
                                  .Attr<int64_t>("m")
                                  .Attr<int64_t>("n2")
                                  .Attr<int64_t>("npart")
                                  .Attr<int64_t>("nseg2"),
                              {ffi::Traits::kCmdBufferCompatible});   // only stream launches: capturable
