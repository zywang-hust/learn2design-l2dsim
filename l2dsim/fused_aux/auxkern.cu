// Aux kernels: everything per point between the parameters and the fused signal op, and its backward.
//
// forward  = carrier_fwd : cslots -> rhs + matrix (static plan pattern, A^T) -> in-place multilevel elimination +
//                          pivoted dense LU -> z = A^{-1} r -> full carrier field c          (one CTA per point)
//          + slots_fwd   : signal slot values v (surfaces, spaces, suspensions, optomechanics, signal injection) and
//                          the readout vector cs at one frequency                              (one CTA per point x f)
// backward = slots_bwd   : slot bars over a chunk of frequencies -> partial parameter bars (G) and carrier-field
//                          bars (H)                                                            (one CTA per point x chunk)
//          + carrier_bwd : c bar = external + H -> full-field forms, adjoint solve, matrix / rhs forms -> cslot bars
//                          -> carrier G; every parameter bar = deterministic gather over its G list
// Bars use the real-pair convention (bar of a complex q = dL/dRe q + i dL/dIm q), as l2dsim.core.eval_forms.
// Formulas mirror l2dsim.core / Model.signal_slots term by term (same operation order where it matters).
// Only reflectivity / tuning / power / mass / length bars are produced (tables.py asserts nothing else is optimised).
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"
#include "aux_gen.h"

namespace ffi = xla::ffi;

struct cplx { double r, i; };
__device__ __forceinline__ cplx mk(double r, double i) { return {r, i}; }
__device__ __forceinline__ cplx add(cplx a, cplx b) { return {a.r + b.r, a.i + b.i}; }
__device__ __forceinline__ cplx sub(cplx a, cplx b) { return {a.r - b.r, a.i - b.i}; }
__device__ __forceinline__ cplx mul(cplx a, cplx b) { return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r}; }
__device__ __forceinline__ cplx cj(cplx a) { return {a.r, -a.i}; }
__device__ __forceinline__ cplx neg(cplx a) { return {-a.r, -a.i}; }
__device__ __forceinline__ cplx ix(cplx a) { return {-a.i, a.r}; }                    // i a
__device__ __forceinline__ cplx sc(cplx a, double s) { return {a.r * s, a.i * s}; }   // real s times a
__device__ __forceinline__ double dot(cplx a, cplx b) { return a.r * b.r + a.i * b.i; }  // Re(conj(a) b)
__device__ __forceinline__ cplx inv(cplx a) {
  double d = a.r * a.r + a.i * a.i;
  return {a.r / d, -a.i / d};
}
__device__ __forceinline__ double cabs1(cplx a) { return fabs(a.r) + fabs(a.i); }
__device__ __forceinline__ cplx cis(double th) {
  double s, c;
  sincos(th, &s, &c);
  return {c, s};
}
__device__ __forceinline__ cplx shfl(cplx a, int src) {
  return {__shfl_sync(0xffffffff, a.r, src), __shfl_sync(0xffffffff, a.i, src)};
}

#define C_LIGHT 299792458.0
#define LAMBDA 1064e-9
#define X_SCALE 1e-09
#define F0 (C_LIGHT / LAMBDA)
#define DEG (M_PI / 180)
#define NTC 128   // carrier kernels
#define NTS 256   // slot kernels

struct Tab {
  const int* t;
  const double* f;
  __device__ int h(int k) const { return t[k]; }
  __device__ const int* a(int k) const { return t + t[k]; }
  __device__ const double* fa(int k) const { return f + (int64_t)f[k]; }
};

// ------------------------------------------------------------------------------------------------ physics
// surface_coeffs (official matrix convention, n = 1): r_left, t, r_right at offset frequency f
struct Surf {
  double sR, sT, ph, cl, cr;
  cplx el, er, et;   // phase factors of rl, rr, t
};
__device__ __forceinline__ Surf surf_eval(double loss, double refl, double tun, double alpha, double f) {
  Surf s;
  double R = (1 - loss) * refl, T = (1 - loss) * (1 - refl);
  s.ph = 2 * (tun * DEG) * (1 + f / F0);
  double ar = alpha * DEG;
  s.cl = cos(ar);
  s.cr = cos(asin(sin(ar)));
  s.sR = sqrt(R);
  s.sT = sqrt(T);
  s.el = cis(s.ph * s.cl);
  s.er = cis(-s.ph * s.cr);
  s.et = cis(M_PI / 2 + 0.5 * (s.ph * s.cl - s.ph * s.cr));
  return s;
}
// bars of (reflectivity, tuning) from bars of (rl, t, rr)
__device__ __forceinline__ void surf_bar(const Surf& s, double loss, double f, cplx brl, cplx bt, cplx brr,
                                         double& grefl, double& gtun) {
  cplx rl = sc(s.el, -s.sR), rr = sc(s.er, -s.sR), t = sc(s.et, -s.sT);
  double bsR = -(dot(brl, s.el) + dot(brr, s.er)), bsT = -dot(bt, s.et);
  double bl = dot(brl, ix(rl)), br = dot(brr, ix(rr)), btt = dot(bt, ix(t));
  double bR = bsR * (0.5 / s.sR), bT = bsT * (0.5 / s.sT);
  grefl += bR * (1 - loss) - bT * (1 - loss);
  double bph = bl * s.cl - br * s.cr + 0.5 * btt * (s.cl - s.cr);
  gtun += bph * (2 * (1 + f / F0)) * DEG;
}

// optomechanical coefficient (left / right) of core.optomech_coeffs; dsR = d ov / d sqrt(R)
__device__ __forceinline__ cplx optomech(double loss, double refl, double tun, double alpha, double f, bool left,
                                         cplx* dsR, double* sR_out) {
  double R = (1 - loss) * refl;
  double rt = tun * DEG;
  cplx tc = cis(rt * f / F0);
  double ph = 2 * rt * (1 + f / F0);
  double ar = alpha * DEG;
  double sR = sqrt(R);
  const double kap = X_SCALE * 2 * M_PI / LAMBDA;
  if (left) {
    double cl = cos(ar);
    cplx e = cis(ph * cl);
    cplx k = mul(tc, mk(0, kap * cl));
    if (dsR) *dsR = mul(k, e);
    if (sR_out) *sR_out = sR;
    return neg(mul(k, sc(e, -sR)));
  }
  double cr = cos(asin(sin(ar)));
  cplx e = cis(-ph * cr);
  cplx k = mul(mul(cj(tc), mk(-1, 0)), mk(0, kap * cr));
  if (dsR) *dsR = mul(k, e);
  if (sR_out) *sR_out = sR;
  return neg(mul(k, sc(e, -sR)));
}
// bars of (reflectivity, tuning) of an optomechanical coefficient from its bar bov
__device__ __forceinline__ void optomech_bar(double loss, double refl, double tun, double alpha, double f, bool left,
                                             cplx bov, double& grefl, double& gtun) {
  cplx dsR;
  double sR;
  cplx ov = optomech(loss, refl, tun, alpha, f, left, &dsR, &sR);
  double bph = dot(bov, ix(ov));                     // d ov / d phase = i ov
  double ar = alpha * DEG;
  double btau, bp;
  if (left) { btau = bph; bp = bph * cos(ar); }
  else { btau = -bph; bp = -bph * cos(asin(sin(ar))); }
  gtun += (btau * f / F0 + bp * (2 * (1 + f / F0))) * DEG;
  grefl += dot(bov, dsR) * (0.5 / sR) * (1 - loss);
}

// space_mod_coeff(f, L), n = 1
__device__ __forceinline__ cplx smc(double f, double L) {
  double wg = 2 * M_PI * f, w0 = 2 * M_PI * F0;
  double mg = -0.5 * w0 / wg * sin(wg * L / 2 / C_LIGHT);
  double phi = -wg * L / 2 / C_LIGHT;
  return mul(mk(0, mg), cis(phi));
}
__device__ __forceinline__ double smc_bar(double f, double L, cplx bs) {
  double wg = 2 * M_PI * f, w0 = 2 * M_PI * F0;
  double a = wg * L / 2 / C_LIGHT;
  double mg = -0.5 * w0 / wg * sin(a);
  double phi = -wg * L / 2 / C_LIGHT;
  cplx e = cis(phi);
  cplx s = mul(mk(0, mg), e);
  double bmg = dot(bs, ix(e)), bphi = dot(bs, ix(s));
  return bmg * (-0.5 * w0 / wg) * cos(a) * (wg / 2 / C_LIGHT) + bphi * (-wg / 2 / C_LIGHT);
}

__device__ __forceinline__ double pget(const double* p, int k) { return k >= 0 ? p[k] : 0.0; }
// d * dA/dP for an amplitude A ~ sqrt(P), dA/dP = s: at P = 0 s is +inf and the bar is the one-sided limit +-inf,
// except where the adjoint d vanishes (0 * inf would be nan); identical to d * s everywhere else
__device__ __forceinline__ double sqrt_bar(double d, double s) { return d == 0 ? d : d * s; }

// ------------------------------------------------------------------------------------------------ carrier
struct CSm {
  cplx *V, *F, *z, *dinv, *D, *x, *ud, *Vb, *cb, *w;
  int* piv;
};
static int64_t carrier_smem(int ncs, int nfill, int nk, int m, int n, bool bwd) {
  int64_t c = ncs + nfill + 2 * nk + m * m + 2 * m;
  if (bwd) c += ncs + n + nk;
  return 16 * c + 4 * m;
}
__device__ CSm carve(char* base, const Tab& T, bool bwd) {
  const int ncs = T.h(A_NCS), nfill = T.h(A_NFILL), nk = T.h(A_NK), m = T.h(A_M), n = T.h(A_N);
  CSm s;
  cplx* q = reinterpret_cast<cplx*>(base);
  s.V = q; q += ncs;
  s.F = q; q += nfill;
  s.z = q; q += nk;
  s.dinv = q; q += nk;
  s.D = q; q += m * m;
  s.x = q; q += m;
  s.ud = q; q += m;
  if (bwd) {
    s.Vb = q; q += ncs;
    s.cb = q; q += n;
    s.w = q; q += nk;
  }
  s.piv = reinterpret_cast<int*>(q);
  return s;
}

// monomial i of carrier form set k: (prod of slot values) * coef, optionally skipping factor d
__device__ __forceinline__ cplx cmono(const Tab& T, int k, int i, const cplx* V, int skip = -1) {
  const int* deg = T.a(A_OFF_DEG_PTR0 + 4 * k);
  const int* slot = T.a(A_OFF_SLOT0 + 4 * k);
  cplx p = mk(1, 0);
  for (int q = deg[i]; q < deg[i + 1]; ++q)
    if (q - deg[i] != skip) p = mul(p, V[slot[q]]);
  const double* cr = T.fa(AF_FOFF_CR0 + 2 * k);
  const double* ci = T.fa(AF_FOFF_CI0 + 2 * k);
  return mul(p, mk(cr[i], ci[i]));
}
static_assert(A_OFF_DEG_PTR1 - A_OFF_DEG_PTR0 == 4 && A_OFF_SLOT2 - A_OFF_SLOT1 == 4, "form set stride");
static_assert(AF_FOFF_CR1 - AF_FOFF_CR0 == 2, "coef stride");

__device__ __forceinline__ cplx seg_sum(const Tab& T, int k, int g, const cplx* V) {
  const int* sp = T.a(A_OFF_SEG_PTR0 + 4 * k);
  cplx acc = mk(0, 0);
  for (int i = sp[g]; i < sp[g + 1]; ++i) acc = add(acc, cmono(T, k, i, V));
  return acc;
}

__device__ void dense_lu_warp(CSm& s, int m) {
  const int lane = threadIdx.x & 31;
  cplx* D = s.D;
  for (int k = 0; k < m; ++k) {
    double best = -1.0;
    int bi = k;
    for (int r = k + lane; r < m; r += 32) {
      double v = cabs1(D[r * m + k]);
      if (v > best) { best = v; bi = r; }
    }
    for (int o = 16; o > 0; o >>= 1) {
      double ob = __shfl_xor_sync(0xffffffff, best, o);
      int oi = __shfl_xor_sync(0xffffffff, bi, o);
      if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    const int p = bi;
    if (lane == 0) s.piv[k] = p;
    if (p != k)
      for (int c = lane; c < m; c += 32) { cplx a = D[k * m + c]; D[k * m + c] = D[p * m + c]; D[p * m + c] = a; }
    __syncwarp();
    const cplx dk = inv(D[k * m + k]);
    for (int r = k + 1 + lane; r < m; r += 32) D[r * m + k] = mul(D[r * m + k], dk);
    __syncwarp();
    for (int c = k + 1 + lane; c < m; c += 32) {
      const cplx ukc = D[k * m + c];
      for (int r = k + 1; r < m; ++r) D[r * m + c] = sub(D[r * m + c], mul(D[r * m + k], ukc));
    }
    __syncwarp();
  }
  for (int a = lane; a < m; a += 32) s.ud[a] = inv(D[a * m + a]);
  __syncwarp();
}

// D x = r (P D = L U) or D^T x = r on s.x[0..m), warp 0, one row per lane (m <= 32)
__device__ void dense_solve(CSm& s, int m, bool trans) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
  const cplx* D = s.D;
  if (!trans) {
    if (lane == 0)
      for (int k = 0; k < m; ++k) {
        int p = s.piv[k];
        if (p != k) { cplx a = s.x[k]; s.x[k] = s.x[p]; s.x[p] = a; }
      }
    __syncwarp();
  }
  cplx x0 = lane < m ? s.x[lane] : mk(0, 0);
  if (!trans) {
    for (int k = 0; k < m; ++k) {
      cplx xk = shfl(x0, k);
      if (lane > k && lane < m) x0 = sub(x0, mul(D[lane * m + k], xk));
    }
    for (int k = m - 1; k >= 0; --k) {
      cplx xk = mul(shfl(x0, k), s.ud[k]);
      if (lane == k) x0 = xk;
      if (lane < k) x0 = sub(x0, mul(D[lane * m + k], xk));
    }
  } else {
    for (int k = 0; k < m; ++k) {
      cplx xk = mul(shfl(x0, k), s.ud[k]);
      if (lane == k) x0 = xk;
      if (lane > k && lane < m) x0 = sub(x0, mul(D[k * m + lane], xk));
    }
    for (int k = m - 1; k >= 0; --k) {
      cplx xk = shfl(x0, k);
      if (lane < k) x0 = sub(x0, mul(D[k * m + lane], xk));
    }
  }
  if (lane < m) s.x[lane] = x0;
  __syncwarp();
  if (trans) {
    if (lane == 0)
      for (int k = m - 1; k >= 0; --k) {
        int p = s.piv[k];
        if (p != k) { cplx a = s.x[k]; s.x[k] = s.x[p]; s.x[p] = a; }
      }
    __syncwarp();
  }
}

// solve on s.z in place with the factors: A_plan^T x = b (trans) or A_plan x = b, as sparse_lu._sweep
__device__ void sweep(const Tab& T, CSm& s, bool trans) {
  const int nlev = T.h(A_NLEV), m = T.h(A_M);
  const int* lev = T.a(trans ? A_OFF_LEV_FT : A_OFF_LEV_F);
  const int* node = T.a(trans ? A_OFF_FT_NODE : A_OFF_F_NODE);
  const int* ptr = T.a(trans ? A_OFF_FT_PTR : A_OFF_F_PTR);
  const int* pos = T.a(trans ? A_OFF_FT_POS : A_OFF_F_POS);
  const int* pp = T.a(trans ? A_OFF_FT_P : A_OFF_F_P);
  for (int l = 0; l < nlev; ++l) {
    for (int t = lev[l] + threadIdx.x; t < lev[l + 1]; t += NTC) {
      cplx upd = mk(0, 0);
      for (int c = ptr[t]; c < ptr[t + 1]; ++c) upd = add(upd, mul(s.F[pos[c]], mul(s.dinv[pp[c]], s.z[pp[c]])));
      s.z[node[t]] = sub(s.z[node[t]], upd);
    }
    __syncthreads();
  }
  const int* dn = T.a(A_OFF_DENSE_NODE);
  for (int a = threadIdx.x; a < m; a += NTC) s.x[a] = s.z[dn[a]];
  __syncthreads();
  dense_solve(s, m, trans);
  __syncthreads();
  for (int a = threadIdx.x; a < m; a += NTC) s.z[dn[a]] = s.x[a];
  __syncthreads();
  const int* lp = T.a(A_OFF_LEV_PIV);
  const int* pn = T.a(A_OFF_PIV_NODE);
  const int* bptr = T.a(trans ? A_OFF_BT_PTR : A_OFF_B_PTR);
  const int* bpos = T.a(trans ? A_OFF_BT_POS : A_OFF_B_POS);
  const int* bj = T.a(trans ? A_OFF_BT_I : A_OFF_B_J);
  for (int l = nlev - 1; l >= 0; --l) {
    for (int k = lp[l] + threadIdx.x; k < lp[l + 1]; k += NTC) {
      const int p = pn[k];
      cplx acc = mk(0, 0);
      for (int c = bptr[k]; c < bptr[k + 1]; ++c) acc = add(acc, mul(s.F[bpos[c]], s.z[bj[c]]));
      s.z[p] = mul(s.dinv[p], sub(s.z[p], acc));
    }
    __syncthreads();
  }
}

// cslots, forms, factorisation and z = A^{-1} r for point b (leaves V, F, dinv, dense LU, z)
__device__ void carrier_solve(const Tab& T, CSm& s, const double* p) {
  const int ncs = T.h(A_NCS), nsurf = T.h(A_NSURF), nlas = T.h(A_NLAS), nnz0 = T.h(A_NNZ0), nfill = T.h(A_NFILL);
  const int nk = T.h(A_NK), nlev = T.h(A_NLEV), m = T.h(A_M), co_s = T.h(A_CO_SURF), co_e = T.h(A_CO_E);
  const int* sp = T.a(A_OFF_SURF_PAR);
  const int* las = T.a(A_OFF_LAS);
  for (int q = threadIdx.x; q < ncs; q += NTC) {
    if (q == 0) s.V[q] = mk(1, 0);
    else if (q == 1) s.V[q] = mk(-1, 0);
  }
  for (int j = threadIdx.x; j < nsurf; j += NTC) {
    const int* a = sp + 4 * j;
    Surf u = surf_eval(p[a[0]], p[a[1]], p[a[2]], pget(p, a[3]), 0.0);
    s.V[co_s + 3 * j] = sc(u.el, -u.sR);
    s.V[co_s + 3 * j + 1] = sc(u.et, -u.sT);
    s.V[co_s + 3 * j + 2] = sc(u.er, -u.sR);
  }
  for (int l = threadIdx.x; l < nlas; l += NTC)
    s.V[co_e + l] = sc(cis(p[las[2 * l + 1]] * DEG), sqrt(2 * p[las[2 * l]] / 1));
  __syncthreads();
  const int *er = T.a(A_OFF_ENT_ROW), *ec = T.a(A_OFF_ENT_COL);
  for (int u = threadIdx.x; u < nfill + nk; u += NTC) {
    if (u < nnz0) {
      cplx a = seg_sum(T, 1, u, s.V);
      if (er[u] == ec[u]) a.r += 1.0;
      s.F[u] = a;
    } else if (u < nfill) {
      s.F[u] = mk(0, 0);
    } else {
      s.z[u - nfill] = seg_sum(T, 0, u - nfill, s.V);
    }
  }
  __syncthreads();
  const int *lp = T.a(A_OFF_LEV_PIV), *pn = T.a(A_OFF_PIV_NODE), *ppos = T.a(A_OFF_PIV_POS);
  const int *lt = T.a(A_OFF_LEV_TGT), *tpos = T.a(A_OFF_TGT_POS), *tptr = T.a(A_OFF_TGT_PTR);
  const int *cip = T.a(A_OFF_C_IP), *cpj = T.a(A_OFF_C_PJ), *cp = T.a(A_OFF_C_P);
  for (int l = 0; l < nlev; ++l) {
    for (int k = lp[l] + threadIdx.x; k < lp[l + 1]; k += NTC) s.dinv[pn[k]] = inv(s.F[ppos[k]]);
    __syncthreads();
    for (int t = lt[l] + threadIdx.x; t < lt[l + 1]; t += NTC) {
      cplx upd = mk(0, 0);
      for (int c = tptr[t]; c < tptr[t + 1]; ++c) upd = add(upd, mul(mul(s.F[cip[c]], s.F[cpj[c]]), s.dinv[cp[c]]));
      s.F[tpos[t]] = sub(s.F[tpos[t]], upd);
    }
    __syncthreads();
  }
  const int* dp = T.a(A_OFF_DENSE_POS);
  for (int q = threadIdx.x; q < m * m; q += NTC) s.D[q] = dp[q] >= 0 ? s.F[dp[q]] : mk(0, 0);
  __syncthreads();
  if (threadIdx.x < 32) dense_lu_warp(s, m);
  __syncthreads();
  sweep(T, s, true);
}

__device__ __forceinline__ cplx ext_val(const CSm& s, int e, int nk) { return e < nk ? s.z[e] : mk(1, 0); }

__global__ void __launch_bounds__(NTC) carrier_fwd(const int* tab, const double* ftab, const double* P, double* cre,
                                                   double* cim) {
  extern __shared__ __align__(16) char smem[];
  Tab T{tab, ftab};
  const int64_t b = blockIdx.x;
  const int npar = T.h(A_NPAR), n = T.h(A_N), nk = T.h(A_NK);
  CSm s = carve(smem, T, false);
  const double* p = P + b * npar;
  carrier_solve(T, s, p);
  const int *sp = T.a(A_OFF_SEG_PTR2), *ext = T.a(A_OFF_EXT2);
  for (int g = threadIdx.x; g < n; g += NTC) {
    cplx acc = mk(0, 0);
    for (int i = sp[g]; i < sp[g + 1]; ++i) acc = add(acc, mul(cmono(T, 2, i, s.V), ext_val(s, ext[i], nk)));
    cre[b * n + g] = acc.r;
    cim[b * n + g] = acc.i;
  }
}

// ------------------------------------------------------------------------------------------------ signal slots
__global__ void __launch_bounds__(NTS) slots_fwd(const int* tab, const double* ftab, const double* P, const double* cre,
                                                 const double* cim, double* vre, double* vim, double* csr, double* csi) {
  Tab T{tab, ftab};
  const int fi = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int npar = T.h(A_NPAR), n = T.h(A_N), nf = T.h(A_NF), nslot = T.h(A_NSLOT), n2 = T.h(A_N2);
  const int nsurf = T.h(A_NSURF), nsp = T.h(A_NSP), nmass = T.h(A_NMASS), nfrc = T.h(A_NFRC), nopt = T.h(A_NOPT);
  const int nsm = T.h(A_NSM), nlm = T.h(A_NLM), nsig = T.h(A_NSIG), ndet = T.h(A_NDET);
  const double f = T.fa(AF_FOFF_FREQ)[fi];
  const double* p = P + b * npar;
  const double* cr_ = cre + b * n;
  const double* ci_ = cim + b * n;
  auto cg = [&](int k) { return mk(cr_[k], ci_[k]); };
  const int64_t row = (b * nf + fi);
  double* vr = vre + row * nslot;
  double* vi = vim + row * nslot;
  auto put = [&](int s_, cplx v) { vr[s_] = v.r; vi[s_] = v.i; };
  const int* surf = T.a(A_OFF_SURF_PAR);
  const int* mpar = T.a(A_OFF_MASS_PAR);
  const int* msurf = T.a(A_OFF_MASS_SURF);
  // item ranges
  const int i_surf = 1, i_sp = i_surf + nsurf, i_chi = i_sp + nsp, i_frc = i_chi + nmass, i_opt = i_frc + nfrc;
  const int i_sm = i_opt + nopt, i_lm = i_sm + nsm, i_sig = i_lm + nlm, i_cs = i_sig + nsig, nit = i_cs + n2;
  for (int it = threadIdx.x; it < nit; it += NTS) {
    if (it < i_surf) {
      put(0, mk(1, 0));
      put(1, mk(-1, 0));
    } else if (it < i_sp) {
      const int j = it - i_surf;
      const int* a = surf + 4 * j;
      Surf u = surf_eval(p[a[0]], p[a[1]], p[a[2]], pget(p, a[3]), f);
      cplx w[3] = {sc(u.el, -u.sR), sc(u.et, -u.sT), sc(u.er, -u.sR)};
      for (int q = 0; q < 3; ++q) {
        put(T.h(A_O_SURF_UP) + 3 * j + q, w[q]);
        put(T.h(A_O_SURF_LO) + 3 * j + q, cj(w[q]));
      }
    } else if (it < i_chi) {
      const int e = it - i_sp;
      const double L = p[T.a(A_OFF_SP_PAR)[e]];
      cplx v = neg(cis(-2 * M_PI * f * L / C_LIGHT));        // space_coeff(f, L); conj(space_coeff(-f, L)) is the same
      put(T.h(A_O_SP_UP) + e, v);
      put(T.h(A_O_SP_LO) + e, v);
    } else if (it < i_frc) {
      const int j = it - i_chi;
      const double w = 2 * M_PI * f;
      put(T.h(A_O_CHI) + j, mk(-(-1 / (p[mpar[j]] * (w * w))), 0));
    } else if (it < i_opt) {
      const int q = it - i_frc;
      const int* r = T.a(A_OFF_FRC) + 3 * q;
      const double a = pget(p, surf[4 * msurf[r[0]] + 3]) * DEG;
      const double fv = r[2] ? -(cos(a) / (C_LIGHT * X_SCALE)) : cos(asin(sin(a))) / (C_LIGHT * X_SCALE);
      cplx lo = mul(mk(-fv, 0), cg(r[1]));
      put(T.h(A_O_FRC_LO) + q, lo);
      put(T.h(A_O_FRC_UP) + q, cj(lo));
    } else if (it < i_sm) {
      const int q = it - i_opt;
      const int* r = T.a(A_OFF_OPT) + 3 * q;
      const int* a = surf + 4 * msurf[r[0]];
      cplx ov = optomech(p[a[0]], p[a[1]], p[a[2]], pget(p, a[3]), f, r[2], nullptr, nullptr);
      cplx up = mul(neg(ov), cg(r[1]));
      put(T.h(A_O_OPT_UP) + q, up);
      put(T.h(A_O_OPT_LO) + q, cj(up));
    } else if (it < i_lm) {
      const int q = it - i_sm;
      const int* r = T.a(A_OFF_SMOD) + 2 * q;
      const double L = p[T.a(A_OFF_SP_PAR)[r[0]]];
      cplx c = cg(r[1]);
      put(T.h(A_O_SMOD_UP) + q, mul(neg(smc(f, L)), c));
      put(T.h(A_O_SMOD_LO) + q, cj(mul(neg(smc(-f, L)), c)));
    } else if (it < i_sig) {
      const int q = it - i_lm;
      const int* r = T.a(A_OFF_LMOD) + 2 * q;
      const double mup = r[1] ? 1 * 0.5 / f : 1 * 0.5, mlo = r[1] ? 1 * 0.5 / (-f) : 1 * 0.5;
      cplx c = cg(r[0]);
      put(T.h(A_O_LMOD_UP) + q, mul(mk(-mup, 0), c));
      put(T.h(A_O_LMOD_LO) + q, cj(mul(mk(-mlo, 0), c)));
    } else if (it < i_cs) {
      const int k = it - i_sig;
      const int* r = T.a(A_OFF_SIG) + 3 * k;
      const double amp = r[1] ? sqrt(p[r[0]]) : p[r[0]];
      put(T.h(A_O_SIG) + k, mul(mk(amp, 0), cis(p[r[2]] * DEG)));
    } else {
      const int q = it - i_cs;
      cplx v = mk(0, 0);
      const int* det = T.a(A_OFF_DET);
      const double* sel = T.fa(AF_FOFF_SEL);
      for (int d = 0; d < ndet; ++d) {
        cplx sv = mul(mk(sel[2 * d], sel[2 * d + 1]), cg(det[3 * d]));
        if (det[3 * d + 1] == q) v = add(v, sv);
        if (det[3 * d + 2] == q) v = add(v, cj(sv));
      }
      csr[row * n2 + q] = v.r;
      csi[row * n2 + q] = v.i;
    }
  }
}

// slot bars of frequencies [f0, f1) -> partial G (signal part) and H for chunk blockIdx.x
__global__ void __launch_bounds__(NTS) slots_bwd(const int* tab, const double* ftab, const double* P, const double* cre,
                                                 const double* cim, const double* vbr, const double* vbi,
                                                 const double* cbr, const double* cbi, double* Gp, double* Hp) {
  Tab T{tab, ftab};
  const int ch = blockIdx.x;
  const int64_t b = blockIdx.y;
  const int npar = T.h(A_NPAR), n = T.h(A_N), nf = T.h(A_NF), nslot = T.h(A_NSLOT), n2 = T.h(A_N2);
  const int nsurf = T.h(A_NSURF), nsp = T.h(A_NSP), nmass = T.h(A_NMASS), nfrc = T.h(A_NFRC), nopt = T.h(A_NOPT);
  const int nsm = T.h(A_NSM), nlm = T.h(A_NLM), nsig = T.h(A_NSIG), ndet = T.h(A_NDET);
  const int ng = T.h(A_NG), ngc = T.h(A_NGC), nh = T.h(A_NH), nch = T.h(A_NCH);
  const int f0 = ch * nf / nch, f1 = (ch + 1) * nf / nch;
  const double* freq = T.fa(AF_FOFF_FREQ);
  const double* p = P + b * npar;
  auto cg = [&](int k) { return mk(cre[b * n + k], cim[b * n + k]); };
  auto vb = [&](int fi, int s_) {
    int64_t o = (b * nf + fi) * nslot + s_;
    return mk(vbr[o], vbi[o]);
  };
  double* G = Gp + (b * nch + ch) * (ng - ngc) - ngc;     // indexed by global G id
  double* H = Hp + (b * nch + ch) * 2 * nh;
  auto putH = [&](int h, cplx v) { H[2 * h] = v.r; H[2 * h + 1] = v.i; };
  const int* surf = T.a(A_OFF_SURF_PAR);
  const int* mpar = T.a(A_OFF_MASS_PAR);
  const int* msurf = T.a(A_OFF_MASS_SURF);
  const int i_sp = nsurf, i_chi = i_sp + nsp, i_frc = i_chi + nmass, i_opt = i_frc + nfrc;
  const int i_sm = i_opt + nopt, i_lm = i_sm + nsm, i_sig = i_lm + nlm, i_det = i_sig + nsig, nit = i_det + ndet;
  for (int it = threadIdx.x; it < nit; it += NTS) {
    if (it < i_sp) {
      const int j = it;
      const int* a = surf + 4 * j;
      const double loss = p[a[0]], refl = p[a[1]], tun = p[a[2]], al = pget(p, a[3]);
      const int ou = T.h(A_O_SURF_UP) + 3 * j, ol = T.h(A_O_SURF_LO) + 3 * j;
      double gr = 0, gt = 0;
      for (int fi = f0; fi < f1; ++fi) {
        const double f = freq[fi];
        Surf u = surf_eval(loss, refl, tun, al, f);
        surf_bar(u, loss, f, add(vb(fi, ou), cj(vb(fi, ol))), add(vb(fi, ou + 1), cj(vb(fi, ol + 1))),
                 add(vb(fi, ou + 2), cj(vb(fi, ol + 2))), gr, gt);
      }
      G[T.h(A_G_SS) + 2 * j] = gr;
      G[T.h(A_G_SS) + 2 * j + 1] = gt;
    } else if (it < i_chi) {
      const int e = it - i_sp;
      const double L = p[T.a(A_OFF_SP_PAR)[e]];
      double gL = 0;
      for (int fi = f0; fi < f1; ++fi) {
        const double f = freq[fi];
        cplx v = neg(cis(-2 * M_PI * f * L / C_LIGHT));
        cplx u = add(vb(fi, T.h(A_O_SP_UP) + e), vb(fi, T.h(A_O_SP_LO) + e));
        gL += dot(u, ix(v)) * (-2 * M_PI * f / C_LIGHT);
      }
      G[T.h(A_G_SP) + e] = gL;
    } else if (it < i_frc) {
      const int j = it - i_chi;
      const double m = p[mpar[j]];
      double gm = 0;
      for (int fi = f0; fi < f1; ++fi) {
        const double w = 2 * M_PI * freq[fi], w2 = w * w, q = m * w2;
        gm += -vb(fi, T.h(A_O_CHI) + j).r / (q * q) * w2;
      }
      G[T.h(A_G_CHI) + j] = gm;
    } else if (it < i_opt) {
      const int q = it - i_frc;
      const int* r = T.a(A_OFF_FRC) + 3 * q;
      const double a = pget(p, surf[4 * msurf[r[0]] + 3]) * DEG;
      const double fv = r[2] ? -(cos(a) / (C_LIGHT * X_SCALE)) : cos(asin(sin(a))) / (C_LIGHT * X_SCALE);
      cplx u = mk(0, 0);
      for (int fi = f0; fi < f1; ++fi)
        u = add(u, add(vb(fi, T.h(A_O_FRC_LO) + q), cj(vb(fi, T.h(A_O_FRC_UP) + q))));
      putH(T.h(A_H_FRC) + q, sc(u, -fv));
    } else if (it < i_sm) {
      const int q = it - i_opt;
      const int* r = T.a(A_OFF_OPT) + 3 * q;
      const int* a = surf + 4 * msurf[r[0]];
      const double loss = p[a[0]], refl = p[a[1]], tun = p[a[2]], al = pget(p, a[3]);
      const cplx c = cg(r[1]);
      cplx hc = mk(0, 0);
      double gr = 0, gt = 0;
      for (int fi = f0; fi < f1; ++fi) {
        const double f = freq[fi];
        cplx u = add(vb(fi, T.h(A_O_OPT_UP) + q), cj(vb(fi, T.h(A_O_OPT_LO) + q)));
        cplx ov = optomech(loss, refl, tun, al, f, r[2], nullptr, nullptr);
        hc = add(hc, mul(cj(neg(ov)), u));
        optomech_bar(loss, refl, tun, al, f, r[2], mul(cj(neg(c)), u), gr, gt);
      }
      putH(T.h(A_H_OPT) + q, hc);
      G[T.h(A_G_OPT) + 2 * q] = gr;
      G[T.h(A_G_OPT) + 2 * q + 1] = gt;
    } else if (it < i_lm) {
      const int q = it - i_sm;
      const int* r = T.a(A_OFF_SMOD) + 2 * q;
      const double L = p[T.a(A_OFF_SP_PAR)[r[0]]];
      const cplx c = cg(r[1]);
      cplx hc = mk(0, 0);
      double gL = 0;
      for (int fi = f0; fi < f1; ++fi) {
        const double f = freq[fi];
        cplx bu = vb(fi, T.h(A_O_SMOD_UP) + q), bl = cj(vb(fi, T.h(A_O_SMOD_LO) + q));
        hc = add(hc, add(mul(cj(neg(smc(f, L))), bu), mul(cj(neg(smc(-f, L))), bl)));
        gL += smc_bar(f, L, mul(cj(neg(c)), bu)) + smc_bar(-f, L, mul(cj(neg(c)), bl));
      }
      putH(T.h(A_H_SM) + q, hc);
      G[T.h(A_G_SM) + q] = gL;
    } else if (it < i_sig) {
      const int q = it - i_lm;
      const int* r = T.a(A_OFF_LMOD) + 2 * q;
      cplx hc = mk(0, 0);
      for (int fi = f0; fi < f1; ++fi) {
        const double f = freq[fi];
        const double mup = r[1] ? 1 * 0.5 / f : 1 * 0.5, mlo = r[1] ? 1 * 0.5 / (-f) : 1 * 0.5;
        hc = add(hc, add(sc(vb(fi, T.h(A_O_LMOD_UP) + q), -mup), sc(cj(vb(fi, T.h(A_O_LMOD_LO) + q)), -mlo)));
      }
      putH(T.h(A_H_LM) + q, hc);
    } else if (it < i_det) {
      const int k = it - i_sig;
      const int* r = T.a(A_OFF_SIG) + 3 * k;
      double g = 0;
      if (r[1]) {
        cplx u = mk(0, 0);
        for (int fi = f0; fi < f1; ++fi) u = add(u, vb(fi, T.h(A_O_SIG) + k));
        g = sqrt_bar(dot(u, cis(p[r[2]] * DEG)), 0.5 / sqrt(p[r[0]]));
      }
      G[T.h(A_G_SIG) + k] = g;
    } else {
      const int d = it - i_det;
      const int* det = T.a(A_OFF_DET) + 3 * d;
      const double* sel = T.fa(AF_FOFF_SEL) + 2 * d;
      cplx su = mk(0, 0), sl = mk(0, 0);
      for (int fi = f0; fi < f1; ++fi) {
        int64_t o = (b * nf + fi) * n2;
        su = add(su, mk(cbr[o + det[1]], cbi[o + det[1]]));
        sl = add(sl, mk(cbr[o + det[2]], cbi[o + det[2]]));
      }
      putH(T.h(A_H_DET) + d, mul(cj(mk(sel[0], sel[1])), add(su, cj(sl))));
    }
  }
}

// ------------------------------------------------------------------------------------------------ carrier backward
__global__ void __launch_bounds__(NTC) carrier_bwd(const int* tab, const double* ftab, const double* P,
                                                   const double* cbre, const double* cbim, const double* Gp,
                                                   const double* Hp, double* pbar) {
  extern __shared__ __align__(16) char smem[];
  Tab T{tab, ftab};
  const int64_t b = blockIdx.x;
  const int npar = T.h(A_NPAR), n = T.h(A_N), nk = T.h(A_NK), ncs = T.h(A_NCS), nnz0 = T.h(A_NNZ0);
  const int ng = T.h(A_NG), ngc = T.h(A_NGC), nh = T.h(A_NH), nch = T.h(A_NCH);
  CSm s = carve(smem, T, true);
  const double* p = P + b * npar;
  carrier_solve(T, s, p);
  // c bar = external + slot partials
  const int *chp = T.a(A_OFF_CH_PTR), *chl = T.a(A_OFF_CH);
  for (int g = threadIdx.x; g < n; g += NTC) {
    cplx acc = mk(cbre[b * n + g], cbim[b * n + g]);
    for (int q = chp[g]; q < chp[g + 1]; ++q) {
      const int h = chl[q];
      for (int c = 0; c < nch; ++c) {
        const double* H = Hp + (b * nch + c) * 2 * nh;
        acc = add(acc, mk(H[2 * h], H[2 * h + 1]));
      }
    }
    s.cb[g] = acc;
  }
  __syncthreads();
  // full-field forms: z bar, then w = A_plan^{-1} conj(z bar)  (A_plan = A^T, z = A_plan^{-T} r)
  const int *eop = T.a(A_OFF_EO_PTR), *eom = T.a(A_OFF_EO_MONO), *ms2 = T.a(A_OFF_MSEG2);
  for (int e = threadIdx.x; e < nk; e += NTC) {
    cplx acc = mk(0, 0);
    for (int q = eop[e]; q < eop[e + 1]; ++q) {
      const int i = eom[q];
      acc = add(acc, mul(cj(cmono(T, 2, i, s.V)), s.cb[ms2[i]]));
    }
    s.w[e] = cj(acc);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < nk; e += NTC) { cplx t = s.z[e]; s.z[e] = s.w[e]; s.w[e] = t; }   // z <- conj(zbar), w <- z
  __syncthreads();
  sweep(T, s, false);
  // now s.z = w (adjoint), s.w = z (solution). rhs bar = conj(w); matrix entry bar = -conj(z_row w_col) (into F)
  const int *er = T.a(A_OFF_ENT_ROW), *ec = T.a(A_OFF_ENT_COL);
  for (int k = threadIdx.x; k < nnz0; k += NTC) s.F[k] = neg(cj(mul(s.w[er[k]], s.z[ec[k]])));
  __syncthreads();
  // cslot bars: gather over the occurrences of each slot in the three form sets
  const int *op = T.a(A_OFF_OCC_PTR), *oc = T.a(A_OFF_OCC), *ext = T.a(A_OFF_EXT2);
  const int *ms0 = T.a(A_OFF_MSEG0), *ms1 = T.a(A_OFF_MSEG1);
  for (int sl = threadIdx.x; sl < ncs; sl += NTC) {
    cplx acc = mk(0, 0);
    for (int q = op[sl]; q < op[sl + 1]; ++q) {
      const int o = oc[q], k = o >> 28, i = (o >> 3) & ((1 << 25) - 1), d = o & 7;
      cplx a = cmono(T, k, i, s.V, d), ob;
      if (k == 0) ob = cj(s.z[ms0[i]]);
      else if (k == 1) ob = s.F[ms1[i]];
      else { a = mul(a, ext[i] < nk ? s.w[ext[i]] : mk(1, 0)); ob = s.cb[ms2[i]]; }
      acc = add(acc, mul(cj(a), ob));
    }
    s.Vb[sl] = acc;
  }
  __syncthreads();
  // carrier G: surfaces at f = 0 and laser fields; reuse s.F as the G buffer
  double* Gc = reinterpret_cast<double*>(s.F);
  const int nsurf = T.h(A_NSURF), nlas = T.h(A_NLAS), co_s = T.h(A_CO_SURF), co_e = T.h(A_CO_E);
  const int* sp = T.a(A_OFF_SURF_PAR);
  const int* las = T.a(A_OFF_LAS);
  for (int j = threadIdx.x; j < nsurf; j += NTC) {
    const int* a = sp + 4 * j;
    Surf u = surf_eval(p[a[0]], p[a[1]], p[a[2]], pget(p, a[3]), 0.0);
    double gr = 0, gt = 0;
    surf_bar(u, p[a[0]], 0.0, s.Vb[co_s + 3 * j], s.Vb[co_s + 3 * j + 1], s.Vb[co_s + 3 * j + 2], gr, gt);
    Gc[T.h(A_G_CS) + 2 * j] = gr;
    Gc[T.h(A_G_CS) + 2 * j + 1] = gt;
  }
  for (int l = threadIdx.x; l < nlas; l += NTC) {
    const double amp = sqrt(2 * p[las[2 * l]] / 1);
    Gc[T.h(A_G_CE) + l] = sqrt_bar(dot(s.Vb[co_e + l], cis(p[las[2 * l + 1]] * DEG)), 0.5 / amp) / 1 * 2;
  }
  __syncthreads();
  const int *pgp = T.a(A_OFF_PG_PTR), *pg = T.a(A_OFF_PG);
  for (int q = threadIdx.x; q < npar; q += NTC) {
    double acc = 0;
    for (int k = pgp[q]; k < pgp[q + 1]; ++k) {
      const int g = pg[k];
      if (g < ngc) acc += Gc[g];
      else
        for (int c = 0; c < nch; ++c) acc += Gp[(b * nch + c) * (ng - ngc) + g - ngc];
    }
    pbar[b * npar + q] = acc;
  }
}

// ------------------------------------------------------------------------------------------------ FFI
static ffi::Error launch_check(cudaError_t e) {
  if (e != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(e));
  return ffi::Error::Success();
}

// every input holds B points of `per` elements (per = 0: some multiple of B); ops.py broadcasts unbatched operands
struct Opnd { const char* name; size_t count; int64_t per; };
static ffi::Error size_check(int64_t B, std::initializer_list<Opnd> ops) {
  for (const Opnd& o : ops)
    if (o.per ? (int64_t)o.count != B * o.per : o.count % B)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                        std::string("l2d_aux: operand ") + o.name + " does not split into " + std::to_string(B));
  return ffi::Error::Success();
}
#define L2D_TRY(x) do { ffi::Error e_ = (x); if (e_.failure()) return e_; } while (0)

static ffi::Error Fwd(cudaStream_t st, ffi::Buffer<ffi::S32> tab, ffi::Buffer<ffi::F64> ftab, ffi::Buffer<ffi::F64> p,
                      ffi::ResultBuffer<ffi::F64> cre, ffi::ResultBuffer<ffi::F64> cim,
                      ffi::ResultBuffer<ffi::F64> vre, ffi::ResultBuffer<ffi::F64> vim,
                      ffi::ResultBuffer<ffi::F64> csr, ffi::ResultBuffer<ffi::F64> csi, int64_t npar, int64_t ncs,
                      int64_t nfill, int64_t nk, int64_t m, int64_t n, int64_t nf) {
  const int64_t B = p.element_count() / npar;
  if (B == 0) return ffi::Error::Success();
  L2D_TRY(size_check(B, {{"p", p.element_count(), npar}}));
  const int64_t sm = carrier_smem(ncs, nfill, nk, m, n, false);
  L2D_TRY(launch_check(cudaFuncSetAttribute(carrier_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)));
  carrier_fwd<<<B, NTC, sm, st>>>(tab.typed_data(), ftab.typed_data(), p.typed_data(), cre->typed_data(),
                                  cim->typed_data());
  slots_fwd<<<dim3(nf, B), NTS, 0, st>>>(tab.typed_data(), ftab.typed_data(), p.typed_data(), cre->typed_data(),
                                         cim->typed_data(), vre->typed_data(), vim->typed_data(), csr->typed_data(),
                                         csi->typed_data());
  return launch_check(cudaGetLastError());
}

static ffi::Error Bwd(cudaStream_t st, ffi::Buffer<ffi::S32> tab, ffi::Buffer<ffi::F64> ftab, ffi::Buffer<ffi::F64> p,
                      ffi::Buffer<ffi::F64> cre, ffi::Buffer<ffi::F64> cim, ffi::Buffer<ffi::F64> cbr,
                      ffi::Buffer<ffi::F64> cbi, ffi::Buffer<ffi::F64> vbr, ffi::Buffer<ffi::F64> vbi,
                      ffi::Buffer<ffi::F64> csbr, ffi::Buffer<ffi::F64> csbi, ffi::ResultBuffer<ffi::F64> pbar,
                      ffi::ResultBuffer<ffi::F64> Gp, ffi::ResultBuffer<ffi::F64> Hp, int64_t npar, int64_t ncs,
                      int64_t nfill, int64_t nk, int64_t m, int64_t n, int64_t nf) {
  const int64_t B = p.element_count() / npar;
  if (B == 0) return ffi::Error::Success();
  L2D_TRY(size_check(B, {{"p", p.element_count(), npar}, {"cre", cre.element_count(), n}, {"cim", cim.element_count(), n},
                         {"cbr", cbr.element_count(), n}, {"cbi", cbi.element_count(), n}}));
  L2D_TRY(size_check(B * nf, {{"vbr", vbr.element_count(), 0}, {"vbi", vbi.element_count(), 0},
                              {"csbr", csbr.element_count(), 0}, {"csbi", csbi.element_count(), 0}}));
  const int64_t sm = carrier_smem(ncs, nfill, nk, m, n, true);
  L2D_TRY(launch_check(cudaFuncSetAttribute(carrier_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm)));
  slots_bwd<<<dim3(AUX_NCH, B), NTS, 0, st>>>(tab.typed_data(), ftab.typed_data(), p.typed_data(), cre.typed_data(),
                                              cim.typed_data(), vbr.typed_data(), vbi.typed_data(), csbr.typed_data(),
                                              csbi.typed_data(), Gp->typed_data(), Hp->typed_data());
  carrier_bwd<<<B, NTC, sm, st>>>(tab.typed_data(), ftab.typed_data(), p.typed_data(), cbr.typed_data(),
                                  cbi.typed_data(), Gp->typed_data(), Hp->typed_data(), pbar->typed_data());
  return launch_check(cudaGetLastError());
}

#define ATTRS                       \
  .Attr<int64_t>("npar")            \
      .Attr<int64_t>("ncs")         \
      .Attr<int64_t>("nfill")       \
      .Attr<int64_t>("nk")          \
      .Attr<int64_t>("m")           \
      .Attr<int64_t>("n")           \
      .Attr<int64_t>("nf")

XLA_FFI_DEFINE_HANDLER_SYMBOL(l2d_aux_fwd, Fwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>() ATTRS,
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(l2d_aux_bwd, Bwd,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::S32>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>() ATTRS,
                              {ffi::Traits::kCmdBufferCompatible});

extern "C" int l2d_aux_layout() { return AUX_LAYOUT; }
