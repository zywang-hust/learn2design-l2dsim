"""Static-pattern sparse LU in pure JAX: multilevel independent-set elimination + small dense remainder.

Usage (the pattern is fixed per topology, only the values change):
    plan = make_plan(P, levels=8)            # numpy, once per topology
    solve_t = make_solve_t(plan)
    u = solve_t(vals, c)                     # u = A^{-T} c, vals = A[..., plan.rows, plan.cols]
                                             # jit / vmap / grad all work; the VJP reuses the factors

Algorithm
  Level l picks an independent set P_l of low-degree alive nodes (no edges between them => A_PP diagonal) and forms the
  Schur complement  S = A_NN - A_NP D^-1 A_PN  on the static (filled) pattern.  Every level is a handful of *gathers*
  (no scatters: complex128 scatter is serialised on GPU) over padded contribution lists.  After `levels` levels, each
  diagonal block (setup) leaves m_b alive nodes; they are gathered into dense (m x m) matrices (padded with identity to
  a common m) and factorised with pivoted LU (cuSOLVER).  The sparse part is unpivoted; diag of UIFO systems is 1
  (A = I - M) and accuracy is checked against dense LU.
"""
from dataclasses import dataclass, field
import numpy as np
import jax, jax.numpy as jnp
import jax.scipy.linalg as jsl

jax.config.update("jax_enable_x64", True)


@dataclass
class Level:
    piv: np.ndarray        # (p,) pivot node ids
    piv_pos: np.ndarray    # (p,) positions of (p,p) in current value vector
    src: np.ndarray        # (nnz_new,) position of (i,j) in current vector, or Z (zero slot)
    c_ip: np.ndarray       # (nnz_new, C) positions of (i,p)   (Z for padding)
    c_pj: np.ndarray       # (nnz_new, C) positions of (p,j)
    c_k: np.ndarray        # (nnz_new, C) pivot index k in piv  (0 for padding; harmless since c_ip -> 0)
    # RHS sweeps over the full node vector (n,), padded lists
    f_pos: np.ndarray      # (n, Cf) positions of (i,p) for forward  b_i -= a_ip/d_p b_p
    f_k: np.ndarray        # (n, Cf) pivot index k  ; node id = piv[k]
    ft_pos: np.ndarray     # (n, Cf') positions of (p,i) for transposed forward  c_i -= a_pi/d_p c_p
    ft_k: np.ndarray
    b_pos: np.ndarray      # (p, Cb) positions of (p,j)  back:  x_p = (b_p - sum a_pj x_j)/d_p
    b_j: np.ndarray        # (p, Cb) node j (n -> zero slot)
    bt_pos: np.ndarray     # (p, Cb') positions of (j,p)  transposed back
    bt_j: np.ndarray
    nnz: int = 0           # size of current value vector (input of this level)


@dataclass
class Plan:
    n: int
    rows: np.ndarray       # level-0 pattern (row-major), incl. full diagonal
    cols: np.ndarray
    levels: list
    dense_pos: np.ndarray  # (nb, m, m) positions into final value vector; Z -> 0, Z+1 -> 1 (identity padding)
    dense_nodes: np.ndarray  # (nb, m) node ids (n -> padding)
    node_slot: np.ndarray  # (n,) flat index into (nb*m) dense solution, or nb*m (zero) for eliminated nodes
    is_dense: np.ndarray   # (n,) bool
    stats: dict = field(default_factory=dict)


def _pad(lists, fill, width=None):
    w = max([len(l) for l in lists] + [1]) if width is None else width
    out = np.full((len(lists), w), fill, dtype=np.int32)
    for i, l in enumerate(lists):
        out[i, :len(l)] = l
    return out


def make_plan(P, blocks=None, levels=8, dmax=10**9, min_alive=8, protect=None, max_dense=None):
    """P: (n,n) bool static pattern. blocks: list of (lo,hi) diagonal blocks (independent systems).
    levels: number of sparse elimination levels; remaining nodes go to dense LU per block.
    protect: optional bool (n,) nodes never eliminated sparsely (kept for the pivoted dense part).
    max_dense: if more than this many nodes of a block are left after `levels`, keep adding levels until it fits (or
    nothing more can be eliminated); the plan is unchanged whenever `levels` already leave <= max_dense."""
    P = np.asarray(P, bool).copy()
    n = P.shape[0]
    P[np.arange(n), np.arange(n)] = True
    if blocks is None:
        blocks = [(0, n)]
    block_of = np.zeros(n, int)
    for bi, (lo, hi) in enumerate(blocks):
        block_of[lo:hi] = bi
    rows0, cols0 = np.nonzero(P)
    rowset = [set(np.nonzero(P[i])[0]) - {i} for i in range(n)]
    colset = [set(np.nonzero(P[:, j])[0]) - {j} for j in range(n)]
    alive = np.ones(n, bool)
    # current entry -> position
    pos = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(rows0, cols0))}
    LV = []
    alive_count = [[int((block_of == b).sum())] for b in range(len(blocks))]
    lev = 0
    while lev < levels or (max_dense is not None
                           and np.bincount(block_of[alive], minlength=len(blocks)).max() > max_dense):
        lev += 1
        Z = len(pos)
        deg = {v: len(rowset[v] | colset[v]) for v in np.nonzero(alive)[0]}
        bcount = np.bincount(block_of[alive], minlength=len(blocks))
        chosen, blocked = [], set()
        taken = np.zeros(len(blocks), int)
        for v in sorted(deg, key=lambda u: (deg[u], u)):
            if deg[v] > dmax or v in blocked or (protect is not None and protect[v]):
                continue
            b = block_of[v]
            if bcount[b] - taken[b] <= min_alive:
                continue
            chosen.append(v); taken[b] += 1
            blocked |= rowset[v] | colset[v] | {v}
        if not chosen:
            break
        piv = np.array(sorted(chosen))
        kof = {int(p): k for k, p in enumerate(piv)}
        pivset = set(kof)
        # Schur update structure
        contrib = {}
        for p in piv:
            for i in colset[p]:
                for j in rowset[p]:
                    contrib.setdefault((i, j), []).append((pos[(i, p)], pos[(p, j)], kof[int(p)]))
        # forward / back sweep lists (based on current pattern, before update)
        f_lists = [[] for _ in range(n)]; ft_lists = [[] for _ in range(n)]
        for p in piv:
            for i in colset[p]:
                f_lists[i].append((pos[(i, p)], kof[int(p)]))
            for j in rowset[p]:
                ft_lists[j].append((pos[(p, j)], kof[int(p)]))
        b_lists = [[(pos[(int(p), j)], j) for j in sorted(rowset[p])] for p in piv]
        bt_lists = [[(pos[(i, int(p))], i) for i in sorted(colset[p])] for p in piv]
        # new pattern
        for p in piv:
            for i in colset[p]:
                rowset[i].discard(p)
            for j in rowset[p]:
                colset[j].discard(p)
            for i in colset[p]:
                for j in rowset[p]:
                    if i != j:
                        rowset[i].add(j); colset[j].add(i)
            alive[p] = False
        for p in piv:
            rowset[p] = set(); colset[p] = set()
        new_entries = sorted([(i, i) for i in np.nonzero(alive)[0]] +
                             [(i, j) for i in np.nonzero(alive)[0] for j in rowset[i]])
        new_entries = [(int(i), int(j)) for i, j in new_entries]
        src = np.array([pos.get(e, Z) for e in new_entries], np.int32)
        cl = [contrib.get(e, []) for e in new_entries]
        C = max([len(c) for c in cl] + [1])
        c_ip = _pad([[t[0] for t in c] for c in cl], Z, C)
        c_pj = _pad([[t[1] for t in c] for c in cl], Z, C)
        c_k = _pad([[t[2] for t in c] for c in cl], 0, C)
        lv = Level(piv=piv, piv_pos=np.array([pos[(int(p), int(p))] for p in piv], np.int32), src=src,
                   c_ip=c_ip, c_pj=c_pj, c_k=c_k,
                   f_pos=_pad([[t[0] for t in l] for l in f_lists], Z), f_k=_pad([[t[1] for t in l] for l in f_lists], 0),
                   ft_pos=_pad([[t[0] for t in l] for l in ft_lists], Z), ft_k=_pad([[t[1] for t in l] for l in ft_lists], 0),
                   b_pos=_pad([[t[0] for t in l] for l in b_lists], Z), b_j=_pad([[t[1] for t in l] for l in b_lists], n),
                   bt_pos=_pad([[t[0] for t in l] for l in bt_lists], Z), bt_j=_pad([[t[1] for t in l] for l in bt_lists], n),
                   nnz=Z)
        LV.append(lv)
        pos = {e: k for k, e in enumerate(new_entries)}
        for b in range(len(blocks)):
            alive_count[b].append(int((alive & (block_of == b)).sum()))
    Z = len(pos)
    nodes_b = [np.nonzero(alive & (block_of == b))[0] for b in range(len(blocks))]
    m = max(len(v) for v in nodes_b)
    dense_pos = np.full((len(blocks), m, m), Z, np.int32)
    dense_nodes = np.full((len(blocks), m), n, np.int32)
    node_slot = np.full(n, len(blocks) * m, np.int32)
    for b, nodes in enumerate(nodes_b):
        for a, i in enumerate(nodes):
            dense_nodes[b, a] = i
            node_slot[i] = b * m + a
            for c, j in enumerate(nodes):
                dense_pos[b, a, c] = pos.get((int(i), int(j)), Z)
        for a in range(len(nodes), m):
            dense_pos[b, a, a] = Z + 1
    stats = dict(n=n, nnz0=len(rows0), levels=len(LV), m=m, alive=alive_count,
                 nnz_levels=[lv.nnz for lv in LV] + [Z], C=[lv.c_ip.shape[1] for lv in LV])
    return Plan(n=n, rows=rows0.astype(np.int32), cols=cols0.astype(np.int32), levels=LV, dense_pos=dense_pos,
                dense_nodes=dense_nodes, node_slot=node_slot, is_dense=alive.copy(), stats=stats)


def _take(v, idx):
    return jnp.take(v, jnp.asarray(idx), axis=-1, mode="clip", unique_indices=False, indices_are_sorted=False)


# Value vectors are kept entry-major, (nnz, ...), so every gather moves contiguous rows of the batch.
def _take0(v, idx):
    return jnp.take(v, jnp.asarray(idx), axis=0, mode="clip", unique_indices=False, indices_are_sorted=False)


def _ext0(v, *vals):
    pad = jnp.broadcast_to(jnp.asarray(vals, v.dtype).reshape((len(vals),) + (1,) * (v.ndim - 1)),
                           (len(vals),) + v.shape[1:])
    return jnp.concatenate([v, pad], 0)


def factor(plan, vals):
    """vals (nnz0, ...) -> (level vectors, dinv per level, dense LU on (..., nb, m, m))."""
    vs, dinvs = [], []
    v = vals
    for lv in plan.levels:
        dinv = 1.0 / _take0(v, lv.piv_pos)
        ve = _ext0(v, 0.0)
        upd = jnp.sum(_take0(ve, lv.c_ip) * _take0(ve, lv.c_pj) * _take0(dinv, lv.c_k), 1)
        vs.append(v); dinvs.append(dinv)
        v = _take0(ve, lv.src) - upd
    D = _take0(_ext0(v, 0.0, 1.0), plan.dense_pos)  # (nb, m, m, ...)
    D = jnp.moveaxis(D, (0, 1, 2), (-3, -2, -1))
    return vs, dinvs, jsl.lu_factor(D)


def _sweep(plan, fac, b, trans):
    """b (n, ...). Solve A x = b (trans=False) or A^T x = b (trans=True)."""
    vs, dinvs, lu = fac
    n = plan.n
    for lv, v, dinv in zip(plan.levels, vs, dinvs):
        pos, k = (lv.ft_pos, lv.ft_k) if trans else (lv.f_pos, lv.f_k)
        bp = _take0(b, lv.piv)
        b = b - jnp.sum(_take0(_ext0(v, 0.0), pos) * _take0(dinv * bp, k), 1)
    nb, m = plan.dense_nodes.shape
    rhs = jnp.moveaxis(_take0(_ext0(b, 0.0), plan.dense_nodes), (0, 1), (-2, -1))  # (..., nb, m)
    xd = jsl.lu_solve(lu, rhs, trans=1 if trans else 0)
    xd = jnp.moveaxis(xd, (-2, -1), (0, 1)).reshape((nb * m,) + xd.shape[:-2])
    x = _take0(_ext0(xd, 0.0), plan.node_slot)
    for lv, v, dinv in reversed(list(zip(plan.levels, vs, dinvs))):
        pos, j = (lv.bt_pos, lv.bt_j) if trans else (lv.b_pos, lv.b_j)
        xp = dinv * (_take0(b, lv.piv) - jnp.sum(_take0(_ext0(v, 0.0), pos) * _take0(_ext0(x, 0.0), j), 1))
        sl = np.full(n, len(lv.piv), np.int32); sl[lv.piv] = np.arange(len(lv.piv))
        msk = jnp.asarray(sl < len(lv.piv)).reshape((n,) + (1,) * (x.ndim - 1))
        x = jnp.where(msk, _take0(_ext0(xp, 0.0), sl), x)
    return x


def make_solve_t(plan):
    """Returns solve_t(vals, c) -> A^{-T} c (vals (..., nnz0), c (..., n)).  The custom VJP reuses the factors."""
    def fac_(vals): return factor(plan, jnp.moveaxis(vals, -1, 0))
    def sw_(fac, b, trans): return jnp.moveaxis(_sweep(plan, fac, jnp.moveaxis(b, -1, 0), trans), 0, -1)

    @jax.custom_vjp
    def solve_t(vals, c):
        return sw_(fac_(vals), c, True)

    def fwd(vals, c):
        fac = fac_(vals)
        u = sw_(fac, c, True)
        return u, (fac, u)

    def bwd(res, ubar):
        fac, u = res
        w = sw_(fac, ubar, False)    # A^{-1} ubar
        vbar = -(_take(u, plan.rows) * _take(w, plan.cols))
        return vbar, w

    solve_t.defvjp(fwd, bwd)
    return solve_t
