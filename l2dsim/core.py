"""Netlist -> reduced linear systems (build time, numpy) and their JAX evaluation.

Physics model (plane-wave frequency-domain interferometer, Finesse conventions):

Every optical port p of a mirror / beamsplitter / directional beamsplitter has an
incoming field a_p and an outgoing field b_p.  Sources (laser, squeezer) sit at
the far end of a space ("endpoint" with an emitted field and an absorbed field).
The full system is written row-per-unknown as  z_i + sum_j A_ij z_j = s_i.

At build time we eliminate, symbolically, every unknown whose row only refers to
other unknowns (inputs, endpoints, injected-signal unknowns, suspension force /
displacement).  What remains is a system on outgoing fields only (and for the
signal system, upper and conjugated-lower sidebands of them).  Matrix entries of
the reduced system are sums of products ("monomials") of primitive coefficient
values ("slots"), evaluated at run time with static gather / segment-sum index
patterns on separate real and imaginary float64 arrays (no complex scatter).

The three benchmark setups (strain signal, laser amplitude noise, laser frequency
noise) share one signal matrix; they differ only in the right-hand side.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

C_LIGHT = 299_792_458.0
LAMBDA = 1064e-9
F0 = C_LIGHT / LAMBDA
H_PLANCK = 6.626_070_15e-34
X_SCALE = 1e-09
HARD, SOFT, DET = 3.5e6, 2e3, 1e-2

SIZE = {"mirror": 4, "bs": 8, "dbs": 8}
PORTS = {
    "mirror": {"left": 0, "right": 2},
    "bs": {"left": 0, "top": 2, "right": 4, "bottom": 6},
    "dbs": {"left": 0, "top": 2, "right": 4, "bottom": 6},
}
MODES = ("q", "ampl", "freq")


# ---------------------------------------------------------------------------
# symbolic polynomials over slot ids: dict {sorted slot tuple: complex coef}
# ---------------------------------------------------------------------------

def _pmul(a, b):
    out = {}
    for sa, ca in a.items():
        for sb, cb in b.items():
            k = tuple(sorted(sa + sb))
            out[k] = out.get(k, 0) + ca * cb
    return out


def _padd(dst, src, scale=1.0):
    for k, c in src.items():
        v = dst.get(k, 0) + scale * c
        if v == 0:
            dst.pop(k, None)
        else:
            dst[k] = v


class LinSys:
    """Sparse symbolic system  z_i + sum_j A_ij z_j = sum_s S_is  (sigma-tagged sources)."""

    def __init__(self, n):
        self.n = n
        self.A = [dict() for _ in range(n)]
        self.refs = [set() for _ in range(n)]
        self.S = [dict() for _ in range(n)]
        self.elim = []          # order of elimination
        self.rec = {}           # j -> (row_j, src_j) at elimination time

    def add(self, r, c, slots, coef=1.0):
        assert r != c
        row = self.A[r].setdefault(c, {})
        _padd(row, {tuple(sorted(slots)): coef})
        self.refs[c].add(r)

    def src(self, r, sigma, slots, coef=1.0):
        _padd(self.S[r].setdefault(sigma, {}), {tuple(sorted(slots)): coef})

    def eliminate(self, j):
        row, srcj = self.A[j], self.S[j]
        assert j not in row, f"self reference in eliminated row {j}"
        for r in list(self.refs[j]):
            a = self.A[r].pop(j)
            for k, p in row.items():
                _padd(self.A[r].setdefault(k, {}), _pmul(a, p), -1.0)
                self.refs[k].add(r)
            for sg, p in srcj.items():
                _padd(self.S[r].setdefault(sg, {}), _pmul(a, p), -1.0)
        for k in row:
            self.refs[k].discard(j)
        self.refs[j] = set()
        self.rec[j] = (row, srcj)
        self.elim.append(j)
        self.A[j], self.S[j] = {}, {}

    def kept(self):
        e = set(self.elim)
        return [i for i in range(self.n) if i not in e]

    def expand(self, kept_pos):
        """Each eliminated z_j as {('k', kept_pos)|('s', sigma): poly} (fully resolved)."""
        expr = {}
        for j in reversed(self.elim):
            row, srcj = self.rec[j]
            e = {}
            for sg, p in srcj.items():
                _padd(e.setdefault(("s", sg), {}), p)
            for k, p in row.items():
                if k in kept_pos:
                    _padd(e.setdefault(("k", kept_pos[k]), {}), p, -1.0)
                else:
                    for key, q in expr[k].items():
                        _padd(e.setdefault(key, {}), _pmul(p, q), -1.0)
            expr[j] = {k: v for k, v in e.items() if v}
        return expr


# ---------------------------------------------------------------------------
# compiled monomial forms
# ---------------------------------------------------------------------------

@dataclass
class Forms:
    idx: np.ndarray    # (m, D) slot ids (0 = constant one)
    cre: np.ndarray    # (m,)
    cim: np.ndarray
    seg: np.ndarray    # (m,) target segment
    ext: np.ndarray | None  # (m,) index into an external vector, or None
    nseg: int


def make_forms(items, nseg, with_ext=False):
    """items: iterable of (seg, poly) or (seg, ext, poly)."""
    rows = []
    for it in items:
        if with_ext:
            seg, ext, poly = it
        else:
            (seg, poly), ext = it, -1
        for slots, c in poly.items():
            if c != 0:
                rows.append((seg, ext, slots, complex(c)))
    rows.sort(key=lambda r: r[0])
    D = max([len(r[2]) for r in rows] + [1])
    m = len(rows)
    idx = np.zeros((max(m, 1), D), np.int32)
    cre = np.zeros(max(m, 1))
    cim = np.zeros(max(m, 1))
    seg = np.zeros(max(m, 1), np.int32)
    ext = np.zeros(max(m, 1), np.int32)
    for i, (s, e, slots, c) in enumerate(rows):
        idx[i, : len(slots)] = slots
        cre[i], cim[i], seg[i], ext[i] = c.real, c.imag, s, e
    return Forms(idx, cre, cim, seg, ext if with_ext else None, nseg)


def _cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def _bucket_tables(lists, fill, widths=(2, 4, 8, 16, 32, 64)):
    """Row lists -> padded tables grouped by length (rows of similar length share a width) + inverse order.

    sum(take(src_ext, table), -1) over the groups, concatenated and re-ordered with `inv`, gives one
    sum per row: a segment reduction as gathers only (a scatter-add would serialise on atomics)."""
    groups = {}
    for k, l in enumerate(lists):
        w = next((w for w in widths if len(l) <= w), None)
        groups.setdefault(w, []).append(k)          # None: longer than every width
    tabs, order = [], []
    for w in sorted(groups, key=lambda w: (w is None, w or 0)):
        rows = groups[w]
        width = w if w is not None else max(len(lists[k]) for k in rows)
        t = np.full((len(rows), width), fill, np.int32)
        for a, k in enumerate(rows):
            t[a, :len(lists[k])] = lists[k]
        tabs.append(t)
        order += rows
    inv = np.empty(len(lists), np.int32)
    inv[np.asarray(order, np.int64)] = np.arange(len(lists), dtype=np.int32)
    return tabs, inv                    # numpy: jnp constants made while tracing would leak as tracers


def _reduce(tabs, inv, x):
    """x (..., k) -> (..., rows): row sums of the table entries (index k = zero padding)."""
    xe = jnp.concatenate([x, jnp.zeros(x.shape[:-1] + (1,), x.dtype)], -1)
    parts = [jnp.sum(jnp.take(xe, t, axis=-1), -1) for t in tabs]
    return jnp.take(jnp.concatenate(parts, -1), inv, axis=-1)


def _form_fn(F: Forms, nslot, next_, conj_poly):
    """Gather-only evaluation of a Forms with a hand-written VJP (cached on F)."""
    key = (nslot, next_, conj_poly)
    cache = F.__dict__.setdefault("_fns", {})
    if key in cache:
        return cache[key]
    m, D = F.idx.shape
    idx = F.idx
    coef_r, coef_i = F.cre, F.cim
    seg = F.seg
    seg_lists = [[] for _ in range(F.nseg)]
    for i, s in enumerate(F.seg):
        seg_lists[s].append(i)
    seg_tab = _bucket_tables(seg_lists, m)
    slot_lists = [[] for _ in range(nslot)]
    for i in range(m):
        for d in range(D):
            if F.idx[i, d] > 0:                    # slot 0 is the constant one: no gradient needed
                slot_lists[F.idx[i, d]].append(i * D + d)
    slot_tab = _bucket_tables(slot_lists, m * D)
    has_ext = F.ext is not None
    if has_ext:
        e = F.ext
        ext_lists = [[] for _ in range(next_)]
        for i, x in enumerate(F.ext):
            ext_lists[x].append(i)
        ext_tab = _bucket_tables(ext_lists, m)

    def products(vre, vim, ere, eim):
        gr, gi = vre[..., idx], vim[..., idx]       # (..., m, D)
        pr, pi = gr[..., 0], gi[..., 0]
        for d in range(1, D):
            pr, pi = _cmul(pr, pi, gr[..., d], gi[..., d])
        pr, pi = _cmul(pr, pi, coef_r, coef_i)       # P = coef * prod(g)
        if conj_poly:
            pi = -pi
        if has_ext:
            Er, Ei = ere[..., e], eim[..., e]
            qr, qi = _cmul(pr, pi, Er, Ei)
        else:
            Er = Ei = None
            qr, qi = pr, pi
        return gr, gi, pr, pi, Er, Ei, qr, qi

    def primal(vre, vim, ere, eim):
        *_, qr, qi = products(vre, vim, ere, eim)
        return _reduce(*seg_tab, qr), _reduce(*seg_tab, qi)

    f = jax.custom_vjp(primal)

    def fwd(vre, vim, ere, eim):     # plain primal (not f): keeps forward-over-reverse (HVP) working
        return primal(vre, vim, ere, eim), (vre, vim, ere, eim)

    def bwd(res, ct):
        vre, vim, ere, eim = res
        gr, gi, pr, pi, Er, Ei, _, _ = products(vre, vim, ere, eim)
        Or, Oi = ct[0][..., seg], ct[1][..., seg]   # cotangent per monomial
        # a_d = coef * prod_{d' != d} g_d'  via prefix / suffix products
        one = (jnp.ones_like(gr[..., 0]), jnp.zeros_like(gr[..., 0]))
        pre = [one]
        for d in range(D - 1):
            pre.append(_cmul(*pre[-1], gr[..., d], gi[..., d]))
        suf = [one]
        for d in range(D - 1, 0, -1):
            suf.append(_cmul(*suf[-1], gr[..., d], gi[..., d]))
        suf = suf[::-1]
        gbar_r, gbar_i = [], []
        for d in range(D):
            ar, ai = _cmul(*_cmul(*pre[d], *suf[d]), coef_r, coef_i)
            if conj_poly:      # out = E conj(a g):  gbar = conj(O) E conj(a)
                xr, xi = Or, -Oi
                if has_ext:
                    xr, xi = _cmul(xr, xi, Er, Ei)
                br, bi = _cmul(xr, xi, ar, -ai)
            else:              # out = E a g:        gbar = O conj(E a)
                if has_ext:
                    ar, ai = _cmul(ar, ai, Er, Ei)
                br, bi = _cmul(Or, Oi, ar, -ai)
            gbar_r.append(br); gbar_i.append(bi)
        flat = lambda xs: jnp.stack(xs, -1).reshape(xs[0].shape[:-1] + (m * D,))
        vbar_r = _reduce(*slot_tab, flat(gbar_r))
        vbar_i = _reduce(*slot_tab, flat(gbar_i))
        if has_ext:            # out = E Q, Q = P (P already conjugated if conj_poly):  ebar = O conj(Q)
            br, bi = _cmul(Or, Oi, pr, -pi)
            return vbar_r, vbar_i, _reduce(*ext_tab, br), _reduce(*ext_tab, bi)
        return vbar_r, vbar_i, None, None

    f.defvjp(fwd, bwd)
    cache[key] = f
    return f


def eval_forms(F: Forms, vre, vim, conj_poly=False, ext_re=None, ext_im=None):
    """vre/vim: (..., nslot).  Returns (..., nseg) real & imag (gather-only, custom VJP)."""
    if F.ext is not None:
        fn = _form_fn(F, vre.shape[-1], ext_re.shape[-1], conj_poly)
        return fn(vre, vim, ext_re, ext_im)
    fn = _form_fn(F, vre.shape[-1], 0, conj_poly)
    return fn(vre, vim, None, None)


class Slots:
    """Named contiguous blocks of slot values; slot 0 is the constant 1."""

    def __init__(self):
        self.blocks = [("one", 1)]
        self.off = {"one": 0}
        self.n = 1

    def block(self, name, size):
        self.off[name] = self.n
        self.blocks.append((name, size))
        self.n += size
        return self.off[name]

    def __call__(self, name, i=0):
        return self.off[name] + i

    def assemble(self, vals: dict, lead=()):
        """vals: name -> complex array (..., size). Returns re, im of shape lead+(n,)."""
        parts = []
        for name, size in self.blocks:
            if name == "one":
                v = jnp.ones(lead + (1,), jnp.complex128)
            else:
                v = jnp.broadcast_to(vals[name], lead + (size,))
            parts.append(v)
        v = jnp.concatenate(parts, axis=-1)
        return jnp.real(v), jnp.imag(v)


# ---------------------------------------------------------------------------
# component coefficient functions (degrees, Hz, metres; Finesse sign conventions)
# ---------------------------------------------------------------------------

def _cos_right(alpha, n1, n2):
    return jnp.cos(jnp.arcsin(n1 / n2 * jnp.sin(jnp.radians(alpha))))


def surface_coeffs(loss, refl, tuning, f, alpha, nl=1.0, nr=1.0):
    """Returns (r_left, t, r_right) entries of the official matrix convention (i.e. -S)."""
    R = (1 - loss) * refl
    T = (1 - loss) * (1 - refl)
    phl = 2 * jnp.radians(tuning) * nl * (1 + f / F0)
    phr = 2 * jnp.radians(tuning) * nr * (1 + f / F0)
    cl = jnp.cos(jnp.radians(alpha))
    rl = -jnp.sqrt(R) * jnp.exp(1j * phl * cl)
    rr = -jnp.sqrt(R) * jnp.exp(-1j * phr * _cos_right(alpha, nr, nl))
    t = -jnp.sqrt(T) * jnp.exp(1j * (jnp.pi / 2 + 0.5 * (phl * cl - phr * _cos_right(alpha, nl, nr))))
    return rl, t, rr


def space_coeff(f, L, n=1.0):
    return -jnp.exp(-1j * 2 * jnp.pi * f * L * n / C_LIGHT)


def space_mod_coeff(f, L, n=1.0):
    wg = 2 * jnp.pi * f
    w0 = 2 * jnp.pi * F0
    mg = -0.5 * w0 / wg * jnp.sin(wg * L * n / 2 / C_LIGHT)
    phi = -wg * L * n / 2 / C_LIGHT
    return 1j * mg * jnp.exp(1j * phi)


def optomech_coeffs(f, tuning, refl, loss, alpha, nl=1.0, nr=1.0):
    """corrected optomechanical phase (left, right) as in the official matrix entries."""
    R = (1 - loss) * refl
    tc = jnp.exp(1j * jnp.radians(tuning) * f / F0)
    ph = 2 * jnp.radians(tuning) * (1 + f / F0)
    rl = -jnp.sqrt(R) * jnp.exp(1j * ph * nl * jnp.cos(jnp.radians(alpha)))
    rr = -jnp.sqrt(R) * jnp.exp(-1j * ph * nr * _cos_right(alpha, nr, nl))
    oml = 1j * X_SCALE * 2 * jnp.pi / LAMBDA * jnp.cos(jnp.radians(alpha))
    omr = 1j * X_SCALE * 2 * jnp.pi / LAMBDA * _cos_right(alpha, nl, nr)
    left = -(tc * oml * rl)
    right = -(jnp.conj(tc) * -1 * omr * rr)
    return left, right


# ---------------------------------------------------------------------------
# compile a netlist
# ---------------------------------------------------------------------------

class Compiled:
    pass


def compile_net(net, opt_pairs=None):
    """Build all static structures for `net`.

    opt_pairs: public optimisation pairs (list of (comp, prop) or list of such
    lists for coupled parameters).  None means no free parameters.
    """
    C = Compiled()
    nodes = net.nodes
    pnames = list(net.params.keys())
    pidx = {k: i for i, k in enumerate(pnames)}
    C.pnames = pnames
    C.pdefault = np.array([float(net.params[k]) for k in pnames])
    for k in pnames:
        if k.endswith("_refractive_index"):
            assert net.params[k] == 1.0
    # optimisation map: param -> x index
    xsrc = np.zeros(len(pnames), np.int32)
    isopt = np.zeros(len(pnames), bool)
    nx = 0
    if opt_pairs is not None:
        for xi, pair in enumerate(opt_pairs):
            members = pair if isinstance(pair[0], (list, tuple)) else [pair]
            for comp, prop in members:
                k = f"{comp}_{prop}"
                if k not in pidx:
                    raise KeyError(f"unknown optimisation target {k}")
                xsrc[pidx[k]] = xi
                isopt[pidx[k]] = True
        nx = len(opt_pairs)
    C.xsrc, C.isopt, C.nx = xsrc, isopt, nx

    # ---------------- carrier layout (same ordering as the reference) ----------
    ep = {}
    n = 0
    for sp in net.spaces:
        if nodes[sp["src"]]["type"] in ("laser", "squeezer"):
            assert sp["src"] not in ep
            ep[sp["src"]] = (n, n + 1)  # (absorbed field, emitted field)
            n += 2
        assert nodes[sp["tgt"]]["type"] in SIZE, "space targets must be optical components"
    base = {}
    for name, d in nodes.items():
        if d["type"] in SIZE:
            base[name] = n
            n += SIZE[d["type"]]
    N = n
    C.N, C.ep, C.base = N, ep, base

    def pin(c, port):
        return base[c] + PORTS[nodes[c]["type"]][port]

    surfaces = [k for k, d in nodes.items() if d["type"] in ("mirror", "bs")]
    sidx = {k: i for i, k in enumerate(surfaces)}
    lasers = [k for k, d in nodes.items() if d["type"] == "laser"]
    squeezers = [k for k, d in nodes.items() if d["type"] == "squeezer"]
    masses = [k for k, d in nodes.items() if d["type"] == "mass"]
    dbss = [k for k, d in nodes.items() if d["type"] == "dbs"]
    signals = [k for k, d in nodes.items() if d["type"] == "signal"]
    spaces = net.spaces
    spidx = {sp["name"]: i for i, sp in enumerate(spaces)}

    # surface parameter indices
    C.surf_loss = np.array([pidx[f"{s}_loss"] for s in surfaces], np.int32)
    C.surf_refl = np.array([pidx[f"{s}_reflectivity"] for s in surfaces], np.int32)
    C.surf_tun = np.array([pidx[f"{s}_tuning"] for s in surfaces], np.int32)
    C.surf_alpha = np.array([pidx[f"{s}_alpha"] if nodes[s]["type"] == "bs" else -1 for s in surfaces], np.int32)
    C.ep_out_of_laser = [ep[l][1] for l in lasers]
    C.laser_P = np.array([pidx[f"{l}_power"] for l in lasers], np.int32)
    C.laser_ph = np.array([pidx[f"{l}_phase"] for l in lasers], np.int32)
    C.space_L = np.array([pidx[f"{sp['name']}_length"] for sp in spaces], np.int32)

    # space endpoints in carrier indices
    sp_io = []
    for sp in spaces:
        if sp["src"] in ep:
            s_in, s_out = ep[sp["src"]]
        else:
            s_in = pin(sp["src"], sp["sport"])
            s_out = s_in + 1
        t_in = pin(sp["tgt"], sp["tport"])
        sp_io.append((s_in, s_out, t_in, t_in + 1))
    C.sp_io = np.array(sp_io, np.int32)

    # surface placement: (out_offset, in_offset, which(0=rl,1=t,2=rr))
    PLACE = {
        "mirror": [(1, 0, 0), (1, 2, 1), (3, 0, 1), (3, 2, 2)],
        "bs": [(1, 2, 0), (1, 4, 1), (3, 0, 0), (3, 6, 1), (5, 0, 1), (5, 6, 2), (7, 2, 1), (7, 4, 2)],
    }
    DBS_PLACE = [(1, 2), (3, 6), (5, 0), (7, 4)]

    # ---------------- carrier system ------------------------------------------
    cs = Slots()
    cs.block("mone", 1)
    cs.block("surf", 3 * len(surfaces))
    cs.block("E", len(lasers))
    C.cslots = cs
    L = LinSys(N)
    for s in surfaces:
        b = base[s]
        for o, i, w in PLACE[nodes[s]["type"]]:
            L.add(b + o, b + i, (cs("surf", 3 * sidx[s] + w),))
    for d in dbss:
        b = base[d]
        for o, i in DBS_PLACE:
            L.add(b + o, b + i, (cs("mone"),))
    for (s_in, s_out, t_in, t_out) in sp_io:
        # carrier offset frequency is 0: the propagation factor is exactly -1
        L.add(s_in, t_out, (cs("mone"),))
        L.add(t_in, s_out, (cs("mone"),))
    for li, l in enumerate(lasers):
        L.src(ep[l][1], "rhs", (cs("E", li),))
    in_vars = []
    for s in surfaces + dbss:
        for pt, off in PORTS[nodes[s]["type"]].items():
            in_vars.append(base[s] + off)
    out_vars = sorted(set(range(N)) - set(in_vars) - {v for e in ep.values() for v in e})
    dbs_out = sorted(base[d] + o for d in dbss for o in (1, 3, 5, 7))
    for v in [e[1] for e in ep.values()] + sorted(in_vars) + dbs_out + [e[0] for e in ep.values()]:
        L.eliminate(v)
    kept = L.kept()
    out_vars = [v for v in out_vars if v not in set(dbs_out)]
    assert kept == out_vars
    kpos = {k: i for i, k in enumerate(kept)}
    nk = len(kept)
    C.c_kept = np.array(kept, np.int32)
    C.c_nk = nk
    C.c_mat = make_forms([(kpos[r] * nk + kpos[c], p) for r in kept for c, p in L.A[r].items()], nk * nk)
    C.c_rhs = make_forms([(kpos[r], p) for r in kept for sg, p in L.S[r].items()], nk)
    expr = L.expand(kpos)
    items = []
    for j, e in expr.items():
        for key, p in e.items():
            items.append((j, key[1] if key[0] == "k" else nk, p))
    for k in kept:
        items.append((k, kpos[k], {(): 1.0}))
    C.c_full = make_forms(items, N, with_ext=True)

    # ---------------- power-constraint index sets (reference ordering) --------
    C.pw_bs = np.array([base[s] + k for s in surfaces if nodes[s]["type"] == "bs" for k in range(8)], np.int32)
    C.pw_mirror = np.array([base[s] + k for s in surfaces if nodes[s]["type"] == "mirror" for k in range(4)], np.int32)
    C.pw_iso = np.array([base[d] + k for d in dbss for k in range(8)], np.int32)
    readouts = [k for k, d in nodes.items() if d["type"] == "readout"]
    C.det_idx = np.array([pin(nodes[r]["comp"], nodes[r]["port"]) + 1 for r in readouts], np.int32)
    C.homodyne = getattr(net, "homodyne", None)

    # ---------------- signal system -------------------------------------------
    nm = len(masses)
    nsig = len(signals)
    NS = 2 * N + 2 * nm + nsig
    ss = Slots()
    ss.block("mone", 1)
    ss.block("surf_up", 3 * len(surfaces))
    ss.block("surf_lo", 3 * len(surfaces))
    ss.block("sp_up", len(spaces))
    ss.block("sp_lo", len(spaces))
    ss.block("chi", nm)
    # force entries: (mass j, carrier index, left?) ; optomech: (mass j, out index, carrier idx, left?)
    frc, opt = [], []
    C.mass_par = np.array([pidx[f"{m}_mass"] for m in masses], np.int32)
    mass_surf = []
    for j, m in enumerate(masses):
        tgt = nodes[m]["target"]
        tt = nodes[tgt]["type"]
        assert tt in ("mirror", "bs")
        b = base[tgt]
        mass_surf.append(sidx[tgt])
        if tt == "mirror":
            for k in range(4):
                frc.append((j, b + k, k < 2))
            opt += [(j, b + 1, b + 0, True), (j, b + 3, b + 2, False)]
        else:
            for k in range(8):
                frc.append((j, b + k, k < 4))
            opt += [(j, b + 1, b + 2, True), (j, b + 3, b + 0, True),
                    (j, b + 5, b + 6, False), (j, b + 7, b + 4, False)]
    C.mass_surf = np.array(mass_surf, np.int32)
    C.frc = np.array([(a, b_, int(c)) for a, b_, c in frc], np.int32).reshape(-1, 3)
    C.opt = np.array([(a, b_, c, int(d)) for a, b_, c, d in opt], np.int32).reshape(-1, 4)
    ss.block("frc_up", len(frc))
    ss.block("frc_lo", len(frc))
    ss.block("opt_up", len(opt))
    ss.block("opt_lo", len(opt))
    # signals
    smod, lmod = [], []  # smod: (signal k, space e, carrier idx) ; lmod: (signal k, laser li, kind 0 amp/1 freq)
    sig_amp_par, sig_amp_sqrt, sig_ph_par, sig_mode = [], [], [], []
    links = {a: (fn, src) for a, fn, src in net.links}
    for k, s in enumerate(signals):
        d = nodes[s]
        an = f"{s}_amplitude"
        if an in links:
            sig_amp_par.append(pidx[links[an][1]])
            sig_amp_sqrt.append(True)
        else:
            sig_amp_par.append(pidx[an])
            sig_amp_sqrt.append(False)
        sig_ph_par.append(pidx[f"{s}_phase"])
        sig_mode.append(MODES.index(d["mode"]))
        if d["kind"] == "space":
            e = spidx[d["target"]]
            s_in, _, t_in, _ = sp_io[e]
            smod += [(k, e, s_in), (k, e, t_in)]
        else:
            lmod.append((k, lasers.index(d["target"]), 0 if d["kind"] == "amp" else 1))
    C.smod = np.array(smod, np.int32).reshape(-1, 3)
    C.lmod = np.array(lmod, np.int32).reshape(-1, 3)
    C.sig_amp_par = np.array(sig_amp_par, np.int32)
    C.sig_amp_sqrt = np.array(sig_amp_sqrt, bool)
    C.sig_ph_par = np.array(sig_ph_par, np.int32)
    ss.block("smod_up", len(smod))
    ss.block("smod_lo", len(smod))
    ss.block("lmod_up", len(lmod))
    ss.block("lmod_lo", len(lmod))
    ss.block("sig", nsig)
    C.sslots = ss

    U = lambda i: i
    Lo = lambda i: N + i
    Fv = lambda j: 2 * N + 2 * j
    Xv = lambda j: 2 * N + 2 * j + 1
    Sv = lambda k: 2 * N + 2 * nm + k
    L = LinSys(NS)
    for s in surfaces:
        b = base[s]
        for o, i, w in PLACE[nodes[s]["type"]]:
            L.add(U(b + o), U(b + i), (ss("surf_up", 3 * sidx[s] + w),))
            L.add(Lo(b + o), Lo(b + i), (ss("surf_lo", 3 * sidx[s] + w),))
    for d in dbss:
        b = base[d]
        for o, i in DBS_PLACE:
            L.add(U(b + o), U(b + i), (ss("mone"),))
            L.add(Lo(b + o), Lo(b + i), (ss("mone"),))
    for e, (s_in, s_out, t_in, t_out) in enumerate(sp_io):
        for X, blk in ((U, "sp_up"), (Lo, "sp_lo")):
            L.add(X(s_in), X(t_out), (ss(blk, e),))
            L.add(X(t_in), X(s_out), (ss(blk, e),))
    for j in range(nm):
        L.add(Xv(j), Fv(j), (ss("chi", j),))
    for q, (j, ci, _) in enumerate(frc):
        L.add(Fv(j), U(ci), (ss("frc_up", q),))
        L.add(Fv(j), Lo(ci), (ss("frc_lo", q),))
    for q, (j, oi, ci, _) in enumerate(opt):
        L.add(U(oi), Xv(j), (ss("opt_up", q),))
        L.add(Lo(oi), Xv(j), (ss("opt_lo", q),))
    for q, (k, e, ci) in enumerate(smod):
        L.add(U(ci), Sv(k), (ss("smod_up", q),))
        L.add(Lo(ci), Sv(k), (ss("smod_lo", q),))
    for q, (k, li, _) in enumerate(lmod):
        eo = ep[lasers[li]][1]
        L.add(U(eo), Sv(k), (ss("lmod_up", q),))
        L.add(Lo(eo), Sv(k), (ss("lmod_lo", q),))
    for k in range(nsig):
        L.src(Sv(k), MODES[sig_mode[k]], (ss("sig", k),))

    # noise sources (sigma = ('n', var)); covariance entries listed separately
    noise_entries = []  # (var_a, var_b, kind, index)  kind: 'half', 'loss', 'sqd', 'sqo', 'sqoc'
    for l in lasers:
        eo = ep[l][1]
        noise_entries += [(U(eo), U(eo), "half", 0), (Lo(eo), Lo(eo), "half", 0)]
    for qi, sq in enumerate(squeezers):
        eo = ep[sq][1]
        noise_entries += [(U(eo), U(eo), "sqd", qi), (U(eo), Lo(eo), "sqo", qi),
                          (Lo(eo), Lo(eo), "sqd", qi), (Lo(eo), U(eo), "sqoc", qi)]
    for s in surfaces:
        b = base[s]
        outs = [1, 3] if nodes[s]["type"] == "mirror" else [1, 3, 5, 7]
        for o in outs:
            noise_entries += [(U(b + o), U(b + o), "loss", sidx[s]), (Lo(b + o), Lo(b + o), "loss", sidx[s])]
    used = set()
    for sp in spaces:
        if nodes[sp["src"]]["type"] in ("mirror", "bs"):
            used.add((sp["src"], sp["sport"]))
        if nodes[sp["tgt"]]["type"] in ("mirror", "bs"):
            used.add((sp["tgt"], sp["tport"]))
    for s in surfaces:
        for pt in PORTS[nodes[s]["type"]]:
            if (s, pt) not in used:
                v = pin(s, pt)
                noise_entries += [(U(v), U(v), "half", 0), (Lo(v), Lo(v), "half", 0)]
    nvars = sorted({a for a, _, _, _ in noise_entries} | {b for _, b, _, _ in noise_entries})
    for v in nvars:
        L.src(v, ("n", v), ())
    C.sq_db = np.array([pidx[f"{s}_db"] for s in squeezers], np.int32)
    C.sq_ang = np.array([pidx[f"{s}_angle"] for s in squeezers], np.int32)

    C.NS = NS
    # elimination order: signal unknowns, emitted endpoint fields, inputs, absorbed endpoint
    # fields, suspension displacement, suspension force
    order = [Sv(k) for k in range(nsig)]
    order += [X(ep[s][1]) for X in (U, Lo) for s in ep]
    order += [X(v) for X in (U, Lo) for v in sorted(in_vars)]
    order += [X(v) for X in (U, Lo) for v in dbs_out]
    order += [X(ep[s][0]) for X in (U, Lo) for s in ep]
    order += [Xv(j) for j in range(nm)] + [Fv(j) for j in range(nm)]
    for v in order:
        L.eliminate(v)
    kept = L.kept()
    assert kept == [U(v) for v in out_vars] + [Lo(v) for v in out_vars]
    kpos = {k: i for i, k in enumerate(kept)}
    n2 = len(kept)
    C.s_n = n2
    C.s_mat = make_forms([(kpos[r] * n2 + kpos[c], p) for r in kept for c, p in L.A[r].items()], n2 * n2)
    rhs_items = []
    for r in kept:
        for sg, p in L.S[r].items():
            if sg in MODES:
                rhs_items.append((kpos[r] * 3 + MODES.index(sg), p))
    C.s_rhs = make_forms(rhs_items, n2 * 3)
    # noise transfer: u_v = sum_i conj(T[i, v]) w_i  for each noise var v
    nvpos = {v: i for i, v in enumerate(nvars)}
    titems = []
    for r in kept:
        for sg, p in L.S[r].items():
            if isinstance(sg, tuple) and sg[0] == "n":
                titems.append((nvpos[sg[1]], kpos[r], p))
    C.noise_T = make_forms(titems, len(nvars), with_ext=True)
    C.noise_entries = [(nvpos[a], nvpos[b], k, i) for a, b, k, i in noise_entries]
    C.n_noise_vars = len(nvars)
    # readouts in the reduced signal system
    C.det_up = np.array([kpos[U(d)] for d in C.det_idx], np.int32)
    C.det_lo = np.array([kpos[Lo(d)] for d in C.det_idx], np.int32)
    C.n_surf, C.n_mass, C.n_sig, C.n_space = len(surfaces), nm, nsig, len(spaces)
    C.n_frc, C.n_opt = len(frc), len(opt)
    return C
