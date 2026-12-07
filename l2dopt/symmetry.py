"""D4 symmetry of the UIFO grid: move designs between topologies.

Pure numpy / python (no differometor, no dfbench, no jax), so it can ship in the
submission package.

Conventions (the same as ``l2dsim.netlist`` / the official ``uifo`` builder)
---------------------------------------------------------------------------
* Grid positions are (row, col), row 0 = top, col 0 = left.  Cells are
  (1..n, 1..n); boundary slots are the 4n non-corner frame positions, ordered
  top row (0,1..n), then per row (r,0),(r,n+1), then bottom row (n+1,1..n).
* Topology string: ``<n*n centre chars>-<4n boundary chars>``.  Centre chars
  ``A-D`` = beamsplitter (bs), ``E-H`` = directional beamsplitter (dbs), with
  orientation left/right/top/bottom.  Boundary chars L/S/D/H.
* Geometric directions L, T, R, B (left/top/right/bottom on screen).  Mirror
  ``m{d}{x}{y}`` sits on side d of cell (x,y) with its *left* port facing the
  centre; boundary mirror ``m{x}{y}`` has its *right* port facing the grid.

What a D4 element g does
------------------------
Positions and directions are mapped by g; components are renamed accordingly
(``transform_names``).  Every component keeps its internal port convention, so
the map is a graph isomorphism of the optical network:

* mirrors / boundary mirrors: left port still faces the centre (grid) ->
  reflectivity, tuning, mass unchanged.
* bs centre: orientation k means port ``left`` points to direction CYCLE[k] and
  ports left, top, right, bottom go clockwise.  The reflecting front face is
  {left, top}.  Rotations shift k.  Reflections reverse the clockwise order; the
  port relabelling (left<->top, right<->bottom) is an exact internal symmetry of
  the bs (keeps the front face), so the image is again a bs char with the *same*
  tuning.
* dbs: the circulation left->right->bottom->top->left maps to the circulation of
  another dbs char under every g (rotations and reflections alike; the four
  dbs chars are one D4 orbit).  No parameters.
* spaces: all lengths keep their value; horizontal and vertical inter-cell
  groups map to whole groups.  Under a 90 degree turn every strain-injection
  phase (0 horizontal / 180 vertical) flips by 180 degrees together, i.e. the
  strain signal changes sign globally; |signal| and hence the loss are unchanged.
* boundary lasers, squeezers, homodyne bhbs/lo: unchanged values.

Hence for all 8 g the value map f is the identity: x_new[name'] = x_old[name].

Extra gauge symmetry (independent of g): a bs of orientation k is exactly the
bs of orientation k+2 (A<->B, C<->D) with its tuning negated (relabel
left<->right, top<->bottom swaps the two faces; r_l(phi) = r_r(-phi), the
transmission phase is symmetric at equal refractive index, and the suspension
displacement flips sign together with the face).  ``build_transfer`` uses this
when the target char is the opposite orientation.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------------------
# group elements
# ---------------------------------------------------------------------------

G_NAMES = ("id", "rot90", "rot180", "rot270", "flip_lr", "flip_ud", "transpose", "antitranspose")
# action on (u, v) = (row - c, col - c); rot90 is clockwise on screen (top -> right).
G_MATS = (
    ((1, 0), (0, 1)),
    ((0, 1), (-1, 0)),
    ((-1, 0), (0, -1)),
    ((0, -1), (1, 0)),
    ((1, 0), (0, -1)),
    ((-1, 0), (0, 1)),
    ((0, 1), (1, 0)),
    ((0, -1), (-1, 0)),
)
CYCLE = ("L", "T", "R", "B")  # clockwise
DVEC = {"L": (0, -1), "T": (-1, 0), "R": (0, 1), "B": (1, 0)}
VDIR = {v: k for k, v in DVEC.items()}
MDIR = {"l": "L", "t": "T", "r": "R", "b": "B"}
DM = {v: k for k, v in MDIR.items()}

ORIENTS = ("left", "right", "top", "bottom")       # char order within a kind
ORIENT_K = {"left": 0, "top": 1, "right": 2, "bottom": 3}
KINDS = ("bs", "dbs")
PORTS4 = ("left", "top", "right", "bottom")
DBS_NEXT = {"left": "right", "right": "bottom", "bottom": "top", "top": "left"}
BS_GAUGE = str.maketrans("BD", "AC")      # bs gauge class representative: B -> A, D -> C


def _apply(g, u, v):
    (a, b), (c, d) = G_MATS[g]
    return a * u + b * v, c * u + d * v


def g_compose(g1, g2):
    """Index of g1 o g2 (apply g2 first)."""
    m = np.array(G_MATS[g1]) @ np.array(G_MATS[g2])
    return [i for i in range(8) if (np.array(G_MATS[i]) == m).all()][0]


def g_inverse(g):
    return [i for i in range(8) if g_compose(i, g) == 0][0]


def map_dir(g, d):
    return VDIR[_apply(g, *DVEC[d])]


def map_pos(g, pos, size=3):
    """(row, col) -> (row, col); cells and boundary slots alike."""
    s = size + 1
    U, V = 2 * pos[0] - s, 2 * pos[1] - s       # doubled offsets from the grid centre
    U2, V2 = _apply(g, U, V)
    return (U2 + s) // 2, (V2 + s) // 2


# ---------------------------------------------------------------------------
# centre components
# ---------------------------------------------------------------------------

def char_info(ch):
    i = ord(ch) - ord("A")
    return KINDS[i // 4], ORIENTS[i % 4]


def info_char(kind, orient):
    return chr(ord("A") + 4 * KINDS.index(kind) + ORIENTS.index(orient))


def port_dirs(orient):
    k = ORIENT_K[orient]
    return {p: CYCLE[(i + k) % 4] for i, p in enumerate(PORTS4)}


def _bs_front(orient):
    pd = port_dirs(orient)
    return frozenset((pd["left"], pd["top"]))


def _dbs_edges(orient):
    pd = port_dirs(orient)
    return frozenset((pd[p], pd[DBS_NEXT[p]]) for p in PORTS4)


@lru_cache(maxsize=None)
def map_center_char(ch, g):
    """Image char of a centre char under g (exact, tuning unchanged)."""
    kind, orient = char_info(ch)
    if kind == "bs":
        img = frozenset(map_dir(g, d) for d in _bs_front(orient))
        out = [o for o in ORIENTS if _bs_front(o) == img]
    else:
        img = frozenset((map_dir(g, a), map_dir(g, b)) for a, b in _dbs_edges(orient))
        out = [o for o in ORIENTS if _dbs_edges(o) == img]
    assert len(out) == 1, (ch, g, out)
    return info_char(kind, out[0])


def center_port_map(ch, g):
    """Port relabelling src port -> image port for a centre char under g.

    bs: identity (rotations) or left<->top, right<->bottom (reflections); both keep the
    front face, so no tuning change.  dbs: a cyclic shift of the circulation.
    """
    img = map_center_char(ch, g)
    pd_src, pd_img = port_dirs(char_info(ch)[1]), port_dirs(char_info(img)[1])
    inv = {d: p for p, d in pd_img.items()}
    return {p: inv[map_dir(g, d)] for p, d in pd_src.items()}


def bs_opposite(ch):
    """The gauge-equivalent bs char (A<->B, C<->D); centre tuning must be negated."""
    kind, orient = char_info(ch)
    assert kind == "bs"
    k = (ORIENT_K[orient] + 2) % 4
    return info_char("bs", [o for o, kk in ORIENT_K.items() if kk == k][0])


def center_relation(src_ch, dst_ch):
    """How a centre maps onto a different centre char (both already in the target frame).

    'same'      identical char: exact, sign +1
    'flip'      bs, opposite orientation: exact with centre tuning negated
    'perp'      bs, perpendicular orientation: params exist, physics differs
    'dbs_diff'  both dbs, different circulation (no params)
    'lost'      src bs -> dst dbs: src centre params dropped
    'missing'   src dbs -> dst bs: dst centre params have no source
    """
    if src_ch == dst_ch:
        return "same"
    ks, _ = char_info(src_ch)
    kd, _ = char_info(dst_ch)
    if ks == "bs" and kd == "bs":
        return "flip" if bs_opposite(src_ch) == dst_ch else "perp"
    if ks == "dbs" and kd == "dbs":
        return "dbs_diff"
    return "lost" if ks == "bs" else "missing"


# ---------------------------------------------------------------------------
# topology strings
# ---------------------------------------------------------------------------

def boundary_positions(size=3):
    pos = [(0, c) for c in range(1, size + 1)]
    for r in range(1, size + 1):
        pos += [(r, 0), (r, size + 1)]
    pos += [(size + 1, c) for c in range(1, size + 1)]
    return pos


def cell_positions(size=3):
    return [(r, c) for r in range(1, size + 1) for c in range(1, size + 1)]


def split_topology(topo, size=3):
    inner, outer = topo.split("-")
    assert len(inner) == size * size and len(outer) == 4 * size, topo
    return (dict(zip(cell_positions(size), inner)), dict(zip(boundary_positions(size), outer)))


def join_topology(centers, bounds, size=3):
    return ("".join(centers[p] for p in cell_positions(size)) + "-"
            + "".join(bounds[p] for p in boundary_positions(size)))


def transform_topology(topo: str, g: int, size: int = 3) -> str:
    """Topology string after applying D4 element g (0..7) to the whole layout."""
    centers, bounds = split_topology(topo, size)
    nc = {map_pos(g, p, size): map_center_char(ch, g) for p, ch in centers.items()}
    nb = {map_pos(g, p, size): ch for p, ch in bounds.items()}
    return join_topology(nc, nb, size)


def bs_canonical(topo):
    """Replace B->A, D->C (bs gauge class representative)."""
    inner, outer = topo.split("-")
    return inner.translate(BS_GAUGE) + "-" + outer


# ---------------------------------------------------------------------------
# component / parameter names
# ---------------------------------------------------------------------------

_RE_CENTER = re.compile(r"^center(\d)(\d)(sus)?$")
_RE_GMIR = re.compile(r"^m([lrtb])(\d)(\d)(sus)?$")
_RE_BMIR = re.compile(r"^m(\d)(\d)(sus)?$")
_RE_BND = re.compile(r"^boundary(\d)(\d)(bhbs|lo)?$")


def map_component(name, g, size=3):
    """Component name -> its image under g (spaces handled by ``map_space``)."""
    m = _RE_CENTER.match(name)
    if m:
        x, y = map_pos(g, (int(m[1]), int(m[2])), size)
        return f"center{x}{y}{m[3] or ''}"
    m = _RE_GMIR.match(name)
    if m:
        x, y = map_pos(g, (int(m[2]), int(m[3])), size)
        return f"m{DM[map_dir(g, MDIR[m[1]])]}{x}{y}{m[4] or ''}"
    m = _RE_BMIR.match(name)
    if m:
        x, y = map_pos(g, (int(m[1]), int(m[2])), size)
        return f"m{x}{y}{m[3] or ''}"
    m = _RE_BND.match(name)
    if m:
        x, y = map_pos(g, (int(m[1]), int(m[2])), size)
        return f"boundary{x}{y}{m[3] or ''}"
    raise KeyError(f"unknown component name {name!r}")


@lru_cache(maxsize=None)
def _space_table(size=3):
    """frozenset({compA, compB}) -> official space name (all spaces that can exist)."""
    n, n1 = size, size + 1
    names = []
    for x in range(1, n + 1):
        for y in range(1, n + 1):
            for d in "ltrb":
                names.append(f"center{x}{y}_m{d}{x}{y}")
            if x > 1:
                names.append(f"mt{x}{y}_mb{x-1}{y}")
            if y > 1:
                names.append(f"mr{x}{y-1}_ml{x}{y}")
    for x in range(1, n + 1):
        names += [f"m{x}0_ml{x}1", f"mr{x}{n}_m{x}{n1}"]
    for y in range(1, n + 1):
        names += [f"m0{y}_mt1{y}", f"mb{n}{y}_m{n1}{y}"]
    for (x, y) in boundary_positions(size):
        names += [f"boundary{x}{y}_m{x}{y}", f"boundary{x}{y}lo_boundary{x}{y}bhbs",
                  f"m{x}{y}_boundary{x}{y}bhbs"]
    tab = {}
    for nm in names:
        a, b = nm.split("_")
        tab[frozenset((a, b))] = nm
    return tab


def map_space(name, g, size=3):
    a, b = name.split("_")
    key = frozenset((map_component(a, g, size), map_component(b, g, size)))
    return _space_table(size)[key]


def map_param(comp, prop, g, size=3):
    """(component, property) -> image (component, property) under g.  Value map is identity."""
    if "_" in comp:
        return map_space(comp, g, size), prop
    return map_component(comp, g, size), prop


def _members(pair):
    return [tuple(m) for m in pair] if isinstance(pair[0], (list, tuple)) else [tuple(pair)]


def transform_names(pairs, g, size=3):
    """Map optimisation pairs (single or coupled lists) to their images under g.

    Returns a list with the same structure.  For every g the value map is the
    identity, i.e. x_new[transform_names(pairs)[i]] = x_old[i].
    """
    out = []
    for p in pairs:
        ms = [list(map_param(c, q, g, size)) for c, q in _members(p)]
        out.append(ms if isinstance(p[0], (list, tuple)) else ms[0])
    return out


def pair_keys(pairs):
    """For each pair: the frozenset of its member (comp, prop) tuples."""
    return [frozenset(_members(p)) for p in pairs]


# ---------------------------------------------------------------------------
# moving designs
# ---------------------------------------------------------------------------

def _param_kind(comp):
    """('center', pos) | ('boundary', pos) | ('mirror', None) | ('space', None)."""
    if "_" in comp:
        return ("space", None)
    m = _RE_CENTER.match(comp)
    if m:
        return ("center", (int(m[1]), int(m[2])))
    m = _RE_BND.match(comp)
    if m:
        return ("boundary", (int(m[1]), int(m[2])))
    return ("mirror", None)


def build_transfer(src_topo, src_pairs, g, dst_topo, dst_pairs, size=3, approx=True):
    """Static index map for moving any design of ``src_topo`` onto ``dst_topo`` via g.

    Returns dict with
      idx  (n_dst,) int   source x index (or -1)
      sign (n_dst,) float +1 / -1 (bs gauge flip on centre tuning)
      mask (n_dst,) bool  target parameter received a value
      exact (n_dst,) bool value comes through an exact equivalence (same char / gauge flip /
                          same boundary type); mirrors, masses and spaces are always
                          'exact' when the full topology matches up to gauge.
      topo_exact bool     transformed src == dst up to the bs gauge (=> loss identical)
      cells, bounds       per-position relation strings
    so that x_dst[mask] = sign[mask] * x_src[idx[mask]].

    approx=False refuses values whose component changed physics ('perp' bs, or a
    boundary of another type -- the latter only affects type-specific params,
    which never match by name anyway).
    """
    t = transform_topology(src_topo, g, size)
    tc, tb = split_topology(t, size)
    dc, db = split_topology(dst_topo, size)
    cell_rel = {p: center_relation(tc[p], dc[p]) for p in dc}
    bnd_rel = {p: ("same" if tb[p] == db[p] else f"{tb[p]}->{db[p]}") for p in db}
    topo_exact = all(r in ("same", "flip") for r in cell_rel.values()) and all(
        r == "same" for r in bnd_rel.values())

    # src member name -> (x index)
    src_index = {}
    for i, p in enumerate(src_pairs):
        for c, q in _members(p):
            src_index[map_param(c, q, g, size)] = i

    n = len(dst_pairs)
    idx = np.full(n, -1, np.int64)
    sign = np.ones(n)
    exact = np.zeros(n, bool)
    for j, p in enumerate(dst_pairs):
        for c, q in _members(p):
            if (c, q) not in src_index:
                continue
            kind, pos = _param_kind(c)
            ok_exact = True
            if kind == "center":
                rel = cell_rel[pos]
                if rel == "flip" and q == "tuning":
                    sign[j] = -1.0
                if rel == "perp":
                    ok_exact = False
                    if not approx:
                        continue
            elif kind == "boundary":
                ok_exact = bnd_rel[pos] == "same"
            idx[j] = src_index[(c, q)]
            exact[j] = ok_exact and topo_exact if kind in ("mirror", "space") else ok_exact
            break
    return dict(idx=idx, sign=sign, mask=idx >= 0, exact=exact, topo_exact=topo_exact,
                transformed=t, cells=cell_rel, bounds=bnd_rel)


def apply_transfer(tr, x_src, fill=np.nan):
    """x_src (..., n_src) -> x_dst (..., n_dst); unmatched entries = fill."""
    x_src = np.asarray(x_src, float)
    out = np.full(x_src.shape[:-1] + (len(tr["idx"]),), fill, float)
    m = tr["mask"]
    out[..., m] = tr["sign"][m] * x_src[..., tr["idx"][m]]
    return out


def map_design(src_topo, src_pairs, src_x, g, dst_topo=None, dst_pairs=None, size=3, approx=True):
    """Move one design (bounded x in ``src_pairs`` order) through g onto ``dst_topo``.

    dst_topo defaults to the transformed topology and dst_pairs to the
    transformed names (in that case the result is exact and mask is all True).
    Returns (x_dst with NaN where missing, mask, transfer-info dict).
    """
    if dst_topo is None:
        dst_topo = transform_topology(src_topo, g, size)
    if dst_pairs is None:
        dst_pairs = transform_names(src_pairs, g, size)
    tr = build_transfer(src_topo, src_pairs, g, dst_topo, dst_pairs, size, approx)
    return apply_transfer(tr, src_x), tr["mask"], tr
