"""Unit tests for l2dopt.symmetry (CPU only, no differometor needed).

    python -m l2dopt.test_symmetry          (pytest collects them as well)

The structural test builds the l2dsim netlist of a topology and of its image and
checks that the name map is a port-preserving graph isomorphism (which is what
makes the loss exactly invariant).  Numerical invariance on dataset designs is
checked on GPU by analysis/sym_validate.py.
"""
import itertools
import random

import numpy as np

from l2dopt import symmetry as S
from l2dsim import netlist as N

OPT_PROPS = ("reflectivity", "tuning", "db", "angle", "power", "mass", "length")


def random_topology(rng, readout="D"):
    inner = "".join(rng.choice("ABCDEFGH") for _ in range(9))
    outer = [rng.choice("LS") for _ in range(12)]
    outer[rng.randrange(12)] = readout
    return inner + "-" + "".join(outer)


def pairs_from_net(topo):
    """Re-implementation of uifo + constrain_inter_grid_cell_spaces naming (order irrelevant)."""
    net = N.uifo_net(topo)
    singles, horiz, vert = [], {}, {}
    for k in net.params:
        comp, prop = None, None
        for p in OPT_PROPS:
            if k.endswith("_" + p):
                comp, prop = k[: -len(p) - 1], p
        if comp is None:
            continue
        if comp.endswith(("lo",)) and prop == "power":   # homodyne LO is not optimised
            continue
        if prop == "length":
            if "center" in comp or "boundary" in comp:
                continue
            if "mr" in comp and "_ml" in comp:
                horiz.setdefault(comp.split("_")[0][-1], []).append([comp, prop])
                continue
            if "mt" in comp and "_mb" in comp:
                vert.setdefault(comp.split("_")[0][-2], []).append([comp, prop])
                continue
        singles.append([comp, prop])
    return singles + list(horiz.values()) + list(vert.values())


def test_group_table():
    for a, b, c in itertools.product(range(8), repeat=3):
        assert S.g_compose(a, S.g_compose(b, c)) == S.g_compose(S.g_compose(a, b), c)
    for g in range(8):
        assert S.g_compose(g, S.g_inverse(g)) == 0


def test_orient_table_matches_netlist():
    for o in S.ORIENTS:
        pd = S.port_dirs(o)
        assert [pd[p] for p in N._ORIENT_PORTS[o]] == ["L", "T", "R", "B"]


def test_center_chars():
    for ch in "ABCDEFGH":
        orbit = {S.map_center_char(ch, g) for g in range(8)}
        kind = S.char_info(ch)[0]
        assert orbit == (set("ABCD") if kind == "bs" else set("EFGH"))
        for g in range(8):
            pm = S.center_port_map(ch, g)
            if kind == "bs":
                # front face {left, top} is kept => tuning unchanged
                assert {pm["left"], pm["top"]} == {"left", "top"}
            else:
                for p in S.PORTS4:
                    assert S.DBS_NEXT[pm[p]] == pm[S.DBS_NEXT[p]]
    assert [S.bs_opposite(c) for c in "ABCD"] == list("BADC")


def test_topology_roundtrip():
    rng = random.Random(0)
    for _ in range(50):
        t = random_topology(rng, rng.choice("DH"))
        for g in range(8):
            t2 = S.transform_topology(t, g)
            assert S.transform_topology(t2, S.g_inverse(g)) == t
            for h in range(8):
                assert S.transform_topology(t2, h) == S.transform_topology(t, S.g_compose(h, g))


def _port_map(comp, g, topo):
    """Port relabelling of a node under g (identity except for bs / dbs centres)."""
    if comp.startswith("center") and not comp.endswith("sus"):
        x, y = int(comp[6]), int(comp[7])
        ch = S.split_topology(topo)[0][(x, y)]
        return S.center_port_map(ch, g)
    return None


def test_graph_isomorphism():
    for seed in range(12):
        _check_isomorphism(seed)


def _check_isomorphism(seed):
    rng = random.Random(seed)
    t = random_topology(rng, rng.choice("DH"))
    a = N.uifo_net(t)
    for g in range(8):
        t2 = S.transform_topology(t, g)
        b = N.uifo_net(t2)
        # nodes: same types
        assert len(a.nodes) == len(b.nodes)
        for nm, d in a.nodes.items():
            if d["type"] in ("signal", "readout"):
                continue
            nm2 = S.map_component(nm, g)
            assert b.nodes[nm2]["type"] == d["type"], (nm, nm2)
            if d["type"] == "mass":
                assert b.nodes[nm2]["target"] == S.map_component(d["target"], g)
        # spaces: endpoints and ports map consistently
        bsp = {sp["name"]: sp for sp in b.spaces}
        rot = g in (1, 3, 6, 7)    # horizontal <-> vertical
        for sp in a.spaces:
            nm2 = S.map_space(sp["name"], g)
            s2 = bsp[nm2]
            ends = {}
            for c, p in ((sp["src"], sp["sport"]), (sp["tgt"], sp["tport"])):
                pm = _port_map(c, g, t)
                ends[S.map_component(c, g)] = pm[p] if pm else p
            assert ends == {s2["src"]: s2["sport"], s2["tgt"]: s2["tport"]}, (sp, s2)
            # strain-injection phase: global flip under 90-degree turns
            ph1 = a.params.get(f"s{sp['src']}{sp['tgt']}_phase")
            ph2 = b.params.get(f"s{s2['src']}{s2['tgt']}_phase")
            if ph1 is not None:
                assert ph2 is not None
                assert (ph2 - ph1) % 360 == (180 if rot else 0), (sp["name"], nm2, ph1, ph2)
        # fixed parameters equal
        for k, v in a.params.items():
            for suf in ("_loss", "_alpha", "_refractive_index"):
                if k.endswith(suf):
                    comp = k[: -len(suf)]
                    comp2 = S.map_space(comp, g) if "_" in comp else S.map_component(comp, g)
                    assert b.params[comp2 + suf] == v


def test_transform_names_matches_pairs():
    for seed in range(10):
        rng = random.Random(100 + seed)
        t = random_topology(rng, rng.choice("DH"))
        p = pairs_from_net(t)
        for g in range(8):
            p2 = pairs_from_net(S.transform_topology(t, g))
            assert set(S.pair_keys(S.transform_names(p, g))) == set(S.pair_keys(p2))


def test_map_design_identity_and_gauge():
    rng = random.Random(5)
    nrng = np.random.default_rng(0)
    for _ in range(20):
        t = random_topology(rng, rng.choice("DH"))
        p = pairs_from_net(t)
        x = nrng.random(len(p))
        g = rng.randrange(8)
        t2 = S.transform_topology(t, g)
        # target in a different (shuffled) pair order
        p2 = pairs_from_net(t2)
        rng.shuffle(p2)
        xd, mask, tr = S.map_design(t, p, x, g, t2, p2)
        assert mask.all() and tr["topo_exact"] and (tr["sign"] > 0).all()
        back = {k: v for k, v in zip(S.pair_keys(S.transform_names(p, g)), x)}
        for k, v in zip(S.pair_keys(p2), xd):
            assert back[k] == v
        # gauge flip of every bs: same values except negated centre tuning
        inner, outer = t2.split("-")
        flip = "".join(S.bs_opposite(c) if c in "ABCD" else c for c in inner) + "-" + outer
        pf = pairs_from_net(flip)
        xf, mf, trf = S.map_design(t, p, x, g, flip, pf)
        assert mf.all() and trf["topo_exact"]
        for k, v, s in zip(pf, xf, trf["sign"]):
            if not isinstance(k[0], list) and k[0].startswith("center") and k[1] == "tuning":
                assert s == -1
            else:
                assert s == 1


def test_missing_and_lost():
    # target: centre 11 becomes a bs where the source has a dbs -> its 3 params missing
    t = "EAAAAAAAA-LLLLLLLLLLLD"
    d = "AAAAAAAAA-LLLLLLLLLDLS"
    p, pd = pairs_from_net(t), pairs_from_net(d)
    xd, mask, tr = S.map_design(t, p, np.arange(len(p), dtype=float), 0, d, pd)
    miss = sorted(tuple(pd[i]) for i in np.nonzero(~mask)[0])
    assert miss == [("boundary43", "angle"), ("boundary43", "db"),
                    ("center11", "reflectivity"), ("center11", "tuning"), ("center11sus", "mass")]
    assert tr["cells"][(1, 1)] == "missing" and tr["bounds"][(4, 3)] == "D->S"
    assert not tr["topo_exact"]


def test_bs_canonical():
    assert S.bs_canonical("ABCDEFGHA-LLLLLLLLLLLD") == "AACCEFGHA-LLLLLLLLLLLD"


if __name__ == "__main__":
    tests = [fn for nm, fn in list(globals().items()) if nm.startswith("test_") and callable(fn)]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print(f"{len(tests)} tests passed")
