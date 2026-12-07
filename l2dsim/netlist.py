"""Netlists for UIFO grids and the Voyager reference detector.

A netlist is a plain description of the optical graph: ordered nodes (optical
components, sources, readouts, suspensions, signal injections) and ordered
spaces.  Node and space names follow the benchmark's naming convention so that
the public ``optimization_pairs`` (component, property) map onto parameters by
name.  Insertion order is kept stable because the power-constraint arrays are
reported in node order.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

LOSS = 5e-6  # default surface loss (fraction of power)

INTERIOR = {}  # char -> (kind, orientation)
for _i, _kind in enumerate(["bs", "dbs"]):
    for _j, _o in enumerate(["left", "right", "top", "bottom"]):
        INTERIOR[chr(ord("A") + 4 * _i + _j)] = (_kind, _o)
BOUNDARY = {"L": "laser", "S": "squeezer", "D": "detector", "H": "homodyne"}

# Which centre port faces (ml, mt, mr, mb) for each orientation.
_ORIENT_PORTS = {
    "left": ["left", "top", "right", "bottom"],
    "top": ["bottom", "left", "top", "right"],
    "right": ["right", "bottom", "left", "top"],
    "bottom": ["top", "right", "bottom", "left"],
}


class Net:
    def __init__(self):
        self.nodes = OrderedDict()   # name -> dict(type=..., ...)
        self.spaces = []             # dicts: name, src, tgt, sport, tport
        self.params = OrderedDict()  # "<owner>_<prop>" -> default value
        self.links = []              # (param_name, fn_name, source_param_name)

    # ---- construction helpers -------------------------------------------------
    def node(self, ntype, name, **kw):
        assert name not in self.nodes, name
        self.nodes[name] = dict(type=ntype, **kw)

    def mirror(self, name, refl=0.5, tuning=0.0, loss=LOSS):
        self.node("mirror", name)
        self.params[f"{name}_loss"] = loss
        self.params[f"{name}_reflectivity"] = refl
        self.params[f"{name}_tuning"] = tuning

    def bs(self, name, refl=0.5, tuning=0.0, loss=LOSS, alpha=45.0):
        self.node("bs", name)
        self.params[f"{name}_loss"] = loss
        self.params[f"{name}_reflectivity"] = refl
        self.params[f"{name}_tuning"] = tuning
        self.params[f"{name}_alpha"] = alpha

    def dbs(self, name):
        self.node("dbs", name)

    def laser(self, name, power=1.0, phase=0.0):
        self.node("laser", name)
        self.params[f"{name}_power"] = power
        self.params[f"{name}_phase"] = phase

    def squeezer(self, name, db=0.0, angle=90.0):
        self.node("squeezer", name)
        self.params[f"{name}_db"] = db
        self.params[f"{name}_angle"] = angle

    def mass(self, name, target, mass=40.0):
        self.node("mass", name, target=target)
        self.params[f"{name}_mass"] = mass

    def space(self, src, tgt, sport="right", tport="left", length=0.0):
        name = f"{src}_{tgt}"
        self.spaces.append(dict(name=name, src=src, tgt=tgt, sport=sport, tport=tport))
        self.params[f"{name}_length"] = length
        self.params[f"{name}_refractive_index"] = 1.0

    def signal(self, name, mode, target, amplitude=1.0, phase=0.0, kind="space"):
        """kind: 'space' (strain on a space), 'amp' / 'freq' (laser modulation)."""
        self.node("signal", name, mode=mode, target=target, kind=kind)
        if isinstance(amplitude, tuple):  # ("sqrt", laser_power_param)
            self.params[f"{name}_amplitude"] = 0.0
            self.links.append((f"{name}_amplitude", amplitude[0], amplitude[1]))
        else:
            self.params[f"{name}_amplitude"] = amplitude
        self.params[f"{name}_phase"] = phase

    def readout(self, name, comp, port):
        """Power detector / quantum-noise readout at the output of `comp.port`."""
        self.node("readout", name, comp=comp, port=port)


# ---------------------------------------------------------------------------
# UIFO grid
# ---------------------------------------------------------------------------

def parse_topology(topology: str, size: int):
    inner, outer = topology.split("-")
    assert len(inner) == size * size
    centers = {}
    k = 0
    for r in range(1, size + 1):
        for c in range(1, size + 1):
            centers[(r, c)] = INTERIOR[inner[k]]
            k += 1
    pos = [(0, c) for c in range(1, size + 1)]
    for r in range(1, size + 1):
        pos += [(r, 0), (r, size + 1)]
    pos += [(size + 1, c) for c in range(1, size + 1)]
    assert len(outer) == len(pos)
    bounds = {p: BOUNDARY[ch] for p, ch in zip(pos, outer)}
    return centers, bounds


def uifo_net(topology: str, size: int = 3) -> Net:
    """All three modulation modes in one netlist (signals tagged by mode)."""
    centers, bounds = parse_topology(topology, size)
    S = Net()
    readouts = []  # names of ('det', name) or ('hd', top, right)

    def cell(x, y):
        kind, orient = centers[(x, y)]
        c = f"center{x}{y}"
        if kind == "bs":
            S.bs(c)
            S.mass(f"{c}sus", c)
        else:
            S.dbs(c)
        for m in ("ml", "mr", "mt", "mb"):
            S.mirror(f"{m}{x}{y}")
        for m in ("ml", "mr", "mt", "mb"):
            S.mass(f"{m}{x}{y}sus", f"{m}{x}{y}")
        for m, port in zip(("ml", "mt", "mr", "mb"), _ORIENT_PORTS[orient]):
            S.space(c, f"{m}{x}{y}", sport=port, length=1.0)
        for m, ph in (("ml", 0), ("mr", 0), ("mt", 180), ("mb", 180)):
            S.signal(f"s{c}{m}{x}{y}", "q", f"{c}_{m}{x}{y}", phase=ph)

    def boundary(x, y, kind, side):
        m = f"m{x}{y}"
        S.mirror(m)
        S.mass(f"{m}sus", m)
        b = f"boundary{x}{y}"
        if kind == "detector":
            readouts.append(("det", m, "left"))
        elif kind == "homodyne":
            lo, bh = f"{b}lo", f"{b}bhbs"
            S.laser(lo, power=0.01, phase=0.0)
            S.bs(bh)
            readouts.append(("hd", bh))
            S.space(lo, bh, tport="bottom")
            S.space(m, bh, sport="left", tport="left")
            S.signal(f"s{m}{bh}", "q", f"{m}_{bh}", phase=180 if side in ("top", "bottom") else 0)
            S.signal(f"s{lo}{bh}", "q", f"{lo}_{bh}", phase=180 if side in ("left", "right") else 0)
            S.signal(f"s{lo}", "ampl", lo, amplitude=("sqrt", f"{lo}_power"), kind="amp")
            S.signal(f"s{lo}f", "freq", lo, kind="freq")
        else:
            (S.laser if kind == "laser" else S.squeezer)(b)
            S.space(b, m)
            S.signal(f"s{b}{m}", "q", f"{b}_{m}", phase=180 if side in ("top", "bottom") else 0)
            if kind == "laser":
                S.signal(f"s{b}", "ampl", b, amplitude=("sqrt", f"{b}_power"), kind="amp")
                S.signal(f"s{b}f", "freq", b, kind="freq")

    for x in range(1, size + 1):
        for y in range(1, size + 1):
            cell(x, y)
    for x in range(1, size + 1):
        for y in range(1, size + 1):
            if x > 1:
                S.space(f"mt{x}{y}", f"mb{x-1}{y}", sport="right", tport="right")
                S.signal(f"smt{x}{y}mb{x-1}{y}", "q", f"mt{x}{y}_mb{x-1}{y}", phase=180)
            if y > 1:
                S.space(f"mr{x}{y-1}", f"ml{x}{y}", sport="right", tport="right")
                S.signal(f"smr{x}{y-1}ml{x}{y}", "q", f"mr{x}{y-1}_ml{x}{y}", phase=0)
    n1 = size + 1
    for x in range(1, size + 1):
        boundary(x, 0, bounds[(x, 0)], "left")
        S.space(f"m{x}0", f"ml{x}1", tport="right")
        S.signal(f"sm{x}0ml{x}1", "q", f"m{x}0_ml{x}1", phase=0)
        boundary(x, n1, bounds[(x, n1)], "right")
        S.space(f"mr{x}{size}", f"m{x}{n1}", tport="right")
        S.signal(f"smr{x}{size}m{x}{n1}", "q", f"mr{x}{size}_m{x}{n1}", phase=0)
    for y in range(1, size + 1):
        boundary(0, y, bounds[(0, y)], "top")
        S.space(f"m0{y}", f"mt1{y}", tport="right")
        S.signal(f"sm0{y}mt1{y}", "q", f"m0{y}_mt1{y}", phase=180)
        boundary(n1, y, bounds[(n1, y)], "bottom")
        S.space(f"mb{size}{y}", f"m{n1}{y}", tport="right")
        S.signal(f"smb{size}{y}m{n1}{y}", "q", f"mb{size}{y}_m{n1}{y}", phase=180)

    assert len(readouts) == 1, f"expected exactly one readout, got {readouts}"
    r = readouts[0]
    if r[0] == "det":
        S.readout("det", r[1], r[2])
        S.homodyne = None
    else:
        S.readout("det-top", r[1], "top")
        S.readout("det-right", r[1], "right")
        S.homodyne = 180.0  # qhd phase (degrees) applied to the second readout
    return S


# ---------------------------------------------------------------------------
# Voyager reference
# ---------------------------------------------------------------------------

def _r_from_t(T, loss=LOSS):
    """Internal reflectivity parameter from a transmissivity spec."""
    return (1 - T - loss) / (1 - loss)


def voyager_net() -> Net:
    S = Net()
    S.laser("l0", power=153, phase=0)
    S.mirror("prm", refl=_r_from_t(0.049), tuning=0)
    S.bs("bs", refl=_r_from_t(0.5), tuning=63.63961030678928, alpha=45)
    S.mirror("itmy", refl=_r_from_t(0.002))
    S.mirror("etmy", refl=_r_from_t(1.5e-05))
    S.mirror("itmx", refl=_r_from_t(0.002))
    S.mirror("etmx", refl=_r_from_t(1.5e-05))
    S.mirror("srm", refl=_r_from_t(0.046), tuning=90)
    S.dbs("dbs1")
    S.dbs("dbs2")
    S.squeezer("sq", db=10, angle=0)
    S.mirror("fm1", refl=_r_from_t(0.1e-2))
    S.mirror("fm2", refl=_r_from_t(1.5e-05), tuning=-0.014)
    S.bs("bhbs", refl=_r_from_t(0.5), tuning=1e-07, alpha=45)
    S.laser("lo", power=0.01, phase=0)
    for nm, tg, ms in (("prmsus", "prm", 29.243802983873618), ("bssus", "bs", 48.634040943805395),
                       ("itmysus", "itmy", 200), ("etmysus", "etmy", 200), ("itmxsus", "itmx", 200),
                       ("etmxsus", "etmx", 200), ("srmsus", "srm", 50)):
        S.mass(nm, tg, ms)
    S.space("l0", "prm", length=1)
    S.space("prm", "bs", length=1)
    S.space("bs", "itmy", length=1, sport="top")
    S.space("itmy", "etmy", length=4000)
    S.space("bs", "itmx", length=1, sport="right")
    S.space("itmx", "etmx", length=4000)
    S.space("bs", "srm", length=10, sport="bottom")
    S.space("srm", "dbs1", length=1, tport="left")
    S.space("sq", "dbs2", length=1, tport="top")
    S.space("dbs1", "dbs2", length=10, sport="top", tport="right")
    S.space("dbs2", "fm1", length=1, sport="left")
    S.space("fm1", "fm2", length=300)
    S.space("dbs1", "bhbs", length=1, sport="right", tport="left")
    S.space("lo", "bhbs", length=10, tport="bottom")
    for nm, tg, ph in (("fl0prm", "l0_prm", 0), ("fprmbs", "prm_bs", 0), ("fbsitmy", "bs_itmy", 180),
                       ("fitmyetmy", "itmy_etmy", 180), ("fbsitmx", "bs_itmx", 0),
                       ("fitmxetmx", "itmx_etmx", 0), ("bssrm", "bs_srm", 180)):
        S.signal(nm, "q", tg, phase=ph)
    S.signal("fl0", "ampl", "l0", amplitude=("sqrt", "l0_power"), kind="amp")
    S.signal("flo", "ampl", "lo", amplitude=("sqrt", "lo_power"), kind="amp")
    S.signal("fl0f", "freq", "l0", kind="freq")
    S.signal("flof", "freq", "lo", kind="freq")
    S.readout("det-top", "bhbs", "top")
    S.readout("det-right", "bhbs", "right")
    S.homodyne = 180.0
    return S
