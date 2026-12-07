"""Donor library: optimised designs from the public Differometor-30k dataset.

The library is a flat npz (built once from the dataset, shipped with the submission):
  topo[i], loss[i]            one row per design
  off[i]:off[i+1]             slice into key_id / value
  keys[key_id]                parameter name "<component>.<property>" (coupled: "coupled:<first>.<property>")
Built by analysis/build_donors.py.
"""
from __future__ import annotations

import numpy as np

from .symmetry import BS_GAUGE

LIB = __file__.rsplit("/", 1)[0] + "/data/donors.npz"


def split_pair(pair):
    """(component, property, coupled) of an optimization pair; coupled ones are a list of pairs."""
    if isinstance(pair[0], (list, tuple)):
        return pair[0][0], pair[0][1], True
    return pair[0], pair[1], False


def pair_key(pair) -> str:
    comp, prop, coupled = split_pair(pair)
    return f"coupled:{comp}.{prop}" if coupled else f"{comp}.{prop}"


class Library:
    def __init__(self, path=LIB):
        d = np.load(path, allow_pickle=False)
        self.topo = d["topo"]
        self.loss = d["loss"]
        self.off = d["off"]
        self.key_id = d["key_id"]
        self.value = d["value"]
        self.keys = d["keys"]
        self.n = len(self.topo)
        # centre chars up to the bs gauge (A~B, C~D: same physics with the centre tuning negated)
        self.inner = np.array([[ord(c) for c in t[:9].translate(BS_GAUGE)] for t in self.topo], np.int16)
        self.outer = np.array([[ord(c) for c in t[10:]] for t in self.topo], np.int16)

    def design(self, i):
        s = slice(self.off[i], self.off[i + 1])
        return dict(zip(self.keys[self.key_id[s]].tolist(), self.value[s].tolist()))

    def pairs(self, i, coupled):
        """Optimization pairs of design i; ``coupled`` maps a first member to its full member list."""
        out = []
        for k in self.keys[self.key_id[self.off[i]:self.off[i + 1]]]:
            comp, prop = k.rsplit(".", 1)
            out.append(coupled[comp[8:]] if comp.startswith("coupled:") else (comp, prop))
        return out

    def x(self, i):
        return self.value[self.off[i]:self.off[i + 1]]

    def similarity(self, topo: str):
        """(centre matches, boundary matches) of every donor against a topology string (bs gauge aware)."""
        a = np.array([ord(c) for c in topo[:9].translate(BS_GAUGE)], np.int16)
        b = np.array([ord(c) for c in topo[10:]], np.int16)
        return (self.inner == a).sum(1), (self.outer == b).sum(1)
