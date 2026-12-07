# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Physical Steane resource and reduced-adapter gadgets of arXiv:2612.02257v1.

Resource preparation follows Figs. 2 and 3(b) of Perlin et al.,
arXiv:2603.04584. The source diagrams use a different Steane numbering.
"""
import math

import cudaq

from .architecture import MERGE_CHECKS, STEANE_CHECKS

# Perlin indices -> Table 5 Steane indices. This maps the parity-check row
# spaces and leaves the destructive X logical representative {1,3,5} fixed.
RESOURCE_LABELS = (0, 1, 4, 3, 6, 5, 2)


def clifford_resource(exponent, *, record_flag=True):
    """Fig. 2 encoded zero, followed by transversal H and the desired phase."""
    data = [33 + i for i in RESOURCE_LABELS]
    gates = [("R", q) for q in range(33, 41)]
    gates += [("H", data[q]) for q in (0, 2, 4)]
    gates += [("CX", data[a], data[b])
              for a, b in ((2, 1), (4, 5), (0, 3), (0, 1), (2, 6), (4, 3),
                           (2, 5), (3, 6))]
    gates += [("H", 40)]
    gates += [("CZ", 40, data[q]) for q in (1, 3, 5)]
    # The Clifford preparation flag is syndrome evidence. On an actual T
    # preparation its flags are vetoes, so its surrogate has no such record.
    gates += [("H", 40), ("M", 40)] if record_flag else [("R", 40)]
    gates += [("H", q) for q in data]
    kind = {2: "S_DAG", -2: "S", 4: "Z", -4: "Z"}[exponent]
    return gates + [(kind, q) for q in data]


@cudaq.kernel
def resource_h(q: cudaq.qview, f: cudaq.qview, labels: list[int]) -> int:
    """Prepare the encoded H eigenstate and pack the five Fig. 3(b) flag outcomes."""
    for i in range(1, 4):
        h(q[labels[i]])
    h(f[0])
    x.ctrl(q[labels[1]], q[labels[0]])
    x.ctrl(q[labels[3]], q[labels[5]])
    x.ctrl(f[0], q[labels[6]])
    x.ctrl(q[labels[2]], q[labels[6]])
    x.ctrl(q[labels[1]], q[labels[4]])
    x.ctrl(q[labels[2]], q[labels[0]])
    x.ctrl(q[labels[3]], q[labels[6]])
    x.ctrl(q[labels[1]], q[labels[5]])
    # RXX(pi/4) in the source diagram, decomposed here into H, CX, Rz.
    h(q[labels[1]])
    h(q[labels[6]])
    x.ctrl(q[labels[1]], q[labels[6]])
    rz(math.pi / 4.0, q[labels[6]])
    x.ctrl(q[labels[1]], q[labels[6]])
    h(q[labels[1]])
    h(q[labels[6]])
    x.ctrl(f[0], q[labels[6]])
    x.ctrl(q[labels[6]], q[labels[4]])
    flag = 0
    if mx(f[0]):
        flag += 1
    s.adj(q)
    # Flagged transversal H measurement. Its two controls form a cat state.
    h(f[1])
    x.ctrl(f[1], f[2])
    h.ctrl(f[1], q[labels[3]])
    h.ctrl(f[2], q[labels[5]])
    h.ctrl(f[1], q[labels[0]])
    h.ctrl(f[2], q[labels[2]])
    h.ctrl(f[1], q[labels[1]])
    h.ctrl(f[2], q[labels[6]])
    h.ctrl(f[1], q[labels[4]])
    x.ctrl(f[1], f[2])
    if mx(f[1]):
        flag += 2
    if mz(f[2]):
        flag += 4
    h(f[3])
    h(f[4])
    z.ctrl(f[3], q[labels[3]])
    x.ctrl(f[4], q[labels[2]])
    z.ctrl(f[3], q[labels[2]])
    x.ctrl(f[4], q[labels[3]])
    z.ctrl(f[3], q[labels[1]])
    x.ctrl(f[4], q[labels[4]])
    z.ctrl(f[3], q[labels[4]])
    x.ctrl(f[4], q[labels[1]])
    if mx(f[3]):
        flag += 8
    if mx(f[4]):
        flag += 16
    return flag


@cudaq.kernel
def magic_resource(q: cudaq.qview, flags: cudaq.qview, labels: list[int],
                   inverse: bool) -> int:
    """Prepare a flagged T or T† resource in the Table 5 Steane labeling."""
    reset(q)
    reset(flags)
    flag = resource_h(q, flags, labels)
    # Brown's T rotates +X towards +Y. Logical H S† maps |H> to T|+>.
    # Logical S† on this Steane block is physical S on all seven wires.
    if inverse:
        s.adj(q)
    else:
        s(q)
    h(q)
    return flag


def merge_round(layout):
    """Emit one nine-check reduced merge, using six additional flag CNOTs.

    Ions 30..32 are adapters, 33..39 are Steane data, 40..48 are Z
    check ancillas and 49..51 flag the three weight-four Steane checks.
    The flag pair brackets the middle two interactions of each Steane check.
    """
    gates = [("R", q) for q in range(40, 52)]
    gates += [("H", q) for q in range(49, 52)]
    for i, row in enumerate(MERGE_CHECKS):
        anc = 40 + i
        for j, q in enumerate(row):
            if i >= 6 and j in (1, 3):
                gates.append(("CX", 49 + i - 6, anc))
            gates.append(("CX", layout[q] if q < 30 else q, anc))
    gates += [("H", q) for q in range(49, 52)]
    gates += [("M", q) for q in range(40, 52)]
    return gates


def split_checks():
    """Return conserved X checks through the split, including adapter byproducts.

    Each incident edge cancels the anticommutation at two joint checks. An
    even vertex subset therefore has a representative among the three edges.
    The product of all three edge Xs is a further conserved check.
    """
    from .architecture import X_CHECKS, LOGICAL_Z
    result = []
    for name, checks, port in (("bring", X_CHECKS, LOGICAL_Z[4]),
                               ("steane", STEANE_CHECKS, (0, 1, 4))):
        for i, check in enumerate(checks):
            touched = {j for j, q in enumerate(port) if q in check}
            # A0 joins V0,V1. A1 joins V1,V2. A2 joins V2,V0.
            edges = ((), (0,), (1,), (2,))
            pairs = (set(), {0, 1}, {1, 2}, {2, 0})
            result.append((name, i, edges[pairs.index(touched)]))
    return tuple(result)


def merge_detectors(start, round_index):
    """Predict the nine checks and three Steane flags in one merge packet."""
    rows = []
    for i in range(9):
        if round_index:
            rows.append((start - 12 + i, start + i))
        elif i not in (3, 4, 5):
            rows.append((start + i,))
    rows.extend((start + i,) for i in range(9, 12))
    return rows


def split_detectors(start):
    """Close the adapter and resource X checks on their ten split records."""
    rows = [(start, start + 1, start + 2)]
    for family, i, edges in split_checks():
        if family == "steane":
            rows.append(
                tuple(start + j for j in edges) +
                tuple(start + 3 + q for q in STEANE_CHECKS[i]))
    return rows
