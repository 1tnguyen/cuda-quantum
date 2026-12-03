# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Physical gate schedules for Figs. 1–5 and 8. Each yields a Fabric gadget."""
from .codes import helix, surface5


class Schedule:

    def __init__(self):
        self.gates = []
        self.reads = []

    def gate(self, name, *qubits):
        self.gates.append((name, *qubits))

    def measure(self, q, basis, role="check"):
        if basis == "X":
            self.gate("H", q)
        self.gate("M", q)
        self.reads.append(role)


def surface_checks(c, offset, anc, bases, *, flagged):
    """Use one ancilla per face of a given basis, reusing the bank for Z."""
    from cudaq.logical.architecture.geometry import rotated_surface_lattice
    lattice = rotated_surface_lattice(5)
    index = {xy: i for i, xy in enumerate(lattice.coordinates)}
    for basis in bases:
        faces = [f for f in lattice.faces if f.sublattice == int(basis == "X")]
        # Eight weight-four faces need an extra flag if hooks are to be
        # distinguished across the chain map. Boundary checks have weight two.
        flags = {
            i: anc + len(faces) + k
            for k, i in enumerate(i for i, face in enumerate(faces)
                                  if flagged and len(face.support) == 4)
        }

        def cx(control, target):
            pair = (control, target) if basis == "X" else (target, control)
            c.gate("CX", *pair)

        for i in range(len(faces)):
            c.gate("R", anc + i)
            if basis == "X":
                c.gate("H", anc + i)
        for flag in flags.values():
            c.gate("R", flag)
            if basis == "Z":
                c.gate("H", flag)
        # Last two corners share a row for X and a column for Z. A propagated
        # ancilla hook is transverse to the corresponding logical chain.
        for k, (u, v) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
            if k in (1, 3):
                for i, flag in flags.items():
                    cx(anc + i, flag)
            dx, dy = (u, v) if basis == "X" else (v, u)
            for i, face in enumerate(faces):
                x, y = face.coordinate
                q = index.get((x + dx, y + dy))
                if q is not None:
                    cx(anc + i, offset + q)
        for i, face in enumerate(faces):
            c.measure(anc + i, basis,
                      (basis, tuple(offset + q for q in face.support)))
            if i in flags:
                c.measure(flags[i], "Z" if basis == "X" else "X", "flag")


def surface_h(c):
    """Transversal H exchanges CSS families after a quarter-turn relabeling."""
    d = 5
    for q in range(d * d):
        c.gate("H", q)
    for row in range(d // 2):
        for col in range(row, d - 1 - row):
            orbit = [row * d + col]
            for _ in range(3):
                y, x = divmod(orbit[-1], d)
                orbit.append(x * d + d - 1 - y)
            for a, b in zip(orbit, orbit[1:]):
                c.gate("SWAP", a, b)


def extract(c,
            code,
            offset,
            anc,
            *,
            bases="XZ",
            odd=False,
            subset=None,
            flagged_preparation=False,
            surface_flags=False):
    """Fig. 8: ten inner ancillas and separate banks for upper X/Z checks."""
    if code == surface5():
        surface_checks(c, offset, anc, bases, flagged=surface_flags)
        return
    for basis in bases:
        rows = code.hx if basis == "X" else code.hz
        for i, row in enumerate(rows):
            if subset == "inner" and i >= 5 or subset in ("full",
                                                          "short") and i < 5:
                continue
            if subset == "short" and not (basis == "X" and i in (6, 7)):
                continue
            if code.name == "helix_d6" and i == 9 and subset != "full":
                continue  # fifth upper generator is redundant (Table I)
            if code.name == "helix_d3" and i == 4:
                continue
            if code.name == "helix_d6" and i < 5 and (bases == "XZ" or
                                                      flagged_preparation):
                if basis == bases[0]:
                    inner_check(c, offset + 4 * i, anc + 2 * i, odd)
                continue
            data = [offset + j for j in row]
            if len(data) == 8:
                shor_check(c, data,
                           anc + 4 * ((i - 5) % 4) + 16 * (basis == "Z"), basis)
            else:
                # One ancilla for d=3 checks and the one-basis d=6 preparation.
                c.gate("R", anc)
                if basis == "X":
                    c.gate("H", anc)
                for q in data:
                    c.gate("CX", *((anc, q) if basis == "X" else (q, anc)))
                c.measure(anc, basis, (basis, tuple(data)))


def inner_check(c, start, anc, odd):
    # Fig. 8a/b. SWAPs are permutations. Outcome-controlled Paulis are
    # deferred into the classical frame recovered from noiseless flows.
    a, b, d, e = [start + (i + 2 * odd) % 4 for i in range(4)]
    x, z = anc, anc + 1
    c.gate("R", x)
    c.gate("R", z)
    c.gate("H", x)
    for control, target in ((a, z), (x, b), (b, z), (x, a), (d, z), (x, e),
                            (z, e), (d, x)):
        c.gate("CX", control, target)
    c.gate("SWAP", d, x)
    c.gate("SWAP", e, z)
    c.measure(x, "X", ("X", tuple(range(start, start + 4))))
    c.measure(z, "Z", ("Z", tuple(range(start, start + 4))))


def shor_check(c, data, anc, basis):
    # Fig. 8c for X. Hadamard-dualize the circuit for Z.
    def cx(a, b):
        c.gate("CX", *((a, b) if basis == "X" else (b, a)))

    for i in range(4):
        c.gate("R", anc + i)
        if (i == 0) == (basis == "X"):
            c.gate("H", anc + i)
    for a, b in ((0, 1), (0, 2), (1, 3)):
        cx(anc + a, anc + b)
    for i, q in enumerate(data):
        cx(anc + i % 4, q)
    for a, b in ((0, 3), (1, 2), (0, 1)):
        cx(anc + a, anc + b)
    for i in range(4):
        c.measure(anc + i, basis if i == 0 else ("Z" if basis == "X" else "X"),
                  (basis, tuple(data)) if i == 0 else "flag")


def native(c, name, offset, anc):
    """Fig. 4 automorphisms and Fig. 5 flagged fold-transversal phase."""

    def g(op, *q):
        c.gate(op, *(offset + j for j in q))

    if name in ("swap", "cxswap"):
        # Products of permutations in Fig. 4 act right-to-left.
        if name == "swap":
            for a, b in ((1, 3), (3, 4), (0, 1)):
                for j in range(4):
                    g("SWAP", 4 * a + j, 4 * b + j)
        for i in range(0, 20, 4):
            if name == "cxswap":
                g("SWAP", i, i + 3)
            g("SWAP", i, i + 2)
    elif name == "hhswap":
        for i in range(20):
            g("H", i)
    elif name == "cz":
        for i in range(20):
            g("S_DAG" if i % 4 in (0, 3) else "S", i)
        for i in helix(6).lz[1]:  # Appendix A residual logical Z1
            g("Z", i)
    elif name == "ss":
        for a, b in ((8, 19), (9, 17), (10, 18), (11, 16)):
            g("CZ", a, b)
        for a, b in ((0, 1), (4, 5), (12, 14)):
            u, v = offset + a, offset + b
            c.gate("R", anc)
            c.gate("R", anc + 1)
            c.gate("H", anc + 1)
            for op, i, j in (("CX", u, anc), ("CX", anc + 1, v), ("CZ", u, v),
                             ("CZ", u, anc + 1), ("CX", u, anc), ("CX", anc + 1,
                                                                  v)):
                c.gate(op, i, j)
            c.measure(anc, "Z", "flag")
            c.measure(anc + 1, "X", "flag")
        for i in (2, 3, 6, 7, 13, 15):
            g("S", i)
        for row in helix(6).lz:
            for i in row:
                g("Z", i)
    else:
        raise ValueError(name)
