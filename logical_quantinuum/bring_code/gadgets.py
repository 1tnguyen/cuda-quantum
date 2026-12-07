# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Native gate and check realizations for Brown et al., arXiv:2612.02257v1."""
from functools import cache

import stim

from .architecture import LOGICAL_X, LOGICAL_Z, REFLECTIONS, X_CHECKS, Z_CHECKS


def pauli(axis, support):
    """Place one of the Table 2 or 3 operators in the physical reference frame."""
    p = stim.PauliString(30)
    for q in support:
        p[q] = axis
    return p


CHECKS = tuple(
    pauli(axis, row)
    for axis, rows in (("X", X_CHECKS), ("Z", Z_CHECKS))
    for row in rows)


def native_gate(symbol, layout):
    """Emit physical pulses and carry the updated reference-to-carrier map."""
    gates = []
    if symbol in REFLECTIONS:
        if symbol == "h":
            gates.extend(("H", q) for q in layout)
        return gates, tuple(layout[i] for i in REFLECTIONS[symbol])
    if symbol not in ("s", "S"):
        raise ValueError(f"unknown origami gate {symbol!r}")
    # S versus S-dagger on the six fixed points is fixed by the signed logical
    # action (Table 4). The other 24 data ions receive twelve two-qubit gates.
    for i, j in enumerate(REFLECTIONS["h"]):
        if i < j:
            gates.append(("CZ", layout[i], layout[j]))
        elif i == j:
            inverse = (i in (1, 10, 20)) != (symbol == "S")
            gates.append(("S_DAG" if inverse else "S", layout[i]))
    return gates, layout


@cache
def physical_action(symbol):
    """Tableau in reference coordinates, including geometric permutations."""
    circuit = stim.Circuit()
    layout = tuple(range(30))
    gates, mapped = native_gate(symbol, layout)
    circuit.append("I", [29])
    for gate, *targets in gates:
        circuit.append(gate, targets)
    for q, v in enumerate(mapped):
        if q < v:
            circuit.append("SWAP", [q, v])
    return circuit.to_tableau()


@cache
def logical_action(symbol):
    """Restrict a physical Clifford to the signed eight-logical codespace."""
    xs = [pauli("X", r) for r in LOGICAL_X]
    zs = [pauli("Z", r) for r in LOGICAL_Z]
    state = stim.TableauSimulator()
    state.set_state_from_stabilizers([*CHECKS, *zs])

    def restrict(p):
        evolved = physical_action(symbol)(p)
        image = stim.PauliString(8)
        representative = stim.PauliString(30)
        for i, (x, z) in enumerate(zip(xs, zs)):
            has_x, has_z = not evolved.commutes(z), not evolved.commutes(x)
            if has_x:
                representative *= x
            if has_z:
                representative *= z
            if has_x and has_z:
                representative *= 1j
            image[i] = ("I", "X", "Z", "Y")[has_x + 2 * has_z]
        sign = state.peek_observable_expectation(evolved * representative)
        if not sign:
            raise ValueError(
                "native Clifford moved an operator outside the code")
        return sign * image

    return stim.Tableau.from_conjugated_generators(xs=list(map(restrict, xs)),
                                                   zs=list(map(restrict, zs)))


def full_round(layout):
    """Measure Z then X, using five collision-free CNOT layers per family."""
    gates = [("R", a) for a in range(30, 52)]
    gates.extend(("H", a) for a in range(30, 41))
    for basis, rows in (("Z", Z_CHECKS), ("X", X_CHECKS)):
        for layer in zip(*rows, strict=True):
            for i, q in enumerate(layer):
                a = (30 if basis == "X" else 41) + i
                pair = (a, layout[q]) if basis == "X" else (layout[q], a)
                gates.append(("CX", *pair))
    gates.extend(("H", a) for a in range(30, 41))
    gates.extend(("M", a) for a in range(30, 52))
    return gates


@cache
def automorphisms():
    """Return one reflection word for each of the 120 virtual permutations."""
    identity = tuple(range(30))
    words = {identity: ""}
    pending = [identity]
    for layout in pending:
        for symbol in "abc":
            child = tuple(layout[i] for i in REFLECTIONS[symbol])
            if child not in words:
                words[child] = words[layout] + symbol
                pending.append(child)
    return tuple(words.values())


@cache
def canonical_recoveries():
    """Dual Pauli strings change one stabilizer sign and commute with all logicals.

    These known Pauli-frame updates make the reference sector canonical after
    preparation and full rounds. Applying them as noise-free single-ion Paulis
    is equivalent under the example's exclusively two-qubit depolarizing noise.
    """
    result = []
    for checks, logicals, action in ((X_CHECKS, LOGICAL_X, "ZC"),
                                     (Z_CHECKS, LOGICAL_Z, "XC")):
        basis = {}
        for i, row in enumerate(checks + logicals):
            a, b = sum(1 << q for q in row), 1 << i
            for q in sorted(basis):
                if a >> q & 1:
                    a ^= basis[q][0]
                    b ^= basis[q][1]
            pivot = (a & -a).bit_length() - 1
            if pivot < 0:
                raise ValueError("dependent Bring check/logical basis")
            basis[pivot] = a, b
        for i in range(len(checks)):
            support = 0
            for q in sorted(basis, reverse=True):
                a, b = basis[q]
                if ((b >> i) ^ (a & support).bit_count()) & 1:
                    support |= 1 << q
            result.append(
                (action, tuple(q for q in range(30) if support >> q & 1)))
    return tuple(result)


@cache
def _spans():
    """Map a physical stabilizer mask to its independent Table 2 generators."""
    spans = []
    for family in (X_CHECKS, Z_CHECKS):
        span = {0: 0}
        for i, row in enumerate(family):
            mask = sum(1 << q for q in row)
            span.update({k ^ mask: v | (1 << i) for k, v in span.items()})
        spans.append(span)
    return spans


def preceding_checks(p):
    """Expand an incoming check in the preceding measured stabilizer basis."""
    masks = [
        sum(1 << i
            for i, bit in enumerate(bits)
            if bit)
        for bits in p.to_numpy()
    ]
    indices = [
        11 * j + i
        for j, mask in enumerate(masks)
        for i in range(11)
        if _spans()[j][mask] >> i & 1
    ]
    product = stim.PauliString(30)
    for i in indices:
        product *= CHECKS[i]
    if product != p:
        raise ValueError(f"native action changes the reference codespace: {p}")
    return indices
