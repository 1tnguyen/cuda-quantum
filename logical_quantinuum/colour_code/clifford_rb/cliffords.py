# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Uniform signed two-qubit Cliffords and a shortest-entangler native synthesis."""
from functools import cache
from heapq import heappop, heappush
from typing import NamedTuple

import stim


class CliffordSequence(NamedTuple):
    gates: list[int]
    clifford_ends: list[int]


def symplectic(tableau):
    return tuple(a.tobytes() for a in tableau.to_numpy()[:4])


@cache
def representatives():
    # Minimize physical entanglers first. SWAP is a change of wire names.
    names = ("H 0", "H 1", "S 0", "S 1", "CX 0 1", "CX 1 0", "SWAP 0 1")
    generators = [
        stim.Tableau.from_circuit(stim.Circuit("I 1\n" + name))
        for name in names
    ]
    identity = stim.Tableau(2)
    start = symplectic(identity)
    words = {start: ((), identity)}
    costs = {start: (0, 0)}
    queue = [(0, 0, start)]
    while queue:
        cx, length, key = heappop(queue)
        if (cx, length) != costs[key]:
            continue
        word, current = words[key]
        for gate, generator in enumerate(generators):
            result = current.then(generator)
            k = symplectic(result)
            cost = cx + (gate in (4, 5)), length + 1
            if k not in costs or cost < costs[k]:
                costs[k] = cost
                words[k] = (*word, gate), result
                heappush(queue, (*cost, k))
    if len(words) != 720:
        raise RuntimeError("incomplete two-qubit symplectic group")
    return words


def sequence(length, rng) -> CliffordSequence:
    """Draw m independent Cliffords, append the signed inverse, and retain the end of each word."""
    if length < 1:
        raise ValueError("sequence length must be positive")
    words = representatives()
    elements = tuple(words.values())
    total = stim.Tableau(2)
    instructions = []
    ends = []
    swapped = False
    for i in range(length + 1):
        if i < length:
            word, representative = elements[rng.integers(720)]
            pauli = stim.PauliString([int(rng.integers(4)) for _ in range(2)])
            total = total.then(representative).then(pauli.to_tableau())
        else:
            inverse = total.inverse()
            word, representative = words[symplectic(inverse)]
            pauli = representative.inverse().then(inverse).to_pauli_string()
        for gate in word:
            if gate == 6:
                swapped = not swapped
            else:
                instructions.append(gate ^ int(swapped))
        for q in range(2):
            wire = q ^ int(swapped)
            if pauli[q] in (1, 2):
                instructions.append(6 + wire)  # X
            if pauli[q] in (2, 3):
                instructions.append(8 + wire)  # Z
        ends.append(len(instructions))
    # A final wire exchange preserves the benchmark's |00> success condition.
    return CliffordSequence(instructions, ends)
