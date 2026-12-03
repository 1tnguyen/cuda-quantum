# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Figure 2: compile each imported two-slot Clifford over the Fig. 4–5 gates."""
from functools import lru_cache
import heapq
import stim

from ..gadgets import Schedule, native

NATIVE = {
    "swap": "SWAP 0 1",
    "cxswap": "CX 0 1\nSWAP 0 1",
    "hhswap": "H 0 1\nSWAP 0 1",
    "cz": "CZ 0 1",
    "ss": "S 0 1"
}


def key(t):
    return tuple(bytes(a) for a in t.to_numpy()[:4])


@lru_cache(None)
def lookup(bare=False):
    """Dijkstra on Sp(4,2). Minimize costly gates, then word length."""
    identity = stim.Tableau(2)
    start = key(identity)
    words = {start: ((), identity)}
    best = {start: (0, 0)}
    queue = [(0, 0, start)]
    words_by_gate = NATIVE
    if bare:
        words_by_gate = {
            name: name
            for name in ("H 0", "H 1", "S 0", "S 1", "CX 0 1", "CX 1 0")
        }
    generators = {
        name: stim.Tableau.from_circuit(stim.Circuit(circuit + "\nI 1"))
        for name, circuit in words_by_gate.items()
    }
    while queue:
        phases, length, k = heapq.heappop(queue)
        if best[k] != (phases, length):
            continue
        path, t = words[k]
        for name, g in generators.items():
            new = t.then(g)
            costly = name.startswith("CX") if bare else name == "ss"
            costs = (phases + costly, length + 1)
            dest = key(new)
            if dest not in best or costs < best[dest]:
                words[dest] = (path + (name,), new)
                best[dest] = costs
                heapq.heappush(queue, (*costs, dest))
    if len(words) != 720:
        raise RuntimeError("Fig. 4–5 generators must span Sp(4,2)")
    return words


def schedule_cliffords(operations, fabric, syndrome_round, *, bare=False):
    t = stim.Tableau(2)
    for action, slots in operations:
        if action != "idle":
            gate = "S_DAG" if action == "sdg" else action.upper()
            t.append(stim.Tableau.from_named_gate(gate), slots)
            continue
        if slots == (1,):
            continue
        if slots != (0,):
            raise ValueError("expected one Clifford boundary on slot zero")
        path, implemented = lookup(bare)[key(t)]
        c = Schedule()
        for name in path:
            if bare:
                op, *targets = name.split()
                c.gate(op, *map(int, targets))
            else:
                native(c, name, 0, fabric.code.n)
            if name == "ss":
                fabric.add(c)
                syndrome_round()
                c = Schedule()
        correction = implemented.inverse().then(t).to_pauli_string()
        for i in range(2):
            for op, row in (("X", fabric.code.lx[i]), ("Z", fabric.code.lz[i])):
                if correction[i] in ((1, 2) if op == "X" else (2, 3)):
                    for q in row:
                        c.gate(op, q)
        fabric.add(c)
        t = stim.Tableau(2)
    if t != stim.Tableau(2):
        raise ValueError("unclosed Clifford at end of kernel")
