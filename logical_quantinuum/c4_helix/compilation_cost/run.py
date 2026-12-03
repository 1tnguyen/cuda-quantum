# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Estimate the Figure 7 compilation costs from imported random CUDA-Q circuits.

Noah Berthusen et al., “Experimental validation of a compact fault-tolerant
architecture for trapped ions” (2026). https://arxiv.org/abs/2609.03194
"""
import argparse
import json
import random
from statistics import mean
import cudaq
import stim
from ..clifford_rb.compiler import key, lookup
from ..fabric import source_ops


@cudaq.kernel
def clifford(width: int, actions: list[int], left: list[int], right: list[int]):
    q = cudaq.qvector(width)
    for i in range(len(actions)):
        if actions[i] == 0:
            h(q[left[i]])
        elif actions[i] == 1:
            s(q[left[i]])
        else:
            x.ctrl(q[left[i]], q[right[i]])
    mz(q)


def uniform_tableau(width, rng):
    """Draw a signed symplectic basis uniformly, one hyperbolic pair at a time."""
    mask = (1 << width) - 1

    def pairing(a, b):
        return (((a & mask) & (b >> width)) ^ ((b & mask) &
                                               (a >> width))).bit_count() % 2

    basis = [1 << i for i in range(2 * width)]

    def draw():
        choice = rng.randrange(1, 1 << len(basis))
        v = 0
        for i, b in enumerate(basis):
            if choice >> i & 1:
                v ^= b
        return v

    def pauli(v):
        p = stim.PauliString(width)
        for i in range(width):
            x = (v >> i) & 1
            z = (v >> (width + i)) & 1
            p[i] = ("IX", "ZY")[z][x]
        p.sign = rng.choice((1, -1))
        return p

    xs, zs = [], []
    while basis:
        x, z = draw(), draw()
        while not pairing(x, z):
            z = draw()
        xs.append(pauli(x))
        zs.append(pauli(z))
        # Project to the symplectic complement; keep an independent basis.
        remaining = {}
        for b in basis:
            v = b ^ (x if pairing(b, z) else 0) ^ (z if pairing(b, x) else 0)
            while v and v.bit_length() in remaining:
                v ^= remaining[v.bit_length()]
            if v:
                remaining[v.bit_length()] = v
        basis = list(remaining.values())
    return stim.Tableau.from_conjugated_generators(xs=xs, zs=zs)


def gates_from_kernel(t):
    width = len(t)
    actions, left, right = [], [], []
    for gate in t.to_circuit():
        gate_id = ("H", "S", "CX").index(gate.name)
        q = [v.value for v in gate.targets_copy()]
        stride = 2 if gate_id == 2 else 1
        for i in range(0, len(q), stride):
            actions.append(gate_id)
            left.append(q[i])
            right.append(q[i + stride - 1])
    imported = [
        (op, qs)
        for op, qs in source_ops(clifford, (width, actions, left, right))
        if op not in ("prepare", "Z")
    ]
    compiled = stim.Circuit()
    for op, qs in imported:
        compiled.append("S_DAG" if op == "sdg" else op.upper(), qs)
    # Include wires on which the synthesis happened to apply the identity.
    compiled.append("I", [width - 1])
    if stim.Tableau.from_circuit(compiled) != t:
        raise ValueError("Quake import changed the sampled Clifford")
    return imported


def native_depth(tableau):
    word, _ = lookup()[key(tableau)]
    # Free permutations, virtual residual Pauli. Adjacent layers of physical
    # one-qubit Cliffords can be composed under the carrier relabeling.
    depth = 0
    singles = False
    for gate in word:
        if gate == "ss":
            depth += int(singles) + 4
            singles = False
        elif gate in ("cz", "hhswap"):
            singles = True
        elif gate not in ("swap", "cxswap"):
            raise ValueError(f"missing native depth for {gate}")
    return depth + int(singles)


def volume(width, operations):
    clocks = {arch: [0] * width for arch in ("surface", "color")}
    ready = [0] * (width // 2)
    accumulated = [stim.Tableau(2) for _ in ready]

    def flush(block):
        ready[block] += native_depth(accumulated[block])
        accumulated[block] = stim.Tableau(2)

    for op, qs in operations:
        blocks = tuple(q // 2 for q in qs)
        for arch, ticks in clocks.items():
            depth = 4 if arch == "surface" and op in ("s", "sdg") else 1
            finish = depth + max(ticks[q] for q in qs)
            for q in qs:
                ticks[q] = finish
        if len(set(blocks)) == 1:
            gate = stim.Tableau.from_named_gate("S_DAG" if op ==
                                                "sdg" else op.upper())
            accumulated[blocks[0]].append(gate, [q % 2 for q in qs])
        else:
            if op != "cx":
                raise ValueError(f"unsupported interblock gate {op}")
            for b in blocks:
                flush(b)
            end = max(ready[b] for b in blocks) + 2
            for b in blocks:
                ready[b] = end
    for block in range(len(ready)):
        flush(block)
    return {
        "helix": max(ready) * 20 * len(ready),
        "surface": max(clocks["surface"]) * 25 * width,
        "color": max(clocks["color"]) * 19 * width
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, default=(2, 10, 18))
    parser.add_argument("--circuits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=260903194)
    args = parser.parse_args()
    if args.circuits < 1 or any(w < 2 or w % 2 for w in args.widths):
        parser.error(
            "use positive circuit counts and even widths of at least two")
    rng = random.Random(args.seed)
    rows = []
    for w in args.widths:
        runs = [
            volume(w, gates_from_kernel(uniform_tableau(w, rng)))
            for _ in range(args.circuits)
        ]
        rows.append({
            "width": w,
            "mean_volume": {
                name: mean(run[name] for run in runs) for name in runs[0]
            }
        })
    print(json.dumps(vars(args) | {"runs": rows}))


if __name__ == "__main__":
    main()
