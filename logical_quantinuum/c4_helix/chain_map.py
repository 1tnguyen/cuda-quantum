# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Depth-two Fig. 3 interface, independently synthesized for our carrier order."""

# Rows are control-surface index, target-Helix index. The paper reports the
# depth and logical action. Its physical edge list is unspecified. We solved
# the CSS pairing constraints below over GF(2) with degree <= 2 on each side,
# then two-colored the bipartite edges into disjoint CNOT layers.
LAYERS = (
    ((5, 10), (10, 9), (11, 8), (12, 0), (13, 1), (14, 2), (15, 5), (16, 3),
     (17, 11), (18, 7), (19, 4), (20, 6), (21, 12), (22, 15), (23, 17), (24,
                                                                         16)),
    ((11, 11), (12, 1), (13, 0), (14, 3), (15, 16), (16, 2), (17, 8), (18, 5),
     (19, 6), (20, 17), (21, 15), (22, 12), (23, 19), (24, 18)),
)


def check_map(control, target):
    for layer in LAYERS:
        left, right = zip(*layer)
        if any(not 0 <= q < control.n for q in left) or any(
                not 0 <= q < target.n for q in right):
            raise ValueError("chain-map edge lies outside its code block")
        if len(set(left)) != len(left) or len(set(right)) != len(right):
            raise ValueError("chain-map layer contains a carrier collision")
    # Pair every propagated X check/logical on A with every Z check/logical
    # on B. Only the chosen logical-X/logical-Z pair may anticommute. This
    # simultaneously verifies the dual Z propagation back to the control.
    for i, x in enumerate((*control.hx, *control.lx)):
        for j, z in enumerate((*target.hz, *target.lz)):
            parity = sum(
                a in x and b in z for layer in LAYERS for a, b in layer) % 2
            if parity != int(i == len(control.hx) and j == len(target.hz)):
                raise ValueError(f"incorrect chain map on CSS pair {i},{j}")


def append_cnot(schedule, control, target):
    check_map(control, target)
    for layer in LAYERS:
        for a, b in layer:
            schedule.gate("CX", a, control.n + b)
