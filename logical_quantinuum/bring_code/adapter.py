# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Detector and branch-observable contract for one isolated reduced adapter."""
import stim

from .architecture import LOGICAL_Z, STEANE_CHECKS
from .gadgets import CHECKS, full_round
from .surgery import merge_round, merge_detectors, split_checks, split_detectors


def adapter_circuit(layout=tuple(range(30))):
    """Measure a joint logical ZZ and split the blocks, followed by a full round.

    Takes a Bring and Steane block on entry. The scratch bank for the final
    full round can reuse the measured adapter, resource, and check ancillas.
    Returns the physical Clifford gates and the absolute indices of each record.
    """
    gates = []
    for q in range(30, 33):
        gates += [("R", q), ("H", q)]
    for _ in range(3):
        gates.extend(merge_round(layout))
    for q in range(30, 40):
        gates += [("H", q), ("M", q)]
    gates.extend(full_round(layout))
    return tuple(gates)


def branch_contract():
    """Record parities for known input syndrome signs and an unknown joint ZZ.

    There are 12 records per merge round (nine checks and three flags), ten
    split X measurements (A then S) and 22 post-split Bring records (X then Z).
    Initial code checks have positive signs in this isolated instrument. A
    circuit prefix must substitute its incoming syndrome frame at these seams.
    """
    detectors = []
    for r in range(3):
        start = 12 * r
        detectors.extend(merge_detectors(start, r))
    edge, post = 36, 46
    detectors.extend(split_detectors(edge))
    for family, i, subset in split_checks():
        if family == "bring":
            detectors.append(tuple(edge + j for j in subset) + (post + i,))
    # The three retained Z signs have more recent witnesses in merge round 3.
    for i in range(11):
        last = (24 + i - 6,) if 6 <= i < 9 else ()
        detectors.append(last + (post + 11 + i,))
    return tuple(detectors), (27, 28, 29)


def verify_adapter():
    """Prove the measurement flows on arbitrary encoded inputs in reference labels."""
    physical = stim.Circuit()
    for gate, *qubits in adapter_circuit():
        physical.append(gate, qubits)

    def x_or_z(axis, support):
        p = stim.PauliString(52)
        for q in support:
            p[q] = axis
        return p

    # Prove V0*V1*V2 measures the input operator, including for random outcomes.
    detectors, branch = branch_contract()
    zz = x_or_z("Z", LOGICAL_Z[4] + (33, 34, 37))
    if not physical.has_flow(stim.Flow(input=zz, measurements=branch)):
        raise ValueError("joint parity lost at merge")
    stabilizers = []
    for p in CHECKS:
        stabilizers.append(p + stim.PauliString(22))
    for axis in ("X", "Z"):
        stabilizers.extend(
            x_or_z(axis, tuple(33 + q for q in row)) for row in STEANE_CHECKS)
    # Prepare the + syndrome sector with arbitrary logical Bring and Steane
    # inputs. Stim's flow solver may use only the initial stabilizer projectors
    # to complete a declared detector, never a logical input/output projector.
    prep = stim.Circuit()
    for p in stabilizers:
        prep.append("MPP", p)
    combined = prep + physical
    n = len(stabilizers)
    for row in detectors:
        # For these instruments each predicted record parity is either +1 or
        # one incoming code check. Verify its sign as well as its support.
        if any(
                combined.has_flow(
                    stim.Flow(measurements=[*init, *(n + i
                                                     for i in row)]))
                for init in ((), *((i,) for i in range(n)))):
            continue
        raise ValueError(f"unverified adapter detector on records {row}")
    return len(detectors)
