# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Noiseless codespace reference for the signed steering and feed-forward circuits.

The eight data wires here represent logical qubits. The extra two represent a
logical resource and parity meter. This reference tests coherent evolution and
branch signs independently of the physical faults and decoder.
"""
import math

import cudaq
import stim

from .architecture import PORT_PHASES
from .gadgets import logical_action


@cudaq.kernel
def inject(port: cudaq.qubit, resource: cudaq.qubit, meter: cudaq.qubit,
           angle: float) -> bool:
    """Teleport a phase using a joint ZZ measurement and an X resource readout."""
    reset(resource)
    reset(meter)
    h(resource)
    rz(angle, resource)
    x.ctrl(port, meter)
    x.ctrl(resource, meter)
    parity_bit = mz(meter)
    h(resource)
    if mz(resource):
        z(port)
    return parity_bit


@cudaq.kernel
def reference(gates: list[int], left: list[int], right: list[int], word: int,
              prep_x: bool, measure_x: bool) -> int:
    """Execute signed native Cliffords and teleport every resource onto port 4."""
    q = cudaq.qvector(8)
    resource = cudaq.qubit()
    meter = cudaq.qubit()
    for i in range(8):
        if (word >> i) & 1:
            x(q[i])
        if prep_x:
            h(q[i])
    branch = 0
    for i in range(len(gates)):
        gate = gates[i]
        if gate == 0:
            h(q[left[i]])
        elif gate == 1:
            s(q[left[i]])
        elif gate == 2:
            x.ctrl(q[left[i]], q[right[i]])
        else:
            # left is a signed number of pi/4 rotations. right selects a
            # teleported correction (T or its proxy) or a Pauli frame update
            # (a fixed S injection in the Toffoli steering circuit).
            angle = left[i] * math.pi / 4.0
            outcome = inject(q[4], resource, meter, angle)
            if right[i] == 1:
                branch = 2 * branch
                if outcome:
                    branch += 1
                    second = inject(q[4], resource, meter, 2.0 * angle)
                    if second and (left[i] == 1 or left[i] == -1):
                        z(q[4])
            elif outcome:
                z(q[4])
    output = branch << 8
    for i in range(8):
        if measure_x:
            h(q[i])
        if mz(q[i]):
            output += 1 << i
    return output


def instructions(schedule):
    """Lower each contiguous word to the signed logical action of its physical gadgets."""
    gates, left, right = [], [], []
    for token in schedule:
        if token in PORT_PHASES:
            angle, correction = PORT_PHASES[token]
            gates.append(3)
            left.append(angle)
            right.append(int(correction))
            continue
        clifford = stim.Tableau(8)
        for symbol in token.replace("(", "").replace(")", ""):
            clifford = clifford.then(logical_action(symbol))
        for inst in clifford.to_circuit():
            kind = {"H": 0, "S": 1, "CX": 2}[inst.name]
            ions = [v.value for v in inst.targets_copy()]
            stride = 2 if kind == 2 else 1
            for j in range(0, len(ions), stride):
                gates.append(kind)
                left.append(ions[j])
                right.append(ions[j + 1] if kind == 2 else 0)
    return gates, left, right
