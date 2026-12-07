# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compose origami Clifford layers, syndrome histories and terminal observables."""
import stim

from .compiler import PathCompiler, PathTrace
from .gadgets import CHECKS, full_round, native_gate, physical_action, preceding_checks


def compile_mirror(layers, p):
    """Follow the changing stabilizer frame and decode the final eight-bit block."""
    compiler = PathCompiler(p, scale=None, cap=100, final_cap=100, order=50)
    path = PathTrace()
    compiler.clifford(path,
                      [("R", q) for q in path.layout] + full_round(path.layout))
    # Initial X measurements project |0>^30; only the eleven Z signs are known.
    path.detectors.extend((i,) for i in range(11, 22))
    previous = 0
    for word in layers:
        gates = []
        transform = stim.Tableau(30)
        for symbol in word:
            pulses, path.layout = native_gate(symbol, path.layout)
            gates.extend(pulses)
            transform = transform.then(physical_action(symbol))
        start = path.records
        compiler.clifford(path, gates + full_round(path.layout))
        inverse = transform.inverse()
        for i, check in enumerate(CHECKS):
            path.detectors.append(
                tuple(previous + j for j in preceding_checks(inverse(check))) +
                (start + i,))
        previous = start
    incoming = [(previous + 11 + i,) for i in range(11)]
    compiler.readout(path, "Z", incoming)
    return compiler.finish()
