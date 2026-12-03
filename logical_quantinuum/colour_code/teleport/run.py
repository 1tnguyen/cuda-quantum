# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Teleport the six Pauli eigenstates between triangular colour-code patches.

Colour-code gadgets follow Lavasani et al., arXiv:2610.24077. State
teleportation is an application of those gadgets, with no paper data series.
"""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "logical_quantinuum.colour_code.teleport"

import cudaq
import numpy as np

from ..architecture import ColourCode, configure_decoder, decoder_noise
from ..execution import configured_decoder, set_target, shot_noise

Z, X, Y = range(3)


@cudaq.kernel
def teleport(basis: int, minus: bool) -> tuple[bool, bool, bool]:
    """Return the two Bell measurement bits and the verified receiver sign."""
    q = cudaq.qvector(3)
    if minus:
        x(q[0])
    if basis != Z:
        h(q[0])
    if basis == Y:
        s(q[0])

    h(q[1])
    x.ctrl(q[1], q[2])
    x.ctrl(q[0], q[1])
    h(q[0])
    # Encoded readout uses two sessions for all four Bell outcomes.
    #
    # A,B records --+--> ID 0 --> a,b --> conditional X and Z on C
    #               |
    #               +--> ID 1 --> joint parity --> apply frame --> receiver sign
    # C readout ----------^
    #
    # The frame uses b for Z verification, a for X, and a XOR b for Y.
    a = mz(q[0])
    b = mz(q[1])
    if b:
        x(q[2])
    if a:
        z(q[2])

    # Rotate the chosen verification basis into the receiver's X readout.
    if basis == Z:
        h(q[2])
    if basis == Y:
        s.adj(q[2])
    return a, b, mx(q[2])


def run_state(distance, basis, minus, shots, p, seed, *, backend=None):
    """Run the same teleportation and verification circuit for either encoding."""
    set_target(backend, distance, 3, p)
    cudaq.set_random_seed(seed)
    if distance == 1:
        # Bare baseline: run the teleportation kernel directly on three physical qubits.
        results = cudaq.run(teleport, basis, minus, shots_count=shots, noise_model=shot_noise(p))
    else:
        architecture = ColourCode(distance, blocks=3)
        setup = configure_decoder(teleport, basis, minus, architecture=architecture,
                                  noise_model=decoder_noise(p))
        with configured_decoder(setup.config):
            results = cudaq.run(setup.kernel, shots_count=shots, noise_model=shot_noise(p))
    bits = np.asarray(results, dtype=bool)
    if bits.shape != (shots, 3):
        raise RuntimeError(
            f"expected {shots} teleportation result triples, got {bits.shape}"
        )
    a, b, output = bits.T
    branches = np.bincount(2 * a + b, minlength=4)
    return dict(distance=distance,
                state=("-" if minus else "+") + "ZXY"[basis],
                failures=int((output != minus).sum()),
                shots=shots,
                branches=branches.tolist())


def main():
    from .compare import run_sweep

    run_sweep(run_state)


if __name__ == "__main__":
    main()
