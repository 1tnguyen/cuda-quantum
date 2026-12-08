# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Colour-code memory in Figure 1 and Table 1. --shots counts shots per eigenstate.

Ali Lavasani et al., “Quantum error correction well below the color code
threshold” (2026). https://arxiv.org/abs/2610.24077
"""
from math import sqrt

import cudaq
import cudaq.logical as cql

# Support both direct script execution and python -m.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "logical_quantinuum.colour_code.memory"

from ..architecture import ColourCode, configure_decoder, decoder_noise
from ..execution import configured_decoder, set_target, shot_noise

Z_BASIS, X_BASIS, Y_BASIS = range(3)
BASIS_INDEX = {"Z": Z_BASIS, "X": X_BASIS, "Y": Y_BASIS}


def memory(rounds: int, basis: int, minus: bool):
    """Store one logical Pauli eigenstate as in Lavasani et al., Figure 1 and Table 1.

    Starting from logical |0>, prepare the eigenstate selected by `basis`
    and `minus`. The +1 and -1 states are |0> and |1> for Z, |+> and |->
    for X, and |+i> and |-i> for Y. Setting `minus=True` selects -1.

    Each logical idle lowers to one SWAP-superdense round measuring the X
    and Z face checks. The paper uses 20 rounds. Undo the basis rotation
    and measure logical Z to read out the original Pauli observable. The
    decoded bit is False for +1 and True for -1, so a memory error occurs
    when the returned bit differs from `minus`.
    """

    @cql.program(name="memory")
    def store() -> bool:
        q = cql.prepare_zero()
        if minus:
            q = cql.x(q)
        if basis != Z_BASIS:
            q = cql.h(q)
        if basis == Y_BASIS:
            q = cql.s(q)
        for _ in range(rounds):
            q = cql.idle(q, rounds=1)
        if basis == Y_BASIS:
            q = cql.sdg(q)
        if basis != Z_BASIS:
            q = cql.h(q)
        return cql.measure_z(q)

    return cql.compile(store)


def run_state(distance, rounds, basis, minus, shots, p, seed, *, backend=None):
    """Return the number of corrected measurements with the wrong eigenvalue."""
    if distance not in (3, 5, 7) or basis not in BASIS_INDEX:
        raise ValueError("expected distance 3, 5 or 7 and basis X, Y or Z")
    if min(rounds, shots) < 1 or not 0 <= p <= .75:
        raise ValueError("require positive rounds and shots and 0 <= p <= .75")

    set_target(backend, distance, 1, p)
    cudaq.set_random_seed(seed)
    architecture = ColourCode(distance, blocks=1)
    setup = configure_decoder(memory(rounds, BASIS_INDEX[basis], minus),
                              architecture=architecture,
                              noise_model=decoder_noise(p))
    with configured_decoder(setup.config):
        measured = cudaq.run(setup.kernel, shots_count=shots, noise_model=shot_noise(p))
    if len(measured) != shots:
        raise RuntimeError("expected one decoded logical bit per shot")
    return sum(bit != minus for bit in measured)


def memory_rate(failures, shots, rounds):
    """Table 1 rate and one-sigma Wilson interval, pooling counts before scaling."""
    f = failures / shots
    scale = rounds + .5
    center = (failures + .5) / (shots + 1)
    half_width = sqrt(shots * f * (1 - f) + .25) / (shots + 1)
    return dict(failures=failures,
                shots=shots,
                per_cycle=f / scale,
                wilson_68=[(center - half_width) / scale,
                           (center + half_width) / scale])


def main():
    from .compare import run_sweep

    run_sweep(run_state, memory_rate)


if __name__ == "__main__":
    main()
