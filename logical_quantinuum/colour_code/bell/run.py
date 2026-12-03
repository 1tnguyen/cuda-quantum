# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Prepare a logical Bell pair on two triangular colour-code patches.

The code and gadgets follow Ali Lavasani et al., “Quantum error correction
well below the color code threshold” (2026). https://arxiv.org/abs/2610.24077
"""

import cudaq
import numpy as np

# Support both direct script execution and python -m.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "logical_quantinuum.colour_code.bell"

from ..architecture import ColourCode, configure_decoder, decoder_noise
from ..execution import configured_decoder, set_target, shot_noise


@cudaq.kernel
def bell() -> tuple[bool, bool]:
    """Prepare logical Φ+ and read both patches in the Z basis."""
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    return mz(q[0]), mz(q[1])


def sample(kernel, arguments, distance, p, shots, seed, *, backend=None):
    set_target(backend, distance, 2, p)
    cudaq.set_random_seed(seed)
    if distance == 1:
        # Bare baseline: run the kernel directly on two physical qubits.
        measured = cudaq.run(kernel, *arguments, shots_count=shots, noise_model=shot_noise(p))
    else:
        architecture = ColourCode(distance, blocks=2)
        setup = configure_decoder(kernel, *arguments, architecture=architecture,
                                  noise_model=decoder_noise(p))
        with configured_decoder(setup.config):
            measured = cudaq.run(setup.kernel, shots_count=shots, noise_model=shot_noise(p))
    bits = np.asarray(measured, dtype=bool)
    if bits.shape != (shots, 2):
        raise RuntimeError("expected two decoded logical bits per shot")
    return bits


def main():
    from .compare import run_sweep

    run_sweep(bell, sample)


if __name__ == "__main__":
    main()
