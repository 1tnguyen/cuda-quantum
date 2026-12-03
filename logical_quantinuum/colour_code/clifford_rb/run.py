# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Two-qubit colour-code randomized benchmarking from Figure 5.

Ali Lavasani et al., “Quantum error correction well below the color code
threshold” (2026). https://arxiv.org/abs/2610.24077

From the repository root:
    python3 -m logical_quantinuum.colour_code.clifford_rb.run --length 69 --shots 128
"""
import cudaq

# Support both direct script execution and python -m.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "logical_quantinuum.colour_code.clifford_rb"

from ..architecture import ColourCode, configure_decoder, decoder_noise
from ..execution import configured_decoder, set_target, shot_noise
from ..device import colour_device

@cudaq.kernel
def apply_native(q: cudaq.qview, op: int):
    if op == 0:
        h(q[0])
    elif op == 1:
        h(q[1])
    elif op == 2:
        s(q[0])
    elif op == 3:
        s(q[1])
    elif op == 4:
        x.ctrl(q[0], q[1])
    elif op == 5:
        h(q)
        x.ctrl(q[0], q[1])
        h(q)
    elif op == 6:
        x(q[0])
    elif op == 7:
        x(q[1])
    elif op == 8:
        z(q[0])
    else:
        z(q[1])


@cudaq.kernel
def benchmark(gates: list[int], clifford_ends: list[int]) -> tuple[bool, bool]:
    """Apply the sampled two-qubit Cliffords and their recovery, then measure.

    On the host, sequence() in cliffords.py accumulates the product of the
    sampled Cliffords, calls total.inverse(), and appends the native gates
    for that inverse to gates. Each clifford_ends entry is an exclusive end
    index. The final loop iteration therefore executes the recovery gates
    in gates[clifford_ends[-2]:clifford_ends[-1]], returning an ideal shot
    to |00>.
    """
    q = cudaq.qvector(2)
    start = 0
    for i in range(len(clifford_ends)):
        for j in range(start, clifford_ends[i]):
            apply_native(q, gates[j])
        start = clifford_ends[i]
        # Extract after every seven sampled Cliffords, then measure immediately
        # after the final recovery Clifford.
        if (i + 1) % 7 == 0 and i + 1 < len(clifford_ends):
            cudaq.idle(q[0], q[1])
    return mz(q[0]), mz(q[1])


def benchmark_device(distance):
    return colour_device(distance, blocks=2)


def run(distance, circuit, shots, p, seed, *, backend=None):
    if distance not in (1, 3, 5) or shots < 1 or not 0 <= p <= .75:
        raise ValueError(
            "require distance 1, 3 or 5, positive shots and 0 <= p <= .75")
    set_target(backend, distance, 2, p)
    cudaq.set_random_seed(seed)
    arguments = (circuit.gates, circuit.clifford_ends)
    if distance == 1:
        # Bare baseline: run the Clifford sequence directly on two physical qubits.
        results = cudaq.run(benchmark, *arguments, shots_count=shots, noise_model=shot_noise(p))
    else:
        architecture = ColourCode(distance, blocks=2)
        setup = configure_decoder(benchmark, *arguments, architecture=architecture,
                                  noise_model=decoder_noise(p))
        with configured_decoder(setup.config):
            results = cudaq.run(setup.kernel, shots_count=shots, noise_model=shot_noise(p))
    if len(results) != shots or any(len(pair) != 2 for pair in results):
        raise RuntimeError("expected two logical bits per shot")
    # The ideal recovery gives 00. Either bit set counts as one failed shot.
    return sum(any(pair) for pair in results)


def main():
    from .compare import run_sweep

    run_sweep(run)


if __name__ == "__main__":
    main()
