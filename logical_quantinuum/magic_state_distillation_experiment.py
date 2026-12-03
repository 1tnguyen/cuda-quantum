# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""15-to-1 T-state distillation with a per-attempt detector error model.

One attempt consumes 15 independently noisy raw states. Four initialize the
check rows and eleven drive teleported Pauli-product rotations. A raw state
is |T> = T|+> with probability 1-p and Z|T> with probability p. All Clifford
operations, resets, measurements and classical feed-forward are ideal. Using
bare qubits for the five rows isolates the effect of raw-state preparation noise.

The four final X checks D0..D3 are zero on an ideal attempt. Random injection
outcomes choose S corrections inside the kernel. With either outcome, a Z
fault on the consumed state leaves a Z on the rotation's entire support.
Those errors commute through subsequent corrected rotations and compose by
XOR. A Z on output row 4 flips L0, measured here by an ideal destructive
T-basis verification. A consumer can keep row 4 from
distill() when its returned syndrome is zero.

For example, a raw fault on rotation support (0, 1, 4) contributes the single
correlated event D0 D1 L0. The DEM describes all attempts. Postselect D=0
to compute the conditional output error
P(L0=1 | D=0) = P(L0=1, D=0) / P(D=0). Conditioning correlates the input
faults. If a fault can change the branch taken and its effect depends on that
branch, one alternative is to propagate the joint distribution of the branch,
checks and output through each measurement. Coherent raw-state errors would
also require a quantum noise model beyond these independent Pauli events.

    python3 logical_quantinuum/magic_state_distillation_experiment.py --dem factory.dem

The circuit follows Litinski, https://doi.org/10.22331/q-2019-03-05-128.
"""

import argparse
from collections import Counter
from pathlib import Path

import cudaq
import numpy as np
import stim
from cudaq.logical.protocols import FIFTEEN_TO_ONE_ROTATION_SUPPORTS

# Collect each supported parity onto its highest-index row.
ROTATION_MASKS = [
    sum(1 << row
        for row in support)
    for support in FIFTEEN_TO_ONE_ROTATION_SUPPORTS
]
PIVOTS = [max(support) for support in FIFTEEN_TO_ONE_ROTATION_SUPPORTS]


@cudaq.kernel
def raw_t(q: cudaq.qubit, faulty: bool):
    h(q)
    t(q)
    if faulty:
        z(q)


@cudaq.kernel
def collect_parity(rows: cudaq.qview, mask: int, pivot: int):
    for row in range(pivot):
        if (mask >> row) & 1:
            x.ctrl(rows[row], rows[pivot])


@cudaq.kernel
def distill(rows: cudaq.qview, faults: int) -> int:
    """Start with five zeroed rows, return the syndrome and leave row 4 live."""
    for row in range(4):
        raw_t(rows[row], ((faults >> row) & 1) != 0)
    h(rows[4])
    raw = cudaq.qubit()
    for i in range(len(ROTATION_MASKS)):
        reset(raw)
        raw_t(raw, ((faults >> (4 + i)) & 1) != 0)
        pivot = PIVOTS[i]
        mask = ROTATION_MASKS[i]
        collect_parity(rows, mask, pivot)
        x.ctrl(rows[pivot], raw)
        # A 0 teleports T onto the parity. A 1 teleports T-dagger, corrected by S.
        if mz(raw):
            s(rows[pivot])
        collect_parity(rows, mask, pivot)

    # The odd row carries T-dagger|+>. S converts it to T|+>.
    s(rows[4])
    syndrome = 0
    for row in range(4):
        if mx(rows[row]):
            syndrome += 1 << row
    return syndrome


@cudaq.kernel
def verify_attempt(faults: int) -> tuple[int, bool]:
    rows = cudaq.qvector(5)
    syndrome = distill(rows, faults)
    t.adj(rows[4])
    h(rows[4])
    return syndrome, mz(rows[4])


def detector_error_model(p):
    """Propagate one independent Z fault per raw state to the five final bits."""
    model = stim.DetectorErrorModel()
    for support in ((0,), (1,), (2,), (3,), *FIFTEEN_TO_ONE_ROTATION_SUPPORTS):
        targets = [
            stim.target_relative_detector_id(row)
            if row < 4 else stim.target_logical_observable_id(0)
            for row in support
        ]
        model.append('error', p, targets)
    return model


def exact_rates(model):
    """Convolve independent DEM events on 16 syndromes and two output values."""
    distribution = np.zeros(32)
    distribution[0] = 1.
    states = np.arange(32)
    for event in model:
        p, = event.args_copy()
        flip = 0
        for target in event.targets_copy():
            bit = 4 if target.is_logical_observable_id() else target.val
            flip ^= 1 << bit
        distribution = (1 - p) * distribution + p * distribution[states ^ flip]
    accepted = distribution[0] + distribution[16]
    return accepted, distribution[16] / accepted


def run(shots, p, seed):
    cudaq.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    # Each bit selects a physical Z on its raw input. Group identical masks
    # so the simulator can execute multiple independent shots of one circuit.
    raw_faults = rng.random((shots, 15)) < p
    masks = raw_faults @ (1 << np.arange(15))
    accepted = wrong = 0
    for mask, count in Counter(masks.tolist()).items():
        for syndrome, output_error in cudaq.run(verify_attempt,
                                                mask,
                                                shots_count=count):
            if syndrome == 0:
                accepted += 1
                wrong += int(output_error)
    return accepted, wrong


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', type=int, default=1000)
    parser.add_argument('--p',
                        type=float,
                        default=0.05,
                        help='independent Z-error probability per raw T state')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dem',
                        type=Path,
                        help='write the one-attempt Stim DEM')
    parser.add_argument('--emulate',
                        action='store_true',
                        help='use the local Quantinuum Helios-1SC emulator')
    args = parser.parse_args()
    if args.shots < 1 or not 0 <= args.p <= 1 or args.seed < 0:
        parser.error(
            'require positive shots, 0 <= p <= 1 and a nonnegative seed')
    model = detector_error_model(args.p)
    if args.dem:
        model.to_file(str(args.dem))
    acceptance, output_error = exact_rates(model)
    if args.emulate:
        cudaq.set_target('quantinuum', machine='Helios-1SC', emulate=True)
    else:
        cudaq.set_target('qpp-cpu')
    accepted, wrong = run(args.shots, args.p, args.seed)
    print(f'Raw T-state error probability {args.p:g}')
    print(
        f'Accepted {accepted}/{args.shots} attempts (DEM probability {acceptance:.6g})'
    )
    if accepted:
        print(
            f'Wrong outputs {wrong}/{accepted} accepted (DEM conditional error {output_error:.6g})'
        )
    else:
        print(
            f'No accepted output to verify (DEM conditional error {output_error:.6g})'
        )
