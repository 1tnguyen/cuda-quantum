# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Predict Bell infidelity from gate probes and compare it with measured parities.

This study extends the colour-code experiments and uses the two-qubit Clifford
RB data in Figure 5 of Ali Lavasani et al., “Quantum error correction well
below the color code threshold” (2026). https://arxiv.org/abs/2610.24077
"""
import argparse
import json

import cudaq
import numpy as np

from ..clifford_rb.compare import PAPER_EPSILON
from ..device import ENTANGLER_P
from ..execution import parse_execution_args
from .run import sample

Z, X, Y = range(3)
# Recorded local fit at ENTANGLER_P, from ../clifford_rb/README.md.
LOCAL_RB_EPSILON = {3: 2.59e-4, 5: 2.81e-5}


@cudaq.kernel
def bell_in_basis(basis: int) -> tuple[bool, bool]:
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    if basis == Y:
        s.adj(q[0])
        s.adj(q[1])
    if basis != Z:
        h(q[0])
        h(q[1])
    return mz(q[0]), mz(q[1])


@cudaq.kernel
def gate_probe(x_basis: bool, with_cx: bool) -> tuple[bool, bool]:
    q = cudaq.qvector(2)
    if x_basis:
        h(q[0])
        h(q[1])
    if with_cx:
        x.ctrl(q[0], q[1])
    if x_basis:
        h(q[0])
        h(q[1])
    return mz(q[0]), mz(q[1])


def study(distance, p, shots, seed, *, backend=None):
    seeds = np.random.default_rng([seed, distance]).integers(1, 2**31, size=7)
    counts = {}
    for i, (label, x_basis, with_cx) in enumerate(
        (("prep_z", False, False), ("h_echo", True, False),
         ("cx_z", False, True), ("cx_x", True, True))):
        a, b = sample(gate_probe, (x_basis, with_cx), distance, p, shots,
                      int(seeds[i]), backend=backend).T
        counts[label] = dict(control=int(a.sum()),
                             target=int(b.sum()),
                             parity=int((a ^ b).sum()))
    bell_errors = {}
    for i, (label, basis) in enumerate((("XX", X), ("YY", Y), ("ZZ", Z))):
        a, b = sample(bell_in_basis, (basis,), distance, p, shots, int(seeds[4 + i]), backend=backend).T
        bell_errors[label] = int(((a ^ b) != (basis == Y)).sum())

    # Under CX, XX pulls back to XI, and ZZ to IZ. Assume the two
    # Bell-stabilizer flips are independent in the gate-based prediction.
    def predict(x, z):
        return x + z - x * z

    def infidelity(x, y, z):
        return (x + y + z) / 2

    x_count, z_count = counts["cx_x"]["parity"], counts["cx_z"]["parity"]
    actual = infidelity(*(k / shots for k in bell_errors.values()))
    estimate = predict(x_count / shots, z_count / shots)
    # Separate binomial samples in each basis and probe. Use Jeffreys
    # posteriors so zero observed errors still have a finite upper bound.
    rng = np.random.default_rng([seed, distance, 1])

    def draws(k):
        return rng.beta(k + .5, shots - k + .5, size=50000)

    def interval(samples):
        return np.quantile(samples, [.025, .975]).tolist()

    x_draws, z_draws = draws(x_count), draws(z_count)
    h_draws = draws(counts["h_echo"]["control"])
    prediction_draws = predict(x_draws, z_draws)
    actual_draws = infidelity(*(draws(k) for k in bell_errors.values()))
    return dict(distance=distance,
                shots_per_setting=shots,
                p=p,
                seed=seed,
                gate_probe_counts=counts,
                bell_parity_errors=bell_errors,
                h_echo_excess=(counts["h_echo"]["control"] -
                               counts["prep_z"]["control"]) / shots,
                cx_x_excess=(x_count - counts["h_echo"]["control"]) / shots,
                cx_z_excess=(z_count - counts["prep_z"]["target"]) / shots,
                excess_intervals_95=dict(
                    h_echo=interval(h_draws -
                                    draws(counts["prep_z"]["control"])),
                    cx_x=interval(x_draws - h_draws),
                    cx_z=interval(z_draws - draws(counts["prep_z"]["target"]))),
                predicted_infidelity=estimate,
                measured_infidelity=actual,
                predicted_interval_95=interval(prediction_draws),
                measured_interval_95=interval(actual_draws),
                measured_minus_predicted_interval_95=interval(actual_draws -
                                                              prediction_draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance",
                        type=int,
                        nargs="+",
                        choices=(3, 5),
                        default=[3, 5])
    parser.add_argument("--shots",
                        type=int,
                        help="shots per probe or measurement basis")
    parser.add_argument("--p", type=float, default=ENTANGLER_P)
    parser.add_argument("--seed", type=int, default=24077)
    args = parse_execution_args(parser)
    if args.shots is None:
        args.shots = 1 if args.target == "quantinuum" else 20000
    if args.shots < 1 or args.seed < 0 or not 0 <= args.p <= .75:
        parser.error(
            "require positive shots, nonnegative seed, and 0 <= p <= .75")
    for distance in args.distance:
        result = study(distance, args.p, args.shots, args.seed, backend=args)
        if args.p == ENTANGLER_P:
            result["local_rb_error_per_clifford"] = LOCAL_RB_EPSILON[distance]
            result["paper_rb_error_per_clifford"] = PAPER_EPSILON[distance]
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
