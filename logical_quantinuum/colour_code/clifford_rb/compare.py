# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run all three Figure 5 lengths and fit the error probability per Clifford."""
import argparse
import json

import numpy as np

from ..device import ENTANGLER_P
from ..execution import experiment_target, parse_execution_args
from .cliffords import sequence

PAPER_LENGTHS = (69, 139, 209)
PAPER_CIRCUITS = (2220, 1110, 666)
PAPER_EPSILON = {1: .00095, 3: .0007, 5: .00007}


def fit(lengths, failures, totals, seed):
    """Appendix E, with a free SPAM intercept. Intervals condition on the circuits."""
    lengths = np.asarray(lengths)
    failures, totals = np.asarray(failures), np.asarray(totals)
    rates = failures / totals
    if np.any(rates >= .75):
        raise ValueError(
            "the measured failure rate is outside the log fit's domain")
    weights = (lengths - lengths.mean()) / np.sum((lengths - lengths.mean())**2)

    def epsilon(probabilities):
        slope = np.log(.75 - probabilities) @ weights
        return -.75 * np.expm1(slope)

    # Jeffreys binomial intervals remain informative for a zero-failure cell.
    rng = np.random.default_rng(seed)
    draws = rng.beta(failures + .5,
                     totals - failures + .5,
                     size=(20000, len(lengths)))
    draws = draws[(draws < .75).all(axis=1)]
    interval = np.quantile(epsilon(draws),
                           [.025, .975]).tolist() if len(draws) else None
    return float(epsilon(rates)), interval


def run_sweep(run):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance",
                        type=int,
                        nargs="+",
                        choices=tuple(PAPER_EPSILON))
    parser.add_argument("--length",
                        type=int,
                        nargs="+",
                        help="random Cliffords before recovery")
    parser.add_argument("--circuits",
                        type=int,
                        help="independent sequences at each length")
    parser.add_argument("--shots", type=int, help="shots per sequence")
    parser.add_argument("--paper-counts",
                        action="store_true",
                        help="sample 2220, 1110, 666 sequences, one shot each")
    parser.add_argument("--p", type=float, default=ENTANGLER_P)
    parser.add_argument("--seed", type=int, default=24077)
    parser.add_argument("--selene-leakage", choices=("depolarize", "persistent"),
                        help="Selene Helios-alpha leakage treatment (default: depolarize)")
    args = parse_execution_args(parser, default_target="selene")
    if args.target == "selene":
        args.selene_leakage = args.selene_leakage or "depolarize"
    elif args.selene_leakage is not None:
        parser.error("--selene-leakage applies to the local Selene mock")
    remote = args.target == "quantinuum"
    if args.distance is None:
        args.distance = [3] if remote else list(PAPER_EPSILON)
    if args.length is None:
        args.length = [69] if remote else list(PAPER_LENGTHS)
    if args.circuits is None:
        args.circuits = 1 if remote else 16
    if args.shots is None:
        args.shots = 1 if remote else 64
    if min(*args.length, args.circuits,
           args.shots) < 1 or not 0 <= args.p <= .75:
        parser.error("require positive lengths/counts and 0 <= p <= .75")
    if len(set(args.length)) != len(args.length) or len(set(
            args.distance)) != len(args.distance):
        parser.error("specify each length and distance only once")
    if args.paper_counts and not set(args.length).issubset(PAPER_LENGTHS):
        parser.error("--paper-counts requires Figure 5 lengths (69, 139, 209)")
    args.length.sort()
    shots = 1 if args.paper_counts else args.shots
    counts = [
        PAPER_CIRCUITS[PAPER_LENGTHS.index(m)]
        if args.paper_counts else args.circuits for m in args.length
    ]
    from ..plots import plot_rb

    with experiment_target(args):
        failures = measure_sequences(run, args, counts, shots)
    totals = np.asarray(counts) * shots
    estimates = {}
    for distance, column in failures.items():
        estimate, interval = None, None
        if len(args.length) >= 2 and np.all(np.asarray(column) / totals < .75):
            estimate, interval = fit(args.length, column, totals, args.seed)
        estimates[distance] = estimate, interval
        print(
            json.dumps(
                dict(distance=distance,
                     target=args.target,
                     selene_leakage=args.selene_leakage if args.p else None,
                     failures=column,
                     epsilon=estimate,
                     conditional_interval_95=interval,
                     paper=PAPER_EPSILON[distance])))
    if 3 in estimates and 5 in estimates:
        d3, d5 = estimates[3][0], estimates[5][0]
        ratio = d3 / d5 if all(
            e is not None and e > 0 for e in (d3, d5)) else None
        print(
            json.dumps(
                dict(distance_3_to_5_suppression=ratio, paper_suppression=9)))
    plot_rb(args, failures, totals, estimates, PAPER_EPSILON)


def measure_sequences(run, args, counts, shots):
    failures = {d: [] for d in args.distance}
    for length, count in zip(args.length, counts, strict=True):
        # Each implementation sees the same sampled signed Clifford sequence.
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, length]))
        for distance in failures:
            failures[distance].append(0)
        for circuit in range(count):
            instructions = sequence(length, rng)
            seeds = dict(
                zip(PAPER_EPSILON,
                    rng.integers(1, 2**31, size=len(PAPER_EPSILON))))
            for distance, column in failures.items():
                seed = int(seeds[distance])
                failed = run(distance,
                             instructions,
                             shots,
                             args.p,
                             seed,
                             backend=args)
                column[-1] += failed
                print(json.dumps(
                    dict(distance=distance,
                         length=length,
                         circuit=circuit,
                         shots=shots,
                         failures=failed,
                         extraction_rounds=length // 7 if distance > 1 else 0,
                         p=args.p,
                         seed=args.seed)),
                      flush=True)
    return failures


def main():
    from .run import run

    run_sweep(run)


if __name__ == "__main__":
    main()
