# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run and plot the colour-code memory experiment."""
import argparse
import json

from ..device import ENTANGLER_P
from ..execution import experiment_target, parse_execution_args
from .reference import PAPER_SHOTS


def run_sweep(run_state, memory_rate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance",
                        type=int,
                        nargs="+",
                        choices=(3, 5, 7),
                        help="one or more code distances")
    parser.add_argument("--rounds", type=int, default=20)
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument(
        "--paper-counts",
        action="store_true",
        help="use the total logical shots at each distance in Table 1")
    counts.add_argument("--shots", type=int, help="shots per eigenstate")
    parser.add_argument("--p", type=float, default=ENTANGLER_P)
    parser.add_argument("--seed", type=int, default=24077)
    parser.add_argument("--selene-leakage", choices=("depolarize", "persistent"),
                        help="Selene Helios-alpha leakage treatment (default: depolarize)")
    args = parse_execution_args(parser, default_target="selene")
    if args.target == "selene":
        args.selene_leakage = args.selene_leakage or "depolarize"
    elif args.selene_leakage is not None:
        parser.error("--selene-leakage applies to the local Selene mock")
    if args.distance is None:
        args.distance = [3] if args.target == "quantinuum" else [3, 5, 7]
    if args.shots is None:
        args.shots = 1 if args.target == "quantinuum" else 64
    if len(set(args.distance)) != len(args.distance):
        parser.error("specify each distance only once")
    if min(args.rounds, args.shots) < 1 or not 0 <= args.p <= .75:
        parser.error("require positive rounds and shots and 0 <= p <= .75")
    from ..plots import plot_memory

    with experiment_target(args):
        results = measure_memory(args, run_state, memory_rate)
    plot_memory(args, results)


def measure_memory(args, run_state, memory_rate):
    results = {}
    for distance in args.distance:
        total = PAPER_SHOTS[distance] if args.paper_counts else 6 * args.shots
        per_state, remainder = divmod(total, 6)
        # Allocate remaining shots round-robin across bases and signs.
        extra = ("+X", "-Y", "+Z", "-X", "+Y", "-Z")[:remainder]
        failures = 0
        for i, basis in enumerate(("X", "Y", "Z")):
            for minus in (False, True):
                seed = args.seed + 2 * i + int(minus)
                state = ("-" if minus else "+") + basis
                shots = per_state + (state in extra)
                failed = run_state(distance,
                                   args.rounds,
                                   basis,
                                   minus,
                                   shots,
                                   args.p,
                                   seed,
                                   backend=args)
                failures += failed
                print(json.dumps(
                    dict(distance=distance,
                         state=state,
                         seed=seed,
                         failures=failed,
                         shots=shots)),
                      flush=True)
        results[distance] = memory_rate(failures, total, args.rounds)
        print(json.dumps(
            dict(distance=distance,
                 rounds=args.rounds,
                 target=args.target,
                 selene_leakage=(getattr(args, "selene_leakage", "depolarize")
                                 if args.target == "selene" and args.p else None),
                 p=args.p,
                 **results[distance])),
              flush=True)
    return results
