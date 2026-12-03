# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run and plot the colour-code bell experiment."""
import argparse
from collections import Counter
import json

from ..device import ENTANGLER_P
from ..execution import experiment_target, parse_execution_args


def run_sweep(bell, sample):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, nargs="+", choices=(3, 5))
    parser.add_argument("--shots", type=int, help="shots per distance")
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
        args.distance = [3] if args.target == "quantinuum" else [3, 5]
    if len(set(args.distance)) != len(args.distance):
        parser.error("specify each distance only once")
    if ((args.shots is not None and args.shots < 1) or args.seed < 0 or
            not 0 <= args.p <= .75):
        parser.error("require positive shots, nonnegative seed, and 0 <= p <= .75")
    from ..plots import plot_bell

    results = {}
    with experiment_target(args):
        for distance in args.distance:
            default_shots = 1 if args.target == "quantinuum" else {3: 16_384, 5: 131_072}[distance]
            shots = args.shots or default_shots
            # Keep each Selene job within the mock's execution timeout.
            batch_size = min(shots, 4096) if args.target == "selene" else shots
            counts = Counter()
            for batch, start in enumerate(range(0, shots, batch_size)):
                bits = sample(bell, (), distance, args.p, min(batch_size, shots - start),
                              args.seed + batch, backend=args)
                counts.update(f"{int(a)}{int(b)}" for a, b in bits)
            results[distance] = counts
            print(json.dumps(dict(distance=distance, shots=shots, counts=counts)), flush=True)
    plot_bell(args, results)
