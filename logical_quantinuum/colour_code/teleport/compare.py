# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run and plot the colour-code teleport experiment."""
import argparse
import json

from ..device import ENTANGLER_P
from ..execution import experiment_target, parse_execution_args
from ..plots import plot_teleport


def run_sweep(run_state):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, choices=(3, 5), default=3)
    parser.add_argument("--shots", type=int)
    parser.add_argument("--seed", type=int, default=24077)
    parser.add_argument("--p", type=float, default=ENTANGLER_P)
    parser.add_argument("--selene-leakage",
                        choices=("depolarize", "persistent"),
                        default="depolarize")
    args = parse_execution_args(parser, default_target="selene")
    if args.distance == 5 and args.target != "local":
        parser.error(
            "three distance-5 patches use 111 carriers; Helios has 98. Use --target local."
        )
    if args.shots is None:
        args.shots = 1 if args.target == "quantinuum" else 2048
    if args.shots < 1 or not 0 <= args.p <= 1:
        parser.error("shots must be positive and p must be between 0 and 1")
    states = {1: [], args.distance: []}
    with experiment_target(args):
        for distance, rows in states.items():
            for basis in range(3):
                for minus in (False, True):
                    seed = args.seed + 2 * basis + minus
                    state = run_state(distance, basis, minus, args.shots, args.p,
                                      seed, backend=args)
                    rows.append(state)
                    print(json.dumps(state), flush=True)
    plot_teleport(args, states)
