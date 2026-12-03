# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Simulate six interleaved interblock CNOTs and QEC cycles from Appendix C, Figure 14.

Noah Berthusen et al., “Experimental validation of a compact fault-tolerant
architecture for trapped ions” (2026). https://arxiv.org/abs/2609.03194
"""
import argparse
import json
import cudaq
from ..codes import helix, surface5
from ..experiment import arguments, lower, validate
from ..statistics import sample, interval


@cudaq.kernel
def repeated_map():
    q = cudaq.qvector(3)
    for i in range(6):
        x.ctrl(q[0], q[1])
        cudaq.idle(q[0])
    mz(q)


@cudaq.kernel
def repeated_transversal():
    q = cudaq.qvector(4)
    for i in range(6):
        x.ctrl(q[0], q[2])
        x.ctrl(q[1], q[3])
        cudaq.idle(q[1])
        cudaq.idle(q[0])
    mz(q)


def main():
    parser = arguments(__doc__)
    parser.add_argument(
        "--surface-flags",
        action=argparse.BooleanOptionalAction,
        help="flag propagated ancilla faults on weight-four surface checks")
    # Both flags are needed for the mixed circuit to resolve every pair of DEM
    # faults on its logical Z outputs. The transversal circuit uses Helix only.
    parser.set_defaults(flagged_preparation=True, surface_flags=True)
    args = parser.parse_args()
    validate(args)
    results = {}
    for i, (name, kernel, first) in enumerate(
        (("homomorphic", repeated_map, surface5()),
         ("transversal", repeated_transversal, helix(6)))):
        circuit = lower(kernel, (), [first, helix(6)],
                        interblock=True,
                        flagged_preparation=args.flagged_preparation,
                        surface_flags=args.surface_flags)
        out = sample(circuit,
                     args.p,
                     args.shots,
                     args.seed + i,
                     idle_ratio=args.idle_ratio,
                     helios=args.noise_profile == "helios",
                     crosstalk_ratio=args.crosstalk_ratio,
                     workers=args.workers,
                     gamma=args.gamma,
                     beam=args.beam,
                     dem_dir=args.dem_dir,
                     name=name)
        out["block_failure_interval95"] = interval(out["failures"], args.shots)

        # Appendix C reports the equivalent block error per repeated operation.
        def per_layer(q):
            return 1 - (1 - q)**(1 / 6)

        out["per_entangling_layer"] = per_layer(out["failures"] / args.shots)
        out["per_layer_interval95"] = [
            per_layer(q) for q in out["block_failure_interval95"]
        ]
        results[name] = out
    print(json.dumps(vars(args) | results, default=str))


if __name__ == "__main__":
    main()
