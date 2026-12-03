# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Prepare a GHZ state across surface and C4-Helix encodings as in Figure 3.

Noah Berthusen et al., “Experimental validation of a compact fault-tolerant
architecture for trapped ions” (2026). https://arxiv.org/abs/2609.03194
"""
import json
import cudaq
from ..codes import helix, surface5, physical_qubit
from scipy.stats import binomtest
from ..experiment import arguments, lower, validate
from ..statistics import sample


@cudaq.kernel
def parallel_ghz(x_basis: bool, triplets: int):
    q = cudaq.qvector(3 * triplets)
    for i in range(triplets):
        h(q[3 * i])
    for i in range(triplets):
        x.ctrl(q[3 * i], q[3 * i + 1])
    for i in range(triplets):
        x.ctrl(q[3 * i + 1], q[3 * i + 2])
    if x_basis:
        mx(q)
    else:
        mz(q)


@cudaq.kernel
def ghz(x_basis: bool):
    parallel_ghz(x_basis, 1)


def main():
    parser = arguments(__doc__)
    parser.add_argument("--bare",
                        action="store_true",
                        help="three physical qubits for the Fig. 3 baseline")
    parser.add_argument(
        "--triplets",
        type=int,
        default=1,
        help=
        "parallel GHZ triplets per shot for the bare control (Fig. 3 uses 32)")
    parser.add_argument(
        "--check-after-relabel",
        action="store_true",
        help="also extract both blocks after the virtual terminal CNOT")
    parser.add_argument(
        "--surface-flags",
        action="store_true",
        help="flag propagated ancilla faults on weight-four surface checks")
    args = parser.parse_args()
    if args.bare and args.surface_flags:
        parser.error("surface flags require encoded GHZ")
    if args.bare and args.check_after_relabel:
        parser.error("the extra encoded extraction requires encoded GHZ")
    if not 1 <= args.triplets <= (32 if args.bare else 1):
        parser.error("encoded GHZ uses one triplet; bare GHZ supports 1 to 32")
    if args.triplets > 1 and args.gamma is not None:
        parser.error("parallel bare triplets have no syndrome to postselect")
    validate(args)
    trials = args.shots * args.triplets
    results = {}
    for i, basis in enumerate(("Z", "X")):
        blocks = [physical_qubit()] * (3 * args.triplets) if args.bare else [
            surface5(), helix(6)
        ]
        entry, inputs = (ghz, (basis == "X",)) if args.triplets == 1 else (
            parallel_ghz, (basis == "X", args.triplets))
        model = lower(entry,
                      inputs,
                      blocks,
                      bare=args.bare,
                      check_after_relabel=args.check_after_relabel,
                      flagged_preparation=args.flagged_preparation,
                      surface_flags=args.surface_flags)
        out = sample(model,
                     args.p,
                     args.shots,
                     args.seed + i,
                     groups=args.triplets,
                     idle_ratio=args.idle_ratio,
                     helios=args.noise_profile == "helios",
                     crosstalk_ratio=args.crosstalk_ratio,
                     workers=args.workers,
                     gamma=args.gamma,
                     beam=args.beam,
                     dem_dir=args.dem_dir,
                     name=f"ghz-{basis}")
        out["mismatch_interval95"] = list(
            binomtest(out["failures"], trials).proportion_ci(method="exact"))
        results[basis] = out
    lower_bound = 1 - sum(row["failures"] for row in results.values()) / trials
    print(
        json.dumps(vars(args) | results | {
            "fidelity_lower_bound_estimate":
                lower_bound,
            "fidelity_upper_bound_estimate":
                1 - results["Z"]["failures"] / trials
        },
                   default=str))


if __name__ == "__main__":
    main()
