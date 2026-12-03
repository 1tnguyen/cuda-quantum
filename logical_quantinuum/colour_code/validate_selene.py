# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

"""Check ideal Helios return values for every colour-code experiment."""
import argparse

import numpy as np

from .bell.study import study
from .clifford_rb.cliffords import sequence
from .clifford_rb.compare import PAPER_LENGTHS
from .clifford_rb.run import run as run_rb
from .execution import parse_execution_args
from .memory.run import run_state
from .teleport.run import run_state as teleport_state


def check(label, failures):
    if failures:
        raise RuntimeError(f"{label}: {failures} unexpected ideal outcomes")
    print(f"PASS {label}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots",
                        type=int,
                        default=1,
                        help="shots per setting")
    args = parse_execution_args(parser)
    if args.shots < 1 or args.target != "selene":
        parser.error(
            "use --selene or set CUDAQ_COLOUR_SELENE_PORT, and use a positive shot count")
    seed = 24077
    for d in (3, 5, 7):
        for basis in ("X", "Y", "Z"):
            for minus in (False, True):
                check(f"memory d={d} {'-' if minus else '+'}{basis} rounds=20",
                      run_state(d, 20, basis, minus, args.shots, 0., seed, backend=args))
    for length in PAPER_LENGTHS:
        rng = np.random.default_rng([seed, length])
        circuit = sequence(length, rng)
        for d in (1, 3, 5):
            check(f"Clifford RB d={d} length={length}",
                  run_rb(d, circuit, args.shots, 0., seed, backend=args))
    for d in (3, 5):
        result = study(d, 0., args.shots, seed, backend=args)
        for probe, counts in result["gate_probe_counts"].items():
            check(f"gate probe d={d} {probe}",
                  counts["control"] + counts["target"])
        for basis, count in result["bell_parity_errors"].items():
            check(f"Bell d={d} {basis}", count)

    for basis in range(3):
        for minus in (False, True):
            record = teleport_state(3, basis, minus, args.shots, 0.,
                                    seed + 2 * basis + minus, backend=args)
            check(f"teleport d=3 {record['state']}", record["failures"])


if __name__ == "__main__":
    main()
