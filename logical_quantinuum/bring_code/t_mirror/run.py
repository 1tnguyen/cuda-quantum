# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Adaptive T–T† and proxy mirrors, Brown et al., arXiv:2612.02257v1, Fig. 4."""
import argparse
from collections import Counter

import cudaq

from logical_quantinuum.bring_code.architecture import BringArchitecture
from logical_quantinuum.bring_code.encoded_kernel import encoded
from logical_quantinuum.bring_code.plots import agreement
from logical_quantinuum.bring_code.runtime import accepted, configured, options
from logical_quantinuum.bring_code.logical_reference import instructions, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = options(parser, 128)
    if args.mode != "ideal":
        schedule = ("proxy", "proxyInv") if args.mode == "proxy" else ("T",
                                                                       "Tinv")
        architecture = BringArchitecture(args.p)
        config, program = architecture.adaptive(schedule,
                                                "XX",
                                                scale=.5,
                                                cap=100,
                                                final_cap=100,
                                                order=10)
        with configured(config):
            shots = cudaq.run(encoded,
                              *program,
                              0,
                              shots_count=args.shots,
                              noise_model=architecture.shot_noise())
        rows = accepted(shots)
        print(args.mode, "accepted", len(rows), "/", len(shots))
        for branch in (None, 0, 1, 2, 3):
            cohort = [r for r in rows if branch is None or r[2] == branch]
            print("path", branch if branch is not None else "all", "shots",
                  len(cohort), "raw block",
                  sum(r[0] == 0 for r in cohort), "corrected block",
                  sum(r[1] == 0 for r in cohort), "corrected port",
                  sum(not r[1] & 16 for r in cohort), "corrected memory bits",
                  sum(7 - (r[1] & 239).bit_count() for r in cohort))
        agreement(__file__,
                  args.mode,
                  f"Bring T mirror · {args.mode}",
                  ("Port L4", "Mean memory bit", "Whole block"),
                  ([not bits & 16 for _, bits, _ in rows], [
                      1 - (bits & 239).bit_count() / 7 for _, bits, _ in rows
                  ], [bits == 0 for _, bits, _ in rows]),
                  (.958, .976, .921) if args.mode == "proxy" else
                  (.904, .957, .835),
                  4,
                  mean_bits=(1,))
        return
    for name, schedule in (("Clifford proxy", ("proxy", "proxyInv")),
                           ("non-Clifford", ("T", "Tinv"))):
        shots = cudaq.run(reference,
                          *instructions(schedule),
                          0,
                          True,
                          True,
                          shots_count=args.shots)
        print(name, "noiseless block successes",
              sum(s % 256 == 0 for s in shots), "/", len(shots),
              "decision counts", sorted(Counter(s >> 8 for s in shots).items()))


if __name__ == "__main__":
    main()
