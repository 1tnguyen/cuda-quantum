# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Adaptive weight-eight rotation, Brown et al., arXiv:2612.02257v1, Fig. 6."""
import argparse
from random import Random

import cudaq

from logical_quantinuum.bring_code.architecture import BringArchitecture
from logical_quantinuum.bring_code.encoded_kernel import encoded
from logical_quantinuum.bring_code.plots import agreement
from logical_quantinuum.bring_code.runtime import accepted, configured, options
from logical_quantinuum.bring_code.logical_reference import instructions, reference

# Eq. 20 in execution order. Capital S denotes the inverse physical fold.
STEER = "cbcabcabShabcabcbShcabcba"
UNSTEER = "abcbac(hs)bcbacba(hs)bacbacbc"


def passes(setting, word, out):
    """Seven same-basis checks or the sign-aligned mixed parity of App. B.3."""
    if setting in ("ZZ", "XX"):
        flip_mask = 0b11111000 if setting == "ZZ" else 0b00001111
        return word ^ out in (0, flip_mask)
    # U† O U contributes -Z0..3 for ZX and +X3..7 for XZ.
    if setting == "ZX":
        return ((out & 248).bit_count() + (word & 15).bit_count()) % 2 == 1
    return ((out & 15).bit_count() + (word & 248).bit_count()) % 2 == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = options(parser, 128)
    rng = Random(args.seed)
    counts = [0] * 32
    for _ in range(args.shots):
        counts[rng.randrange(32)] += 1
    if args.mode != "ideal":
        architecture = BringArchitecture(args.p)
        resource = "proxy" if args.mode == "proxy" else "T"
        estimates = []
        for setting in ("ZZ", "XX", "ZX", "XZ"):
            config, program = architecture.adaptive((STEER, resource, UNSTEER),
                                                    setting,
                                                    scale=.2,
                                                    cap=50,
                                                    final_cap=25,
                                                    order=50)
            rows = []
            with configured(config):
                for word, count in enumerate(counts):
                    if count:
                        shots = cudaq.run(encoded,
                                          *program,
                                          word,
                                          shots_count=count,
                                          noise_model=architecture.shot_noise())
                        rows.extend((word, *r) for r in accepted(shots))
            scores = [
                int(passes(setting, word, bits)) for word, _, bits, _ in rows
            ]
            if resource == "T" and setting[0] != setting[1]:
                scores = [2 * bit - 1 for bit in scores]
            estimates.append(scores)
            for branch in (None, 0, 1):
                cohort = [r for r in rows if branch is None or r[3] == branch]
                raw = sum(
                    passes(setting, word, bits) for word, bits, _, _ in cohort)
                correct = sum(
                    passes(setting, word, bits) for word, _, bits, _ in cohort)
                score = correct / len(cohort) if cohort else None
                if score is not None and resource == "T" and setting[
                        0] != setting[1]:
                    score = 2 * score - 1
                print(args.mode,
                      setting,
                      "branch",
                      branch,
                      "accepted",
                      len(cohort),
                      "raw positive",
                      raw,
                      "corrected positive",
                      correct,
                      "score",
                      score,
                      flush=True)
        agreement(__file__,
                  args.mode,
                  f"Bring weight-eight rotation · {args.mode}",
                  ("ZZ", "XX", "ZX", "XZ"),
                  estimates,
                  (.902, .898, .955, .939) if args.mode == "proxy" else
                  (.926, .865, .629, .668),
                  6,
                  signed=(2, 3) if resource == "T" else ())
        return
    for kind in ("proxy", "T"):
        gates = instructions((STEER, kind, UNSTEER))
        for setting in ("ZZ", "XX", "ZX", "XZ"):
            successes = 0
            for word, count in enumerate(counts):
                if count:
                    shots = cudaq.run(reference,
                                      *gates,
                                      word,
                                      setting[0] == "X",
                                      setting[1] == "X",
                                      shots_count=count)
                    successes += sum(
                        passes(setting, word, s & 255) for s in shots)
            fraction = successes / args.shots
            score = 2 * fraction - 1 if kind == "T" and setting[0] != setting[
                1] else fraction
            print(kind, setting, "noiseless score", score, "positive shots",
                  successes, "/", args.shots)


if __name__ == "__main__":
    main()
