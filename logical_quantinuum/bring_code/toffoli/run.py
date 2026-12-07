# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Steered Toffoli truth table, Brown et al., arXiv:2612.02257v1, Fig. 7."""
import argparse
from collections import Counter

import cudaq

from logical_quantinuum.bring_code.architecture import BringArchitecture
from logical_quantinuum.bring_code.encoded_kernel import encoded
from logical_quantinuum.bring_code.plots import truth_table
from logical_quantinuum.bring_code.runtime import accepted, configured, options
from logical_quantinuum.bring_code.logical_reference import instructions, reference

# Eq. 23. Each resource is teleported onto port 4, including the two fixed
# Clifford resources. Uppercase S inside a word is an inverse fold.
SCHEDULE = (
    "cbcabcaba",
    "T",
    "abacbacbccbabcaba",
    "T",
    "abacbabchbabcbca",
    "T",
    "acbcbabhhcbabcSbabcbcbaShabc",
    "fixedSinv",
    "habcbcaba",
    "T",
    "abacbcbahhababcabaShabcba",
    "T",
    "abcba(hs)abacbabahaShbcabcba",
    "T",
    "abcbacbhhbcababcaShbcbcabcaShbcbcabca",
    "T",
    "acbacbcb(hs)acbacbcb(hs)acbabacb(hs)a",
    "fixedS",
    "cba(hs)abcbcbabscbabch",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # The paper uses a Clifford proxy to generate DEMs only. Running that
    # proxy on a simulator would implement a different unitary from Toffoli.
    args = options(parser, 16, modes=("ideal", "non-clifford"))
    counts = [[0] * 8 for _ in range(8)]
    if args.mode == "non-clifford":
        architecture = BringArchitecture(args.p)
        config, program = architecture.adaptive(SCHEDULE,
                                                "ZZ",
                                                scale=.5,
                                                cap=49,
                                                final_cap=49,
                                                order=10,
                                                final_order=300)
        with configured(config):
            for word in range(8):
                shots = cudaq.run(encoded,
                                  *program,
                                  word,
                                  shots_count=args.shots,
                                  noise_model=architecture.shot_noise())
                rows = accepted(shots)
                for _, bits, _ in rows:
                    counts[word][bits & 7] += 1
                expected = word ^ (4 if word & 3 == 3 else 0)
                print("input",
                      word,
                      "accepted",
                      len(rows),
                      "/",
                      len(shots),
                      "raw block",
                      sum(raw == expected for raw, _, _ in rows),
                      "corrected block",
                      sum(bits == expected for _, bits, _ in rows),
                      "corrected active",
                      sum(bits & 7 == expected for _, bits, _ in rows),
                      flush=True)
        truth_table(__file__, args.mode, counts)
        return
    gates = instructions(SCHEDULE)
    paths = Counter()
    for word in range(8):
        shots = cudaq.run(reference,
                          *gates,
                          word,
                          False,
                          False,
                          shots_count=args.shots)
        expected = word ^ (4 if word & 3 == 3 else 0)
        paths.update(s >> 8 for s in shots)
        for s in shots:
            counts[word][s & 7] += 1
        print("input", word, "ideal", expected, "noiseless block successes",
              sum((s & 255) == expected for s in shots), "/", args.shots)
    truth_table(__file__, args.mode, counts)
    print("observed paths", len(paths), "/ 128")


if __name__ == "__main__":
    main()
