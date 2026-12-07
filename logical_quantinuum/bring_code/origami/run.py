# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Origami randomized mirrors, Brown et al., arXiv:2612.02257v1, Sec. V.1."""
import argparse
import json
from random import Random
from pathlib import Path

import cudaq
from logical_quantinuum.bring_code.encoded_kernel import encoded
from logical_quantinuum.bring_code.runtime import accepted, configured

from logical_quantinuum.bring_code.gadgets import automorphisms
from logical_quantinuum.bring_code.architecture import BringArchitecture, DEFAULT_ENTANGLER_PROBABILITY


def mirror(length, rng):
    """Draw from all 120 automorphisms, with optional H and a fold per layer."""
    words = automorphisms()
    forward = [
        rng.choice(words) +
        ("h" + rng.choice(words) if rng.randrange(2) else "") + "s"
        for _ in range(length)
    ]
    return forward + [
        word[::-1].replace("s", "S") for word in reversed(forward)
    ]


def plot(rows, output):
    """Show circuit spread and the paper's four hardware survival fractions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import binomtest

    depths = sorted({r["m"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for field, label, colour in (("raw_success", "Raw", "#a14519"),
                                 ("corrected_success", "CUDA-QX BP+OSD",
                                  "#17577c")):
        values, low, high = [], [], []
        for d in depths:
            group = [r for r in rows if r["m"] == d]
            n = sum(r["shots"] for r in group)
            k = sum(r[field] for r in group)
            lo, hi = binomtest(k, n).proportion_ci(method="wilson")
            values.append(k / n)
            low.append(max(0, k / n - lo))
            high.append(max(0, hi - k / n))
            ax.scatter([d] * len(group), [r[field] / r["shots"] for r in group],
                       s=12,
                       alpha=.26,
                       color=colour)
        ax.errorbar(depths,
                    values,
                    yerr=[low, high],
                    fmt="o-",
                    color=colour,
                    capsize=3,
                    label=label)
        # Endpoints from Sec. V.1, intermediate marker centers from Fig. 3(a).
        paper = (.8273, .5385, .3223,
                 .209) if field == "raw_success" else (.9926, .9578, .9416,
                                                       .9085)
        ax.scatter((1, 3, 5, 7),
                   paper,
                   marker="s",
                   facecolors="none",
                   edgecolors=colour,
                   s=60,
                   label=f"{label.split()[0]} · paper"
                   if field == "raw_success" else "Corrected · paper")
    ax.set(xlabel="Forward layers, m",
           ylabel="Eight-logical block survival",
           title="Bring origami mirrors · CUDA-Q Logical",
           ylim=(0, 1.04))
    ax.legend(ncol=2, fontsize=8)
    ax.set_xticks(sorted(set(depths) | {1, 3, 5, 7}))
    fig.text(.5,
             .001,
             "Brown et al., arXiv:2612.02257v1, Fig. 3",
             ha="center",
             fontsize=8)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1, 3, 5, 7])
    parser.add_argument("--circuits", type=int, default=1)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2257)
    parser.add_argument("--p",
                        type=float,
                        default=DEFAULT_ENTANGLER_PROBABILITY,
                        help="two-qubit depolarization per CX or CZ")
    parser.add_argument("--plot",
                        type=Path,
                        default=Path(__file__).with_name("origami.png"))
    args = parser.parse_args()
    if min(*args.lengths, args.circuits, args.shots) < 1 or not 0 <= args.p < 1:
        parser.error(
            "require positive lengths, shots and circuits, and 0 <= p < 1")
    cudaq.set_target("stim")
    architecture = BringArchitecture(args.p)
    noise = architecture.shot_noise()
    rng = Random(args.seed)
    rows = []
    for depth in args.lengths:
        for seq in range(args.circuits):
            layers = mirror(depth, rng)
            config, program = architecture.origami(layers)
            cudaq.set_random_seed(rng.randrange(2**31))
            with configured(config):
                shots = cudaq.run(encoded,
                                  *program,
                                  0,
                                  shots_count=args.shots,
                                  noise_model=noise)
            outcomes = accepted(shots)
            if len(outcomes) != args.shots:
                raise RuntimeError("origami has no resource flags")
            row = dict(m=depth,
                       sequence=seq,
                       layers=layers,
                       shots=args.shots,
                       p=args.p,
                       raw_success=sum(raw == 0 for raw, _, _ in outcomes),
                       corrected_success=sum(
                           corrected == 0 for _, corrected, _ in outcomes))
            rows.append(row)
            print(json.dumps(row), flush=True)
    plot(rows, args.plot)


if __name__ == "__main__":
    main()
