# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Comparison figures for the measured observables of arXiv:2612.02257v1."""
from pathlib import Path
from scipy.stats import binomtest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def agreement(source,
              mode,
              title,
              labels,
              estimates,
              reference,
              figure,
              *,
              signed=(),
              mean_bits=()):
    """Plot actual accepted-shot means, their standard errors, and published values."""
    fig, ax = plt.subplots(figsize=(6.4, 3.9), layout="constrained")
    x = np.arange(len(labels))
    means = [np.mean(group) if len(group) else np.nan for group in estimates]
    errors = [[], []]
    for i, group in enumerate(estimates):
        n = len(group)
        if not n:
            lo = hi = np.nan
        elif i in mean_bits:
            # The seven memory bits on one shot are correlated.
            # A single observation cannot estimate between-shot variation.
            delta = 1.96 * np.std(group, ddof=1) / n**.5 if n > 1 else 1
            lo, hi = max(0, means[i] - delta), min(1, means[i] + delta)
        else:
            lo, hi = binomtest(sum(v > 0 for v in group),
                               n).proportion_ci(method="wilson")
            if i in signed:
                lo, hi = 2 * lo - 1, 2 * hi - 1
        errors[0].append(max(0, means[i] - lo) if n else np.nan)
        errors[1].append(max(0, hi - means[i]) if n else np.nan)
    ax.errorbar(x - .08,
                means,
                yerr=errors,
                fmt="o",
                capsize=3,
                color="#17577c",
                label="CUDA-Q Logical · CUDA-QX BP+OSD")
    ax.scatter(x + .08,
               reference,
               marker="s",
               edgecolors="#a14519",
               facecolors="none",
               label=f"Brown et al. · Fig. {figure}")
    ax.set(xticks=x,
           xticklabels=labels,
           ylim=(-1.05 if signed else 0, 1.08),
           title=title,
           ylabel="Pass fraction (ZZ, XX) or parity expectation (ZX, XZ)"
           if signed else "Agreement")
    ax.legend(fontsize=8)
    fig.text(.5, 0, "Brown et al., arXiv:2612.02257v1", ha="center", fontsize=8)
    path = Path(source).with_name(f"{Path(source).parent.name}_{mode}.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def truth_table(source, mode, counts):
    """Show measured active-bit transitions, using L0 as the first printed bit."""
    counts = np.asarray(counts)
    totals = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts,
                      totals,
                      out=np.full(counts.shape, np.nan),
                      where=totals != 0)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    # The kernel packs L0 into the low bit. Fig. 7 lists L0 first and
    # orders the printed strings lexicographically, from 000 through 111.
    words = [f"{i:03b}" for i in range(8)]
    plot_order = [int(word[::-1], 2) for word in words]
    mesh = ax.imshow(rates[np.ix_(plot_order, plot_order)],
                     cmap="Blues",
                     vmin=0,
                     vmax=1)
    ax.set(xticks=range(8),
           yticks=range(8),
           xticklabels=words,
           yticklabels=words,
           xlabel="Measured L0 L1 L2",
           ylabel="Prepared L0 L1 L2")
    fig.colorbar(mesh, ax=ax, label="Fraction of accepted shots")
    expected = [word ^ (4 if word & 3 == 3 else 0) for word in range(8)]
    # Fig. 7 weights each prepared input equally after acceptance filtering.
    active = np.mean(rates[np.arange(8), expected])
    ax.set_title(
        f"Bring Toffoli · {mode}\n"
        f"Active three-bit agreement: {mode} {active:.1%}, hardware 64.6%",
        fontsize=10)
    fig.text(.5,
             0,
             "Brown et al., arXiv:2612.02257v1, Fig. 7",
             ha="center",
             fontsize=8)
    fig.savefig(Path(source).with_name(f"toffoli_{mode}.png"),
                dpi=160,
                bbox_inches="tight")
    plt.close(fig)
