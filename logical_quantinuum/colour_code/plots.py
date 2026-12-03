# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Plots for the colour-code experiments."""
from pathlib import Path
import sys

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from .memory.reference import PAPER_FAILURES, PAPER_SHOTS, TABLE_1

DECODER = "CUDA-QX nv-qldpc-decoder (relay BP + OSD)"
FIGURE_5_ERRORS = {1: (1.4e-4, .6e-4), 3: (1.e-4, 1.e-4), 5: (3.e-5, 3.e-5)}
PAPER = 'Lavasani et al., “Quantum error correction well below the color code threshold” (2026), arXiv:2610.24077v1'
PAPER_COLOUR = "#a64b17"
RUN_COLOUR = "#126683"


def backend_label(args):
    if args.target == "selene":
        if not args.p:
            return "Selene mock (ideal)"
        leakage = getattr(args, "selene_leakage", None)
        if leakage == "depolarize":
            return "Selene Helios-alpha (leakage as depolarization)"
        if leakage == "persistent":
            return "Selene Helios-alpha (persistent leakage)"
        return "Selene mock (Helios-alpha)"
    return "Local Stim" if args.target == "local" else args.machine


def save(fig, relative_path, reference):
    fig.text(.04, .035, f"{PAPER}, {reference}.", fontsize=9, color="#414950")
    path = Path(__file__).resolve().parent / relative_path
    fig.savefig(path, dpi=160, facecolor="white")
    print(f"Saved {path}", file=sys.stderr)


def plot_bell(args, results):
    """Show the decoded Z outcomes and odd-parity failure rate by distance."""
    distances = sorted(results)
    fig = Figure(figsize=(10, 5.4))
    outcomes, parity = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.10, right=.97, bottom=.21, top=.72, wspace=.36)
    fig.suptitle("Logical Bell pair · H → CX → Z readout", x=.10, ha="left", fontsize=17)
    fig.text(.10, .87, f"CUDA-Q Logical on {backend_label(args)}  ·  {DECODER}", fontsize=10)
    labels = ("00", "01", "10", "11")
    x = np.arange(len(labels))
    width = .68 / len(distances)
    for i, d in enumerate(distances):
        counts = results[d]
        shots = sum(counts.values())
        colour = {3: RUN_COLOUR, 5: "#a65020"}[d]
        outcomes.bar(x + (i - (len(distances) - 1) / 2) * width,
                     [counts.get(bitstring, 0) / shots for bitstring in labels],
                     width=width, color=colour, label=f"d = {d}")
        wrong = counts.get("01", 0) + counts.get("10", 0)
        rate = wrong / shots
        # Two-sided 95% Wilson interval, including a finite upper bound at zero.
        z = 1.96
        center = (wrong + z**2 / 2) / (shots + z**2)
        half = z * np.sqrt(shots * rate * (1 - rate) + z**2 / 4) / (shots + z**2)
        lo, hi = max(0, center - half), min(1, center + half)
        parity.vlines(i, lo, hi, color=colour)
        parity.plot([i, i], [lo, hi], "_", color=colour)
        parity.plot(i, rate, "o", color=colour, clip_on=False)
        parity.annotate(f"{wrong:,}/{shots:,}", (i, hi), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=9)

    outcomes.plot(x, [.5, 0, 0, .5], "k_", markersize=18, markeredgewidth=2, label="Ideal Φ⁺")
    outcomes.set(xticks=x, xticklabels=labels, xlabel="Decoded Z outcomes", ylabel="Fraction of shots")
    outcomes.set_ylim(0, max(.61, outcomes.get_ylim()[1]))
    outcomes.legend(ncol=len(distances) + 1, loc="lower left", bbox_to_anchor=(0, 1),
                    frameon=False)
    parity.set(xticks=range(len(distances)), xticklabels=[f"d = {d}" for d in distances],
               xlabel="Code distance", ylabel="ZZ failure probability",
               xlim=(-.5, len(distances) - .5))
    parity.set_ylim(0, parity.get_ylim()[1] * 1.20)
    for ax in (outcomes, parity):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
    fig.text(.10, .085, "ZZ failures are decoded 01 or 10 outcomes. Error bars show 95% Wilson "
             "intervals.", fontsize=9)
    save(fig, "bell/colour_code_bell.png", "Fig. 8a (patch preparation)")


def plot_memory(args, results):
    fig = Figure(figsize=(9, 5.5))
    ax = fig.subplots()
    fig.subplots_adjust(left=.12, right=.97, bottom=.21, top=.71)
    fig.suptitle("Colour-code memory", x=.12, ha="left", fontsize=18)
    ax.set_title(
        f"{args.rounds} extraction rounds in this run  ·  six Pauli eigenstates per distance",
        loc="left",
        fontsize=11)
    distances = sorted(results)
    hw = np.array([TABLE_1[d] for d in distances])
    ax.errorbar(np.array(distances) + .08,
                hw[:, 0],
                yerr=hw[:, 1:].T,
                fmt="s",
                capsize=4,
                color=PAPER_COLOUR,
                label="Helios-1 hardware · 20 rounds\nTesseract decoder (Table 1)")
    for d in distances:
        ax.annotate(f"{PAPER_FAILURES[d]}/{PAPER_SHOTS[d]:,}", (d + .08, TABLE_1[d][0]),
                    xytext=(3, -8), textcoords="offset points", va="top",
                    ha="left", fontsize=9, color=PAPER_COLOUR)
    zero_label = None
    for i, d in enumerate(distances):
        r = results[d]
        rate = r["per_cycle"]
        low, high = r["wilson_68"]
        x = d - .08
        if rate:
            ax.vlines(x, low, high, color=RUN_COLOUR)
        else:
            zero_label = "▼  68% upper bound for zero observed failures"
        ax.plot(x,
                rate or high,
                "o" if rate else "v",
                color=RUN_COLOUR,
                label=f"CUDA-Q Logical on {backend_label(args)}\n{DECODER}" if i == 0 else None)
        ax.annotate(f'{r["failures"]}/{r["shots"]}', (x, rate or high),
                    xytext=(-3, 7),
                    textcoords="offset points",
                    ha="right",
                    fontsize=9)
    ax.set(yscale="log",
           xlabel="Code distance",
           ylabel="Logical error probability per cycle",
           xticks=distances,
           xlim=(min(distances) - .6, max(distances) + .6))
    ax.margins(y=.25)
    ax.grid(axis="y", alpha=.24)
    ax.legend(loc="upper left", bbox_to_anchor=(.075, .90),
              bbox_transform=fig.transFigure, ncol=2, frameon=False, fontsize=9)
    fig.text(
        .12,
        .105,
        "Labels give failures / shots. Error bars show 68% Wilson intervals." +
        (f"   {zero_label}" if zero_label else ""),
        fontsize=9)
    save(fig, "memory/colour_code_memory.png", "Table 1 (Tesseract)")


def plot_rb(args, failures, totals, estimates, paper_epsilon):
    fig = Figure(figsize=(11, 5.8))
    raw, fits = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.97, bottom=.24, top=.73, wspace=.33)
    fig.suptitle("Two-qubit Clifford randomized benchmarking",
                 x=.08,
                 ha="left",
                 fontsize=18)
    raw.set_title("Measured recovery failures",
                  loc="left",
                  fontsize=11)
    fits.set_title("Fitted error per two-qubit Clifford",
                   loc="left",
                   fontsize=11)
    encodings = {1: "Bare", 3: "d = 3", 5: "d = 5"}
    for d, column in sorted(failures.items()):
        raw.plot(args.length,
                 np.asarray(column) / totals,
                 "o-",
                 label="Bare (no decoder)" if d == 1 else encodings[d])
    peak = max(np.max(np.asarray(column) / totals) for column in failures.values())
    top = min(1.03, max(.02, 1.15 * peak))
    if top >= .75:
        raw.axhline(.75, color="#666666", linestyle=":", label="RB asymptote")
    raw.set(xlabel="Random Cliffords before recovery",
            ylabel="Failure probability",
            xticks=args.length,
            ylim=(-.025 * top, top))
    raw.yaxis.set_major_formatter(PercentFormatter(1))
    raw.legend()
    distances = sorted(failures)
    positions = np.arange(len(distances))
    encoded = any(d > 1 for d in distances)
    run_label = (f"CUDA-Q Logical on {backend_label(args)}\nEncoded: {DECODER}"
                 if encoded else f"CUDA-Q on {backend_label(args)}\nBare qubits (no decoder)")
    paper_label = "Helios-1 hardware (Fig. 5)\n" + (
        "Encoded: Tesseract decoder" if encoded else "Bare qubits (no decoder)")
    fits.errorbar(positions + .10, [paper_epsilon[d] for d in distances],
                  yerr=np.array([FIGURE_5_ERRORS[d] for d in distances]).T,
                  fmt="s",
                  capsize=4,
                  color=PAPER_COLOUR,
                  label=paper_label)
    for i, d in enumerate(distances):
        value, interval = estimates[d]
        if value is not None:
            if interval is not None:
                fits.vlines(i - .10, *interval, color=RUN_COLOUR)
            fits.plot(i - .10, value, "o", color=RUN_COLOUR)
    if any(value is not None for value, _ in estimates.values()):
        fits.plot([], [], "o", color=RUN_COLOUR, label=run_label)
    else:
        # A single length still has measured data and a decoder to identify.
        raw.get_legend().set_title(run_label, prop={"size": 8})
    fits.set(xticks=positions,
             xticklabels=[encodings[d] for d in distances],
             xlim=(-.5, len(distances) - .5),
             xlabel="Encoding",
             ylabel="Error per Clifford")
    # A linear scale preserves interval widths even when a fit crosses zero.
    fits.yaxis.set_major_formatter(PercentFormatter(1))
    fits.legend(loc="upper left", bbox_to_anchor=(.075, .91),
                bbox_transform=fig.transFigure, ncol=2, frameon=False, fontsize=9)
    for ax in (raw, fits):
        ax.grid(axis="y", alpha=.24)
    sample = (
        "Paper sequence counts, 1 shot each" if args.paper_counts else
        f"Sequences per length: {args.circuits}    Shots per sequence: {args.shots}"
    )
    fig.text(
        .08,
        .13,
        f"{sample}    ·    Run: 95% intervals conditional on sampled sequences    ·    Hardware: published error bars",
        fontsize=9)
    missing = [
        encodings[d] for d, (value, _) in estimates.items() if value is None
    ]
    if encoded and not missing:
        fig.text(.08, .09, "Encoded circuits use one shared extraction round every seven random Cliffords.",
                 fontsize=9)
    if missing:
        reason = ("only one length sampled" if len(args.length) == 1 else
                  "observed failure fraction reached or exceeded 75%")
        fig.text(.08,
                 .09,
                 f"No fit for {', '.join(missing)} ({reason}).",
                 fontsize=9)
    save(fig, "clifford_rb/colour_code_clifford_rb.png", "Fig. 5")


def plot_teleport(args, states):
    """Plot receiver sign errors and Bell outcomes for all six test states."""
    fig = Figure(figsize=(11, 5.6))
    errors, branches = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.98, bottom=.23, top=.80, wspace=.30)
    fig.suptitle(f"State teleportation on {backend_label(args)}", fontsize=15)
    encodings = ((1, "Bare · 3 qubits", "#a24d17", "s", -.18),
                 (args.distance, f"Encoded · colour code d={args.distance}",
                  "#126683", "o", .18))
    for distance, label, color, marker, shift in encodings:
        rows = states[distance]
        for i, row in enumerate(rows):
            n, k = row["shots"], row["failures"]
            p, z = k / n, 1.96
            center = (k + z * z / 2) / (n + z * z)
            half = z * np.sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
            x = i + shift
            errors.vlines(x, max(0., center - half), center + half, color=color)
            errors.plot(x, p, marker, color=color, clip_on=False)
            errors.annotate(str(k), (x, center + half),
                            ha="center",
                            xytext=(0, 4),
                            textcoords="offset points",
                            fontsize=8,
                            color=color)
        counts = np.sum([r["branches"] for r in rows], axis=0)
        branches.bar(np.arange(4) + shift,
                     counts / counts.sum(),
                     width=.34,
                     color=color,
                     label=label)
    errors.set(xticks=np.arange(6),
               xticklabels=[r["state"] for r in states[1]],
               ylabel="Receiver sign error",
               xlabel="Teleported input")
    errors.set_ylim(0, errors.get_ylim()[1] * 1.18)
    branches.axhline(.25, color="#444444", linestyle="--", label="Ideal 25%")
    branches.set(xticks=np.arange(4),
                 xticklabels=["00", "01", "10", "11"],
                 xlabel="Sender bits (a, b)",
                 ylabel="Fraction of shots")
    handles, labels = branches.get_legend_handles_labels()
    fig.legend(handles,
               labels,
               loc="upper center",
               ncol=3,
               frameon=False,
               bbox_to_anchor=(.5, .93))
    for ax in (errors, branches):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel(
        f"{args.shots:,} shots per input per encoding · labels give failures · 95% Wilson intervals\n"
        f"Encoded: CUDA-Q Logical + {DECODER}   ·   Bare: no decoder\n"
        "Colour-code gadgets: Lavasani et al., arXiv:2610.24077 (2026).",
        fontsize=9)
    path = Path(__file__).with_name("teleport") / "colour_code_teleport.png"
    fig.savefig(path, dpi=160)
    print(f"Saved {path}", file=sys.stderr)
