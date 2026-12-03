# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Appendix C.2 confidence gap between the two largest logical-class masses."""
from functools import lru_cache
import numpy as np


def _active_width(columns):
    """Maximum number of detector parities crossing a fault-column boundary."""
    spans = {}
    for index, (detectors, _, _) in enumerate(columns):
        while detectors:
            bit = detectors & -detectors
            if bit in spans:
                spans[bit][1] = index
            else:
                spans[bit] = [index, index]
            detectors ^= bit
    counts = np.zeros(len(columns) + 1, dtype=int)
    for first, last in spans.values():
        counts[first] += 1
        counts[last] -= 1
    return int(counts.cumsum().max())


def decode(dem, syndromes, actual, gamma, beam, *, narrow_order=False):
    from frontier import FrontierModel, decode_frontier
    from frontier.progressive import ProgressiveColumn, build_frontier_layout
    columns = []
    for fault in dem.flattened():
        if fault.type != "error":
            continue
        p, = fault.args_copy()
        det = log = 0
        for target in fault.targets_copy():
            if target.is_relative_detector_id():
                det ^= 1 << target.val
            elif target.is_logical_observable_id():
                log ^= 1 << target.val
        columns.append((det, log, p))
    # Close early detectors first. Stim's serialized DEM is ordered by its
    # first detector, which need not be the last one touched by that fault.
    columns.sort(key=lambda col: (col[0].bit_length(), col[0]))
    if narrow_order:
        # Starting with the earliest touched detector can reduce the number
        # of open parity constraints. Only the exact DEM determines the order.
        earliest = sorted(columns, key=lambda col: (col[0] & -col[0], col[0]))
        columns = min((columns, earliest), key=_active_width)
    cols = [
        ProgressiveColumn("helix", i, str(i), i, (1 - p, p), (0, h), (0, l), h)
        for i, (h, l, p) in enumerate(columns)
    ]
    model = FrontierModel(
        tuple(cols), build_frontier_layout(cols,
                                           num_detectors=dem.num_detectors),
        dem.num_detectors, dem.num_observables)

    @lru_cache(maxsize=4096)
    def one(syndrome):
        result = decode_frontier(model, syndrome, K=beam, Delta=30.)
        return result.logical_hat, result.terminal_top_log_mass_gap

    accepted = wrong = unresolved = all_wrong = 0
    for record, truth in zip(syndromes, actual, strict=True):
        prediction, gap = one(
            int.from_bytes(np.packbits(record, bitorder="little"), "little"))
        bad = prediction != int.from_bytes(
            np.packbits(truth, bitorder="little"), "little")
        all_wrong += int(bad)
        if prediction is None:
            unresolved += 1
        elif gap >= gamma:
            accepted += 1
            wrong += int(bad)
    return all_wrong, {
        "gamma":
            gamma,
        "beam":
            beam,
        "accepted":
            accepted,
        "accepted_failures":
            wrong,
        "unresolved":
            unresolved,
        **({
            "max_active_detectors": model.layout.max_active_detectors
        } if narrow_order else {})
    }
