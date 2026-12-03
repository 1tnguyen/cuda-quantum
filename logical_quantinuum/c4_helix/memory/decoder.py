# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Whole-shot Tesseract decoding for the memory benchmark."""
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import repeat

import numpy as np
from tesseract_decoder import tesseract

from ..statistics import mask, positions


def _fault_basis(signatures, priors):
    """Factor the detector matrix once, pivoting on the most likely faults first."""
    basis = {}
    for index in sorted(range(len(priors)),
                        key=priors.__getitem__,
                        reverse=True):
        syndrome, faults = signatures[index], 1 << index
        while syndrome:
            pivot = syndrome.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = syndrome, faults
                break
            row, explanation = basis[pivot]
            syndrome ^= row
            faults ^= explanation
    return basis


def _solve_syndrome(basis, syndrome):
    faults = 0
    while syndrome:
        pivot = syndrome.bit_length() - 1
        if pivot not in basis:
            raise ValueError("sampled syndrome is outside the DEM column space")
        row, explanation = basis[pivot]
        syndrome ^= row
        faults ^= explanation
    return list(positions(faults))


def replay(dem, syndromes, truth):
    """Select retries by the decoder flag alone. Truth is used only for scoring."""

    @lru_cache(None)
    def decoder(limit, reverse=False):
        order = ({
            "det_orders": [list(reversed(range(dem.num_detectors)))]
        } if reverse else {
            "num_det_orders": 1
        })
        return tesseract.TesseractConfig(dem=dem,
                                         det_beam=6,
                                         pqlimit=limit,
                                         **order).compile_decoder()

    before = np.zeros_like(truth)
    after = np.zeros_like(truth)
    flagged = np.zeros(len(truth), dtype=bool)
    remaining = np.zeros(len(truth), dtype=bool)
    empty = 0
    signatures = []
    basis = None
    for i in np.flatnonzero(syndromes.any(axis=1)):
        first = decoder(30000)
        faults = first.decode_to_errors(syndromes[i])
        before[i] = first.get_observables_from_errors(faults)
        after[i] = before[i]
        flagged[i] = first.low_confidence_flag
        if flagged[i]:
            empty += not faults
            if not signatures:
                signatures = [
                    mask(t.val
                         for t in f.targets_copy()
                         if t.is_relative_detector_id())
                    for f in dem.flattened()
                    if f.type == "error"
                ]
            actual_syndrome = int.from_bytes(
                np.packbits(syndromes[i], bitorder="little"), "little")
            for reverse in (False, True):
                retry = decoder(200000, reverse)
                alternative = retry.decode_to_errors(syndromes[i])
                if not retry.low_confidence_flag:
                    break
            else:
                # Complete an exhausted search with a syndrome-consistent
                # correction. Count these shots separately in the report.
                remaining[i] = True
                if basis is None:
                    priors = [
                        f.args_copy()[0]
                        for f in dem.flattened()
                        if f.type == "error"
                    ]
                    basis = _fault_basis(signatures, priors)
                alternative = _solve_syndrome(basis, actual_syndrome)
            explained = 0
            for fault_id in alternative:
                explained ^= signatures[fault_id]
            if explained != actual_syndrome:
                raise ValueError("correction inconsistent with the syndrome")
            after[i] = first.get_observables_from_errors(alternative)
    wrong = (before != truth).any(axis=1)
    final = (after != truth).any(axis=1)
    summary = dict(failures=int(wrong.sum()),
                   flagged=int(flagged.sum()),
                   flagged_failures=int(wrong[flagged].sum()),
                   flagged_empty=empty)
    summary.update(after_retry=int(final.sum()),
                   still_flagged=int(remaining.sum()),
                   still_flagged_failures=int(final[remaining].sum()))
    return wrong, summary


def _map_shots(function, dem, syndromes, truth, workers, *options):
    count = min(workers, len(truth))
    if count <= 1:
        return [function(dem, syndromes, truth, *options)]
    # Sample once upstream. Chunk boundaries cannot redraw faults or change
    # which logical truth belongs to a detector record.
    with ProcessPoolExecutor(
            count, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(
            pool.map(function, repeat(dem, count),
                     np.array_split(syndromes, count),
                     np.array_split(truth, count),
                     *(repeat(option, count) for option in options)))


def replay_batches(dem, syndromes, truth, workers):
    chunks = _map_shots(replay, dem, syndromes, truth, workers)
    totals = Counter()
    for _, summary in chunks:
        totals.update(summary)
    return np.concatenate([wrong for wrong, _ in chunks]), dict(totals)


def frontier_batches(dem, syndromes, truth, workers, gamma, beam, measurements):
    from ..statistics import decode_shots
    chunks = _map_shots(partial(decode_shots, narrow_order=True), dem,
                        syndromes, truth, workers, gamma, beam, measurements)
    result = chunks[0].copy()
    for key in ("shots", "failures", "raw_failures", "accepted",
                "accepted_failures", "unresolved"):
        result[key] = sum(chunk[key] for chunk in chunks)
    return result
