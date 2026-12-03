# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Appendix A.2/C: sample measurement-dependent paths and decode their own DEMs."""
from collections import Counter, defaultdict
import numpy as np
import stim
from ..noise import annotate, noisy_window
from ..statistics import (flow_basis, mask, positions, reduce_row,
                          save_decoder_records, score, validate_model)
from .trajectory import run_windows


def triggers(short):
    """Express noiseless inner-check signs in the measured preparation frame."""
    flows = flow_basis(short)
    basis = {}
    expected = []
    count = 0
    ref = short.circuit.reference_sample()
    for tag, part in short.parts:
        if tag in ("prep", "decision"):
            rows = []
            for i in range(count, count + part.num_measurements):
                signature = reduce_row(1 << i, flows)
                raw = 0
                while signature and signature.bit_length() - 1 in basis:
                    known, bits = basis[signature.bit_length() - 1]
                    signature ^= known
                    raw ^= bits
                if tag == "prep" and signature:
                    basis[signature.bit_length() - 1] = (signature,
                                                         raw ^ (1 << i))
                elif tag == "decision":
                    if signature:
                        raise ValueError(
                            "inner sign cannot be predicted from preparation")
                    parity = bool(ref[i]) ^ bool(
                        sum(int(ref[j]) for j in positions(raw)) % 2)
                    rows.append((raw, parity))
            if tag == "decision":
                expected.append(rows)
        count += part.num_measurements
    return expected


def check_trigger_coverage(compiled, expected, detectors):
    """Conditioning on the detector record must determine every path choice."""
    basis = {}
    for row in detectors:
        residual = reduce_row(mask(row), basis)
        if residual:
            basis[residual.bit_length() - 1] = residual
    cursor = round_index = 0
    for tag, part in compiled.parts:
        if tag == "decision":
            for j, (prep_support, _) in enumerate(expected[round_index]):
                parity = (1 << (cursor + j)) ^ prep_support
                if reduce_row(parity, basis):
                    raise ValueError(
                        "adaptive trigger is missing from the decoder's syndrome"
                    )
            round_index += 1
        cursor += part.num_measurements


def two_qubit_gates(circuit):
    return sum(
        len(i.targets_copy()) // 2 for i in circuit if i.name in ("CX", "CZ"))


def windows(compiled, p, idle_ratio, helios, crosstalk_ratio, width):
    """An upper check cannot start before the measured inner trigger is ready."""
    segments = []
    ideal = stim.Circuit()
    for tag, part in compiled.parts:
        ideal += part
        if tag == "decision":
            segments.append(ideal)
            ideal = stim.Circuit()
    segments.append(ideal)
    circuits, exposures = [], []
    for i, segment in enumerate(segments):
        terminal = i == len(segments) - 1
        mid = segment.num_measurements
        if terminal:
            mid -= compiled.parts[-1][1].num_measurements
        metrics = {}
        circuits.append(
            noisy_window(segment,
                         p,
                         idle_ratio,
                         helios=helios,
                         crosstalk_ratio=crosstalk_ratio,
                         mid=mid,
                         width=width,
                         continuation=i > 0,
                         barrier=not terminal,
                         metrics=metrics))
        exposures.append(Counter(metrics))
    return circuits, exposures


def sample_paths(build,
                 p,
                 shots,
                 seed,
                 *,
                 idle_ratio,
                 helios,
                 crosstalk_ratio,
                 workers=1,
                 gamma=None,
                 beam=256,
                 dem_dir=None,
                 name="adaptive"):
    short, full = build(False), build(True)
    expected = triggers(short)
    if expected != triggers(full):
        raise ValueError(
            "upper checks changed the noiseless inner sign convention")
    for (tag, a), (other, b) in zip(short.parts, full.parts, strict=True):
        if tag != other or (tag != "upper" and a != b):
            raise ValueError(
                "adaptive alternatives have incompatible physical prefixes")
    # Check the independent Logical conditional lowering and export its QIR.
    from .runtime import run_adaptive, split_record
    ideal, _, _ = annotate(short, short.circuit.copy())
    converter = ideal.compile_m2d_converter()
    for row in run_adaptive(short,
                            full,
                            expected,
                            4,
                            output_dir=dem_dir,
                            name=name):
        path, raw = split_record(row, short, full)
        detections, truth = converter.convert(measurements=np.asarray(
            [raw], dtype=bool),
                                              separate_observables=True)
        if any(path) or detections.any() or truth.any():
            raise ValueError(
                "ideal conditional CUDA-Q record disagrees with its DEM")

    width = max(short.circuit.num_qubits, full.circuit.num_qubits)
    variants, exposures = zip(*(windows(model, p, idle_ratio, helios,
                                        crosstalk_ratio, width)
                                for model in (short, full)),
                              strict=True)
    grouped = defaultdict(list)
    for path, raw in run_windows(variants, expected, shots, seed, width):
        grouped[path].append(raw)
    failures = raw_failures = accepted = accepted_failures = unresolved = 0
    retried = still_flagged = still_flagged_failures = 0
    exposure_totals = Counter()
    by_full_branches = defaultdict(Counter)
    for path, records in grouped.items():
        compiled = short if not any(path) else full if all(path) else build(
            path)
        path_exposure = exposures[0][0].copy()
        noisy = variants[0][0].copy()
        for i, decision in enumerate(path, 1):
            noisy += variants[decision][i]
            path_exposure.update(exposures[decision][i])
        if noisy.without_noise() != compiled.circuit:
            raise ValueError(
                "trajectory gate stream differs from the realized Logical path")
        for key, value in path_exposure.items():
            exposure_totals[key] += len(records) * value
        noisy, det, obs = annotate(compiled, noisy)
        check_trigger_coverage(compiled, expected, det)
        path_name = "".join("1" if decision else "0" for decision in path)
        _, dem = validate_model(compiled, noisy, det, obs, dem_dir,
                                f"{name}-{path_name}")
        detections, truth = noisy.compile_m2d_converter().convert(
            measurements=np.asarray(records, dtype=bool),
            separate_observables=True)
        save_decoder_records(dem_dir, f"{name}-{path_name}", detections, truth)
        counts = score(dem, detections, truth, gamma, beam, workers,
                       noisy.num_measurements)
        by_full_branches[sum(path)].update({
            key: counts[key]
            for key in ("shots", "raw_failures", "failures", "retried",
                        "still_flagged", "unresolved")
            if key in counts
        })
        failures += counts["failures"]
        raw_failures += counts["raw_failures"]
        retried += counts.get("retried", 0)
        still_flagged += counts.get("still_flagged", 0)
        still_flagged_failures += counts.get("still_flagged_failures", 0)
        if gamma is not None:
            accepted += counts["accepted"]
            accepted_failures += counts["accepted_failures"]
            unresolved += counts["unresolved"]
    out = {
        "shots":
            shots,
        "failures":
            failures,
        "raw_failures":
            raw_failures,
        "paths":
            len(grouped),
        "rounds":
            len(expected),
        "all_upper_two_qubit_gates":
            two_qubit_gates(full.circuit),
        "fixed_two_qubit_gates":
            two_qubit_gates(build(None).circuit),
        "full_branches":
            sum(sum(path) * len(records) for path, records in grouped.items())
    }
    out.update({f"mean_{key}": n / shots for key, n in exposure_totals.items()})
    out["by_full_branches"] = dict(sorted(by_full_branches.items()))
    if gamma is None:
        out.update(retried=retried,
                   still_flagged=still_flagged,
                   still_flagged_failures=still_flagged_failures)
    if gamma is not None:
        out.update(accepted=accepted,
                   accepted_failures=accepted_failures,
                   unresolved=unresolved)
    return out
