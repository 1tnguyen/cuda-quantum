# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Construct deterministic check parities and decode the full measured circuit."""
import math

import cudaq
import numpy as np
import stim


def mask(row):
    result = 0
    for i in row:
        result ^= 1 << i
    return result


def positions(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def reduce_row(row, basis):
    remainder = 0
    while row:
        pivot = row.bit_length() - 1
        if pivot in basis:
            row ^= basis[pivot]
        else:
            remainder |= 1 << pivot
            row ^= 1 << pivot
    return remainder


def flow_basis(compiled):
    # Eliminate output stabilizers, then reduce masks modulo *all* ideal
    # measurement-only flows. The residual is the intrinsic random sign.
    end = compiled.circuit.copy()
    end.append("R", range(end.num_qubits))
    flows = {}
    for flow in end.flow_generators():
        if flow.input_copy().weight or flow.output_copy().weight:
            continue
        row = reduce_row(mask(flow.measurements_copy()), flows)
        if row:
            flows[row.bit_length() - 1] = row
    return flows


def annotations(compiled):
    flows = flow_basis(compiled)
    history = {}
    previous = {}
    detectors = []
    observables = []
    for is_check, rows in ((True, compiled.checks),
                           (False, [(None, r) for r in compiled.witnesses])):
        for label, support in rows:
            raw = mask(support)
            if isinstance(label, tuple):
                earlier = previous.get(label, 0)
                previous[label] = raw
                raw ^= earlier
            signature = reduce_row(raw, flows)
            # Each pivot stores both an independent gauge and its raw records.
            # Prefer recent syndrome records to keep consecutive rounds local.
            residual = signature
            parity = raw
            while residual and residual.bit_length() - 1 in history:
                known, record = history[residual.bit_length() - 1]
                residual ^= known
                parity ^= record
            if is_check:
                if residual:
                    history[residual.bit_length() - 1] = (residual, parity)
                else:
                    detectors.append(tuple(positions(parity)))
                    if signature:
                        history[signature.bit_length() - 1] = (signature, raw)
            elif residual:
                raise ValueError(
                    "logical witness is random after sign tracking")
            else:
                observables.append(tuple(positions(parity)))
    return detectors, observables


def noisy_circuit(compiled, p, idle_ratio=0.):
    """Unreduced Appendix C reference for memory detector diagnostics."""
    from .noise import noisy_window
    det, obs = annotations(compiled)
    noisy = noisy_window(compiled.circuit,
                         p,
                         idle_ratio,
                         helios=False,
                         crosstalk_ratio=0.,
                         width=compiled.circuit.num_qubits,
                         mid=compiled.circuit.num_measurements -
                         compiled.parts[-1][1].num_measurements)
    n = noisy.num_measurements
    for row in det:
        noisy.append("DETECTOR", [stim.target_rec(i - n) for i in row])
    for i, row in enumerate(obs):
        noisy.append("OBSERVABLE_INCLUDE",
                     [stim.target_rec(j - n) for j in row], i)
    return noisy, det, obs


def check_cudaq(compiled, det, obs):
    # Execute the actual physical lowering. Sample formatting, record order and
    # frame corrections are checked independently from the fast Stim sampler.
    cudaq.set_target("stim")
    raw = np.asarray(cudaq.run(compiled.physical, shots_count=4), dtype=bool)
    ref = compiled.circuit.reference_sample()
    if raw.shape != (4, len(ref)):
        raise ValueError(
            f"CUDA-Q record shape {raw.shape}, expected (4,{len(ref)})")
    for row in det + obs:
        if np.any(np.logical_xor.reduce((raw ^ ref)[:, row], axis=1)):
            raise ValueError(
                "CUDA-Q and the Fabric Clifford projection disagree")
    if any(np.logical_xor.reduce(ref[list(row)]) for row in obs):
        raise ValueError(
            "ideal physical circuit returned the wrong logical state")


def export_qir(physical, directory, name):
    from cudaq.kernel.kernel_decorator import _kernel_from_quake
    directory.mkdir(parents=True, exist_ok=True)
    kernel = _kernel_from_quake(physical.to_quake())
    (directory / f"{name}.ll").write_text(
        cudaq.translate(kernel, format="qir-adaptive:1.0"))


def validate_model(compiled, circuit, det, obs, directory, name):
    from .noise import cudaq_dem, instrumented_kernel, write_circuit
    check_cudaq(compiled, det, obs)
    kernel = instrumented_kernel(circuit)
    dem = cudaq_dem(kernel, circuit)
    if directory is not None:
        export_qir(compiled.physical, directory, name)
        write_circuit(circuit, directory / f"{name}.stim")
        dem.to_file(directory / f"{name}.dem")
        (directory / f"{name}-noise.qke").write_text(str(kernel))
    return kernel, dem


def save_decoder_records(directory, name, detectors, observables):
    """Preserve paired shot data for replay with other whole-shot decoders."""
    if directory is not None:
        np.savez_compressed(directory / f"{name}-records.npz",
                            detectors=detectors,
                            observables=observables)


def score(dem, syndromes, truth, gamma, beam, workers, measurements):
    from .memory.decoder import frontier_batches, replay_batches
    if gamma is not None:
        return frontier_batches(dem, syndromes, truth, workers, gamma, beam,
                                measurements)
    _, result = replay_batches(dem, syndromes, truth, workers)
    return dict(shots=len(truth),
                failures=result["after_retry"],
                raw_failures=int(truth.any(axis=1).sum()),
                retried=result["flagged"],
                still_flagged=result["still_flagged"],
                still_flagged_failures=result["still_flagged_failures"],
                measurements=measurements,
                detectors=dem.num_detectors,
                dem_errors=dem.num_errors)


def bare_failure_probability(dem, groups):
    """Probability of any wrong bit in a one- or two-witness bare group."""
    width, remainder = divmod(dem.num_observables, groups)
    if dem.num_detectors or remainder or width not in (1, 2):
        raise ValueError("expected one or two bare witnesses per group")
    # Fourier inversion on each group's parity bits gives P(all zero). Each
    # independent DEM fault multiplies a parity bias by 1-2p if it flips it.
    biases = np.ones((groups, 1 << width))
    for fault in dem.flattened():
        if fault.type != "error":
            continue
        support = {}
        for target in fault.targets_copy():
            group, bit = divmod(target.val, width)
            support[group] = support.get(group, 0) ^ (1 << bit)
        for group, mask in support.items():
            for parity in range(1, 1 << width):
                if (parity & mask).bit_count() % 2:
                    biases[group, parity] *= 1 - 2 * fault.args_copy()[0]
    return float(1 - biases.mean())


def sample(compiled,
           p,
           shots,
           seed,
           *,
           idle_ratio=None,
           helios=True,
           crosstalk_ratio=None,
           workers=1,
           gamma=None,
           beam=256,
           dem_dir=None,
           name="circuit",
           groups=1):
    from .noise import physical_circuit, sample_records
    metrics = {}
    circuit, det, obs = physical_circuit(compiled,
                                         p,
                                         idle_ratio,
                                         helios=helios,
                                         metrics=metrics,
                                         crosstalk_ratio=crosstalk_ratio)
    kernel, dem = validate_model(compiled, circuit, det, obs, dem_dir, name)
    syndromes, truth = sample_records(kernel, circuit, shots, seed)
    save_decoder_records(dem_dir, name, syndromes, truth)
    if groups > 1:
        if dem.num_detectors or gamma is not None:
            raise ValueError(
                "grouped endpoints require unencoded, unconditional measurements"
            )
        failures = int(truth.reshape(shots, groups, -1).any(axis=2).sum())
        counts = dict(shots=shots,
                      trials=shots * groups,
                      failures=failures,
                      raw_failures=failures,
                      detectors=0,
                      measurements=circuit.num_measurements,
                      dem_errors=dem.num_errors)
    else:
        counts = score(dem, syndromes, truth, gamma, beam, workers,
                       circuit.num_measurements)
    if dem.num_detectors == 0 and dem.num_observables in (groups, 2 * groups):
        counts["exact_bare_failure_probability"] = bare_failure_probability(
            dem, groups)
    return counts | metrics


def decode_shots(dem,
                 syndromes,
                 actual,
                 gamma,
                 beam,
                 num_measurements,
                 *,
                 narrow_order=False):
    from .frontier import decode
    shots = len(actual)
    if dem.num_errors:
        failures, extra = decode(dem,
                                 syndromes,
                                 actual,
                                 gamma,
                                 beam,
                                 narrow_order=narrow_order)
    else:
        failures = int(actual.any(axis=1).sum())
        extra = dict(gamma=gamma,
                     accepted=shots,
                     accepted_failures=failures,
                     unresolved=0)
    return {
        "shots": shots,
        "failures": failures,
        "raw_failures": int(actual.any(axis=1).sum()),
        "detectors": dem.num_detectors,
        "measurements": num_measurements,
        "dem_errors": dem.num_errors,
        **extra
    }


def interval(k, n):
    """Wilson 95% binomial interval, including zero-event samples."""
    z = 1.959963984540054
    p = k / n
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [
        0.0 if k == 0 else max(0, (p + z * z / (2 * n) - radius) /
                               (1 + z * z / n)),
        1.0 if k == n else min(1,
                               (p + z * z / (2 * n) + radius) / (1 + z * z / n))
    ]
