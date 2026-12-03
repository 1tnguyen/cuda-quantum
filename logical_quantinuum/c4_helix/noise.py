# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Instrument physical Logical gadgets for CUDA-Q's Stim target."""
import math
from collections import Counter

import cudaq
import numpy as np
import stim

from .statistics import annotations, mask, reduce_row

# Ratios to the reference noise scale p = .001.
HELIOS_IDLE_RATIO = .017
HELIOS_CROSSTALK_RATIO = .05


def exposure_ratios(helios, idle_ratio, crosstalk_ratio):
    if idle_ratio is None:
        idle_ratio = HELIOS_IDLE_RATIO if helios else .1
    if crosstalk_ratio is None:
        crosstalk_ratio = HELIOS_CROSSTALK_RATIO if helios else 0.
    return idle_ratio, crosstalk_ratio


def independent(rows):
    """Keep the first independent measurement parities in extraction order."""
    basis = {}
    for support in rows:
        residual = reduce_row(mask(support), basis)
        if residual:
            basis[residual.bit_length() - 1] = residual
            yield support


def _schedule(circuit, helios):
    ready = [0] * circuit.num_qubits
    occupied = Counter()
    entanglers = Counter()
    gates = []
    for inst in circuit:
        targets = [t.value for t in inst.targets_copy()]
        if inst.name not in ("R", "H", "X", "Z", "S", "S_DAG", "CX", "CZ", "M"):
            raise ValueError(f"unexpected physical gate {inst.name}")
        arity = 2 if inst.name in ("CX", "CZ") else 1
        for i in range(0, len(targets), arity):
            group = targets[i:i + arity]
            tick = max(ready[q] for q in group)
            if helios:
                while occupied[tick] >= 8 or (arity == 2 and
                                              entanglers[tick] >= 4):
                    tick += 1
                occupied[tick] += 1
                entanglers[tick] += arity == 2
            for q in group:
                ready[q] = tick + 1
            gates.append((inst.name, group, tick))
    return gates


def noisy_window(ideal,
                 p,
                 idle_ratio,
                 *,
                 helios,
                 crosstalk_ratio,
                 mid,
                 width,
                 continuation=False,
                 barrier=False,
                 metrics=None):
    """Instrument one causal window, closing live-carrier waits at feedback."""
    if not 0 <= mid <= ideal.num_measurements or width < ideal.num_qubits:
        raise ValueError(
            "window readout count or carrier width is inconsistent")
    gates = _schedule(ideal, helios)
    flashes = Counter()
    for name, _, tick in gates:
        if name == "M" and mid:
            flashes[tick] += 1
            mid -= 1
    exposure = [0]
    for tick in range(1 + max(t for _, _, t in gates)):
        exposure.append(exposure[-1] + flashes[tick])

    if metrics is not None:
        metrics.update(scheduled_slots=len(exposure) - 1,
                       two_qubit_gates=sum(len(g) == 2 for _, g, _ in gates),
                       mid_readouts=exposure[-1],
                       idle_carrier_slots=0,
                       spectator_exposures=0)
    circuit = stim.Circuit()
    ready = [0] * width
    if helios:
        scale = p / .001
        p1 = scale * 3.75e-5  # (3/2) times measured single-qubit infidelity
        p2 = scale * 7.9e-4 * 1.25
        spam = scale * 3.3e-4 / 2
    else:
        p1, p2, spam = p / 10, p, p

    def waiting(q, tick):
        wait = tick - ready[q]
        n = (exposure[tick] -
             exposure[max(0, ready[q] - 1)] if ready[q] or continuation else 0)
        if metrics is not None:
            metrics["idle_carrier_slots"] += wait
            metrics["spectator_exposures"] += n
        if wait and idle_ratio and p:
            flip = -math.expm1(wait * math.log1p(-2 * p * idle_ratio)) / 2
            circuit.append("Z_ERROR", [q], flip)
        if n and crosstalk_ratio and p:
            prob = -.75 * math.expm1(
                n * math.log1p(-4 * crosstalk_ratio * p / 3))
            circuit.append("DEPOLARIZE1", [q], prob)

    for name, group, tick in gates:
        for q in group:
            if name != "R":
                waiting(q, tick)
            ready[q] = tick + 1
        if name == "M" and spam:
            circuit.append("X_ERROR", group, spam)
        circuit.append(name, group)
        if p and name != "M":
            if name == "R":
                circuit.append("X_ERROR", group, spam)
            elif len(group) == 2:
                circuit.append("DEPOLARIZE2", group, p2)
            else:
                circuit.append("DEPOLARIZE1", group, p1)
    if barrier:
        end = len(exposure) - 1
        for q in range(width):
            waiting(q, end)
    return circuit


def physical_circuit(compiled,
                     p,
                     idle_ratio,
                     *,
                     helios,
                     crosstalk_ratio=None,
                     metrics=None):
    idle_ratio, crosstalk_ratio = exposure_ratios(helios, idle_ratio,
                                                  crosstalk_ratio)
    mid = compiled.circuit.num_measurements - compiled.parts[-1][
        1].num_measurements
    circuit = noisy_window(compiled.circuit,
                           p,
                           idle_ratio,
                           helios=helios,
                           crosstalk_ratio=crosstalk_ratio,
                           mid=mid,
                           metrics=metrics,
                           width=compiled.circuit.num_qubits)
    return annotate(compiled, circuit)


def annotate(compiled, circuit):
    det, obs = annotations(compiled)
    det = list(independent(det))
    n = circuit.num_measurements
    for row in det:
        circuit.append("DETECTOR", [stim.target_rec(i - n) for i in row])
    for k, row in enumerate(obs):
        circuit.append("OBSERVABLE_INCLUDE",
                       [stim.target_rec(i - n) for i in row], k)
    return circuit, det, obs


def instrumented_kernel(circuit):
    """Emit the physical circuit with explicit CUDA-Q apply_noise operations."""
    kernel = cudaq.make_kernel()
    register = kernel.qalloc(circuit.num_qubits)
    qubits = [register[i] for i in range(circuit.num_qubits)]
    records = []
    channels = {
        "X_ERROR": cudaq.XError,
        "Z_ERROR": cudaq.ZError,
        "DEPOLARIZE1": cudaq.Depolarization1,
        "DEPOLARIZE2": cudaq.Depolarization2
    }
    for inst in circuit:
        targets = [t.value for t in inst.targets_copy()]
        name = inst.name
        params = inst.gate_args_copy()
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            raw = [records[index] for index in targets]
            if name == "DETECTOR":
                kernel.detector(*raw)
            else:
                kernel.logical_observable(*raw, observable_index=int(params[0]))
            continue
        arity = 2 if name in ("CX", "CZ", "DEPOLARIZE2") else 1
        for i in range(0, len(targets), arity):
            group = [qubits[q] for q in targets[i:i + arity]]
            if name in channels:
                kernel.apply_noise(channels[name], *params, *group)
            elif name == "M":
                records.append(kernel.mz(*group))
            elif name == "R":
                kernel.reset(*group)
            elif name in ("CX", "CZ", "H", "X", "Z", "S", "S_DAG"):
                getattr(kernel,
                        "sdg" if name == "S_DAG" else name.lower())(*group)
            else:
                raise ValueError(f"unsupported physical operation {name}")
    return kernel


def write_circuit(circuit, path):
    """Preserve composed noise probabilities across a Stim text round trip."""
    with path.open("w") as stream:
        for inst in circuit:
            # Stim's default circuit printer rounds gate arguments to six
            # significant digits. Keep its target and annotation formatting.
            line = str(inst)
            if inst.gate_args_copy():
                _, sep, targets = line.partition(" ")
                params = ",".join(
                    format(v, ".17g") for v in inst.gate_args_copy())
                line = f"{inst.name}({params}){sep}{targets}"
            print(line, file=stream)


def cudaq_dem(kernel, circuit):
    result = cudaq.dem_from_kernel(kernel,
                                   noise_model=cudaq.NoiseModel(),
                                   return_measurement_matrices=False)
    dem = stim.DetectorErrorModel(result.dem)
    if not dem.approx_equals(circuit.detector_error_model(), atol=1e-12):
        raise ValueError(
            "CUDA-Q apply_noise DEM disagrees with the sampled circuit")
    return dem


def sample_records(kernel, circuit, shots, seed):
    """Sample explicit noisy measurements, preserving mid-circuit record order."""
    cudaq.set_random_seed(seed)
    results = cudaq.sample(kernel,
                           shots_count=shots,
                           explicit_measurements=True,
                           noise_model=cudaq.NoiseModel())
    rows = results.get_sequential_data()
    if len(rows) != shots or any(
            len(row) != circuit.num_measurements for row in rows):
        raise ValueError("CUDA-Q returned an unexpected physical record shape")
    raw = np.frombuffer("".join(rows).encode("ascii"),
                        dtype=np.uint8).reshape(shots, -1)
    return circuit.compile_m2d_converter().convert(measurements=raw == ord("1"),
                                                   separate_observables=True)


def check_marginals(dem, syndromes, truth):
    """Compare each CUDA-Q record parity with its exact marginal under the DEM."""
    from scipy.stats import binomtest
    parity_bias = np.ones(dem.num_detectors + dem.num_observables)
    for fault in dem.flattened():
        if fault.type != "error":
            continue
        prob, = fault.args_copy()
        for target in fault.targets_copy():
            if target.is_relative_detector_id():
                parity_bias[target.val] *= 1 - 2 * prob
            elif target.is_logical_observable_id():
                parity_bias[dem.num_detectors + target.val] *= 1 - 2 * prob
    expected = (1 - parity_bias) / 2
    counts = np.concatenate([syndromes.sum(axis=0), truth.sum(axis=0)])
    pvalues = [
        binomtest(k, len(truth), p).pvalue
        for k, p in zip(counts, expected, strict=True)
    ]
    cutoff = .01 / len(pvalues)
    return dict(comparisons=len(pvalues),
                min_p=min(pvalues),
                bonferroni_cutoff=cutoff,
                outside=int(sum(p < cutoff for p in pvalues)))
