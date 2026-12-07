# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Fault-column and measurement maps for a selected Clifford surrogate path."""
from collections import Counter

import numpy as np
import stim
import cudaq_qec as qec


def fault_columns(circuit, detectors, observables, probability):
    """Propagate each of the fifteen Pauli faults of each entangler once.

    A channel before a random merge outcome has a meaningful *change* in its
    logical Pauli frame. Paired trajectories share the ideal randomness. No
    check constrains the value of the merge or an unknown terminal logical.
    Distinct Pauli labels at a single site are mutually exclusive; identical
    columns from independent sites combine by the XOR probability law.
    """
    sites = sum(inst.name in (
        "CX", "CZ") and not inst.targets_copy()[0].is_measurement_record_target
                for inst in circuit)
    if not sites:
        raise ValueError(
            "a decoder prefix requires at least one noisy entangler")
    # Iterate individual operations: the caller preserves sites as separate
    # instructions, including neighbouring instances of the same gate.
    sim = stim.FlipSimulator(batch_size=15 * sites,
                             num_qubits=52,
                             disable_stabilizer_randomization=True)
    site = 0
    for inst in circuit:
        sim.do(inst)
        targets = inst.targets_copy()
        if inst.name not in ("CX",
                             "CZ") or targets[0].is_measurement_record_target:
            continue
        u, v = (t.value for t in targets)
        for op in range(1, 16):
            col = 15 * site + op - 1
            sim.set_pauli_flip(op >> 2, qubit_index=u, instance_index=col)
            sim.set_pauli_flip(op & 3, qubit_index=v, instance_index=col)
        site += 1
    flips = sim.get_measurement_flips(bit_packed=True)
    rows = np.stack([
        np.bitwise_xor.reduce(flips[list(row)], axis=0)
        for row in (*detectors, *observables)
    ])
    columns = np.packbits(np.unpackbits(rows, axis=1,
                                        bitorder="little")[:, :15 * sites],
                          axis=0,
                          bitorder="little").T
    # Only nonzero signatures need to be submitted to the decoder.
    total = {}
    zero = bytes(columns.shape[1])
    for offset in range(0, len(columns), 15):
        counts = Counter(row.tobytes() for row in columns[offset:offset + 15])
        for key, count in counts.items():
            if key != zero:
                p = count * probability / 15
                old = total.get(key, 0.)
                total[key] = old + p - 2 * old * p
    bits = np.unpackbits(np.frombuffer(b"".join(total),
                                       dtype=np.uint8).reshape(len(total), -1),
                         axis=1,
                         bitorder="little").T
    sparse = [np.flatnonzero(row).tolist() for row in bits[:len(rows)]]
    return sparse[:len(detectors)], sparse[len(detectors):], list(
        total.values())


def decoder_config(session, circuit, detectors, observables, p, *, scale, cap,
                   order):
    """Configure one causal prefix or terminal path using its actual record order."""
    checks, flips, priors = fault_columns(circuit, detectors, observables, p)
    cfg = qec.decoder_config()
    cfg.id, cfg.type = session, "nv-qldpc-decoder"
    cfg.block_size, cfg.syndrome_size = len(priors), len(detectors)
    cfg.H_sparse, cfg.O_sparse = qec.d_sparse(checks), qec.d_sparse(flips)
    cfg.D_sparse, cfg.error_rate_vec = qec.d_sparse(detectors), priors
    options = dict(use_sparsity=True,
                   bp_method=0 if scale is None else 1,
                   max_iterations=cap,
                   use_osd=True,
                   osd_method=3,
                   osd_order=order)
    if scale is not None:
        options["scale_factor"] = scale
    cfg.decoder_custom_args = options
    return cfg
