# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compare the executed round's detector and logical fault signatures with its DEM."""
from itertools import count

import pytest
import stim
import yaml

import cudaq.logical as cql
import cudaq_edem as edem
from logical_quantinuum.colour_code.architecture import _gadget_edem
from logical_quantinuum.colour_code.device import colour_device
from logical_quantinuum.colour_code.frames import lower_extraction_frames
from logical_quantinuum.colour_code.gadgets import lattice
from logical_quantinuum.colour_code.memory.run import memory, Y_BASIS
from logical_quantinuum.gadget_network import decoder_configuration, measurement_maps


def executed_circuit(module, noise):
    """Read the physical wire SSA and the measurement handles actually enqueued to CUDA-QX."""
    circuit = stim.Circuit()
    carriers, bits, slots, buffers = {}, {}, {}, {}
    indices = count()
    submitted = []
    entry, = (op for op in module.body.operations
              if "cudaq-entrypoint" in op.attributes)
    for view in entry.regions[0].blocks[0].operations:
        op = view.operation
        name, args = op.name, list(op.operands)
        if name == "quake.null_wire":
            carriers[op.result] = next(indices)
        elif name == "quake.discriminate":
            bits[op.result] = bits[args[0]]
        elif name.startswith("quake.") and name != "quake.sink":
            qs = [carriers[a] for a in args]
            gate = name[6:].upper()
            if gate == "MZ":
                bits[op.results[0]] = {circuit.num_measurements}
                gate = "M"
            elif gate == "RESET":
                gate = "R"
            elif gate == "S" and "is_adj" in op.attributes:
                gate = "S_DAG"
            elif len(qs) == 2:
                # All extraction role swaps and frame feedback are software.
                assert gate == "X"
                gate = "CX"
            if gate == "M":
                circuit.append(gate, qs, noise.before_measure_flip_probability)
            else:
                circuit.append(gate, qs)
                if gate == "R":
                    circuit.append("X_ERROR", qs,
                                   noise.after_reset_flip_probability)
                elif gate == "CX":
                    if noise.after_two_qubit_depolarization:
                        circuit.append("DEPOLARIZE2", qs,
                                       noise.after_two_qubit_depolarization)
                    if isinstance(noise,
                                  cql.compiler.IndependentCXDepolarizingNoise):
                        circuit.append("DEPOLARIZE1", qs, noise.probability)
                else:
                    circuit.append("DEPOLARIZE1", qs,
                                   noise.after_clifford_depolarization)
            carriers.update(zip(list(op.results)[-len(qs):], qs, strict=True))
        elif name == "arith.xori" and all(v in bits for v in args):
            # Track physical-record parities. A decoder-corrected output is
            # outside the Clifford circuit used to predict syndrome records.
            bits[op.result] = bits[args[0]] ^ bits[args[1]]
        elif name == "cc.compute_ptr" and str(
                op.result.type) == "!cc.ptr<!quake.measure>":
            index, = op.attributes["rawConstantIndices"]
            slots[op.result] = (args[0], index)
        elif name == "cc.store" and args[1] in slots:
            buffer, index = slots[args[1]]
            buffers.setdefault(buffer, {})[index] = bits[args[0]]
        elif name == "func.call" and op.attributes[
                "callee"].value == "cudaq_qec.enqueue_syndromes":
            buffer, length = args[1].owner.operands
            submitted.extend(
                buffers[buffer][i]
                for i in range(length.owner.attributes["value"].value))
    return circuit, submitted


@pytest.mark.parametrize("distance,blocks,detailed", [(3, 2, False),
                                                      (5, 1, False),
                                                      (7, 1, False),
                                                      (3, 2, True)])
def test_executed_frames_match_gadget_fault_model(distance, blocks, detailed):
    device, gadgets = colour_device(distance, blocks=blocks)
    if blocks == 2:

        @cql.program
        def paired_memory() -> tuple[bool, bool]:
            a, b = cql.prepare_zero(), cql.prepare_zero()
            for _ in range(3):
                a, b = cql.cx(a, b)
                a, b = cql.idle((a, b), rounds=1)
            return cql.measure_z(a), cql.measure_z(b)

        logical = cql.compile(paired_memory)
    else:
        logical = memory(3, Y_BASIS, True)
    encoded = cql.compile(logical,
                          pipeline=cql.compiler.pipelines.qec(),
                          device=device)
    layers = cql.analysis.selected_gadget_layers(encoded, gadgets)
    used = tuple(dict.fromkeys(g for layer in layers for g in layer if g))
    physical = cql.compile(encoded,
                           pipeline=cql.compiler.pipelines.physical(),
                           device=device)
    framed = lower_extraction_frames(physical, distance, layers)
    module = framed.to_quake()
    if blocks == 2:
        # Preparation submits per patch. Each shared idle then measures both
        # patches before the first of its four syndrome packets is consumed.
        entry, = (op for op in module.body.operations
                  if "cudaq-entrypoint" in op.attributes)
        measured = 0
        packet_positions = []
        for view in entry.regions[0].blocks[0].operations:
            op = view.operation
            if op.name == "quake.mz":
                measured += 1
            elif op.name == "func.call" and op.attributes[
                    "callee"].value == "cudaq_qec.enqueue_syndromes":
                packet_positions.append(measured)
        for i in range(3):
            last_measurement = 12 + (i + 1) * 12
            assert packet_positions[4 + 4 * i:8 +
                                    4 * i] == [last_measurement] * 4
    noise = (cql.compiler.StandardDepolarizingNoise(
        after_clifford_depolarization=.0002,
        after_two_qubit_depolarization=.001,
        before_measure_flip_probability=.0004,
        after_reset_flip_probability=.0003) if detailed else
             cql.compiler.IndependentCXDepolarizingNoise(probability=.001))
    circuit, submitted = executed_circuit(module, noise)
    assert submitted == [{i} for i in range(circuit.num_measurements)]
    frame_map = framed.measurement_map()
    # Over three orientations every original data ion reaches an ancilla
    # measurement. Exclude both preparation and destructive data readout.
    faces, rotation, _, _ = lattice(distance)
    n, f = len(rotation), len(faces)
    patch_size = n + 2 * f
    measured = [
        q.value for op in circuit if op.name == "M" for q in op.targets_copy()
    ]
    middle = measured[blocks * 2 * f:-blocks * n]
    assert len(middle) == 3 * blocks * 2 * f
    for patch in range(blocks):
        first = patch * patch_size
        assert set(range(first, first + n)).issubset(middle)
    _, observables, width = measurement_maps(layers, used)
    models = {g: _gadget_edem(g, distance, noise) for g in used}
    composed = cql.analysis.compose_gadget_layers(layers, models)
    config = decoder_configuration(layers,
                                   used,
                                   composed,
                                   measurement_map=frame_map)
    decoder, = yaml.safe_load(config)["decoders"]

    def records(rows, offset=0):
        support = set()
        for i in rows:
            mask = frame_map[i + offset]
            support ^= {j for j in range(mask.bit_length()) if mask & (1 << j)}
        return [
            stim.target_rec(i - circuit.num_measurements)
            for i in sorted(support)
        ]

    row = []
    for event in decoder["D_sparse"]:
        if event == -1:
            circuit.append("DETECTOR", row)
            row = []
        else:
            row.append(stim.target_rec(event - circuit.num_measurements))
    assert not row
    for i, row in enumerate(observables):
        circuit.append("OBSERVABLE_INCLUDE", records(row,
                                                     len(submitted) - width), i)
    independent, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(composed)))

    def faults(dem):
        return {
            tuple(map(str, op.targets_copy())): op.args_copy()[0]
            for op in dem
            if op.type == "error"
        }

    actual = faults(circuit.detector_error_model())
    assert actual
    assert actual == pytest.approx(faults(
        cql.analysis.to_stim_dem(independent)),
                                   rel=1e-12,
                                   abs=1e-16)
