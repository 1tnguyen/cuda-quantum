# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Verify signed RB recovery and the two-patch detector boundary independently."""
import numpy as np
import pytest
import stim

import cudaq
import cudaq.logical as cql
import cudaq_edem as edem
from logical_quantinuum.colour_code.clifford_rb.cliffords import sequence
from logical_quantinuum.colour_code.clifford_rb.run import benchmark, benchmark_device
from logical_quantinuum.gadget_network import measurement_maps


def signatures(dem):
    return {
        tuple(map(str, op.targets_copy())): op.args_copy()[0]
        for op in dem
        if op.type == 'error'
    }


@pytest.mark.parametrize("d", [3, 5])
def test_composed_dem_matches_full_clifford_propagation(d):
    _, gadgets = benchmark_device(d)
    actions = {g.implements: g for g in gadgets}
    prep, sec, h, s, sdg, cx, read = (actions[action] for action in (
        cql.std.prepare_zero, cql.std.idle, cql.std.h, cql.std.s, cql.std.sdg,
        cql.std.cx, cql.std.measure_z))
    layers = ((prep, prep), (h, None), (cx,), (sec, sec), (s, sdg), (sdg, s),
              (cx,), (h, None), (sec, sec), (sec, sec), (read, read))
    used = tuple(dict.fromkeys(g for layer in layers for g in layer if g))
    p = .001
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=p)
    models = {g: cql.analysis.edem_from_gadget(g, noise=noise) for g in used}
    model = cql.analysis.compose_gadget_layers(layers, models)
    dem, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(model)))
    derived = signatures(cql.analysis.to_stim_dem(dem))
    patch_width = cql.compiler.project_clifford(
        cql.compile(prep)).interface.carrier_count
    shot = stim.Circuit()
    for layer in layers:
        lane = 0
        for gadget in layer:
            if gadget:
                proj = cql.compiler.project_clifford(cql.compile(gadget))
                for inst in proj.instructions:
                    qs = [q + lane * patch_width for q in inst.carriers]
                    shot.append(inst.kind, qs)
                    if inst.kind == 'CX':
                        shot.append('DEPOLARIZE1', qs, p)
                lane += max(len(gadget.inputs.blocks),
                            len(gadget.outputs.blocks))
            else:
                lane += 1
    det, obs, width = measurement_maps(layers, used)
    for row in det:
        shot.append('DETECTOR',
                    [stim.target_rec(i - shot.num_measurements) for i in row])
    for i, row in enumerate(obs):
        shot.append('OBSERVABLE_INCLUDE',
                    [stim.target_rec(v - width) for v in row], i)
    direct = signatures(shot.detector_error_model())
    assert direct
    assert derived == pytest.approx(direct, rel=1e-12, abs=1e-16)


@pytest.mark.parametrize("length,rounds", [(1, 0), (69, 9), (139, 19),
                                           (209, 29)])
def test_signed_clifford_recovery_and_extraction_count(length, rounds):
    rng = np.random.default_rng(24077)
    swap = stim.Tableau.from_named_gate("SWAP")
    native = ("H 0", "H 1", "S 0", "S 1", "CX 0 1", "CX 1 0", "X 0", "X 1",
              "Z 0", "Z 1")
    for trial in range(8):
        instructions, ends = sequence(length, rng)
        assert len(ends) == length + 1
        assert ends[-1] == len(instructions)
        circuit = stim.Circuit("I 1")
        for op in instructions:
            circuit += stim.Circuit(native[op])
        # This checks all four signed Pauli-generator images, including phases.
        assert stim.Tableau.from_circuit(circuit) in (stim.Tableau(2), swap)
        if trial == 0:
            device, gadgets = benchmark_device(3)
            target = cql.targets.Target.from_device("colour_test", device)
            target.compile_target.stages[
                0].ir_output_profile.unroll_loops = "all"
            program = cql.compiler.import_quake(
                cudaq.compile(benchmark,
                              instructions,
                              ends,
                              target=target))
            encoded = cql.compile(program,
                                  pipeline=cql.compiler.pipelines.qec(),
                                  device=device)
            calls = encoded.definitions[encoded.root.symbol].calls()
            extract = next(g for g in gadgets if g.implements == cql.std.idle)
            assert calls.count(extract.name) == 2 * rounds
            layers = cql.analysis.selected_gadget_layers(encoded, gadgets)
            assert len(layers[0]) == len(layers[-1]) == 2
            assert sum(layer.count(extract) for layer in layers) == 2 * rounds
            if rounds:
                with pytest.raises(ValueError, match="missing selected gadget"):
                    cql.analysis.selected_gadget_layers(
                        encoded, [g for g in gadgets if g is not extract])
