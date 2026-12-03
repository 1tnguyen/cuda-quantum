# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Check the six Table 1 preparations, basis measurements and LER convention."""
import pytest
import stim

import cudaq
import cudaq.logical as cql
import cudaq_edem as edem
from logical_quantinuum.colour_code.device import colour_device
from logical_quantinuum.colour_code.memory.run import BASIS_INDEX, memory, memory_rate


def memory_layers(rounds, basis, minus):
    device, gadgets = colour_device(7, blocks=1)
    target = cql.targets.Target.from_device("memory_test", device)
    target.compile_target.stages[0].ir_output_profile.unroll_loops = "all"
    logical = cql.compiler.import_quake(
        cudaq.compile(memory, rounds, BASIS_INDEX[basis], minus, target=target))
    encoded = cql.compile(logical,
                          pipeline=cql.compiler.pipelines.qec(),
                          device=device)
    return cql.analysis.selected_gadget_layers(encoded, gadgets)


@pytest.mark.parametrize("basis", ("X", "Y", "Z"))
@pytest.mark.parametrize("minus", (False, True))
def test_memory_selects_twenty_extractions_between_inverse_basis_rotations(
        basis, minus):
    layers = memory_layers(20, basis, minus)
    actions = [g.implements.name for (g,) in layers]
    rotate = {"X": ["h"], "Y": ["h", "s"], "Z": []}[basis]
    unrotate = {"X": ["h"], "Y": ["sdg", "h"], "Z": []}[basis]
    assert actions == [
        "prepare_zero"
    ] + ["x"] * minus + rotate + ["idle"] * 20 + unrotate + ["measure_z"]


def test_paper_memory_normalization_and_zero_failure_uncertainty():
    assert memory_rate(178, 15840,
                       20)["per_cycle"] == pytest.approx(178 / 15840 / 20.5)
    zero = memory_rate(0, 1536, 20)
    assert zero["per_cycle"] == 0
    assert zero["wilson_68"] == pytest.approx([0, 1 / 1537 / 20.5])


def test_distance_seven_y_memory_dem_matches_fault_propagation():
    # Three rounds visit all face orientations, and Y mixes X and Z errors.
    layers = memory_layers(3, "Y", True)
    profiles = [g.contract for (g,) in layers]
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=.001)
    models = {
        g: cql.analysis.edem_from_gadget(g, noise=noise)
        for g in dict.fromkeys(profile.gadget for profile in profiles)
    }
    composed = cql.analysis.compose_gadget_layers(layers, models)
    independent, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(composed)))
    direct = stim.Circuit(cql.compiler.emit_stim(
        profiles, noise=noise)).detector_error_model()

    def faults(model):
        return {
            tuple(map(str, op.targets_copy())): op.args_copy()[0]
            for op in model
            if op.type == "error"
        }

    expected = faults(direct)
    assert expected
    assert faults(cql.analysis.to_stim_dem(independent)) == pytest.approx(
        expected, rel=1e-12, abs=1e-16)
