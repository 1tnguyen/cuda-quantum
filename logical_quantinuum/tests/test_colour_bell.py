# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""The decoded Bell measurements must preserve both branches in every basis."""
import numpy as np
import pytest

import cudaq.logical as cql
from logical_quantinuum.colour_code.bell.run import bell, sample
from logical_quantinuum.colour_code.bell.study import X, Y, Z, bell_in_basis, gate_probe


def test_bell_pair_returns_correlated_logical_bits(monkeypatch):
    selected = cql.analysis.selected_readout_plan
    actions = []

    def record_layers(encoded, gadgets, **kwargs):
        layers, plan = selected(encoded, gadgets, **kwargs)
        actions.extend((patch, g.implements.name) for layer in layers
                       for patch, g in enumerate(layer) if g)
        return layers, plan

    monkeypatch.setattr(cql.analysis, "selected_readout_plan", record_layers)
    a, b = sample(bell, (), 3, 0.0, 128, 1024).T
    assert actions == [(0, "prepare_zero"), (1, "prepare_zero"), (0, "h"),
                       (0, "cx"), (0, "measure_z"), (1, "measure_z")]
    assert np.array_equal(a, b)
    assert 0 < a.sum() < len(a)


@pytest.mark.parametrize("basis", [X, Y, Z])
def test_noiseless_decoded_bell_branches(basis):
    a, b = sample(bell_in_basis, (basis,), 3, 0.0, 128, 1024 + basis).T
    assert np.all((a ^ b) == (basis == Y))
    assert 0 < a.sum() < len(a)


def test_gate_calibration_retains_both_h_gates_per_patch(monkeypatch):
    selected = cql.analysis.selected_readout_plan
    actions = []

    def record_layers(encoded, gadgets, **kwargs):
        layers, plan = selected(encoded, gadgets, **kwargs)
        actions.extend(
            g.implements.name for layer in layers for g in layer if g)
        return layers, plan

    monkeypatch.setattr(cql.analysis, "selected_readout_plan", record_layers)
    bits = sample(gate_probe, (True, False), 3, 0.0, 32, 24077)
    assert actions.count("h") == 4
    assert not np.any(bits)
