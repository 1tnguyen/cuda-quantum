# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""In-shot decoder routing for conditional gates and syndrome extraction."""
import cudaq
import numpy as np
import yaml

from logical_quantinuum.colour_code.architecture import (ColourCode,
                                                         configure_decoder,
                                                         decoder_noise)
from logical_quantinuum.colour_code.execution import configured_decoder
from logical_quantinuum.colour_code.feedback.run import conditional_round


@cudaq.kernel
def successive_rounds() -> tuple[bool, bool, bool]:
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    a = mz(q[0])
    if a:
        cudaq.idle(q[1])
    b = mz(q[1])
    if b:
        x(q[2])
        cudaq.idle(q[2])
    return a, b, mz(q[2])


@cudaq.kernel
def nested_round() -> tuple[bool, bool, bool]:
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    a = mz(q[0])
    b = mz(q[1])
    if a:
        if b:
            cudaq.idle(q[2])
            x(q[2])
    return a, b, mz(q[2])


@cudaq.kernel
def branch_readout() -> tuple[bool, bool, bool]:
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    a = mz(q[0])
    if a:
        b = mz(q[1])
        if b:
            cudaq.idle(q[2])
            x(q[2])
    else:
        b = mx(q[1])
    return a, b, mz(q[2])


def test_conditional_cx_fault_and_extraction():
    cudaq.set_target("stim")
    setup = configure_decoder(conditional_round,
                              architecture=ColourCode(3, 3),
                              noise_model=decoder_noise(.001))
    path_ids = {history: ids for history, _, ids in setup.kernel.paths}
    skipped, taken = path_ids[(False,)], path_ids[(True,)]
    assert skipped[0] == taken[0]
    assert skipped[1] != taken[1]
    graph = yaml.safe_load(setup.config)
    decoders = {d["id"]: d for d in graph["decoders"]}
    # The two banks of three face checks are present only after extraction.
    assert decoders[
        taken[1]]["syndrome_size"] == decoders[skipped[1]]["syndrome_size"] + 6

    # Force XX after one physical CX between the two encoded data blocks.
    # The skipped arm never executes that gate.
    paulis = [0.] * 15
    paulis[4] = 1.
    noise = cudaq.NoiseModel()
    noise.add_channel("x", [13, 26], cudaq.Pauli2(paulis))

    def execute(config):
        cudaq.set_random_seed(24077)
        with configured_decoder(config):
            measurements = cudaq.run(setup.kernel,
                                     shots_count=96,
                                     noise_model=noise)
        return np.asarray(measurements, dtype=bool).T

    decision, control, target = execute(setup.config)
    assert 0 < sum(decision) < len(decision)
    assert np.all(control[decision]) and np.array_equal(target, decision)

    # Preserve the exact fault and decisions, but suppress correction outputs
    # only for the taken arm. The raw parity must expose the injected error.
    decoders[taken[1]]["O_sparse"] = [-1, -1]
    raw_decision, raw_control, raw_target = execute(yaml.safe_dump(graph))
    assert np.array_equal(raw_decision, decision)
    assert np.all(~raw_control[decision]) and np.all(~raw_target[decision])
    assert np.array_equal(raw_target[~decision], target[~decision])


def test_successive_and_nested_extraction():
    cudaq.set_target("stim")
    for kernel, expected in ((successive_rounds, lambda a, b: b),
                             (nested_round, lambda a, b: a and b)):
        setup = configure_decoder(kernel,
                                  architecture=ColourCode(3, 3),
                                  noise_model=decoder_noise(.001))
        cudaq.set_random_seed(24077)
        with configured_decoder(setup.config):
            results = cudaq.run(setup.kernel, shots_count=96)
        assert len(results) == 96
        assert len({(a, b) for a, b, _ in results}) == 4
        assert all(bit == expected(a, b) for a, b, bit in results)


def test_branch_local_decoded_measurement_controls_extraction():
    cudaq.set_target("stim")
    setup = configure_decoder(branch_readout,
                              architecture=ColourCode(3, 3),
                              noise_model=decoder_noise(.001))
    # X verification on the skipped path can wait for the terminal session.
    # In the other arm the Z result is needed before the nested decision.
    assert setup.readout_plan[(False,)].session_ends == (1, 3)
    assert setup.readout_plan[(True, True)].session_ends == (1, 2, 3)
    with configured_decoder(setup.config):
        results = cudaq.run(setup.kernel, shots_count=96)
    assert len(results) == 96
    assert set(map(tuple, results)) == {(False, False, False),
                                        (True, False, False),
                                        (True, True, True)}


def test_prefix_correction_selects_the_physical_extraction_arm():

    @cudaq.kernel
    def feedback_on_zero() -> tuple[bool, bool]:
        q = cudaq.qvector(2)
        decision = mz(q[0])
        if decision:
            x(q[1])
            cudaq.idle(q[1])
        return decision, mz(q[1])

    cudaq.set_target("stim")
    setup = configure_decoder(feedback_on_zero,
                              architecture=ColourCode(3, 2),
                              noise_model=decoder_noise(.001))
    noise = cudaq.NoiseModel()
    # Stim samples XError via a geometric distribution with p strictly below one.
    noise.add_channel("mz", [0], cudaq.XError(.999999))
    for correct_prefix in (True, False):
        cudaq.set_random_seed(24077)
        graph = yaml.safe_load(setup.config)
        if not correct_prefix:
            prefix_id = setup.kernel.paths[0][2][0]
            prefix = next(d for d in graph["decoders"] if d["id"] == prefix_id)
            prefix["O_sparse"] = [-1]
        with configured_decoder(yaml.safe_dump(graph)):
            rows = cudaq.run(setup.kernel, noise_model=noise, shots_count=32)
        # The exact same injected readout error either gets corrected before
        # branching, or switches both the physical gate and its decoder path.
        bit = not correct_prefix
        assert len(rows) == 32 and set(map(tuple, rows)) == {(bit, bit)}
