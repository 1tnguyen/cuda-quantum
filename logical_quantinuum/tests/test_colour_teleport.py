# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Exercise both decoded Bell controls while the receiver remains live."""
import cudaq
import cudaq.logical as cql
import numpy as np
import pytest
import yaml

from logical_quantinuum.colour_code.architecture import (ColourCode,
                                                         configure_decoder,
                                                         decoder_noise)
from logical_quantinuum.colour_code.execution import configured_decoder
from logical_quantinuum.colour_code.teleport import run


@pytest.mark.parametrize(
    ("carrier", "basis", "prefix_flips"), [(0, run.X, True), (14, run.Z, True),
                                           (2, run.X, False),
                                           (13, run.Z, False)])
def test_sender_feedforward_and_joint_verification(monkeypatch, carrier, basis,
                                                   prefix_flips):
    cudaq.set_target("stim")
    shots = 32
    execute = cudaq.run
    trials = []

    def inject(physical, *, shots_count, noise_model):
        # One near-certain flip on a sender data carrier's destructive read.
        noise_model.add_channel("mz", [carrier], cudaq.XError(.999999))
        bits = execute(physical,
                       shots_count=shots_count,
                       noise_model=noise_model)
        trials.append(np.asarray(bits, dtype=bool))
        return bits

    monkeypatch.setattr(cudaq, "run", inject)
    normal = run.run_state(3, basis, False, shots, 0., 24077)
    assert normal["failures"] == 0
    assert all(normal["branches"])

    # Repeat the same shots with raw Bell bits driving the physical gates.
    # Flipping a control changes C's physical sign and the kernel's final XOR
    # together. Dropping the physical gate would break the verified sign.
    configure = configured_decoder

    def raw_sender(config):
        graph = yaml.safe_load(config)
        sender, _ = graph["decoders"]
        sender["O_sparse"] = [-1, -1]
        return configure(yaml.safe_dump(graph))

    monkeypatch.setattr(run, "configured_decoder", raw_sender)
    assert run.run_state(3, basis, False, shots, 0., 24077)["failures"] == 0
    changed = trials[0][:, :2] ^ trials[1][:, :2]
    control = 0 if basis == run.X else 1
    assert np.all(changed[:, control] == prefix_flips)
    assert not np.any(changed[:, 1 - control])

    # Without either decoder's correction, these injected faults reverse the
    # verified sign, including the two faults invisible to prefix correction.
    def raw_both(config):
        graph = yaml.safe_load(config)
        sender, receiver = graph["decoders"]
        sender["O_sparse"] = [-1, -1]
        receiver["O_sparse"] = [-1]
        return configure(yaml.safe_dump(graph))

    monkeypatch.setattr(run, "configured_decoder", raw_both)
    assert run.run_state(3, basis, False, shots, 0., 24077)["failures"] == shots


def test_successive_decisions_share_z_gadget_and_propagate_committed_frame():

    @cudaq.kernel
    def copy_twice() -> tuple[bool, bool, bool]:
        q = cudaq.qvector(3)
        h(q[0])
        a = mz(q[0])
        if a:
            x(q[1])
        b = mz(q[1])
        if b:
            x(q[2])
        return a, b, mz(q[2])

    cudaq.set_target("stim")
    setup = configure_decoder(copy_twice,
                              architecture=ColourCode(3, blocks=3),
                              noise_model=decoder_noise(0.))
    assert len(setup.readout_plan) == 4
    for plan in setup.readout_plan.values():
        assert plan.session_ends == (1, 2, 3)
        assert plan.frame_inputs == ((), (0,), (0, 1))
    with configured_decoder(setup.config):
        bits = np.asarray(cudaq.run(setup.kernel, shots_count=64))
    assert np.all(bits[:, :1] == bits)
    assert 0 < bits[:, 0].sum() < 64


def test_same_architecture_can_run_a_smaller_terminal_kernel():
    from logical_quantinuum.colour_code.bell.run import bell

    cudaq.set_target("stim")
    setup = configure_decoder(bell,
                              architecture=ColourCode(3, blocks=3),
                              noise_model=decoder_noise(0.))
    assert setup.readout_plan.session_ends == (2,)
    with configured_decoder(setup.config):
        bits = np.asarray(cudaq.run(setup.kernel, shots_count=32))
    assert np.all(bits[:, 0] == bits[:, 1])


def test_noisy_physical_paulis_split_receiver_sessions():
    cudaq.set_target("stim")
    noise = cql.compiler.StandardDepolarizingNoise(
        after_clifford_depolarization=.0001,
        after_two_qubit_depolarization=.001,
        after_reset_flip_probability=.0002,
        before_measure_flip_probability=.0003)
    setup = configure_decoder(run.teleport,
                              run.Y,
                              False,
                              architecture=ColourCode(3, 3),
                              noise_model=noise)
    ids = setup.session_ids
    assert len({prefix for prefix, _ in ids.values()}) == 1
    assert len({receiver for _, receiver in ids.values()}) == 3
    assert ids[False, True] == ids[True, False]
    assert all(
        p.frame_inputs[-1] == (0, 1) for p in setup.readout_plan.values())
