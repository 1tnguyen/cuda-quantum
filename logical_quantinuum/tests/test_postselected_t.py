# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Validate the executable T and its static error-frame model independently."""

import math

import cudaq
import numpy as np
import pytest
from cudaq.logical.protocols import DISTILL_15TO1_T, FIFTEEN_TO_ONE_ROTATION_SUPPORTS

from logical_quantinuum import postselected_t_experiment as factory


@cudaq.kernel
def phase_probe() -> bool:
    q = cudaq.qubit()
    h(q)
    t(q)
    s(q)
    h(q)
    return mz(q)


def check_binomial(count, total, probability):
    # Six standard deviations and one count for rare/discrete outcomes.
    if probability in (0., 1.):
        assert count == total * probability
    else:
        expected = total * probability
        assert abs(count - expected) <= 1 + 6 * math.sqrt(expected *
                                                          (1 - probability))


@pytest.mark.parametrize("mask, accepted, inverted", [
    (0, True, False),
    (1 << 4, False, True),
    ((1 << 2) | (1 << 3) | (1 << 4), True, True),
])
def test_real_gate_and_continuation(mask, accepted, inverted):
    # Raw input 4 hits checks 2 and 3 and the output. The two additional
    # faults cancel both checks and leave the wrong accepted state.
    build = factory.lower(phase_probe, fault_mask=mask)
    cudaq.set_target("quantinuum", emulate=True, machine="Helios-1SC")
    try:
        kernel = build.postselected_kernel()
        # One correction mask covers all five observables after the final packet.
        qir = cudaq.translate(kernel, format="qir-adaptive")
        assert qir.count("call void @__quantum__qis__t__body") == 15
        assert qir.count("call void @reset_decoder_ui64") == 1
        assert qir.count("call i64 @get_corrections_ui64") == 1
        assert "@get_corrections_ui64(i64 0, i64 5, i64 0)" in qir
        assert qir.rindex("call void @enqueue_syndromes_ui64") < qir.index(
            "call i64 @get_corrections_ui64")
        data, flags = factory.run_runtime(phase_probe, 80, 19,
                                          fault_mask=mask).T
        assert np.all(flags == accepted)
        # S then H measures -Y, distinguishing T from its adjoint. Check the
        # data on rejected shots too so a skipped injection cannot pass.
        probability = (1 + (-1 if inverted else 1) / math.sqrt(2)) / 2
        assert abs(data.mean() - probability) < .18
    finally:
        cudaq.reset_target()


def analytic_rates(p, r, decoded):
    # Enumerate the independent raw-input error distribution. For each
    # syndrome, weight the event that readout makes it appear to be zero.
    signatures = ((0,), (1,), (2,), (3,), *FIFTEEN_TO_ONE_ROTATION_SUPPORTS)
    distribution = np.zeros(32)
    distribution[0] = 1.
    indices = np.arange(32)
    for support in signatures:
        flip = sum(1 << i for i in support)
        distribution = (1 - p) * distribution + p * distribution[indices ^ flip]
    check_error = 3 * r**2 - 2 * r**3 if decoded else r
    weights = [
        check_error**i.bit_count() * (1 - check_error)**(4 - i.bit_count())
        for i in range(16)
    ]
    accepted = np.dot(weights, distribution[:16] + distribution[16:])
    bad_factory = np.dot(weights, distribution[16:]) / accepted

    # Minimum-weight decoding flips one carrier for any nonzero Steane
    # syndrome. Enumerating all 128 readout patterns also covers double faults.
    data_error = 0.
    checks = [sum(1 << i for i in row) for row in factory.CODE.hz]
    for mask in range(128):
        weight = mask.bit_count()
        flip = decoded and any((mask & h).bit_count() % 2 for h in checks)
        if bool(weight % 2) != flip:
            data_error += r**weight * (1 - r)**(7 - weight)
    return accepted, bad_factory + data_error - 2 * bad_factory * data_error


@pytest.fixture(scope="module")
def table():
    return factory.correction_table()


@pytest.mark.parametrize("p,r", [(0., 0.), (.01, 0.), (.05, 0.), (.15, 0.),
                                 (0., .05), (.05, .02), (.05, .05)])
def test_stim_decoder_rates(p, r, table):
    circuit = factory.stim_frame_circuit(p, r)
    model = circuit.detector_error_model()
    assert (model.num_detectors, model.num_observables) == (11, 5)
    shots = 500000
    raw, corrected = factory.sample_frame(circuit, table, shots, 77)
    for decoded, (accepted, wrong) in [(False, raw), (True, corrected)]:
        a, e = analytic_rates(p, r, decoded)
        if r == 0.:
            assert a == pytest.approx(DISTILL_15TO1_T.acceptance_probability(p))
            assert e == pytest.approx(DISTILL_15TO1_T.output_error(p))
        check_binomial(accepted, shots, a)
        check_binomial(wrong, accepted, e)


def test_compiled_stim_with_noisy_decoder_packets():
    try:
        data, accept = factory.run_runtime(factory.t_program,
                                           12000,
                                           41,
                                           target="stim",
                                           p=.05,
                                           readout_p=.05).T
        a, e = analytic_rates(.05, .05, True)
        check_binomial(accept.sum(), len(data), a)
        check_binomial(data[accept].sum(), accept.sum(), e)
    finally:
        cudaq.reset_target()
