# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compare the one-attempt DEM with distillation shots and the analytic factory."""

from itertools import combinations

import cudaq
import pytest
from cudaq.logical.protocols import DISTILL_15TO1_T

from logical_quantinuum.magic_state_distillation_experiment import (
    detector_error_model, exact_rates, verify_attempt)


@pytest.mark.parametrize('p', [0., .001, .05, .5, 1.])
def test_dem_matches_factory_acceptance_and_conditional_error(p):
    model = detector_error_model(p)
    assert (model.num_errors, model.num_detectors,
            model.num_observables) == (15, 4, 1)
    acceptance, output_error = exact_rates(model)
    assert acceptance == pytest.approx(
        DISTILL_15TO1_T.acceptance_probability(p))
    assert output_error == pytest.approx(DISTILL_15TO1_T.output_error(p),
                                         abs=1e-14)


def test_kernel_fault_signatures_and_postselection():
    # Decode the emitted DEM independently of the site's index in the kernel.
    signatures = []
    for event in detector_error_model(.05):
        syndrome = 0
        logical = False
        for target in event.targets_copy():
            if target.is_logical_observable_id():
                logical = True
            else:
                syndrome |= 1 << target.val
        signatures.append((syndrome, logical))
    assert sorted(s for s, _ in signatures) == list(range(1, 16))

    # All weight-one and weight-two faults are detected. There are 35 ways
    # three faults can cancel all four checks and flip the distilled output.
    cases = {0: (0, False)}
    cases.update((1 << i, signature) for i, signature in enumerate(signatures))
    for a, b in combinations(range(15), 2):
        syndrome = signatures[a][0] ^ signatures[b][0]
        assert syndrome != 0
        cases[(1 << a) | (1 << b)] = (syndrome,
                                      signatures[a][1] ^ signatures[b][1])
    triples = 0
    for a, b, c in combinations(range(15), 3):
        if signatures[a][0] ^ signatures[b][0] ^ signatures[c][0] == 0:
            assert signatures[a][1] ^ signatures[b][1] ^ signatures[c][1]
            cases[(1 << a) | (1 << b) | (1 << c)] = (0, True)
            triples += 1
    assert triples == 35

    cudaq.set_target('qpp-cpu')
    try:
        for mask, expected in cases.items():
            results = cudaq.run(verify_attempt, mask, shots_count=8)
            assert [tuple(row) for row in results] == [expected] * 8, mask
    finally:
        cudaq.reset_target()
