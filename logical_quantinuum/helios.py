# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Circuit-level Pauli approximation of PECOS Helios-alpha for gadget EDEMs."""
from cudaq.logical.compiler import StandardDepolarizingNoise

# PECOS qsystem_model_alpha().get_p{1,2}_process_infidelity() gives the
# native gate error probabilities (full-angle entangler for CX and CZ).
HELIOS_DECODER_NOISE = StandardDepolarizingNoise(
    after_clifford_depolarization=2.9722222222222223e-5,
    after_two_qubit_depolarization=9.380615522006423e-4,
    # Three quarters of prep faults leak. A depolarized qubit reads 1 half the time.
    after_reset_flip_probability=5e-4 * (1 - 0.75 / 2),
    before_measure_flip_probability=1e-6)  # p_meas_0 and p_meas_1
