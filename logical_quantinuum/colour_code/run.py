# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compatibility entry point for the two-qubit Clifford RB experiment in Figure 5.

Ali Lavasani et al., “Quantum error correction well below the color code
threshold” (2026). https://arxiv.org/abs/2610.24077
"""
from .device import ENTANGLER_P, RELAY_BP
from .clifford_rb.run import apply_native, benchmark, benchmark_device, main, run

if __name__ == "__main__":
    main()
