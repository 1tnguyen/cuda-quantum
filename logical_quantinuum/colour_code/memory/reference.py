# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Helios-1 hardware memory results from Lavasani et al., Table 1 (Tesseract)."""

PAPER_SHOTS = {3: 15840, 5: 21600, 7: 29000}
PAPER_FAILURES = {3: 178, 5: 17, 7: 3}

# Helios-1 hardware, Tesseract decoder. Values are (rate, lower error, upper error).
TABLE_1 = {
    3: (5.5e-4, .4e-4, .4e-4),
    5: (3.8e-5, .8e-5, 1.e-5),
    7: (5.e-6, 2.e-6, 4.e-6)
}
