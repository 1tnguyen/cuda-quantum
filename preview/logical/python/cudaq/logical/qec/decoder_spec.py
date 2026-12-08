# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Target-independent bindings for a whole-shot decoder."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DecoderSpec:
    """Identify a CUDA-QX decoder session and its logical correction width.

    Syndrome measurements are submitted in gadget order. The selected target
    supplies the CUDA-QX device kernels. The application configures the decoder.
    """

    name: str
    session_id: int = 0
    num_observables: int = 1

    def __post_init__(self):
        if (isinstance(self.num_observables, bool) or
                not isinstance(self.num_observables, int) or
                not 1 <= self.num_observables < 2**63):
            raise ValueError(
                "DecoderSpec.num_observables must be a positive int64")
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("decoder name must be a nonempty string")
        if (isinstance(self.session_id, bool) or
                not isinstance(self.session_id, int) or
                not 0 <= self.session_id < 2**63):
            raise ValueError("decoder session_id must be a nonnegative int64")


__all__ = ["DecoderSpec"]
