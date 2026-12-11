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
    """Reference a protocol decoder stream and specify its correction width.

    Reuse a name to share the stream across gadgets. Execution preparation
    assigns distinct runtime IDs to distinct names in the selected graph.
    Supply session_id only when deployment requires a fixed ID.

    Each shot starts with a fresh stream. Submit records in model-column
    order, then call decoder_corrections to read num_observables bits in model
    row order. Reads retain the correction frame. A read with reset=True
    returns the current frame and starts a fresh decoding window.
    decode_bit submits a terminal packet and corrects one signed raw parity.

    The round argument is a logging tag. Automatic tags count submissions
    within the traced body. Replaying a gadget or loop repeats those tags.
    Packet arrival order defines the record columns, including repeated tags.
    """

    name: str
    session_id: int | None = None
    num_observables: int = 1

    def __post_init__(self):
        if (isinstance(self.num_observables, bool) or
                not isinstance(self.num_observables, int) or
                not 1 <= self.num_observables < 2**63):
            raise ValueError(
                "DecoderSpec.num_observables must be a positive int64")
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("decoder name must be a nonempty string")
        if self.session_id is not None and (
                isinstance(self.session_id, bool) or
                not isinstance(self.session_id, int) or
                not 0 <= self.session_id < 2**63):
            raise ValueError("decoder session_id must be a nonnegative int64")


__all__ = ["DecoderSpec"]
