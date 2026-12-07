# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Target-independent bindings for a whole-shot packed-record decoder."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DecoderSpec:
    """Bind a decoder session to three external device-call symbols.

    reset(session) starts a shot. submit(session, count, bits, tag) appends
    measurement records packed least-significant bit first. At the end of
    each session, correction(session, width, 0) returns up to 64 flip bits
    in observable order. The kernel applies them to its measurement parities.

    The application supplies callback implementations and decoder configuration.
    Logical does not select a decoder algorithm or an execution backend.
    """

    name: str
    reset: str
    submit: str
    correction: str
    session_id: int = 0
    num_observables: int = 1

    def __post_init__(self):
        if (isinstance(self.num_observables, bool) or
                not isinstance(self.num_observables, int) or
                not 1 <= self.num_observables < 2**63):
            raise ValueError(
                "DecoderSpec.num_observables must be a positive int64")
        for field in ("name", "reset", "submit", "correction"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value:
                raise TypeError(
                    f"DecoderSpec.{field} must be a nonempty string")
        if len({self.reset, self.submit, self.correction}) != 3:
            raise ValueError("decoder callbacks require distinct symbols")
        if (isinstance(self.session_id, bool) or
                not isinstance(self.session_id, int) or
                not 0 <= self.session_id < 2**63):
            raise ValueError("decoder session_id must be a nonnegative int64")


__all__ = ["DecoderSpec"]
