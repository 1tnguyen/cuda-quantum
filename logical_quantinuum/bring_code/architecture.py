# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Bring and Steane register conventions of Brown et al., arXiv:2612.02257v1."""

from functools import cache

from cudaq.logical.codes import CSSBlock, CSSCode

# One shared parameter chosen from the origami pre-readout detector firing
# fraction (2.83% local, 2.80% hardware), independently of logical scores.
DEFAULT_ENTANGLER_PROBABILITY = .0012

# Table 2. Column order is time order within a check, including the Z checks.
X_CHECKS = ((20, 19, 5, 24, 14), (9, 5, 3, 15, 1), (3, 28, 8, 13, 19),
            (25, 6, 26, 21, 8), (2, 4, 7, 1, 12), (11, 22, 27, 14, 17),
            (17, 24, 9, 7, 29), (12, 23, 25, 28, 15), (21, 13, 20, 27, 0),
            (16, 10, 6, 23, 2), (18, 16, 4, 29, 11))
Z_CHECKS = ((5, 21, 15, 20, 25), (4, 14, 1, 11, 5), (26, 12, 18, 25, 4),
            (28, 7, 19, 12, 24), (1, 8, 2, 3, 6), (15, 29, 23, 9, 16),
            (6, 11, 21, 16, 27), (19, 26, 14, 8, 22), (29, 0, 24, 18, 20),
            (22, 2, 17, 10, 7), (27, 9, 13, 17, 3))
# Table 3. The last three logicals have non-minimal representatives.
LOGICAL_X = ((1, 6, 11), (2, 8, 22), (4, 5, 25), (10, 13, 17), (0, 24, 28),
             (6, 8, 11, 14, 15, 20, 29), (1, 2, 4, 9, 11, 14, 20, 22, 23, 24,
                                          25, 27, 28), (1, 2, 9, 13, 14, 22,
                                                        23))
LOGICAL_Z = ((1, 7, 9), (2, 12, 23), (3, 5, 19), (10, 16, 18), (0, 21, 26),
             (7, 9, 12, 14, 15, 20, 27), (1, 2, 11, 15, 18, 22, 23),
             (1, 2, 11, 14, 15, 18, 20, 22, 23, 27))
STEANE_CHECKS = ((0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6))
# Table 5 uses B0..B29, A0..A2, S0..S6 in this order.
MERGE_CHECKS = (Z_CHECKS[6:9] + ((0, 30, 32, 33), (21, 30, 31, 34),
                                 (26, 31, 32, 37)) +
                tuple(tuple(33 + q for q in row) for row in STEANE_CHECKS))


@cache
def bring_code():
    """Return the single eight-logical block and its 22 measurement ancillas."""
    return CSSCode(name="bring",
                   n=30,
                   k=8,
                   d=3,
                   block=CSSBlock(data=30, sx=11, sz=11),
                   hx=X_CHECKS,
                   hz=Z_CHECKS,
                   lx=LOGICAL_X,
                   lz=LOGICAL_Z)


@cache
def steane_resource():
    """Return the Steane resource in the adapter labeling of Appendix B.2."""
    return CSSCode(name="bring_steane",
                   n=7,
                   k=1,
                   d=3,
                   hx=STEANE_CHECKS,
                   hz=STEANE_CHECKS,
                   lx=((1, 3, 5),),
                   lz=((0, 1, 4),))


# Physical involutions reconstructed from incidence of the twelve faces and
# vertices (including each redundant check), selected by the images in Table 4.
REFLECTIONS = {
    "a": (0, 1, 3, 2, 5, 4, 8, 9, 6, 7, 13, 14, 15, 10, 11, 12, 19, 17, 20, 16,
          18, 26, 27, 28, 29, 25, 21, 22, 23, 24),
    "b": (20, 2, 1, 6, 7, 10, 3, 4, 8, 16, 5, 17, 12, 21, 22, 23, 9, 11, 24, 26,
          0, 13, 14, 15, 18, 28, 19, 27, 25, 29),
    "c": (0, 1, 4, 5, 2, 3, 11, 12, 14, 15, 18, 6, 7, 20, 8, 9, 16, 25, 10, 19,
          13, 27, 26, 29, 28, 17, 22, 21, 24, 23),
    "h": (0, 1, 2, 4, 3, 5, 7, 6, 12, 11, 10, 9, 8, 18, 15, 14, 17, 16, 13, 25,
          20, 24, 23, 22, 21, 19, 28, 29, 26, 27),
}

# Signed port phases in units of pi/4. True requests the additional adaptive
# resource. A fixed S in a steering word only needs a tracked Pauli byproduct.
PORT_PHASES = {
    "T": (1, True),
    "Tinv": (-1, True),
    "proxy": (2, True),
    "proxyInv": (-2, True),
    "fixedS": (2, False),
    "fixedSinv": (-2, False)
}


class BringArchitecture:
    """One Bring block, a reusable Steane port, and one entangler noise law."""

    def __init__(self, probability=DEFAULT_ENTANGLER_PROBABILITY):
        if not 0 <= probability < 1:
            raise ValueError(
                "expected 0 <= two-qubit depolarization probability < 1")
        self.probability = probability
        self.code = bring_code()
        self.resource = steane_resource()

    def shot_noise(self):
        """CUDA-Q applies the channel immediately after CX, CZ and controlled H."""
        import cudaq
        noise = cudaq.NoiseModel()
        if self.probability:
            for gate in ("x", "z", "h"):
                noise.add_all_qubit_channel(gate,
                                            cudaq.Depolarization2(
                                                self.probability),
                                            num_controls=1)
        return noise

    def origami(self, layers):
        """Lower a fixed mirror and its final whole-history decoder."""
        from .mirror import compile_mirror
        return compile_mirror(layers, self.probability or
                              DEFAULT_ENTANGLER_PROBABILITY)

    def adaptive(self,
                 schedule,
                 setting,
                 *,
                 scale,
                 cap,
                 final_cap,
                 order,
                 final_order=None):
        """Lower a named port-injection schedule and its reachable CUDA-QX models."""
        from .compiler import configure
        sequence = tuple(PORT_PHASES.get(token, token) for token in schedule)
        return configure(sequence,
                         setting,
                         self.probability or DEFAULT_ENTANGLER_PROBABILITY,
                         scale=scale,
                         cap=cap,
                         final_cap=final_cap,
                         order=order,
                         final_order=final_order)
