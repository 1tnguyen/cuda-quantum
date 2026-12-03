# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Berthusen et al., arXiv:2609.03194, Table I (zero-based carrier order)."""
from functools import lru_cache

from cudaq.logical.codes import CSSBlock, CSSCode, rotated_surface


@lru_cache(None)
def helix(distance):
    from .memory.run import helix_checks
    n, hx, hz, lx, lz = helix_checks(distance)
    return CSSCode(name=f"helix_d{distance}",
                   n=n,
                   k=2,
                   d=distance,
                   hx=hx,
                   hz=hz,
                   lx=lx,
                   lz=lz)


@lru_cache(None)
def scratch_banks(blocks, surface_flags=False):
    """Place scratch banks on the 98-ion device, reusing addresses at capacity."""
    # Fig. 8 uses 32 upper-check ancillas for the Helix block. Surface X/Z families reuse a bank of 12 ancillas.
    scratch = {
        helix(6): 32,
        helix(3): 1,
        surface5(): 20 if surface_flags else 12,
        physical_qubit(): 0
    }
    if not blocks or any(code not in scratch for code in blocks):
        raise ValueError(
            "expected physical, d=3 or d=6 Helix, or rotated d=5 surface blocks"
        )
    n = sum(code.n for code in blocks)

    widths = [scratch[c] for c in blocks]
    available = 98 - n
    if max(widths) > available:
        raise ValueError(
            "data and largest scratch bank exceed the Helios ion count")
    bases = [0] * len(blocks)
    end = n
    for i in sorted(range(len(blocks)), key=widths.__getitem__, reverse=True):
        bases[i] = min(end, 98 - widths[i])
        end = max(end, bases[i] + widths[i])
    return tuple(bases), end - n


@lru_cache(None)
def packed_code(blocks, surface_flags=False):
    """One Fabric carrier frame for multiple logical slots per encoding."""
    _, banks = scratch_banks(blocks, surface_flags)
    n = sum(code.n for code in blocks)

    def joined(name):
        offset = 0
        rows = []
        for code in blocks:
            rows.extend(
                tuple(offset + q for q in row) for row in getattr(code, name))
            offset += code.n
        return rows

    name = "frame_" + "_".join(c.name for c in blocks)
    if surface_flags and surface5() in blocks:
        name += "_surface_flags"
    return CSSCode(name=name,
                   n=n,
                   k=sum(c.k for c in blocks),
                   d=min(c.d.value for c in blocks),
                   block=CSSBlock(data=n, sx=banks),
                   **{name: joined(name) for name in ("hx", "hz", "lx", "lz")})


@lru_cache(None)
def surface5():
    return rotated_surface(5)


@lru_cache(None)
def physical_qubit():
    return CSSCode(name="physical_qubit", n=1, k=1, d=1, lx=[(0,)], lz=[(0,)])
