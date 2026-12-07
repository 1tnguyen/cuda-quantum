# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Surface-code Bell experiment from Fig. 6 of arXiv:2609.13087.

Time runs from left to right as in Fig. 6(c).

    control  Prep(+)[1] --V-- SEC[3] --V-- @ --V-- SEC[5] --V-- MZ[7]
                                           |
    target   Prep(0)[2] --V-- SEC[4] --V-- X --V-- SEC[6] --V-- MZ[8]

SEC is a syndrome-extraction round. Gadget k supplies measurement record Mk
and detector group Dk. The virtual syndromes V connect each gadget's detector
map to its successor on that patch. Contracting those wires gives Fig. 6(d),
a map from M1,...,M8 to D1,...,D8. The transversal CX mixes the incoming
virtual syndromes without measuring either patch.

Each MZ contributes one logical observable. CUDA-QX returns both correction
bits in one word. The kernel applies bit 0 to the control parity and bit 1
to the target parity. Their XOR is the deterministic Bell parity (Sec. 2.6, Eqs. 17-18).
The simulated noise is independent depolarization on each CX operand.
"""

import argparse

import cudaq
import cudaq.logical as cql
from cudaq.logical.architectures import surface

if __package__:
    from .surface_experiment import run_decoded
else:
    from surface_experiment import run_decoded


@cudaq.kernel
def bell() -> tuple[bool, bool]:
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    return mz(q[0]), mz(q[1])


def main(args):
    decoder = cql.qec.DecoderSpec('bell_decoder',
                                  reset='reset_decoder_ui64',
                                  submit='enqueue_syndromes_ui64',
                                  correction='get_corrections_ui64',
                                  num_observables=2)
    memory = surface.interleaved_nz_definitions(args.distance, decoder=decoder)
    results = run_decoded(bell, (), memory, args.p, args.shots)
    # Each MZ returns its own corrected bit. Unequal bits fail the Bell ZZ check.
    errors = sum(left ^ right for left, right in results)
    print(
        f'd={args.distance} p={args.p:g} Bell parity errors={errors}/{len(results)}'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distance',
                        type=int,
                        choices=(3, 5, 7, 9, 11),
                        default=3)
    parser.add_argument('--p', type=float, default=.001)
    parser.add_argument('--shots', type=int, default=10000)
    args = parser.parse_args()
    if args.shots < 1 or not 0 < args.p <= .75:
        parser.error('require shots >= 1 and 0 < p <= .75')
    main(args)
