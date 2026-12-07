# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Encoded GHZ ladder from Sections 6.2 and 6.3 of arXiv:2609.13087.

With three patches and r syndrome-extraction rounds per rung the circuit is

    q0    |+> -- SEC -- @ -- [SEC]^r ------- [SEC]^r -- M
                        |
    q1    |0> -- SEC -- X -- [SEC]^r -- @ -- [SEC]^r -- M
                                        |
    q2    |0> -- SEC ------- [SEC]^r -- X -- [SEC]^r -- M

Each [SEC]^r column repeats the full layer r times (--rounds), with one
syndrome extraction on each of the n patches (--qubits) per round.
In the Z basis each adjacent pair must agree. In the X basis the XOR of
all n logical outcomes must be zero. Shots use the Bell example's independent
CX-operand depolarization. The separate Table 3 comparison below uses the
paper's original ladder and p=0.01. This kernel adds a full SEC after preparation.

Rotated-surface G3 and G5 comparisons reproduced with Stim 1.16.0:

    Distance         Rounds per rung    Matching DEMs
    3, 5, 7          2, 10, 30          108/108
    11, 15, 21, 31   2, 10               96/96
    3, 5             100                 24/24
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
def ghz(n: int, x_basis: bool):
    q = cudaq.qvector(n)
    h(q[0])
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])
    if x_basis:
        mx(q)
    else:
        mz(q)


def main(args):
    n = args.qubits
    # The shared decoder returns one corrected measurement per terminal patch.
    decoder = cql.qec.DecoderSpec('ghz_decoder',
                                  reset='reset_decoder_ui64',
                                  submit='enqueue_syndromes_ui64',
                                  correction='get_corrections_ui64',
                                  num_observables=n)
    memory = surface.interleaved_nz_definitions(args.distance, decoder=decoder)
    results = run_decoded(ghz, (n, args.basis == 'X'),
                          memory,
                          args.p,
                          args.shots,
                          rounds=args.rounds)
    # Count each failed shot once. Z checks every adjacent pair for agreement.
    # X checks that the parity of all corrected readouts is even.
    if args.basis == 'Z':
        errors = sum(
            any(a != b for a, b in zip(bits, bits[1:])) for bits in results)
    else:
        errors = sum(sum(bits) % 2 for bits in results)
    print(f'G{n} d={args.distance} r={args.rounds} basis={args.basis} '
          f'p={args.p:g} GHZ parity failures={errors}/{len(results)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qubits', type=int, default=3)
    parser.add_argument('--distance', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--basis', choices=('Z', 'X'), default='Z')
    parser.add_argument('--p', type=float, default=.001)
    parser.add_argument('--shots', type=int, default=1000)
    args = parser.parse_args()
    if args.qubits < 2:
        parser.error('require at least two GHZ patches')
    if args.distance < 3 or args.distance % 2 == 0 or args.rounds < 1:
        parser.error('require odd distance >= 3 and rounds >= 1')
    if not 0 < args.p <= .75 or args.shots < 1:
        parser.error('require 0 < p <= .75 and shots >= 1')
    main(args)
