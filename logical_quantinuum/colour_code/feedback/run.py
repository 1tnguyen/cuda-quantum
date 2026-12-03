# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""A decoded measurement controls a logical gate and a syndrome round."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import cudaq

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "logical_quantinuum.colour_code.feedback"

from ..architecture import ColourCode, configure_decoder, decoder_noise
from ..device import ENTANGLER_P
from ..execution import (configured_decoder, experiment_target,
                         parse_execution_args, set_target, shot_noise)


@cudaq.kernel
def conditional_round() -> tuple[bool, bool, bool]:
    """Apply CX and extract when the decoded bit is one. Otherwise apply H."""
    q = cudaq.qvector(3)
    h(q[0])
    x(q[1])
    decision = mz(q[0])
    if decision:
        x.ctrl(q[1], q[2])
        cudaq.idle(q[2])
    else:
        h(q[1])
    return decision, mz(q[1]), mz(q[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int)
    parser.add_argument("--p", type=float, default=ENTANGLER_P)
    args = parse_execution_args(parser, default_target="selene")
    shots = args.shots if args.shots is not None else (
        1 if args.target == "quantinuum" else 128)
    if shots < 1 or not 0 <= args.p <= .75:
        parser.error("require positive shots and 0 <= p <= .75")
    with experiment_target(args):
        set_target(args, distance=3, blocks=3, p=args.p)
        cudaq.set_random_seed(24077)
        architecture = ColourCode(distance=3, blocks=3)
        setup = configure_decoder(conditional_round,
                                  architecture=architecture,
                                  noise_model=decoder_noise(args.p))
        with configured_decoder(setup.config):
            results = cudaq.run(setup.kernel,
                                shots_count=shots,
                                noise_model=shot_noise(args.p))
    print("Outcomes (decision, control, target)")
    for bits, count in sorted(Counter(tuple(row) for row in results).items()):
        print("".join(str(int(bit)) for bit in bits), count)


if __name__ == "__main__":
    main()
