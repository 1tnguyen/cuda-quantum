# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Local target selection, live decoder lifetime, and accepted-shot statistics."""
from contextlib import contextmanager

import cudaq
import cudaq_qec as qec
from .architecture import DEFAULT_ENTANGLER_PROBABILITY


@contextmanager
def configured(config):
    """Load and release the CUDA-QX models for one bounded program."""
    qec.qecrt.load_quantinuum_realtime_decoding()
    try:
        if qec.configure_decoders(config):
            raise RuntimeError("failed to configure the Bring CUDA-QX decoder")
        yield
    finally:
        qec.finalize_decoders()


def options(parser, default_shots, *, modes=("proxy", "non-clifford", "ideal")):
    """Common CLI for the three adaptive programs."""
    parser.add_argument("--shots", type=int, default=default_shots)
    parser.add_argument("--p",
                        type=float,
                        default=DEFAULT_ENTANGLER_PROBABILITY)
    parser.add_argument("--seed", type=int, default=2612)
    parser.add_argument(
        "--mode",
        choices=modes,
        default=modes[0],
        help=
        "proxy runs the encoded Clifford circuit with CUDA-QX; ideal runs the "
        "noiseless logical reference. The experimental non-clifford mode "
        "runs the encoded T resource on tensornet-mps. Its accuracy and cost "
        "at 52 ions have not been validated.")
    args = parser.parse_args()
    if args.shots < 1 or not 0 <= args.p < 1:
        parser.error("require positive shots and 0 <= p < 1")
    cudaq.set_target({
        "proxy": "stim",
        "non-clifford": "tensornet-mps",
        "ideal": "qpp-cpu"
    }[args.mode])
    cudaq.set_random_seed(args.seed)
    return args


def accepted(packed):
    """Return (raw byte, corrected byte, branch history) after T-flag selection."""
    return [(word & 255, (word >> 8) & 255, (word >> 16) & 127)
            for word in packed
            if not word & (1 << 24)]
