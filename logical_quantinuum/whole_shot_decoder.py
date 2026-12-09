# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Configure whole-shot observable corrections from one ordered stream of measurement events."""
import json

import cudaq_qec as qec


def decoder_yaml(*,
                 num_faults,
                 checks,
                 flips,
                 detectors,
                 inner,
                 probabilities=None,
                 session_id=0):
    """Decode one fixed measurement stream into one correction bit per observable."""
    priors = "" if probabilities is None else f"error_rate_vec: {probabilities}"
    return f"""
decoders:
  - id: {session_id}
    block_size: {num_faults}
    syndrome_size: {len(detectors)}
    {priors}
    H_sparse: {qec.d_sparse(checks)}
    O_sparse: {qec.d_sparse(flips)}
    D_sparse: {qec.d_sparse(detectors)}
    task_graph:
      nodes:
        - id: decode
          type: single_window
          inner: {json.dumps(inner)}
      edges:
        - {{from: measurements, to: decode}}
        - {{from: decode, to: output.corrections}}
"""
