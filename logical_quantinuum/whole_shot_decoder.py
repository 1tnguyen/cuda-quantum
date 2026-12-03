# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Configure terminal logical readout from one stream of packed measurement bits."""
import json

import cudaq_qec as qec


def decoder_yaml(*,
                 num_faults,
                 checks,
                 flips,
                 detectors,
                 readouts,
                 terminal_width,
                 inner,
                 probabilities=None):
    """Decode one fixed shot; map its last terminal_width bits to raw observables."""
    priors = "" if probabilities is None else f"error_rate_vec: {probabilities}"
    # The readout node skips the bulk stream and reads the last terminal_width
    # bits at FINAL. Its template has no faults: the decode node owns H, O and
    # the priors. Each m2o row names one patch's raw observable in MZ/MX order.
    empty_fault_rows = [-1] * len(readouts)
    return f"""
decoders:
  - id: 0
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
        - id: readout
          type: logical_readout
          dem_chunks:
            seam: {{from: next, to: prev}}
            phases_supply_D_sparse: true
            connections: [{{from: bulk, to: bulk}}, {{from: bulk, to: terminal}}]
            phases:
              - name: bulk
                spec: {{num_faults: 0, error_rates: [], O_sparse: {empty_fault_rows}, num_measurements: 1}}
              - name: terminal
                spec:
                  num_faults: 0
                  error_rates: []
                  O_sparse: {empty_fault_rows}
                  num_measurements: {terminal_width}
                  m2o_sparse: {qec.d_sparse(readouts)}
        - {{id: corrected, type: xor}}
      edges:
        - {{from: measurements, to: decode}}
        - {{from: measurements, to: readout}}
        - {{from: decode, to: output.corrections}}
        - {{from: decode, to: corrected.a}}
        - {{from: readout, to: corrected.b}}
        - {{from: corrected, to: output.logical}}
syndrome_mapping: [{{id: 0, type: bulk}}, {{id: 1, type: final}}]
"""
