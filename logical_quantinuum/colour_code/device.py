# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Shared colour-code device, noise strength and CUDA-QX decoder settings."""
import math

import cudaq.logical as cql

from .gadgets import colour_code

# Independent Pauli channels on the two operands have entanglement fidelity
# (1-p)^2. Match the independently reported Helios two-qubit infidelity.
ENTANGLER_P = 1 - math.sqrt(1 - 5 * .00079 / 4)


DECODER_RESET = "reset_decoder_ui64"
DECODER_SUBMIT = "enqueue_syndromes_ui64"
DECODER_GET = "get_corrections_ui64"


def colour_device(distance, blocks):
    """Bind one packed measurement stream and the full Clifford gadget set.

    The device declares readout capacity. Individual kernels specialize
    the number of logical results and session boundaries at compilation.
    """
    decoder = cql.qec.DecoderSpec("colour_decoder",
                                  session_id=0,
                                  num_observables=blocks,
                                  reset=DECODER_RESET,
                                  submit=DECODER_SUBMIT,
                                  correction=DECODER_GET)
    code, gadgets = colour_code(distance, decoder)
    architecture = cql.devices.QECArchitecture("colour",
                                               code.default_encoding,
                                               link_roots=gadgets)
    builder = cql.devices.DeviceBuilder("colour_device", source_module=None)
    region = builder.qec.bind(builder.logical.add_compute(capacity=blocks),
                              architecture=architecture)
    builder.physical.bind(
        region,
        to=builder.physical.add_qubits(
            blocks * code.block.size,
            native_actions=cql.architecture.physical_actions.clifford_set(),
            native_instruments=(cql.architecture.physical_instruments.MZ,)))
    return builder.build(), gadgets


# CUDA-QX whole-shot relay belief propagation and combination-sweep OSD.
RELAY_BP = {
    "type": "nv-qldpc-decoder",
    "use_sparsity": True,
    "bp_method": 3,
    "composition": 1,
    "max_iterations": 50,
    "use_osd": True,
    "osd_method": 3,
    "osd_order": 60,
    "gamma0": 0.0,
    "clip_value": 200.0,
    "repeatable": True,
    "srelay_config": {
        "pre_iter": 5,
        "num_sets": 10,
        "stopping_criterion": "All",
        "stop_nconv": 1
    },
    "gamma_dist": [0.1, 0.2]
}
