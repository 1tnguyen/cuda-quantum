# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Shared execution of layered surface-code experiments with a whole-shot decoder."""

import cudaq
import cudaq.logical as cql
import cudaq_qec as qec
from cudaq.logical.architectures import surface
from cudaq.logical.analysis import compose_gadget_layers as compose_layers

if __package__:
    from .gadget_network import decoder_configuration, measurement_maps
    from .surface_schedule import record_layers, scheduled_protocol, surface_layers
else:
    from gadget_network import decoder_configuration, measurement_maps
    from surface_schedule import record_layers, scheduled_protocol, surface_layers


def decoded_memory(distance, stream):
    """Use the experiment's whole-shot model with every record in circuit order."""

    def submit(records):
        cql.ops.submit_syndrome(tuple(records.values()), decoder=stream)

    def correct(records, support):
        order = tuple(records)
        return cql.ops.decode_bit(tuple(records[key] for key in order),
                                  decoder=stream,
                                  parity_indices=tuple(
                                      order.index(key) for key in support))

    return surface.interleaved_nz_definitions(distance,
                                              name=stream.name,
                                              on_checks=submit,
                                              readout=correct)


def surface_device(code, gadgets, n):
    architecture = cql.devices.QECArchitecture('surface',
                                               code.default_encoding,
                                               link_roots=gadgets)
    builder = cql.devices.DeviceBuilder('surface_device', source_module=None)
    # Each logical slot needs one physical block for its data and check ancillas.
    region = builder.qec.bind(builder.logical.add_compute(capacity=n),
                              architecture=architecture)
    builder.physical.bind(
        region,
        to=builder.physical.add_qubits(
            n * code.block.size,
            native_actions=cql.architecture.physical_actions.clifford_set(),
            native_instruments=(cql.architecture.physical_instruments.MZ,)))
    return builder.build()


def run_decoded(kernel,
                args,
                memory,
                p,
                shots,
                *,
                rounds=None,
                prep_rounds=1,
                seams=(),
                observable_groups=None):
    layers = surface_layers(kernel,
                            args,
                            memory,
                            rounds=rounds,
                            prep_rounds=prep_rounds,
                            seams=seams)
    gadgets = tuple(
        dict.fromkeys(g for layer in layers for lane in layer for g in lane))
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=p)
    models = {g: cql.analysis.edem_from_gadget(g, noise=noise) for g in gadgets}
    model = compose_layers(layers, models)
    protocol = scheduled_protocol(kernel.name, layers, memory.code,
                                  observable_groups)
    physical = cql.compile(protocol,
                           pipeline=cql.compiler.pipelines.physical(),
                           device=surface_device(memory.code, gadgets,
                                                 len(layers[0])))
    session_id, = physical.decoder_sessions.values()
    configuration = decoder_configuration(tuple(record_layers(layers)),
                                          gadgets,
                                          model,
                                          observable_groups,
                                          session_id=session_id)
    cudaq.set_target('stim')
    shot_noise = cudaq.NoiseModel()
    # CUDA-Q represents CX as X with one control. Use the same operand noise
    # probability here as in the gadget EDEMs used to configure the decoder.
    shot_noise.add_all_qubit_channel('x',
                                     qec.TwoQubitDepolarization(p),
                                     num_controls=1)
    try:
        if qec.configure_decoders_from_str(configuration) != 0:
            raise RuntimeError('CUDA-QX decoder configuration failed')
        return cudaq.run(physical, shots_count=shots, noise_model=shot_noise)
    finally:
        qec.finalize_decoders()
