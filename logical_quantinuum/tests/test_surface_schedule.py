# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Check the selected surface-code calls before sampling or decoding."""

import cudaq
from cudaq.logical.architectures import surface

from logical_quantinuum.bell_experiment import bell
from logical_quantinuum.ghz_patchwork_experiment import ghz_surgery, zz_surgery
from logical_quantinuum.surface_experiment import decoded_memory
from logical_quantinuum.surface_schedule import record_layers, scheduled_protocol, surface_layers
import cudaq.logical as cql


@cudaq.kernel
def parallel_pairs():
    q = cudaq.qvector(5)
    h(q[0])
    x.ctrl(q[0], q[1])
    x.ctrl(q[2], q[3])
    h(q[1])
    mx(q)


def test_bell_uses_native_plus_and_one_extraction_after_each_layer():
    memory = surface.interleaved_nz_definitions(3)
    sec = (memory.syndrome_extraction,)
    cx = (surface.definitions(3).transversal_cx,)
    layers = surface_layers(bell, (), memory)
    assert layers == (((memory.prepare_plus,),
                       (memory.prepare_zero,)), (sec, sec), (cx,), (sec, sec),
                      ((memory.measure_z_data,),) * 2)


def test_parallel_gates_share_a_boundary_and_spectators_extract():
    memory = surface.interleaved_nz_definitions(3)
    gates = surface.definitions(3)
    sec = ((memory.syndrome_extraction,),) * 5
    layers = surface_layers(parallel_pairs, (), memory, rounds=2)
    cx = (gates.transversal_cx,)
    assert layers == (((memory.prepare_plus,),) + ((memory.prepare_zero,),) * 4,
                      sec, (cx, cx, ()), sec, sec, ((), (gates.h,), (), (), ()),
                      sec, sec, ((memory.measure_x_data,),) * 5)


def test_patchwork_executes_the_same_seams_and_records_as_the_model():
    decoder = cql.qec.DecoderSpec('test_decoder', num_observables=3)
    memory = decoded_memory(3, decoder)
    seams = tuple(
        zz_surgery(memory.code, 3, bottom=bottom, decoder=decoder)
        for bottom in (False, True))
    layers = surface_layers(ghz_surgery, (3, False),
                            memory,
                            seams=seams,
                            rounds=2,
                            prep_rounds=2)
    sec = (memory.syndrome_extraction,)
    extraction = (sec,) * 3
    assert layers == (((memory.prepare_plus,),) * 3, extraction, extraction,
                      ((seams[0],),
                       sec * 3), extraction, extraction, (sec * 3, (seams[1],)),
                      extraction, extraction, ((memory.measure_z_data,),) * 3)
    protocol = scheduled_protocol('check_record_order', layers, memory.code,
                                  ((2,), (0, 3), (0, 1, 4)))
    assert protocol.definitions[protocol.root.symbol].calls() == tuple(
        gadget.name
        for row in record_layers(layers)
        for gadget in row
        if gadget is not None)


def test_memory_links_decoder_kernels_for_active_target():
    from logical_quantinuum.memory_experiment import memory, memory_device

    device = memory_device(9, decoder=cql.qec.DecoderSpec("memory"))
    physical = cql.compile(memory(3),
                           device=device,
                           pipeline=cql.compiler.pipelines.physical())

    def packets():
        module = physical.to_quake()
        entry, = (op for op in module.body.operations
                  if "cudaq-entrypoint" in op.attributes)
        sizes = []
        for view in entry.regions[0].blocks[0].operations:
            op = view.operation
            if op.name == "func.call" and op.attributes[
                    "callee"].value == "cudaq_qec.enqueue_syndromes":
                seq = op.operands[1]
                assert str(seq.type) == "!cc.sequence<!quake.measure>"
                sizes.append(
                    seq.owner.operands[1].owner.attributes["value"].value)
        return sizes, str(module)

    try:
        cudaq.set_target("stim")
        simulation, module = packets()
        assert "simulation_enqueue_syndromes" in module
        # Three rounds of 80 stabilizer measurements, followed by 81 data bits.
        assert simulation == [64, 16] * 3 + [64, 17]
        cudaq.set_target("quantinuum", emulate=True, machine="Helios-1SC")
        quantinuum, module = packets()
        assert "enqueue_syndromes_ui64" in module
        assert quantinuum == simulation
    finally:
        cudaq.reset_target()


def test_network_decoder_uses_compiled_packet_order():
    import yaml
    import cudaq_qec as qec
    from logical_quantinuum.gadget_network import decoder_configuration

    stream = cql.qec.DecoderSpec("reordered")

    def submit(records):
        cql.ops.submit_syndrome(tuple(reversed(records.values())), decoder=stream)

    def readout(records, support):
        submit(records)
        flip, = cql.ops.decoder_corrections(decoder=stream)
        return cql.ops.xor(cql.ops.parity(*(records[key] for key in support)), flip)

    recipe = surface.interleaved_nz_definitions(3, name=stream.name,
                                                on_checks=submit, readout=readout)
    gadgets = (recipe.prepare_zero, recipe.measure_z_with_syndrome)
    contracts = tuple(g.contract for g in gadgets)
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=.001)
    model = cql.analysis.derive_edem_chain(contracts, noise=noise)
    config = decoder_configuration([(g,) for g in gadgets], gadgets, model)
    decoder, = yaml.safe_load(config)["decoders"]
    assert decoder["D_sparse"] == qec.d_sparse(
        cql.compiler.detector_record_indices(contracts, stream=stream.name))
