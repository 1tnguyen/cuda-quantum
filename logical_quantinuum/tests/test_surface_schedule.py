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


@cudaq.kernel
def idle_layer():
    q = cudaq.qvector(2)
    cudaq.idle(q[0])
    mz(q)


def test_idle_and_spectator_extract_once_without_an_extra_boundary():
    memory = surface.interleaved_nz_definitions(3)
    extraction = ((memory.syndrome_extraction,),) * 2
    assert surface_layers(idle_layer, (),
                          memory) == (((memory.prepare_zero,),) * 2, extraction,
                                      extraction,
                                      ((memory.measure_z_data,),) * 2)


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
    decoder = cql.qec.DecoderSpec('test_decoder',
                                  reset='reset_decoder_ui64',
                                  submit='enqueue_syndromes_ui64',
                                  correction='get_corrections_ui64',
                                  num_observables=3)
    memory = surface.interleaved_nz_definitions(3, decoder=decoder)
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
