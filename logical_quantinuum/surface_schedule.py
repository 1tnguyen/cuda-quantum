# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Select and layer the surface gadgets for a measured CUDA-Q kernel."""

from functools import reduce

import cudaq
import cudaq.logical as cql
from cudaq.logical.architectures import surface


def _gate(op, name):
    return (op.name == 'qlx.apply' and
            str(op.attributes['action']) == f'#qlx.action<{name}>')


def _zz_meter(ops):
    """Recognize |0>, CX(a, meter), CX(b, meter), MZ(meter) on its SSA wire."""
    if len(ops) != 4:
        return False
    prepare, first, second, read = ops
    return (prepare.name == 'qlx.prepare' and
            prepare.attributes['state'].value == 'zero' and
            _gate(first, 'cx') and first.operands[1] == prepare.result and
            _gate(second, 'cx') and second.operands[1] == first.results[1] and
            read.name == 'qlx.measure' and
            str(read.attributes['basis']) == '#qlx.pauli<Z>' and
            read.operands[0] == second.results[1] and
            not list(read.result.uses))


def surface_layers(kernel,
                   args,
                   memory,
                   *,
                   rounds=None,
                   prep_rounds=1,
                   seams=()):
    """Schedule independent gates together and extract on every live patch.

    The whole-shot decoder expects a single preparation layer, ordered terminal
    readouts, and adjacent patches for two-patch gadgets. Each lane lists the
    calls on that patch (or patch pair) in execution and measurement-record order.
    By default a bare gate layer gets one SEC, and a layer that already extracts
    gets none added. An explicit rounds count requests post-layer memory rounds.
    """
    if (rounds is not None and rounds < 1) or prep_rounds < 1:
        raise ValueError('extraction counts must be positive')
    target = cql.targets.clifford_t_target()
    target.compile_target.stages[0].ir_output_profile.unroll_loops = 'all'
    compiled = cudaq.compile(kernel, *args, target=target)
    program = cql.compiler.import_quake(compiled, fold_preparation_h=True)
    preparations, gates_by_depth, readouts = _select_gadgets(
        program, memory, seams)
    n = len(preparations)
    if not n or len(readouts) != n:
        raise ValueError('each prepared patch needs a terminal measurement')
    sec = memory.syndrome_extraction
    extraction = ((sec,),) * n
    layers = [tuple(preparations)] + [extraction] * prep_rounds
    for layer in gates_by_depth:
        # A surgery lane runs d merged rounds while unused patches extract.
        internal_rounds = [
            memory.distance if g in seams else g.metadata.get(
                'syndrome_rounds', 0) for g in layer.values()
        ]
        spectator = (sec,) * max(internal_rounds)
        lanes = []
        q = 0
        while q < n:
            gadget = layer.get(q)
            lanes.append((gadget,) if gadget is not None else spectator)
            q += len(gadget.inputs) if gadget is not None else 1
        layers.append(tuple(lanes))
        # Bare gates need a full extraction boundary. On a ZZ surgery rung
        # these are the experiment's requested memory rounds after the split.
        post_rounds = rounds if rounds is not None else int(
            0 in internal_rounds)
        layers.extend([extraction] * post_rounds)
    return (*layers, tuple(readouts))


def _select_gadgets(program, memory, seams):
    """Follow P0 SSA owners to select gadgets and group disjoint gates by depth."""
    block = program.definitions[program.root.symbol].op.regions[0].blocks[0]
    ops = [view.operation for view in block.operations]
    definitions = surface.definitions(memory.distance)
    preparations = {'zero': memory.prepare_zero, 'plus': memory.prepare_plus}
    measurements = {
        '#qlx.pauli<X>': memory.measure_x_data,
        '#qlx.pauli<Z>': memory.measure_z_data
    }
    actions = {
        '#qlx.action<cx>': definitions.transversal_cx,
        '#qlx.action<h>': definitions.h
    }
    prep_layer, readout_layer, readout_bits = [], [], []
    wire, depths, gates_by_depth = {}, [], []
    i = 0
    while i < len(ops):
        op = ops[i]
        i += 1
        if seams and _zz_meter(ops[i - 1:i + 3]):
            first, second = ops[i:i + 2]
            patches = (wire[first.operands[0]], wire[second.operands[0]])
            successors = (first.results[0], second.results[0])
            gadget = seams[patches[0] % len(seams)]
            i += 3
        elif op.name == 'qlx.prepare':
            if gates_by_depth or readout_layer:
                raise ValueError('expected all data preparations before gates')
            state = op.attributes['state'].value
            if state not in preparations:
                raise ValueError(f'unsupported surface preparation {state}')
            wire[op.result] = len(prep_layer)
            prep_layer.append((preparations[state],))
            depths.append(0)
            continue
        elif op.name == 'qlx.measure':
            if wire[op.operands[0]] != len(readout_layer):
                raise ValueError('expected terminal readouts in patch order')
            basis = str(op.attributes['basis'])
            if basis not in measurements:
                raise ValueError(f'unsupported surface readout {basis}')
            readout_layer.append((measurements[basis],))
            readout_bits.append(op.result)
            continue
        elif op.name == 'qlx.return':
            if op.operands and list(op.operands) != readout_bits:
                raise ValueError('expected the terminal bits in patch order')
            continue
        elif op.name == 'arith.constant':
            # The imported idle workload carries a constant index round count.
            if not all(use.owner.operation.name == 'qlx.idle'
                       for use in op.result.uses):
                raise ValueError(f'unsupported surface kernel constant: {op}')
            continue
        elif op.name == 'qlx.idle':
            qubit, count = op.operands
            if count.owner.operation.name != 'arith.constant' or int(
                    count.owner.attributes['value']) != 1:
                raise ValueError('expected a single-round CUDA-Q idle')
            gadget = memory.syndrome_extraction
            patches, successors = (wire[qubit],), op.results
        elif op.name == 'qlx.apply' and str(op.attributes['action']) in actions:
            gadget = actions[str(op.attributes['action'])]
            patches = tuple(wire[value] for value in op.operands)
            successors = op.results
        else:
            raise ValueError(f'unsupported surface kernel operation: {op}')

        if readout_layer or patches != tuple(
                range(patches[0], patches[0] + len(patches))):
            raise ValueError(
                'expected gates on ordered adjacent patches before readout')
        depth = max(depths[q] for q in patches)
        if depth == len(gates_by_depth):
            gates_by_depth.append({})
        gates_by_depth[depth][patches[0]] = gadget
        for q, successor in zip(patches, successors):
            wire[successor] = q
            depths[q] = depth + 1
    return prep_layer, gates_by_depth, readout_layer


def _lane_calls(layer):
    start = 0
    for lane in layer:
        width = len(lane[0].inputs) if lane else 1
        for gadget in lane:
            yield start, width, gadget
        start += width


def record_layers(layers):
    """Flatten parallel lanes in the order that the protocol submits records."""
    n = len(layers[0])
    for layer in layers:
        if all(len(lane) <= 1 for lane in layer):
            yield tuple(lane[0] if lane else None for lane in layer)
            continue
        for start, width, gadget in _lane_calls(layer):
            yield (None,) * start + (gadget,) + (None,) * (n - start - width)


def scheduled_protocol(name, layers, code, observable_groups):
    """Build the physical call sequence and apply the measured Pauli frame."""
    n = len(layers[0])
    builder = cql.compiler.ProtocolBuilder(name,
                                           signature=(),
                                           results=(bool,) * n)
    patches = [
        builder.call(prep, builder.allocate_patch(code, region='compute'))
        for (prep,) in layers[0]
    ]
    outcomes = []
    for layer in layers[1:-1]:
        for start, width, gadget in _lane_calls(layer):
            result = builder.call(gadget, *patches[start:start + width])
            values = result if isinstance(result, tuple) else (result,)
            patches[start:start + width] = values[:width]
            outcomes.extend(values[width:])
    terminal = [
        builder.call(measure, patch)
        for (measure,), patch in zip(layers[-1], patches)
    ]
    if observable_groups is None:
        return builder.finish(*terminal)
    outcomes.extend(terminal)
    # The decoder has already corrected each grouped observable's fault flips.
    # Apply the random measurement frame to its corresponding raw terminal bit.
    result = [
        reduce(builder.xor, [outcomes[i]
                             for i in group])
        for group in observable_groups
    ]
    return builder.finish(*result)
