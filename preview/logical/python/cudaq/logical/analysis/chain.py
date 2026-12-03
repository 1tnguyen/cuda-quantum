# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Derive and compose gadget error models on serial and parallel patch wires."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from cudaq_edem import EDEM, compose_chain

from cudaq.logical.gadgets import GadgetContract
from cudaq.logical.compiler import (
    Depolarize1Placement,
    StandardDepolarizingNoise,
    compile,
    project_clifford,
)
from cudaq.logical.compiler.clifford import CliffordProjection
from .edem import FaultSet, _edem_from_build, standard_depolarizing_faults


def derive_edem_chain(
    profiles: Sequence[GadgetContract],
    *,
    noise: StandardDepolarizingNoise | None = None,
    depolarizations: Mapping[int, Sequence[Depolarize1Placement]] | None = None,
    fault_factory: Callable[[int, GadgetContract, CliffordProjection], FaultSet]
    | None = None,
) -> EDEM:
    """Derive a serial chain, reusing identical gadget/fault-set pairs.

    Contracts are supplied explicitly, for example through a recipe's
    ``gadget_contract(gadget)`` function. The result retains exposed code boundaries and
    all original fault groups; use ``cudaq_edem.project_DEM`` for a closed
    experiment. Repeated occurrences have distinct fault indicators.

    By default, use standard physical noise and per-occurrence depolarization
    placements, as in ``compiler.emit_stim``. Alternatively, ``fault_factory``
    receives (occurrence index, contract, Clifford projection) and
    returns the complete ``FaultSet`` for that occurrence. It cannot be combined
    with ``noise`` or ``depolarizations``. Probabilities remain part of each
    fault set; this helper does not introduce a separate distribution API.
    """
    profiles = tuple(profiles)
    if fault_factory is not None and (noise is not None or
                                      depolarizations is not None):
        raise ValueError("choose fault_factory or standard noise placements")
    if noise is None:
        noise = StandardDepolarizingNoise()
    placements = depolarizations or {}
    if any(i not in range(len(profiles)) for i in placements):
        raise ValueError("depolarization occurrence index is out of range")
    builds, models, occurrences = {}, {}, []
    for index, profile in enumerate(profiles):
        identity = id(profile)
        if identity not in builds:
            build = compile(profile)
            projection = project_clifford(build)
            builds[identity] = build, projection
        build, projection = builds[identity]
        faults = (
            fault_factory(index, profile, projection)
            if fault_factory is not None else standard_depolarizing_faults(
                projection, noise, depolarizations=placements.get(index, ())))
        key = identity, faults
        if key not in models:
            models[key] = _edem_from_build(build, faults=faults)
        occurrences.append(models[key])
    return compose_chain(occurrences)


def selected_gadget_layers(encoded, gadgets):
    """Recover ordered gadget layers from a closed, straight-line P2 build.

    Each patch starts in a one-block preparation and ends in one Boolean
    readout. Interior calls preserve their ordered patch operands and may span
    adjacent wires. A layer contains one gadget per disjoint operation and
    None for each spectator wire. Keep the compiler's measurement order.
    Reject control flow, classical intermediates and implicit wire crossings.
    """
    program = encoded.definitions[encoded.root.symbol]
    if program.kind != "fabric.protocol":
        raise ValueError("expected a compiled P2 protocol")
    by_name = {}
    for gadget in gadgets:
        if by_name.setdefault(gadget.name, gadget) is not gadget:
            raise ValueError(f"ambiguous gadget definition: {gadget.name}")
    operations = tuple(
        view.operation for view in program.op.regions[0].blocks[0].operations)
    width = sum(op.name == "fabric.alloc" for op in operations)
    allocations = 0
    wires, preparations, reads, bits, layers = {}, [], [], [], []
    for op in operations:
        if op.name == "fabric.alloc":
            wires[op.result] = allocations
            allocations += 1
            continue
        if op.name == "arith.constant":
            continue
        if op.name == "fabric.protocol_return":
            if list(op.operands) != bits:
                raise ValueError("expected terminal readouts in patch order")
            continue
        if op.name != "fabric.call":
            raise ValueError(
                f"unsupported operation in gadget layers: {op.name}")
        callee = op.attributes["callee"].value
        if callee not in by_name:
            raise ValueError(f"missing selected gadget definition: {callee}")
        gadget = by_name[callee]
        if any(value not in wires for value in op.operands):
            raise ValueError("gadget layers require live patch operands")
        if len(set(op.operands)) != len(op.operands):
            raise ValueError("a gadget cannot consume the same patch twice")
        targets = tuple(wires.pop(value) for value in op.operands)
        incoming, outgoing = len(gadget.inputs.blocks), len(
            gadget.outputs.blocks)
        if not incoming:
            if (targets != (len(preparations),) or outgoing != 1 or layers or
                    reads):
                raise ValueError(
                    "expected one preparation per patch in allocation order")
            preparations.append(gadget)
        elif not outgoing:
            if (incoming != 1 or len(preparations) != width or
                    targets != (len(reads),) or len(op.results) != 1 or
                    str(op.result.type) != "i1"):
                raise ValueError(
                    "expected one terminal Boolean per patch in order")
            reads.append(gadget)
            bits.append(op.result)
            continue
        else:
            if (reads or len(preparations) != width or incoming != outgoing or
                    incoming != len(targets) or
                    targets != tuple(range(targets[0], targets[0] + incoming))):
                raise ValueError(
                    "expected a patch-preserving gadget on ordered adjacent wires"
                )
            layers.append((None,) * targets[0] + (gadget,) + (None,) *
                          (width - targets[-1] - 1))
        if len(op.results) != outgoing or any(
                result.type != operand.type
                for result, operand in zip(op.results, op.operands)):
            raise ValueError(
                "expected one unchanged patch type per output wire")
        wires.update(zip(op.results, targets))
    if not width or len(reads) != width or wires:
        raise ValueError(
            "gadget layers require a closed preparation-to-readout program")
    return (tuple(preparations), *layers, tuple(reads))


def compose_gadget_layers(layers, models):
    """Compose a closed patch network from its ordered layers and gadget EDEMs.

    A gadget consumes and produces its model's ordered code boundaries. None
    passes one live wire through unchanged. A tuple in a lane represents a
    serial gadget chain on that lane; an empty tuple is also a spectator.
    """
    import cudaq_edem as edem

    def identity(code):
        blocks = []
        for kind, width in ((edem.PortKind.VIRTUAL, code.virtual_outcome_count),
                            (edem.PortKind.SYNDROME, code.syndrome_count),
                            (edem.PortKind.LOGICAL,
                             2 * code.logical_qubit_count)):
            port = edem.Endpoint(kind)
            matrix = edem.SparseMatrix(width, width,
                                       [(i, i) for i in range(width)])
            blocks.append(edem.MatrixBlock(port, port, matrix))
        return edem.EDEM(codes=[code], inputs=[0], outputs=[0], blocks=blocks)

    # Cache parallel rungs and lane chains; composing their occurrences still
    # creates distinct faults for every call, including repeated extractions.
    chains, wires, rungs = {}, {}, {}
    live, network = (), []
    for layer in layers:
        cursor, parallel = 0, []
        for lane in layer:
            if lane is None or lane == ():
                if cursor >= len(live):
                    raise ValueError("spectator lane has no live input patch")
                code = live[cursor]
                key = (code.name, code.syndrome_count,
                       code.virtual_outcome_count, code.logical_qubit_count)
                if key not in wires:
                    wires[key] = identity(code)
                model = wires[key]
            elif isinstance(lane, tuple):
                if lane not in chains:
                    chains[lane] = (models[lane[0]]
                                    if len(lane) == 1 else edem.compose_chain(
                                        [models[g] for g in lane]))
                model = chains[lane]
            else:
                model = models[lane]
            parallel.append(model)
            cursor += len(model.inputs)
        if not parallel or cursor != len(live):
            raise ValueError(
                "gadget layer does not consume the live patch boundary")
        key = tuple(parallel)
        if key not in rungs:
            rungs[key] = edem.tensor_product(parallel)
        rung = rungs[key]
        network.append(rung)
        codes = rung.codes
        live = tuple(codes[i] for i in rung.outputs)
    if live or not network:
        raise ValueError("expected a nonempty closed gadget network")
    return edem.compose_chain(network)


__all__ = [
    "derive_edem_chain", "selected_gadget_layers", "compose_gadget_layers"
]
