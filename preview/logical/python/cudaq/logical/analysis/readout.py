# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Plan in-shot reads of closed, single-logical-qubit Clifford patch networks."""
from dataclasses import dataclass

from cudaq.logical import std
from .paths import path_operations


@dataclass(frozen=True)
class ReadoutPlan:
    """Session ends are exclusive readout indices. Frames name committed bits.

    For read i, decode raw observable i XOR its frame as one observable.
    XOR the same earlier decoded bits into the result at its first use. Each
    session receives the complete record prefix through its last readout.
    """
    session_ends: tuple[int, ...]
    frame_inputs: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        object.__setattr__(self, "session_ends", tuple(self.session_ends))
        object.__setattr__(self, "frame_inputs",
                           tuple(tuple(row) for row in self.frame_inputs))
        start = 0
        for end in self.session_ends:
            if type(end) is not int or not start < end <= len(
                    self.frame_inputs):
                raise ValueError("session boundaries must strictly increase")
            for row in self.frame_inputs[start:end]:
                if any(type(i) is not int or not 0 <= i < start
                       for i in row) or len(set(row)) != len(row):
                    raise ValueError(
                        "frame inputs must be distinct earlier-session readouts"
                    )
            start = end
        if not start or start != len(self.frame_inputs):
            raise ValueError("sessions must cover all decoded readouts")


class PathDependentReadout(ValueError):
    """The arms require separate gadget sequences and decoder models."""


def _guarded_pauli(op, by_name):
    """Recognize a logical X/Z feedback frame for reconstructing joint parities."""
    then, other = (list(r.blocks[0].operations) for r in op.regions)
    if (len(op.operands) != 1 or len(op.results) != 1 or len(then) != 2 or
            len(other) != 1 or then[0].operation.name != "fabric.call" or
            len(then[0].operands) != 1 or len(then[0].results) != 1 or
            list(then[1].operands) != list(then[0].results) or
            list(other[0].operands) != list(then[0].operands)):
        return None
    g = by_name[then[0].attributes["callee"].value]
    if g.implements not in (std.x, std.z):
        return None
    if g.inputs.only().encoding.code.k != 1:
        raise ValueError(
            "Pauli feedback requires a single protected qubit per patch")
    return other[0].operands[0], g.implements


def _propagate_frames(gadget, incoming, patches, outcomes, model_for):
    """Propagate committed bits through the selected gadget's binary response."""
    import cudaq_edem as edem

    outgoing, readouts = [{} for _ in patches], [set() for _ in outcomes]
    if not any(incoming):
        return outgoing, readouts
    model = model_for(gadget)
    if (len(model.inputs) != len(incoming) or
            len(model.outputs) != len(patches) or
            sum(model.observables) != len(outcomes)):
        raise ValueError(
            f"{gadget.name}: frame response disagrees with the gadget interface"
        )
    detectors = {}
    boundary = (edem.PortKind.LOGICAL, edem.PortKind.SYNDROME,
                edem.PortKind.VIRTUAL)
    for block in model.blocks:
        src, dst = block.input, block.output
        if src.kind not in boundary:
            continue
        for row, column in block.matrix.entries:
            inputs = incoming[src.index].get((src.kind, column))
            if not inputs:
                continue
            if dst.kind == edem.PortKind.OBSERVABLE:
                mask = readouts[sum(model.observables[:dst.index]) + row]
            elif dst.kind in boundary:
                mask = outgoing[dst.index].setdefault((dst.kind, row), set())
            elif dst.kind == edem.PortKind.DETECTOR:
                mask = detectors.setdefault((dst.index, row), set())
            else:
                raise ValueError(
                    f"{gadget.name}: unsupported feedback response {dst.kind}")
            mask.symmetric_difference_update(inputs)
    if any(detectors.values()):
        raise ValueError(
            f"{gadget.name}: readout plan cannot apply a frame to detector rows"
        )
    return outgoing, readouts


def selected_readout_plan(encoded,
                          gadgets,
                          *,
                          history=None,
                          noise=None,
                          gadget_model=None):
    """Return every executed gadget and the parity frame for each decoded read.

    Conditional protocols require a structural branch history. The optional
    legacy noise argument has no effect on which physical gadgets execute.
    """
    from functools import cache
    import cudaq_edem as edem
    from .edem import edem_from_gadget

    model_for = cache(
        edem_from_gadget) if gadget_model is None else gadget_model
    root = encoded.definitions[encoded.root.symbol]
    if root.kind != "fabric.protocol":
        raise ValueError("expected a selected P2 protocol")
    operations = tuple(
        v.operation for v in root.op.regions[0].blocks[0].operations)
    by_name = {g.name: g for g in gadgets}
    if len(by_name) != len(gadgets):
        raise ValueError("ambiguous selected gadget names")
    owners, frames, bits = {}, {}, {}
    live, preparations, layers, reads, ends = [], [], [], [], []

    if history is None and any(
            op.name == "cflow.if" and "decoder_decision" not in op.attributes
            for op in operations):
        raise PathDependentReadout(
            "conditional readout requires a selected path")

    for op, terminator in path_operations(operations, history or ()):
        if terminator is not None:
            for result, value in zip(op.results,
                                     terminator.operands,
                                     strict=True):
                if value in owners:
                    owners[result] = owners[value]
                else:
                    bits[result] = bits[value]
            continue
        if op.name == "fabric.alloc":
            owners[op.result] = op.result
        elif op.name == "cflow.if":
            if op.operands[0] not in bits:
                raise ValueError(
                    "conditional requires a logical measurement condition")
            controls = bits[op.operands[0]]
            if controls and max(controls) >= (ends[-1] if ends else 0):
                ends.append(len(reads))
            if "decoder_decision" in op.attributes:
                continue
            guarded = _guarded_pauli(op, by_name)
            if guarded is None:
                continue
            patch_input, action = guarded
            patch = owners[patch_input]
            frame = frames[patch].setdefault(
                (edem.PortKind.LOGICAL, 0 if action == std.x else 1), set())
            for control in controls:
                # A measured control can itself carry a committed frame from
                # an earlier branch. Expand it in the original gadget DEM.
                frame.symmetric_difference_update((control, *reads[control]))
        elif op.name == "fabric.xor":
            a, b = op.operands
            consumed = bits[a] | bits[b]
            if consumed and max(consumed) >= (ends[-1] if ends else 0):
                ends.append(len(reads))
            bits[op.result] = bits[a] ^ bits[b]
        elif op.name == "fabric.call":
            g = by_name[op.attributes["callee"].value]
            targets = [owners[v] for v in op.operands]
            if not g.inputs.blocks:
                if layers or len(targets) != 1:
                    raise ValueError(
                        "expected one preparation per initial patch")
                preparations.append(g)
                owners[op.result] = op.result
                live.append(op.result)
                frames[op.result] = {}
                continue
            if not layers:
                layers.append(tuple(preparations))
            i = live.index(targets[0])
            if live[i:i + len(targets)] != targets:
                raise ValueError(
                    "gadget operands must be ordered adjacent patches")
            layers.append((None,) * i + (g,) + (None,) *
                          (len(live) - i - len(targets)))
            outcomes = [v for v in op.results if str(v.type) == "i1"]
            patches = [v for v in op.results if str(v.type) != "i1"]
            if len(patches) != len(g.outputs.blocks):
                raise ValueError(f"{g.name}: unsupported classical result type")
            if g.contract is not None and len(outcomes) != len(
                    g.contract.observables):
                raise ValueError(
                    f"{g.name}: expected one observable per readout bit")
            outgoing, readouts = _propagate_frames(
                g, [frames.pop(t) for t in targets], patches, outcomes,
                model_for)
            for bit, frame in zip(outcomes, readouts, strict=True):
                bits[bit] = {len(reads)}
                reads.append(tuple(sorted(frame)))
            live[i:i + len(targets)] = patches
            for patch, frame in zip(patches, outgoing, strict=True):
                owners[patch] = patch
                frames[patch] = frame
        elif op.name == "fabric.protocol_return":
            if any(v not in bits for v in op.operands):
                raise ValueError("expected logical measurement results")
        elif op.name != "arith.constant":
            raise ValueError(f"unsupported decode-plan operation {op.name}")
    if live or not reads:
        raise ValueError(
            "expected a closed patch network with destructive readout")
    # Compose simultaneous final reads as a parallel layer when the calls
    # consume the remaining patches from left to right. A joint instrument
    # with surviving patches remains exactly where it appears in the circuit.
    width = len(preparations)
    tail = layers[-width:]
    if (len(reads) == width and len(tail) == width and all(
            len(layer) == width -
            i and layer[0] is not None and len(layer[0].inputs.blocks) == 1 and
            not layer[0].outputs.blocks and all(g is None
                                                for g in layer[1:])
            for i, layer in enumerate(tail))):
        layers[-width:] = [tuple(layer[0] for layer in tail)]
    if not ends or ends[-1] != len(reads):
        ends.append(len(reads))
    return tuple(layers), ReadoutPlan(tuple(ends), tuple(reads))
