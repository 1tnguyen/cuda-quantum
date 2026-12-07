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
    return other[0].operands[0], g.implements


def selected_readout_plan(encoded, gadgets, *, history=None, noise=None):
    """Return every executed gadget and the parity frame for each decoded read.

    Conditional protocols require a structural branch history. The optional
    legacy noise argument has no effect on which physical gadgets execute.
    """
    root = encoded.definitions[encoded.root.symbol]
    if root.kind != "fabric.protocol":
        raise ValueError("expected a selected P2 protocol")
    operations = tuple(
        v.operation for v in root.op.regions[0].blocks[0].operations)
    if all(op.name in ("fabric.alloc", "fabric.call", "arith.constant",
                       "fabric.protocol_return") for op in operations):
        from .chain import selected_gadget_layers
        if history:
            raise ValueError("branch history extends past the selected path")
        layers = selected_gadget_layers(encoded, gadgets)
        count = len(layers[-1])
        return layers, ReadoutPlan((count,), ((),) * count)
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
            frame = frames[patch][0 if action == std.x else 1]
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
                live.extend(targets)
                frames[targets[0]] = (set(), set())
            else:
                if not layers:
                    layers.append(tuple(preparations))
                i = live.index(targets[0])
                if live[i:i + len(targets)] != targets:
                    raise ValueError(
                        "gadget operands must be ordered adjacent patches")
                layers.append((None,) * i + (g,) + (None,) *
                              (len(live) - i - len(targets)))
                x, z = frames[targets[0]]
                action = g.implements
                if not g.outputs.blocks:
                    if len(targets) != 1 or len(op.results) != 1 or str(op.result.type) != "i1":
                        raise ValueError("expected one decoded bit per destructive patch readout")
                    if (x or z) and action not in (std.measure_z, std.measure_x):
                        raise PathDependentReadout("readout requires a path-specific measurement frame")
                    bits[op.result] = {len(reads)}
                    reads.append(
                        tuple(sorted(x if action == std.measure_z else z)))
                    del live[i]
                    continue
                if action == std.cx:
                    tx, tz = frames[targets[1]]
                    tx.symmetric_difference_update(x)
                    z.symmetric_difference_update(tz)
                elif action == std.h:
                    frames[targets[0]] = (z, x)
                elif action in (std.s, std.sdg):
                    z.symmetric_difference_update(x)
                elif (action not in (std.x, std.z, std.idle) and
                      any(any(frames[patch]) for patch in targets)):
                    raise ValueError(
                        f"unsupported feedback frame through {g.name}")
            owners.update(zip(op.results, targets, strict=True))
        elif op.name == "fabric.protocol_return":
            if any(v not in bits for v in op.operands):
                raise ValueError("expected logical measurement results")
        elif op.name != "arith.constant":
            raise ValueError(f"unsupported decode-plan operation {op.name}")
    if live or not reads:
        raise ValueError(
            "expected a closed patch network with destructive readout")
    if not ends or ends[-1] != len(reads):
        ends.append(len(reads))
    return tuple(layers), ReadoutPlan(tuple(ends), tuple(reads))
