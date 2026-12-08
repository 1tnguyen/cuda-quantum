# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Lower Figure 1b's software SWAPs and Pauli frames on CUDA-Q wire values."""
from collections import defaultdict
from dataclasses import dataclass

from cudaq.logical import std
from cudaq.mlir import ir

from .gadgets import clifford_projection, extraction_schedule, lattice


def _round_pattern(faces, rotation, base):
    """Expand the shared gadget schedule into its scalar Quake wire operations."""
    n, f = len(rotation), len(faces)
    banks = {
        "data": range(base, base + n),
        "sx": range(base + n, base + n + f),
        "sz": range(base + n + f, base + n + 2 * f)
    }
    pattern, actions = [], {}
    feedback = defaultdict(list)
    for step, after in clifford_projection(extraction_schedule(faces,
                                                               rotation)):
        gate, source, target, pairs = step
        if gate == "submit":
            continue
        if not target:
            for q in banks[source]:
                pattern.append((gate, (q,)))
                if gate == "mz" and q in feedback:
                    actions[len(pattern) - 1] = ("feedback", feedback[q])
            continue
        wires = [(banks[source][a], banks[target][b]) for a, b in pairs]
        if not wires:
            continue
        if gate == "virtual":
            start = len(pattern)
            h = [("h", (b,)) for _, b in wires]
            pattern.extend(h + [("z", pair) for pair in wires] + h)
            for index in range(start, len(pattern)):
                actions[index] = ("omit", ())
            if after == "feedback":
                for a, b in wires:
                    feedback[a].append((a, b))
            elif after == "exchange":
                actions[len(pattern) - 1] = ("omit_exchange", wires)
        elif gate == "cx":
            pattern.extend(("x", pair) for pair in wires)
            if after == "exchange":
                actions[len(pattern) - 1] = ("exchange", wires)
        else:
            raise ValueError(f"unknown paired extraction gate {gate}")
    return pattern, actions


def extraction_noise_sites(projection, distance):
    """Identify software gates and measurement-controlled Xs in the gadget EDEM."""
    faces, rotation, _, _ = lattice(distance)
    pattern, actions = _round_pattern(faces, rotation, 0)
    names = {"R": "reset", "H": "h", "CX": "x", "CZ": "z", "M": "mz"}
    gates, software, feedback = [], set(), {}
    for op in projection.instructions:
        width = 2 if op.kind in ("CX", "CZ") else 1
        omitted = []
        for i in range(0, len(op.carriers), width):
            action, pairs = actions.get(len(gates), (None, ()))
            gates.append((names[op.kind], op.carriers[i:i + width]))
            omitted.append(action in ("omit", "omit_exchange"))
            if action == "feedback":
                feedback[op.measurement_start +
                         i] = (op.site_id, tuple(b for _, b in pairs))
        if any(omitted):
            if not all(omitted):
                raise ValueError(
                    "projected gate mixes software and physical operations")
            software.add(op.site_id)
    if gates != pattern:
        raise ValueError(
            "projected extraction differs from the physical lowering schedule")
    return software, feedback


def _pauli_branch(op):
    """Check that both arms preserve wire order and the incoming Pauli frame."""
    for region in op.regions:
        block, = region.blocks
        wires = list(block.arguments)
        for view in block.operations:
            gate = view.operation
            if gate.name == "cc.continue" and list(gate.operands) == wires:
                break
            if (gate.name not in ("quake.x", "quake.y", "quake.z") or
                    len(gate.operands) != 1 or len(gate.results) != 1 or
                    gate.operands[0] not in wires):
                raise ValueError(
                    "extraction frame requires a wire-preserving Pauli branch")
            wires[wires.index(gate.operands[0])] = gate.result
        else:
            raise ValueError("Pauli branch did not yield its live wires")


def _wire_operations(block):
    """Index carrier roles in the original straight-line, wire-SSA circuit."""
    roles, wires, gates, operations = {}, [], [], []
    for view in block.operations:
        op = view.operation
        if op.name == "cc.if":
            _pauli_branch(op)
            operands = tuple(roles[v] for v in list(op.operands)[1:])
            roles.update(zip(op.results, operands, strict=True))
            operations.append((op, "if", operands, len(gates)))
            gates.append(("if", operands))
            continue
        if op.regions:
            raise ValueError(
                "colour-code frame lowering requires an unrolled circuit")
        if not op.name.startswith("quake."):
            continue
        name = op.name.removeprefix("quake.")
        if name == "null_wire":
            roles[op.result] = len(wires)
            wires.append(op.result)
            continue
        if name == "discriminate":
            operations.append((op, name, (), None))
            continue
        if name not in ("reset", "h", "s", "x", "y", "z", "mz", "sink"):
            raise ValueError(
                f"unsupported colour-code frame operation {op.name}")
        operands = tuple(roles[value] for value in op.operands)
        if len(operands) != 1 and not (len(operands) == 2 and
                                       name in ("x", "z")):
            raise ValueError(
                f"unsupported colour-code gate arity: {name} on {len(operands)} wires"
            )
        if name != "sink":
            outputs = list(op.results)[int(name == "mz"):]
            roles.update(zip(outputs, operands, strict=True))
        index = len(gates)
        gates.append((name, operands))
        operations.append((op, name, operands, index))
    return wires, gates, operations


def _round_edits(gates, faces, rotation, expected, size):
    """Locate complete selected gadgets and reject a changed compiler expansion."""
    edits = {}
    for patch, count in enumerate(expected):
        pattern, actions = _round_pattern(faces, rotation, patch * size)
        starts = [
            i for i, gate in enumerate(gates)
            if gate == pattern[0] and gates[i:i + len(pattern)] == pattern
        ]
        if len(starts) != count:
            raise ValueError(
                f"patch {patch}: found {len(starts)} extraction rounds, expected {count}"
            )
        for start in starts:
            edits.update((start + i, action) for i, action in actions.items())

    return edits


def _corrected_read(op, correction, raw):
    """Discriminate the raw events needed for a frame-corrected Boolean."""
    with ir.InsertionPoint(op), op.location:
        value = ir.Operation.create("quake.discriminate",
                                    results=[op.result.type],
                                    operands=list(op.operands)).result
        while correction:
            low = correction & -correction
            bit = ir.Operation.create("quake.discriminate",
                                      results=[value.type],
                                      operands=[raw[low]]).result
            value = ir.Operation.create("arith.xori",
                                        results=[value.type],
                                        operands=[value, bit]).result
            correction ^= low
    op.result.replace_all_uses_with(value)


def _lower(module, distance, expected):
    """Route physical wires and fold software corrections into decoder inputs."""
    entry, = (op for op in module.body.operations
              if "cudaq-entrypoint" in op.attributes)
    block, = entry.regions[0].blocks
    wires, gates, operations = _wire_operations(block)
    faces, rotation, _, _ = lattice(distance)
    size = len(rotation) + 2 * len(faces)
    if len(wires) != size * len(expected):
        raise ValueError(
            "physical allocation disagrees with colour-code patch layout")
    edits = _round_edits(gates, faces, rotation, expected, size)

    # Each mask is a parity of raw Z measurements. Clifford conjugation acts
    # linearly on these masks, including through transversal gates on two patches.
    x = [0] * len(wires)
    z = [0] * len(wires)
    measurements, raw, erase = {}, {}, []
    for op, name, qs, index in operations:
        if name == "if":
            # Branch arguments carry the current physical carrier for each
            # role. Conditional Paulis preserve the pending extraction frame.
            for i, q in enumerate(qs):
                op.operands[i + 1] = wires[q]
                wires[q] = op.results[i]
            continue
        if name == "discriminate":
            _, correction = measurements[op.operands[0]]
            if correction:
                _corrected_read(op, correction, raw)
                erase.append(op)
            continue
        action, pairs = edits.get(index, (None, ()))
        if action in ("omit", "omit_exchange"):
            erase.append(op)
        else:
            for i, q in enumerate(qs):
                op.operands[i] = wires[q]
            a = qs[0]
            if name == "mz":
                bit = 1 << len(measurements)
                measurements[op.results[0]] = (bit, x[a])
                raw[bit] = op.results[0]
                wires[a] = op.results[1]
            elif name != "sink":
                for q, result in zip(qs, op.results, strict=True):
                    wires[q] = result
                if len(qs) == 2:
                    a, b = qs
                    if name == "x":
                        x[b] ^= x[a]
                        z[a] ^= z[b]
                    elif name == "z":
                        z[a] ^= x[b]
                        z[b] ^= x[a]
                    else:
                        raise ValueError(f"unsupported controlled gate {name}")
                elif name == "h":
                    x[a], z[a] = z[a], x[a]
                elif name == "s":
                    z[a] ^= x[a]
                elif name == "reset":
                    x[a] = z[a] = 0
        if action in ("exchange", "omit_exchange"):
            for a, b in pairs:
                for values in (wires, x, z):
                    values[a], values[b] = values[b], values[a]
        elif action == "feedback":
            bit, correction = measurements[op.results[0]]
            for _, b in pairs:
                x[b] ^= bit ^ correction
    for op in reversed(erase):
        op.erase()
    module.operation.verify()
    return tuple(bit ^ frame for bit, frame in measurements.values())


@dataclass(frozen=True)
class _FramedCircuit:
    """A CUDA-Q runnable with the colour-code extraction frame lowering."""
    physical: object
    distance: int
    rounds: tuple

    def to_quake(self):
        """Produce the physical CUDA-Q kernel consumed by cudaq.run on any target."""
        module = self.physical.to_quake()
        with module.context:
            _lower(module, self.distance, self.rounds)
        return module

    def measurement_map(self):
        """Return each modeled record as a parity mask over raw events."""
        module = self.physical.to_quake()
        with module.context:
            return _lower(module, self.distance, self.rounds)


def requires_path_layout(encoded, gadgets):
    """A conditional extraction can permute the carriers on just one path.

    Conditional Pauli gates preserve the software extraction frame. Other
    conditional operations can change its basis or its carrier assignment.
    """
    actions = {g.name: g.implements for g in gadgets}
    root = encoded.definitions[encoded.root.symbol].op
    has_round = has_conditional_transform = False

    def visit(view):
        nonlocal has_round, has_conditional_transform
        op = view.operation
        if op.name == "fabric.call":
            action = actions[op.attributes["callee"].value]
            has_round |= action == std.idle
            if op.parent != root and action not in (std.x, std.z):
                has_conditional_transform = True
        return ir.WalkResult.ADVANCE

    root.walk(visit)
    return has_round and has_conditional_transform


def lower_extraction_frames(physical, distance, layers):
    """Implement the selected extraction gadgets' virtual operations in software.

    The composed gadget DEM uses coherent Clifford equivalents. Execution
    exchanges the physical carrier associated with each role and XORs frame
    corrections into classical readouts. The decoder receives raw events. Its
    measurement map includes the same frame parities.
    """
    rounds = [0] * len(layers[0])
    live = list(range(len(rounds)))
    for layer in layers[1:]:
        lane, following = 0, []
        for gadget in layer:
            width = 1 if gadget is None else len(gadget.inputs.blocks)
            patches = live[lane:lane + width]
            if gadget is not None and gadget.implements == std.idle:
                for patch in patches:
                    rounds[patch] += 1
            if gadget is None or gadget.outputs.blocks:
                following.extend(patches)
            lane += width
        if lane != len(live):
            raise ValueError(
                "inconsistent patch count in colour-code gadget layers")
        live = following
    return _FramedCircuit(physical, distance,
                          tuple(rounds)) if any(rounds) else physical
