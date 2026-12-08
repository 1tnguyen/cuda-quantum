# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Import specialized CUDA-Q kernels and lower packed logical slots to Fabric."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import cudaq
import cudaq.logical as cql
from cudaq.logical import ops, std
import stim

from ..surface_experiment import surface_device


def source_ops(kernel, args):
    if isinstance(kernel, cql.compiler.Build):
        if args:
            raise ValueError("a P0 build has no kernel arguments")
        program = kernel
    else:
        target = cql.targets.clifford_t_target()
        target.compile_target.stages[0].ir_output_profile.unroll_loops = "all"
        # Keep repeated experimental gates, including pairs of identical CXs.
        program = cql.compiler.import_quake(cudaq.compile(kernel,
                                                          *args,
                                                          target=target,
                                                          optimization_level=0),
                                            fold_preparation_h=False)
    blocks = program.definitions[program.root.symbol].op.regions[0].blocks
    if len(blocks) != 1:
        raise ValueError("expected a specialized straight-line logical kernel")
    block = blocks[0]
    wire = {}
    count = 0
    for view in block.operations:
        op = view.operation
        if op.name == "qlx.prepare":
            state = op.attributes["state"].value
            if state not in ("zero", "plus"):
                raise ValueError(str(op))
            wire[op.result] = count
            yield "prepare", (count,)
            if state == "plus":
                yield "h", (count,)
            count += 1
        elif op.name in ("qlx.apply", "qlx.idle"):
            if op.name == "qlx.idle":
                constant = op.operands[1].owner.operation
                if constant.name != "arith.constant" or int(
                        constant.attributes["value"]) != 1:
                    raise ValueError("expected a one-round idle")
                name, slots = "idle", (wire[op.operands[0]],)
            else:
                name = str(op.attributes["action"]).removeprefix(
                    "#qlx.action<").removesuffix(">")
                slots = tuple(wire[v] for v in op.operands)
            wire.update(zip(op.results, slots, strict=True))
            yield name, slots
        elif op.name == "qlx.measure":
            basis = str(op.attributes["basis"]).removeprefix(
                "#qlx.pauli<").removesuffix(">")
            if basis not in ("X", "Z"):
                raise ValueError(
                    f"unsupported logical measurement basis {basis}")
            yield basis, (wire[op.operands[0]],)
        elif op.name == "arith.constant":
            if any(u.owner.operation.name != "qlx.idle"
                   for u in op.result.uses):
                raise ValueError(str(op))
        elif op.name != "qlx.return":
            raise ValueError(f"unsupported imported operation {op}")


@lru_cache(maxsize=512)
def compiled_gadget(code, gates):
    """The Clifford sampler and the physical CUDA-Q run share this realization."""
    count = sum(g[0] == "M" for g in gates)
    name = "helix_" + sha256(repr((code.name, gates)).encode()).hexdigest()[:16]

    def realize(block):
        bits = []

        def carrier(i):
            return block.data[i] if i < code.n else block.sx[i - code.n]

        for kind, *q in gates:
            if kind == "M":
                block, bit = ops.mz(carrier(q[0]), record=f"m{len(bits)}")
                bits.append(ops.parity(bit))
            elif kind in ("CX", "CZ"):
                block = (ops.cx if kind == "CX" else ops.cz)(carrier(q[0]),
                                                             carrier(q[1]))
            else:
                action = {
                    "R": ops.reset,
                    "H": ops.h,
                    "S": ops.s,
                    "S_DAG": ops.sdg,
                    "X": ops.x,
                    "Z": ops.z
                }[kind]
                block = action(carrier(q[0]))
        return (block, *bits) if bits else block

    patch = cql.patch[code]
    realize.__annotations__ = {
        "block": patch,
        "return": tuple[(patch,) + (bool,) * count] if count else patch
    }
    action = std.LogicalInstrumentRef(
        name, 1, count) if count else std.LogicalActionRef(name, 1)
    gadget = cql.gadget(name=name, implements=action)(realize)
    projection = cql.compiler.project_clifford(cql.compile(gadget))
    circuit = stim.Circuit()
    for inst in projection.instructions:
        circuit.append(inst.kind, inst.carriers)
    if circuit.num_measurements != count:
        raise ValueError("Fabric measurement count changed")
    return gadget, circuit


@dataclass
class Compiled:
    circuit: stim.Circuit
    checks: list
    witnesses: list
    physical: object
    parts: list
    gadgets: list
    code: object


class Packing:
    """Use one allocated carrier frame; a permutation changes subsequent addresses."""

    def __init__(self, code):
        self.code = code
        self.layout = list(range(code.block.size))
        self.calls = []
        self.parts = []
        self.circuit = stim.Circuit()
        self.checks = []
        self.data = []

    def add(self, schedule, tag=None):
        gates = []
        start = self.circuit.num_measurements
        for op, *q in schedule.gates:
            if op == "SWAP":
                a, b = q
                self.layout[a], self.layout[b] = self.layout[b], self.layout[a]
            else:
                gates.append((op, *(self.layout[i] for i in q)))
        if not gates:
            return
        gadget, circuit = compiled_gadget(self.code, tuple(gates))
        if circuit.num_measurements != len(schedule.reads):
            raise ValueError(
                "every physical measurement must have a record role")
        self.calls.append((gadget, circuit.num_measurements))
        self.parts.append((tag, circuit))
        self.circuit += circuit
        for i, role in enumerate(schedule.reads, start=start):
            if role == "data":
                self.data.append(i)
            else:
                self.checks.append((role, (i,)))

    def finish(self, witnesses, terminal_checks, basis):
        code = self.code

        @cql.gadget(name="helix_release",
                    implements=std.LogicalInstrumentRef("release", 1, 0))
        def release(block: cql.patch[code]) -> None:
            ops.discard(block)

        # Return all named syndrome/terminal bits for offline whole-shot decoding.
        pb = cql.compiler.ProtocolBuilder("helix_experiment",
                                          signature=(),
                                          results=(bool,) *
                                          self.circuit.num_measurements)
        p = pb.allocate_patch(code, region="compute")
        bits = []
        for g, count in self.calls:
            result = pb.call(g, p)
            if count:
                p, *more = result
                bits.extend(more)
            else:
                p = result
        pb.call(release, p)
        roots = tuple(dict.fromkeys([g for g, _ in self.calls] + [release]))
        physical = cql.compile(pb.finish(*bits),
                               pipeline=cql.compiler.pipelines.physical(),
                               device=surface_device(code, roots, 1))

        def records(rows):
            return [tuple(self.data[i] for i in row) for row in rows]

        return Compiled(
            self.circuit, self.checks + list(
                zip(((basis, tuple(row)) for row in terminal_checks),
                    records(terminal_checks))), records(witnesses), physical,
            self.parts, self.calls, code)
