# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Join path-specialized physical CUDA-Q kernels at decoded decision points."""
from dataclasses import dataclass

from cudaq.mlir import ir


def _entry(module):
    return next(op for op in module.body.operations
                if "cudaq-entrypoint" in op.attributes)


def _pure(op):
    return len(op.results) == 1 and (op.name.startswith("arith.") or
                                     op.name == "quake.discriminate")


def _attributes(op):
    return tuple((k, op.attributes[k]) for k in op.attributes)


def _trace(module, sessions):
    """Deliver each whole-shot decoder its record prefix at its first read.

    Measurement sequences remain SSA values until this path is selected. No packets
    from a skipped arm can reach the selected decoder.
    """
    block = _entry(module).regions[0].blocks[0]
    from .decoder_kernels import RESET, SUBMIT, KERNELS
    pending = {}
    for view in list(block.operations):
        op = view.operation
        if op.name != "func.call":
            continue
        callee = op.attributes["callee"].value
        if callee not in KERNELS:
            continue
        original_id = op.operands[0].owner.attributes["value"].value
        with ir.InsertionPoint(op), op.location:
            ty = op.operands[0].type
            op.operands[0] = ir.Operation.create(
                "arith.constant",
                results=[ty],
                attributes={
                    "value": ir.IntegerAttr.get(ty, sessions[original_id])
                }).result
        if callee in (RESET, SUBMIT):
            pending.setdefault(original_id, []).append(op)
        else:
            for packet in pending.pop(original_id, ()):
                packet.move_before(op)
    # A configured logical result can be dead in a specialized continuation.
    for packets in pending.values():
        for packet in packets:
            packet.erase()
    events = [v.operation for v in block.operations if not _pure(v.operation)]
    # The return ABI belongs to the entry point. In particular, remote QIR
    # records fixed tuple elements at the outer return, after the control join.
    ret = events[-1]
    if ret.name != "func.return":
        raise ValueError("expected a physical kernel return")
    if len(ret.operands) == 1 and str(
            ret.operands[0].type) == "!cc.sequence<i1>":
        # The return buffer is allocated after the final result is resolved.
        start = max(i for i, op in enumerate(events) if op.name == "cc.alloca")
        packing = events[start:]
    else:
        packing = [ret]
    # PhysToQuake returns a scalar i1 directly, or writes each tuple bit into
    # a fixed-size buffer. Keep each slot, even if two slots use the same bit.
    stores = [op for op in packing if op.name == "cc.store"]
    if stores:
        exports = tuple(op.operands[0] for op in stores)
    else:
        exports = tuple(packing[-1].operands)
    if any(str(v.type) != "i1" for v in exports):
        raise ValueError(
            "adaptive readout requires the physical Boolean return ABI")
    body = [
        op for op in events if op not in packing or op.name == "func.return"
    ]
    return body, packing, exports


@dataclass
class _Cursor:
    history: tuple
    ops: list
    values: dict
    packing: list
    exports: tuple
    index: int = 0

    def operand(self, value, expressions):
        """Rebuild side-effect-free SSA expressions at a dominating use site."""
        if value in self.values:
            return self.values[value]
        owner = value.owner
        if isinstance(owner, ir.Block):
            raise ValueError(
                "path references a block argument outside its decision")
        op = owner.operation
        if not _pure(op):
            raise ValueError("path operand is unavailable before its producer")
        operands = tuple(self.operand(v, expressions) for v in op.operands)
        key = (op.name, _attributes(op), value.type, operands)
        if key not in expressions:
            expressions[key] = ir.Operation.create(op.name,
                                                   results=[value.type],
                                                   operands=operands,
                                                   attributes=dict(key[1]),
                                                   loc=op.location).result
        self.values[value] = expressions[key]
        return expressions[key]


def _join(cursors, depth, result_types, terminator, expressions):
    """Emit one common prefix, then recurse into the selected continuations."""
    # A cc.if must yield its incoming linear wires. Sink them at the outer
    # join after all arms have finished, alongside the one result-packing ABI.
    sinks = []

    def finish(results, loc):
        if terminator == "func.return":
            for wire in sinks:
                ir.Operation.create("quake.sink", operands=[wire], loc=loc)
            template = cursors[0]
            tail = _Cursor((), [], {}, [], ())
            slots = iter(results)
            for op in template.packing:
                args = []
                for v in op.operands:
                    if str(v.type) == "i1" and op.name in ("cc.store",
                                                           "func.return"):
                        args.append(next(slots))
                    else:
                        args.append(tail.operand(v, expressions))
                packed = ir.Operation.create(
                    op.name,
                    results=[r.type for r in op.results],
                    operands=args,
                    attributes=dict(_attributes(op)),
                    loc=op.location)
                tail.values.update(zip(op.results, packed.results, strict=True))
        else:
            ir.Operation.create(terminator,
                                operands=[*results, *sinks],
                                loc=loc)

    while True:
        ops = [cursor.ops[cursor.index] for cursor in cursors]
        first = ops[0]

        def arguments(cursor, op):
            values = cursor.exports if op.name == "func.return" else op.operands
            return tuple(cursor.operand(v, expressions) for v in values)

        operands = arguments(cursors[0], first)
        for cursor, op in zip(cursors, ops, strict=True):
            if (op.name != first.name or
                    _attributes(op) != _attributes(first) or
                    tuple(v.type for v in op.results) != tuple(
                        v.type for v in first.results) or
                    arguments(cursor, op) != operands):
                raise ValueError(
                    f"paths disagree at {op.name} before decoded decision {depth}"
                )
            cursor.index += 1
        if first.name == "quake.sink":
            sinks.extend(operands)
            continue
        if first.name == "func.return":
            if any(
                    len(c.history) != depth or c.index != len(c.ops)
                    for c in cursors):
                raise ValueError(
                    "physical decision count differs from the logical plan")
            finish(operands, first.location)
            return
        if first.name == "cc.if" and "logical_decision" in first.attributes:
            carried = [v.type for v in operands[1:]]
            branch = ir.Operation.create("cc.if",
                                         results=[*result_types, *carried],
                                         operands=operands,
                                         regions=2,
                                         loc=first.location)
            for region, taken in zip(branch.regions, (True, False),
                                     strict=True):
                arm = ir.Block.create_at_start(region,
                                               [v.type for v in operands[1:]])
                selected = []
                for cursor, op in zip(cursors, ops, strict=True):
                    if depth >= len(cursor.history):
                        raise ValueError(
                            "physical kernel has an unplanned decision")
                    if cursor.history[depth] == taken:
                        cursor.values.update(
                            zip(op.results, arm.arguments, strict=True))
                        selected.append(cursor)
                if not selected:
                    raise ValueError(
                        "decoder paths must cover both arms of each decision")
                with ir.InsertionPoint(arm):
                    _join(selected, depth + 1, result_types, "cc.continue",
                          dict(expressions))
            sinks.extend(list(branch.results)[len(result_types):])
            finish(list(branch.results)[:len(result_types)], first.location)
            return
        if first.regions or first.successors:
            raise ValueError(
                f"unexpected structured operation in a specialized path: {first.name}"
            )
        emitted = ir.Operation.create(first.name,
                                      results=[r.type for r in first.results],
                                      operands=operands,
                                      attributes=dict(_attributes(first)),
                                      loc=first.location)
        for cursor, op in zip(cursors, ops, strict=True):
            cursor.values.update(zip(op.results, emitted.results, strict=True))


@dataclass(frozen=True)
class AdaptiveKernel:
    """A native CUDA-Q runnable assembled from bounded, whole-shot decoder paths."""
    paths: tuple

    def to_quake(self):
        """Rejoin the physical paths as in-shot CUDA-Q conditionals."""
        from cudaq.mlir._mlir_libs import _qlxRuntime

        if not self.paths:
            raise ValueError("expected at least one specialized decoder path")
        modules = [(h, k.to_quake(), ids) for h, k, ids in self.paths]
        module = _qlxRuntime.clone_module(modules[0][1])
        with module.context, ir.Location.unknown(module.context):
            # Rehome independently compiled paths in the output MLIR context.
            originals = [
                m if m.context == module.context else ir.Module.parse(str(m))
                for _, m, _ in modules
            ]
            cursors = []
            for (history, _, ids), original in zip(modules,
                                                   originals,
                                                   strict=True):
                events, packing, exports = _trace(original, ids)
                cursors.append(_Cursor(history, events, {}, packing, exports))
            block = _entry(module).regions[0].blocks[0]
            result_types = [v.type for v in cursors[0].exports]
            for view in reversed(list(block.operations)):
                view.operation.erase()
            with ir.InsertionPoint(block):
                _join(cursors, 0, result_types, "func.return", {})
            module.operation.verify()
        return module
