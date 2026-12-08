# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Route whole-shot decoder kernel calls through the original physical control flow."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from cudaq.mlir import ir
from cudaq.mlir.dialects import cc

from .decoder_kernels import RESET, SUBMIT, KERNELS


@dataclass(frozen=True)
class RoutedKernel:
    """One structured physical kernel and its model IDs for each logical history."""
    physical: object
    session_ids: Mapping

    def to_quake(self):
        module = self.physical.to_quake()
        with module.context, ir.Location.unknown(module.context):
            entry, = (v for v in module.body.operations
                      if "cudaq-entrypoint" in v.attributes)
            _route(entry.regions[0].blocks[0], self.session_ids)
            module.operation.verify()
        return module


def _word(value):
    return ir.Operation.create(
        "arith.constant",
        results=[ir.IntegerType.get_signless(64)],
        attributes={
            "value": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
        }).result


def _call(template, args):
    return ir.Operation.create(
        template.name,
        operands=args,
        results=[v.type for v in template.results],
        attributes=dict(
            (key, template.attributes[key]) for key in template.attributes),
        loc=template.location)


def _dispatch(cases, depth, condition, emit, ty):
    """Generate only the part of the decision tree needed to select a payload."""
    payloads = {payload for _, payload in cases}
    if len(payloads) == 1:
        return emit(next(iter(payloads)))
    if any(depth == len(prefix) for prefix, _ in cases):
        raise ValueError(
            "decoder model depends on a future measurement decision")
    decisions = {prefix[depth][0] for prefix, _ in cases}
    if len(decisions) != 1:
        raise ValueError("inconsistent physical decoder decision order")
    predicate = condition(next(iter(decisions)))
    branch = ir.Operation.create("cc.if",
                                 operands=[predicate],
                                 results=[ty],
                                 regions=2)
    for region, taken in zip(branch.regions, (True, False), strict=True):
        matches = [row for row in cases if row[0][depth][1] == taken]
        if not matches:
            raise ValueError("decoder routing requires both arms of a decision")
        block = ir.Block.create_at_start(region, [])
        with ir.InsertionPoint(block):
            result = _dispatch(matches, depth + 1, condition, emit, ty)
            ir.Operation.create("cc.continue", operands=[result])
    return branch.result


def _route(entry, session_ids):
    # Group measurement submissions at their readout boundary. A session's
    # ID, record count and record order must all agree for shots that have
    # executed the same decisions at the time of the correction call.
    queries, resets, remove = defaultdict(list), {}, set()

    def trace(block, history, ids, prefix, packets):
        for view in block.operations:
            op = view.operation
            if op.name == "cc.if" and "logical_decision" in op.attributes:
                if len(prefix) == len(history):
                    raise ValueError(
                        "physical control flow exceeds the readout plan")
                taken = history[len(prefix)]
                prefix.append((op, taken))
                trace(op.regions[0 if taken else 1].blocks[0], history, ids,
                      prefix, packets)
            elif op.name == "func.call":
                symbol = op.attributes["callee"].value
                if symbol not in KERNELS:
                    continue
                local = op.operands[0].owner.attributes["value"].value
                if not 0 <= local < len(ids):
                    raise ValueError(
                        "decoder binding does not cover a compiled session")
                if symbol == RESET:
                    resets[local] = op
                    remove.add(op)
                elif symbol == SUBMIT:
                    packets[local].append(op)
                    remove.add(op)
                else:
                    queries[op].append(
                        (tuple(prefix), (ids[local],
                                         tuple(packets.pop(local, ())))))
            elif op.regions:
                # Physical gadget feedback can contain arbitrarily many gates.
                # A decoder packet controlled by such a predicate would require
                # a corresponding decision in the supplied fault model.
                def check(view):
                    nested = view.operation
                    if nested.name == "func.call" and nested.attributes[
                            "callee"].value in KERNELS:
                        raise ValueError(
                            "conditional decoder packet requires a modeled decision"
                        )
                    return ir.WalkResult.ADVANCE

                op.walk(check)

    for history, ids in session_ids.items():
        prefix = []
        trace(entry, history, ids, prefix, defaultdict(list))
        if len(prefix) != len(history):
            raise ValueError(
                "logical decision is absent from the physical kernel")

    slots = {}

    def captured(op, index):
        value = op.operands[index]
        if op.block == entry:
            return value
        if not isinstance(
                value.owner,
                ir.Block) and value.owner.operation.name == "arith.constant":
            return value.owner.operation.clone().result
        # Only the selected arm writes this value. Replay reads it under the
        # same guard, after the quantum wires have joined.
        key = (op, value)
        if key not in slots:
            with ir.InsertionPoint.at_block_begin(entry):
                ptr = ir.Type.parse(f"!cc.ptr<{value.type}>")
                slots[key] = cc.AllocaOp(ptr, value.type).result
            with ir.InsertionPoint(op):
                cc.StoreOp(value, slots[key])
        return cc.LoadOp(slots[key]).result

    condition = lambda branch: captured(branch, 0)
    for query, cases in queries.items():
        local = query.operands[0].owner.attributes["value"].value
        with ir.InsertionPoint(query), query.location:

            def replay(model, packets):
                _call(resets[local], [model])
                for packet in packets:
                    args = [
                        model, *(captured(packet, i)
                                 for i in range(1, len(packet.operands)))
                    ]
                    _call(packet, args)
                return _call(query, [model, *list(query.operands)[1:]]).result

            if len({packets for _, (_, packets) in cases}) == 1:
                # For equal record layouts, only the ID depends on the path.
                models = [(prefix, model) for prefix, (model, _) in cases]
                model = _dispatch(models, 0, condition, _word,
                                  query.operands[0].type)
                result = replay(model, cases[0][1][1])
            else:
                result = _dispatch(
                    cases, 0, condition,
                    lambda payload: replay(_word(payload[0]), payload[1]),
                    query.result.type)
            query.result.replace_all_uses_with(result)
        query.erase()
    for op in remove:
        op.erase()
