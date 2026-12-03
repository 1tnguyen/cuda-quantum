# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Specialize finite measurement-controlled paths of a selected QEC protocol."""
from cudaq.mlir import ir


def _choose_arm(branch, taken):
    """Keep the decision point and inline the selected arm's patch transitions."""
    region = branch.regions[0 if taken else 1].blocks[0]
    operations = list(region.operations)
    with ir.InsertionPoint(branch), branch.location:
        decision = ir.Operation.create(
            "cflow.if",
            operands=[branch.operands[0]],
            attributes={"decoder_decision": ir.UnitAttr.get()},
            regions=2)
        for arm in decision.regions:
            block = ir.Block.create_at_start(arm, [])
            with ir.InsertionPoint(block):
                ir.Operation.create("cflow.yield")
    for result, value in zip(branch.results,
                             operations[-1].operands,
                             strict=True):
        result.replace_all_uses_with(value)
    for op in operations[:-1]:
        op.operation.move_before(branch)
    branch.erase()


def selected_paths(encoded):
    """Yield each structural branch history and its verified, specialized P2 build.

    Empty conditionals mark where execution needs a decoded predicate. Both
    arms start from the same incoming patch values. Branch-local gadgets and
    their records occur only in the specialized build for the selected arm.
    """
    from cudaq.logical.compiler.build import Build

    pending = [()]
    while pending:
        history = pending.pop()
        module = encoded._clone_module()
        with module.context, ir.Location.unknown(module.context):
            root = next(op for op in module.body.operations
                        if "sym_name" in op.attributes and
                        op.attributes["sym_name"].value == encoded.root.symbol)
            block = root.regions[0].blocks[0]

            def next_decision():
                return next((op.operation
                             for op in block.operations
                             if op.operation.name == "cflow.if" and
                             "decoder_decision" not in op.attributes), None)

            for taken in history:
                _choose_arm(next_decision(), taken)
            if next_decision() is not None:
                pending.extend((history + (True,), history + (False,)))
                continue
            specialized = Build(context=module.context,
                                module=module,
                                root=encoded.root,
                                profile=encoded.profile,
                                facets=encoded.facets,
                                pipeline=encoded.pipeline,
                                placement=encoded.placement,
                                qec_selection=encoded.qec_selection,
                                device=encoded._device,
                                source_modules=encoded.source_modules,
                                value_groups=[
                                    dict(allocation=v.allocation,
                                         name=v.name,
                                         count=v.count) for v in encoded.values
                                ])
        yield history, specialized
