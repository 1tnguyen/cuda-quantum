# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compile a CUDA-Q kernel against a device's linked QEC architecture."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cudaq.logical.analysis.readout import ReadoutPlan
    from .build import Build

from .compile import compile
from .pipeline import pipelines
from .quake import import_quake


def compile_kernel(kernel, *arguments, device, pipeline=None):
    """Specialize kernel arguments and lower the selected gadgets to a Build.

    By default the physical build retains the kernel's measurement-dependent
    control flow. A measurement's implementation and Boolean result come from
    the gadget selected by the device. Supply pipelines.qec() to inspect or
    bind the selected protocol before continuing physical lowering.
    """
    import cudaq
    from cudaq.logical.targets import Target

    target = Target.from_device(device.name, device)
    target.compile_target.support_conditionals_on_measure_results = True
    target.compile_target.stages[0].ir_output_profile.unroll_loops = "all"
    logical = import_quake(
        cudaq.compile(kernel, *arguments, target=target, optimization_level=0))
    return compile(
        logical,
        device=device,
        pipeline=pipelines.physical() if pipeline is None else pipeline)


@dataclass(frozen=True)
class _PlannedKernel:
    physical: Build
    plan: ReadoutPlan
    route_records: bool = False

    def to_quake(self):
        return self.physical._to_quake(report_acceptance=False,
                                       readout_plan=self.plan,
                                       route_decoder_records=self.route_records)


@dataclass(frozen=True)
class DecodedKernel:
    """Runnable kernel, backend configuration and the readout plans used for both."""
    kernel: object
    config: object
    readout_plan: ReadoutPlan | Mapping[tuple[bool, ...], ReadoutPlan]
    session_ids: Mapping[tuple[bool, ...], tuple[int, ...]]


def _decoder_binding(physical):
    """Read the session bindings of the selected measurement implementations."""
    from cudaq.mlir import ir
    from cudaq.logical.qec import DecoderSpec

    bindings = set()

    def visit(view):
        op = view.operation
        if op.name in ("phys.decode_bit", "phys.submit_syndrome",
                       "phys.decoder_corrections"):
            attrs = op.attributes
            bindings.add(
                DecoderSpec(
                    name=attrs["decoder"].value,
                    session_id=physical.decoder_sessions[
                        attrs["decoder"].value],
                    num_observables=attrs["decoder_num_observables"].value
                    if "decoder_num_observables" in attrs else 1))
        return ir.WalkResult.ADVANCE

    physical.definitions[physical.root.symbol].op.walk(visit)
    if len(bindings) != 1:
        raise ValueError(
            "whole-shot readout planning requires one decoder binding")
    return bindings.pop()


def bind_decoder(encoded,
                 gadgets,
                 *,
                 gadget_model,
                 configure_model,
                 merge_configurations,
                 finalize_kernel=None,
                 measurement_map=None,
                 specialize_physical=False):
    """Bind a whole-shot decoder to a finite, closed network of selected gadgets.

    The gadget supplies the parity and the decoder supplies its correction.
    gadget_model(gadget) supplies the EDEM for one selected implementation.
    configure_model(layers, gadgets, edem, readout_plan=...)
    projects the composed model into a configuration with consecutive
    path-local session IDs. merge_configurations returns the combined
    configuration and one ordered sequence of runtime IDs per path.

    Physical control flow is lowered once when paths have a common readout
    plan. Only record routing and model IDs then depend on the observed path.
    An architecture whose physical layout differs by path can request
    specialize_physical and finalize each physical realization separately.
    finalize_kernel(runnable, layers) applies that architecture's physical
    transformations before decoder routing. When supplied, measurement_map
    describes how the modeled records are obtained from the finalized circuit's
    raw events. configure_model receives it before equivalent sessions merge.
    """
    from cudaq.logical.analysis import compose_gadget_layers, selected_readout_plan
    from cudaq.logical.analysis.paths import branch_histories, selected_paths
    from cudaq.logical.analysis.readout import PathDependentReadout
    from .adaptive_kernel import AdaptiveKernel
    from .decoder_routing import RoutedKernel

    model_for = cache(gadget_model)

    def configure(layers, plan, runnable=None):
        used = tuple(
            dict.fromkeys(
                g for layer in layers for g in layer if g is not None))
        model = compose_gadget_layers(layers, {g: model_for(g) for g in used})
        options = {} if measurement_map is None else {
            "measurement_map": measurement_map(runnable)
        }
        return configure_model(layers,
                               used,
                               model,
                               readout_plan=plan,
                               **options)

    def physical(build, layers, plan, *, route=False):
        result = compile(build,
                         device=encoded._device,
                         pipeline=pipelines.physical())
        runnable = _PlannedKernel(result, plan, route)
        if finalize_kernel is not None:
            runnable = finalize_kernel(runnable, layers)
        return runnable, result

    try:
        layers, plan = selected_readout_plan(encoded, gadgets)
    except PathDependentReadout:
        pass
    else:
        kernel, _ = physical(encoded, layers, plan)
        config = configure(layers, plan, kernel)
        return DecodedKernel(
            kernel, config, plan,
            MappingProxyType({(): tuple(range(len(plan.session_ends)))}))

    layers_by_path, plans, configs = {}, {}, []
    for history in branch_histories(encoded):
        layers, plan = selected_readout_plan(encoded,
                                             gadgets,
                                             history=history,
                                             gadget_model=model_for)
        layers_by_path[history], plans[history] = layers, plan
    shared_layout = not specialize_physical and len(set(plans.values())) == 1
    flat_builds = {}
    if measurement_map is not None or not shared_layout:
        for history, flat in selected_paths(encoded):
            flat_builds[history] = physical(flat, layers_by_path[history],
                                            plans[history])
    for history, plan in plans.items():
        runnable = flat_builds[history][0] if flat_builds else None
        configs.append(configure(layers_by_path[history], plan, runnable))
    config, mappings = merge_configurations(configs)
    session_ids = MappingProxyType({
        history: tuple(ids) for history, ids in zip(plans, mappings, strict=True)
    })
    for history, ids in session_ids.items():
        if (len(ids) != len(plans[history].session_ends) or
                len(set(ids)) != len(ids) or
                any(type(i) is not int or not 0 <= i < 2**63 for i in ids)):
            raise ValueError(
                "expected one distinct nonnegative int64 ID per path session")

    if shared_layout:
        history = next(iter(plans))
        runnable, build = physical(encoded,
                                   layers_by_path[history],
                                   plans[history],
                                   route=True)
        kernel = RoutedKernel(runnable, session_ids)
    else:
        paths, bindings = [], set()
        for history, (runnable, build) in flat_builds.items():
            paths.append((history, runnable, session_ids[history]))
            bindings.add(_decoder_binding(build))
        if len(bindings) != 1:
            raise ValueError(
                "specialized paths require the same decoder binding")
        kernel = AdaptiveKernel(tuple(paths))
    return DecodedKernel(kernel, config, MappingProxyType(plans), session_ids)
