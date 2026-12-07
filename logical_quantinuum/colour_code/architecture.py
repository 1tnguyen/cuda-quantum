# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Lower CUDA-Q kernels and derive CUDA-QX decoder configurations for the colour code."""
from dataclasses import dataclass, replace
from functools import cached_property

import cudaq
import cudaq.logical as cql
from cudaq.logical.compiler.adaptive_kernel import AdaptiveKernel
from cudaq.logical.analysis.paths import selected_paths
from cudaq.logical.analysis.readout import PathDependentReadout

from ..gadget_network import decoder_configuration, merge_decoder_configurations
from ..helios import HELIOS_DECODER_NOISE
from .device import (DECODER_GET, DECODER_RESET, DECODER_SUBMIT, ENTANGLER_P,
                     RELAY_BP, colour_device)
from .frames import extraction_noise_sites, lower_extraction_frames


@dataclass(frozen=True)
class _PlannedKernel:
    physical: object
    plan: cql.analysis.ReadoutPlan

    def to_quake(self):
        """Bind record routing and frame reconstruction before target lowering."""
        return self.physical.to_quake(readout_plan=self.plan)


@dataclass(frozen=True)
class DecoderSetup:
    """Physical CUDA-Q kernel, CUDA-QX configuration, and their common readout plan."""
    kernel: object
    config: str
    readout_plan: cql.analysis.ReadoutPlan | dict[tuple[bool, ...],
                                                  cql.analysis.ReadoutPlan]


def decoder_noise(p):
    """Match the local CX sample or use a circuit-level Pauli prior on Quantinuum."""
    if cudaq.get_target().name == "quantinuum":
        return HELIOS_DECODER_NOISE
    return cql.compiler.IndependentCXDepolarizingNoise(
        probability=p or ENTANGLER_P)


def _gadget_edem(gadget, distance, noise):
    if gadget.implements != cql.std.idle or noise is None:
        return cql.analysis.edem_from_gadget(gadget, noise=noise)
    projection = cql.compiler.project_clifford(cql.compile(gadget.contract))
    software, feedback = extraction_noise_sites(projection, distance)
    # The coherent gadget has already applied the ideal feedback before M.
    # A wrong classical record flips both that bit and its software X updates.
    faults = cql.analysis.standard_depolarizing_faults(
        projection,
        replace(noise, before_measure_flip_probability=0.),
        software_sites=software)
    if noise.before_measure_flip_probability:
        flips = []
        for record in projection.interface.measurements:
            insertions = ()
            if record.index in feedback:
                site, targets = feedback[record.index]
                insertions = (cql.analysis.PauliInsertion(
                    site, tuple((q, "x") for q in targets)),)
            flips.append(
                cql.analysis.ElementaryFault(
                    f"readout{record.index}",
                    noise.before_measure_flip_probability, insertions,
                    (record.record,)))
        faults = cql.analysis.FaultSet((*faults.faults, *flips),
                                       faults.exclusive_groups)
    return cql.analysis.edem_from_gadget(gadget, faults=faults)


@dataclass(frozen=True)
class ColourCode:
    """Triangular colour-code architecture with capacity for the given patches."""
    distance: int
    blocks: int

    @cached_property
    def device_and_gadgets(self):
        """Bind the shared gadgets to the logical and physical patch capacity."""
        return colour_device(self.distance, self.blocks)


def configure_decoder(kernel, *arguments, architecture, noise_model):
    """Lower the specialized kernel and derive its decoder from the same gadgets."""
    device, gadgets = architecture.device_and_gadgets
    target = cql.targets.Target.from_device("colour_code", device)
    target.compile_target.support_conditionals_on_measure_results = True
    # Materialize repeated gadget occurrences for the record and fault maps.
    target.compile_target.stages[0].ir_output_profile.unroll_loops = "all"
    logical = cql.compiler.import_quake(
        cudaq.compile(kernel, *arguments, target=target, optimization_level=0))
    encoded = cql.compile(logical,
                          device=device,
                          pipeline=cql.compiler.pipelines.qec())
    try:
        layers, plan = cql.analysis.selected_readout_plan(encoded, gadgets)
    except PathDependentReadout:
        return _configure_paths(encoded, architecture, noise_model)
    return _configure_layers(encoded, architecture, noise_model, layers, plan,
                             {})


def _configure_paths(encoded, architecture, noise):
    """Preconfigure path-specific decoder models for a single adaptive CUDA-Q shot."""
    _, gadgets = architecture.device_and_gadgets
    histories, setups, models = [], [], {}
    for history, flat in selected_paths(encoded):
        layers, plan = cql.analysis.selected_readout_plan(encoded,
                                                          gadgets,
                                                          history=history)
        histories.append(history)
        setups.append(
            _configure_layers(flat,
                              architecture,
                              noise,
                              layers,
                              plan,
                              models,
                              canonical_columns=True))
    config, session_ids = merge_decoder_configurations(
        setup.config for setup in setups)
    paths = tuple((history, setup.kernel, ids) for history, setup, ids in zip(
        histories, setups, session_ids, strict=True))
    plans = {
        history: setup.readout_plan
        for history, setup in zip(histories, setups, strict=True)
    }
    return DecoderSetup(
        AdaptiveKernel(paths, DECODER_RESET, DECODER_SUBMIT, DECODER_GET),
        config, plans)


def _configure_layers(encoded,
                      architecture,
                      noise_model,
                      layers,
                      plan,
                      models,
                      *,
                      canonical_columns=False):
    device, _ = architecture.device_and_gadgets
    used = tuple(
        dict.fromkeys(g for layer in layers for g in layer if g is not None))
    for gadget in used:
        if gadget not in models:
            models[gadget] = _gadget_edem(gadget, architecture.distance,
                                          noise_model)
    composed = cql.analysis.compose_gadget_layers(layers, models)
    config = decoder_configuration(layers,
                                   used,
                                   composed,
                                   inner=RELAY_BP,
                                   readout_plan=plan,
                                   canonical_columns=canonical_columns)
    physical = cql.compile(encoded,
                           device=device,
                           pipeline=cql.compiler.pipelines.physical())
    runnable = lower_extraction_frames(_PlannedKernel(physical, plan),
                                       architecture.distance, layers)
    return DecoderSetup(runnable, config, plan)
