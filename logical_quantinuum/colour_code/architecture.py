# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Lower CUDA-Q kernels and derive CUDA-QX decoder configurations for the colour code."""
from dataclasses import dataclass, replace
from functools import cached_property, partial

import cudaq
import cudaq.logical as cql
from ..gadget_network import decoder_configuration, merge_decoder_configurations
from ..helios import HELIOS_DECODER_NOISE
from .device import ENTANGLER_P, RELAY_BP, colour_device
from .frames import extraction_noise_sites, lower_extraction_frames, requires_path_layout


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
    """Lower a kernel or P0 build and derive its decoder from the selected gadgets."""
    device, gadgets = architecture.device_and_gadgets
    if isinstance(kernel, cql.compiler.Build):
        if arguments:
            raise ValueError(
                "a compiled logical program takes no kernel arguments")
        encoded = cql.compile(kernel,
                              device=device,
                              pipeline=cql.compiler.pipelines.qec())
    else:
        encoded = cql.compiler.compile_kernel(
            kernel,
            *arguments,
            device=device,
            pipeline=cql.compiler.pipelines.qec())
    selected = set(encoded.definitions[encoded.root.symbol].calls())
    has_extraction = any(
        g.name in selected and g.implements == cql.std.idle for g in gadgets)
    return cql.compiler.bind_decoder(
        encoded,
        gadgets,
        gadget_model=partial(_gadget_edem,
                             distance=architecture.distance,
                             noise=noise_model),
        configure_model=partial(decoder_configuration,
                                inner=RELAY_BP,
                                canonical_columns=True),
        merge_configurations=merge_decoder_configurations,
        specialize_physical=requires_path_layout(encoded, gadgets),
        measurement_map=(lambda runnable: runnable.measurement_map()
                         if hasattr(runnable, "measurement_map") else None)
        if has_extraction else None,
        finalize_kernel=lambda runnable, layers: lower_extraction_frames(
            runnable, architecture.distance, layers))
