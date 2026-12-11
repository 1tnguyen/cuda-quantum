# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compose CUDA-Q Logical gadget layers and bind their records to CUDA-QX."""

from dataclasses import dataclass
from math import isclose

import cudaq.logical as cql
import cudaq_edem as edem
import yaml

if __package__:
    from .whole_shot_decoder import decoder_yaml
else:
    from whole_shot_decoder import decoder_yaml


@dataclass(frozen=True)
class _Readout:
    start: int
    end: int
    detector_count: int
    support: tuple


def _measurement_layout(layers, gadgets):
    """Resolve parities and ordered stream submissions to circuit measurement indices."""
    # Look up each named record's position within one execution of its gadget.
    # Repeated SEC calls use the same lookup at different positions in the shot.
    manifests = {}
    for gadget in gadgets:
        projection = cql.compiler.project_clifford(cql.compile(gadget.contract))
        manifests[gadget] = (projection.record_indices,
                             len(projection.interface.measurements),
                             projection.decoder_submissions)
        if projection.decoder_resets:
            raise ValueError("whole-shot network models require a single decoding window")

    detectors, reads = [], []
    submissions = {}
    offset = 0
    live = []
    for layer in layers:
        # Each live patch carries a table from syndrome bit to the earlier
        # measurement indices whose XOR gives that bit. Consume the previous
        # layer's tables from left to right and build the next layer's tables.
        inputs = iter(live)
        live = []
        for gadget in layer:
            # A bare wire carries its virtual syndromes through a CX on other patches.
            if gadget is None:
                live.append(next(inputs))
                continue
            contract = gadget.contract
            indices, count, streams = manifests[gadget]
            for name, local in streams.items():
                submissions.setdefault(name, []).extend(offset + i for i in local)
            # Each prep starts a wire. A one-patch SEC consumes one table,
            # while the CX takes both tables in control, target order.
            incoming = {port: next(inputs) for port in gadget.inputs}

            def resolve(parity):
                if parity.constant:
                    raise ValueError('detector rows require zero offset')
                support = set()
                # offset counts all measurements from earlier gadget calls.
                # Adding it turns a gadget-local index into a shot-wide index.
                for record in parity.records:
                    support ^= {offset + indices[record.name]}
                # Substitute the measurements behind each incoming syndrome.
                # Set XOR cancels any measurement that appears twice.
                for bit in parity.input_syndromes:
                    support ^= incoming[bit.endpoint][bit.index]
                return support

            # Each row tells CUDA-QX which raw bits to XOR for one detector.
            detectors.extend(
                sorted(resolve(d.parity)) for d in contract.detectors)
            # Carry the resolved output syndromes to the next layer. For example,
            # the CX target's outgoing Z check combines both incoming Z checks.
            # A destructive readout ends its wire and has no output table.
            for port in gadget.outputs:
                live.append({
                    row.index: resolve(row.parity)
                    for row in contract.output_syndromes
                    if row.endpoint == port
                })
            for observable in contract.observables:
                # Record the unsigned parity for inspecting the selected circuit.
                support = tuple(
                    sorted(offset + indices[r.name]
                           for r in observable.parity.records))
                reads.append(
                    _Readout(offset, offset + count, len(detectors), support))
            offset += count
    return detectors, reads, submissions


def measurement_maps(layers, gadgets):
    """Return detector and raw readout maps in gadget execution order."""
    detectors, reads, _ = _measurement_layout(layers, gadgets)
    start = reads[0].start
    return (detectors, [[i - start for i in r.support] for r in reads],
            reads[-1].end - start)


def _parity(rows, indices):
    support = set()
    for i in indices:
        support.symmetric_difference_update(rows[i])
    return sorted(support)


def _prefix_columns(checks, flips, probabilities, *, canonical_columns):
    """Project independent faults onto a prefix and merge equal signatures."""
    signatures = [[] for _ in probabilities]
    for i, row in enumerate([*checks, *flips]):
        for column in row:
            signatures[column].append(i)
    priors = {}
    for col, p in zip(signatures, probabilities, strict=True):
        if col:
            key = tuple(col)
            old = priors.get(key, 0.)
            priors[key] = old + p - 2 * old * p
    rows = [[] for _ in range(len(checks) + len(flips))]
    # Paths with identical record prefixes may enumerate faults in different
    # orders, depending on the gates that follow this readout.
    order = sorted(priors) if canonical_columns else list(priors)
    for col, signature in enumerate(order):
        for i in signature:
            rows[i].append(col)
    return rows[:len(checks)], rows[len(checks):], [priors[k] for k in order]


def decoder_configuration(layers,
                          gadgets,
                          model,
                          observable_groups=None,
                          *,
                          inner=None,
                          session_id=0,
                          readout_plan=None,
                          canonical_columns=False,
                          measurement_map=None):
    # Convert the composed EDEM to independent errors for CUDA-QX, merging
    # columns that flip the same detectors and logical observables.
    independent, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(model)))
    detectors, reads, submissions = _measurement_layout(layers, gadgets)
    if measurement_map is not None:
        if len(measurement_map) != reads[-1].end:
            raise ValueError(
                "frame map does not cover the complete record stream")
        if any(
                type(mask) is not int or mask < 0 or mask.bit_length() > i + 1
                for i, mask in enumerate(measurement_map)):
            raise ValueError(
                "each frame must be a parity of raw events available at that measurement"
            )

        def raw_row(row):
            mask = 0
            for index in row:
                mask ^= measurement_map[index]
            indices = []
            while mask:
                bit = mask & -mask
                indices.append(bit.bit_length() - 1)
                mask ^= bit
            return indices

        detectors = [raw_row(row) for row in detectors]

    if len(submissions) != 1:
        raise ValueError("whole-shot network configuration requires one compiled decoder stream")
    submitted, = submissions.values()
    columns = {record: column for column, record in enumerate(submitted)}
    if len(columns) != len(submitted):
        raise ValueError("duplicate record in whole-shot decoder submissions")
    try:
        detectors = [sorted(columns[i] for i in row) for row in detectors]
    except KeyError as exc:
        raise ValueError(f"detector uses unsubmitted measurement {exc.args[0]}") from exc

    # Coalescing produces one fault port and one row block per output kind.
    # H and O use the same columns as the independent fault probabilities.
    rows = {
        edem.PortKind.DETECTOR: [[] for _ in range(sum(independent.detectors))],
        edem.PortKind.OBSERVABLE:
            [[] for _ in range(sum(independent.observables))]
    }
    for block in independent.blocks:
        for row, fault in block.matrix.entries:
            rows[block.output.kind][row].append(fault)
    fault_port, = independent.faults
    distribution, = fault_port.groups
    checks = rows[edem.PortKind.DETECTOR]
    flips = rows[edem.PortKind.OBSERVABLE]
    probabilities = distribution.probabilities
    inner = inner if inner is not None else {
        "type": "nv-qldpc-decoder",
        "use_sparsity": True,
        "use_osd": True,
        "osd_method": 1
    }
    if readout_plan is None:
        if observable_groups is not None:
            flips = [_parity(flips, group) for group in observable_groups]
        return decoder_yaml(num_faults=fault_port.size,
                            session_id=session_id,
                            checks=checks,
                            flips=flips,
                            detectors=detectors,
                            probabilities=probabilities,
                            inner=inner)
    if observable_groups is not None or len(reads) != len(
            readout_plan.frame_inputs):
        raise ValueError(
            "readout plan must supply the frame for each measurement")
    configs = []
    begin = 0
    # A session covers readouts [begin, end). Its decoder uses all measurement
    # records through readout end - 1, including records from earlier sessions.
    #
    # records through boundary k ---+--> session k     --> decoded bits
    #                               |
    #                               +--> session k + 1 --> next decoded bits
    # records up to the next boundary ------^
    #
    # Each ID selects the projection of this path's DEM for that boundary.
    # Conditional gates can consume decoded bits as soon as their session ends.
    for session, end in enumerate(readout_plan.session_ends):
        groups = [(i, *readout_plan.frame_inputs[i]) for i in range(begin, end)]
        count = reads[end - 1].detector_count
        h = checks[:count]
        o = [_parity(flips, group) for group in groups]
        priors = probabilities
        if len(readout_plan.session_ends) > 1:
            h, o, priors = _prefix_columns(h,
                                           o,
                                           priors,
                                           canonical_columns=canonical_columns)
        config = decoder_yaml(num_faults=len(priors),
                              session_id=session,
                              checks=h,
                              flips=o,
                              probabilities=list(priors),
                              detectors=detectors[:count],
                              inner=inner)
        if len(readout_plan.session_ends) == 1:
            return config
        document = yaml.safe_load(config)
        decoder, = document["decoders"]
        configs.append(decoder)
        begin = end
    document["decoders"] = configs
    return yaml.safe_dump(document, sort_keys=False)


def merge_decoder_configurations(configs):
    """Assign shared IDs to equivalent whole-shot models across mutually exclusive paths."""
    models, mappings = [], []
    layout = None
    for config in configs:
        document = yaml.safe_load(config)
        decoders = document.pop("decoders")
        if layout is not None and document != layout:
            raise ValueError("decoder paths require the same record ABI")
        layout = document
        ids = []
        for decoder in decoders:
            if decoder.pop("id") != len(ids):
                raise ValueError("expected consecutive path-local decoder IDs")
            priors = decoder.pop("error_rate_vec")
            # Identical fault signatures can be coalesced in a different
            # summation order on two paths. Retain the original probabilities.
            for i, (model, rates) in enumerate(models):
                if (i not in ids and model == decoder and
                        len(rates) == len(priors) and all(
                            isclose(p, q, rel_tol=1e-12)
                            for p, q in zip(priors, rates))):
                    break
            else:
                i = len(models)
                models.append((decoder, priors))
            ids.append(i)
        mappings.append(tuple(ids))
    if layout is None:
        raise ValueError("expected at least one decoder configuration")
    document = dict(layout,
                    decoders=[
                        dict(model, error_rate_vec=rates, id=i)
                        for i, (model, rates) in enumerate(models)
                    ])
    return yaml.safe_dump(document, sort_keys=False), mappings
