# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Lower a single source T to one 15-to-1 attempt with whole-shot postselection.

The seven Steane data carriers hold the running program. Its six scratch
carriers hold five bare factory rows and one reusable raw input. The model
includes independent Z errors on raw T states and independent classical
flips of factory-check and terminal-data records. The injection measurement,
feed-forward, memory and Clifford gates are ideal. Each run returns the
terminal data bit and a decoded acceptance bit, including for rejected shots.

The factory follows Litinski, Fig. 15 (https://arxiv.org/abs/1808.02892).
For ideal readout, compare acceptance and conditional output error with
Bravyi and Kitaev, Eqs. 35-38 (https://arxiv.org/pdf/quant-ph/0403025).
Stim propagates the exact Pauli errors for this noise model; the statevector
run executes the physical non-Clifford rotations. For example:

    python3 logical_quantinuum/postselected_t_experiment.py --p .05 --readout-p .02 --dem t.dem
"""

import argparse
import math
from contextlib import contextmanager

import cudaq
import cudaq.logical as cql
import cudaq_qec as qec
import numpy as np
import stim
from cudaq.logical import ops, std
from cudaq.logical.protocols import FIFTEEN_TO_ONE_ROTATION_SUPPORTS
from cudaq.logical.qec import steane

if __package__:
    from .whole_shot_decoder import decoder_yaml
else:
    from whole_shot_decoder import decoder_yaml

CODE = cql.codes.Steane

DECODER = cql.qec.DecoderSpec("factory_and_data",
                              reset="reset_decoder_ui64",
                              submit="enqueue_syndromes_mapped_ui64",
                              logical_readout="get_logical_measurements_ui64",
                              num_observables=5)


def scratch(block, i):
    return block.sx[i] if i < 3 else block.sz[i - 3]


def t_realization(*, error_frame=False, fault_mask=0):
    """Construct the physical factory or its raw-Z error propagation circuit."""
    if not 0 <= fault_mask < 1 << 15:
        raise ValueError("fault_mask must select among the 15 raw inputs")

    def raw_phase(block, carrier, index):
        # In the error-frame experiment |+> carries the raw Z error. X
        # stabilizes |+> and marks the site for an independent noise channel.
        gate = ops.x if error_frame else ops.t
        block = gate(scratch(block, carrier))
        if (fault_mask >> index) & 1:
            # S squared is Z. Keep the readout-only noise marker distinct.
            block = ops.s(scratch(block, carrier))
            block = ops.s(scratch(block, carrier))
        return block

    name = "steane_15to1_error_frame" if error_frame else "steane_15to1_t"

    @cql.gadget(name=name + "_attempt",
                implements=std.LogicalInstrumentRef("factory_t_checks", 1, 4))
    def factory_injection(
        block: cql.patch[CODE]
    ) -> tuple[cql.patch[CODE], bool, bool, bool, bool]:
        for i in range(6):
            block = ops.reset(scratch(block, i))
        for i in range(5):
            block = ops.h(scratch(block, i))
        for i in range(4):
            block = raw_phase(block, i, i)

        for index, support in enumerate(FIFTEEN_TO_ONE_ROTATION_SUPPORTS,
                                        start=4):
            controls, pivot = support[:-1], support[-1]
            block = ops.reset(scratch(block, 5))
            block = ops.h(scratch(block, 5))
            block = raw_phase(block, 5, index)
            for q in controls:
                block = ops.cx(scratch(block, q), scratch(block, pivot))
            block = ops.cx(scratch(block, pivot), scratch(block, 5))
            block, raw = ops.mz(scratch(block, 5))
            if not error_frame:
                block, = ops.cond(ops.parity(raw),
                                  carries=(block,),
                                  then=lambda live:
                                  (ops.s(scratch(live, pivot)),),
                                  else_=lambda live: (live,))
            for q in reversed(controls):
                block = ops.cx(scratch(block, q), scratch(block, pivot))

        if not error_frame:
            block = ops.s(scratch(block, 4))
        checks = []
        for i in range(4):
            block = ops.h(scratch(block, i))
            # Three QND reads of the same X check protect its classical readout.
            for repeat in range(3):
                block = ops.reset(scratch(block, 5))
                block = ops.cx(scratch(block, i), scratch(block, 5))
                # Z preserves the measured population. Attach the simulated
                # classical readout flip only to this copy of the record.
                block = ops.z(scratch(block, 5))
                block, bits = ops.mz(scratch(block, 5),
                                     record=f"check{i}_{repeat}")
                if repeat < 2:
                    ops.submit_syndrome(bits, decoder=DECODER)
            checks.append(
                ops.decode_bit(bits, decoder=DECODER, parity_indices=(0,)))

        for q in CODE.lz[0]:
            block = ops.cx(block.data[q], scratch(block, 4))
        block, magic_z = ops.mz(scratch(block, 4), record="injection_z")
        if not error_frame:
            block, = ops.cond(ops.parity(magic_z),
                              carries=(block,),
                              then=lambda live: (ops.sdg(live.data),),
                              else_=lambda live: (live,))
        return block, *checks

    @cql.protocol(name=name, implements=std.t)
    def postselected_t(block: cql.patch[CODE]) -> cql.patch[CODE]:
        block, *checks = factory_injection(block)
        for bit in checks:
            cql.postselect(bit, expected=False)
        return block

    return postselected_t


@cql.gadget(implements=std.prepare_zero)
def prepare_zero(block: cql.patch[CODE]) -> cql.patch[CODE]:
    # Superpose the eight words generated by the three independent X checks.
    # Each check has a private pivot (3, 5, 6 respectively).
    block = ops.reset(block.data)
    for support in CODE.hx:
        pivot = support[-1]
        block = ops.h(block.data[pivot])
        for target in support[:-1]:
            block = ops.cx(block.data[pivot], block.data[target])
    return block


@cql.gadget(implements=std.measure_z)
def read_data(block: cql.patch[CODE]) -> bool:
    block = ops.z(block.data)  # terminal readout noise sites
    block, bits = ops.mz(block.data, record="data")
    result = ops.decode_bit(bits, decoder=DECODER, parity_indices=CODE.lz[0])
    ops.discard(block)
    return result


def device(realization):
    architecture = cql.devices.QECArchitecture(
        "postselected_steane",
        CODE.default_encoding,
        link_roots=(prepare_zero, steane.transversal_h, steane.steane_logical_s,
                    realization, read_data))
    builder = cql.devices.DeviceBuilder("factory_device", source_module=None)
    region = builder.qec.bind(builder.logical.add_compute(capacity=1),
                              architecture=architecture)
    actions = cql.architecture.physical_actions
    builder.physical.bind(
        region,
        to=builder.physical.add_qubits(
            CODE.block.size,
            native_actions=(*actions.clifford_set(), actions.T),
            native_instruments=(cql.architecture.physical_instruments.MZ,)))
    return builder.build()


@cudaq.kernel
def t_program() -> bool:
    q = cudaq.qubit()
    h(q)
    t(q)
    h(q)
    return mz(q)


def lower(kernel, *, error_frame=False, fault_mask=0):
    """Compile a one-T, one-readout kernel using the experiment's Steane device."""
    if error_frame and kernel is not t_program:
        raise ValueError("the Stim error-frame witness is defined for H-T-H")
    target_device = device(
        t_realization(error_frame=error_frame, fault_mask=fault_mask))
    target = cql.targets.Target.from_device("postselected_steane",
                                            target_device)
    program = cql.compiler.import_quake(cudaq.compile(kernel, target=target))
    return cql.compile(program,
                       pipeline=cql.compiler.pipelines.physical(),
                       device=target_device)


def readout_maps():
    # Packet order is three bits for each factory check, then seven data bits.
    detectors = []
    observables = []
    for start in range(0, 12, 3):
        detectors.extend(([start, start + 1], [start + 1, start + 2]))
        observables.append([start + 2])
    detectors.extend([[12 + i for i in row] for row in CODE.hz])
    observables.append([12 + i for i in CODE.lz[0]])
    return detectors, observables


def decoder_configuration():
    detectors, observables = readout_maps()
    # True raw-state faults can flip the four factory observables and the
    # data together. They have zero syndrome in these readout consistency
    # checks. The full Stim DEM keeps those fault columns for postselection.
    # With independent symmetric readout flips below 1/2, a minimum-weight
    # correction is majority in each triple and Hamming decoding on the data.
    # The largest coset leader has one error in each of the five blocks.
    return decoder_yaml(num_faults=19,
                        checks=detectors,
                        flips=observables,
                        detectors=detectors,
                        readouts=observables,
                        terminal_width=19,
                        inner={
                            "type": "multi_error_lut",
                            "lut_error_depth": 5
                        })


@contextmanager
def configured_decoder():
    qec.qecrt.load_quantinuum_realtime_decoding()
    try:
        if qec.configure_decoders_from_str(decoder_configuration()) != 0:
            raise RuntimeError(
                "CUDA-QX rejected the factory/readout configuration")
        yield
    finally:
        qec.finalize_decoders()


def stim_frame_circuit(p, readout_p):
    """Clifford error-frame circuit for H-T-H and the specified noise law.

    After a corrected diagonal rotation a raw Z fault remains a Z product on
    its support, independent of its measurement branch. Removing the ideal
    phases leaves identity teleportations using |+>. The output logical Z
    error becomes a bit flip after the program's final H. The last observable
    is this error relative to the ideal result, not an ideal H-T-H sample.
    """
    circuit = stim.Circuit()
    data = list(range(6, 13))
    for row in CODE.hx:
        circuit.append("H", data[row[-1]])
        for i in row[:-1]:
            circuit.append("CX", [data[row[-1]], data[i]])
    circuit.append("H", data)
    circuit.append("H", range(5))
    circuit.append("Z_ERROR", range(4), p)
    for support in FIFTEEN_TO_ONE_ROTATION_SUPPORTS:
        pivot = support[-1]
        circuit.append("RX", 5)
        circuit.append("Z_ERROR", 5, p)
        for q in support[:-1]:
            circuit.append("CX", [q, pivot])
        circuit.append("CX", [pivot, 5])
        circuit.append("M", 5)
        for q in reversed(support[:-1]):
            circuit.append("CX", [q, pivot])

    records = []
    for q in range(4):
        circuit.append("H", q)
        for _ in range(3):
            # M(p) corrupts only the reported bit of a QND measurement.
            records.append(circuit.num_measurements)
            circuit.append("M", q, readout_p)
    for i in CODE.lz[0]:
        circuit.append("CX", [data[i], 4])
    circuit.append("M", 4)
    circuit.append("H", data)
    records.extend(range(circuit.num_measurements,
                         circuit.num_measurements + 7))
    circuit.append("M", data, readout_p)
    rec = [stim.target_rec(i - circuit.num_measurements) for i in records]
    detectors, observables = readout_maps()
    for row in detectors:
        circuit.append("DETECTOR", [rec[i] for i in row])
    for index, row in enumerate(observables):
        circuit.append("OBSERVABLE_INCLUDE", [rec[i] for i in row], index)
    return circuit


def correction_table():
    checks, observables = readout_maps()

    def matrix(rows):
        dense = np.zeros((len(rows), 19), dtype=np.uint8)
        for i, row in enumerate(rows):
            dense[i, row] = 1
        return dense

    decoder = qec.get_decoder("multi_error_lut",
                              matrix(checks),
                              O=matrix(observables),
                              output="observables",
                              lut_error_depth=5)
    # Evaluate the same decoder once per possible syndrome for batch sampling.
    syndromes = np.arange(1 << len(checks))[:, None] >> np.arange(
        len(checks)) & 1
    return np.asarray(
        [decoder.decode(row.tolist()).result for row in syndromes], dtype=bool)


def sample_frame(circuit, table, shots, seed):
    detectors, raw = circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True)
    index = detectors @ (1 << np.arange(circuit.num_detectors))
    corrected = raw ^ table[index]

    def counts(values):
        accepted = ~values[:, :4].any(axis=1)
        return int(accepted.sum()), int(values[accepted, 4].sum())

    return counts(raw), counts(corrected)


def run_runtime(program,
                shots,
                seed,
                *,
                target="qpp-cpu",
                p=0.,
                readout_p=0.,
                fault_mask=0):
    """Run the selected P3 with one decoder configuration for all shots."""
    if target == "Helios-1SC":
        cudaq.set_target("quantinuum",
                         machine=target,
                         emulate=True,
                         extra_payload_provider="decoder")
    elif target == "nvidia":
        cudaq.set_target(target, option="fp64")
    else:
        cudaq.set_target(target)
    # A probability-one fault is deterministic. Emit it on each raw input
    # so neither backend receives a degenerate stochastic channel.
    if p == 1:
        fault_mask ^= (1 << 15) - 1
        p = 0.
    kernel = lower(program,
                   error_frame=(target == "stim"),
                   fault_mask=fault_mask).postselected_kernel()
    options = {}
    if p or readout_p:
        if target not in ("stim", "nvidia"):
            raise ValueError("the noise experiment requires Stim or NVIDIA")
        noise = cudaq.NoiseModel()
        if p:
            # In the exact circuit only the 15 raw preparations use physical T.
            gate = "x" if target == "stim" else "t"
            noise.add_all_qubit_channel(gate, cudaq.PhaseFlipChannel(p))
        if readout_p:
            noise.add_all_qubit_channel("z", cudaq.BitFlipChannel(readout_p))
        options["noise_model"] = noise
    cudaq.set_random_seed(seed)
    with configured_decoder():
        results = cudaq.run(kernel, shots_count=shots, **options)
    return np.asarray(results, dtype=bool)


if __name__ == "__main__":
    from pathlib import Path
    from cudaq.logical.protocols import DISTILL_15TO1_T

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=200000)
    parser.add_argument("--runtime-shots", type=int, default=128)
    parser.add_argument("--p", type=float, default=.05)
    parser.add_argument("--readout-p", type=float, default=0.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dem", type=Path)
    parser.add_argument(
        "--physical-target",
        choices=("qpp-cpu", "Helios-1SC", "nvidia"),
        default="qpp-cpu",
        help="NVIDIA also applies the requested noise to the physical T circuit"
    )
    args = parser.parse_args()
    if args.shots < 1 or args.runtime_shots < 1 or args.seed < 0:
        parser.error("shots must be positive and the seed nonnegative")
    if not 0 <= args.p <= 1 or not 0 <= args.readout_p < .5:
        parser.error("require 0 <= p <= 1 and 0 <= readout-p < .5")

    noise_args = {
        "p": args.p,
        "readout_p": args.readout_p
    } if args.physical_target == "nvidia" else {}
    actual = run_runtime(t_program,
                         args.runtime_shots,
                         args.seed,
                         target=args.physical_target,
                         **noise_args)
    kept_data = actual[actual[:, 1], 0]
    print(
        f"Physical H-T-H on {args.physical_target}: {len(kept_data)}/{len(actual)} accepted"
    )
    if len(kept_data):
        print(f"P(data=1 | accepted)={kept_data.mean():.5f} "
              f"(noiseless reference {math.sin(math.pi / 8)**2:.5f})")
    circuit = stim_frame_circuit(args.p, args.readout_p)
    if args.dem:
        circuit.detector_error_model().to_file(str(args.dem))
    for label, (accepted, wrong) in zip(
        ("raw", "decoded"),
            sample_frame(circuit, correction_table(), args.shots, args.seed)):
        print(
            f"Stim {label}: {accepted}/{args.shots} accepted; {wrong}/{accepted} accepted data errors"
        )
    runtime = run_runtime(t_program,
                          args.runtime_shots,
                          args.seed,
                          p=args.p,
                          target="stim",
                          readout_p=args.readout_p)
    print(
        f"CUDA-Q Stim with decoder callbacks: {runtime[:, 1].sum()}/{len(runtime)} accepted; "
        f"{runtime[runtime[:, 1], 0].sum()} accepted data errors")
    print(
        f"Ideal readout reference at p={args.p}: acceptance "
        f"{DISTILL_15TO1_T.acceptance_probability(args.p):.7f}, conditional error "
        f"{DISTILL_15TO1_T.output_error(args.p):.7f}")
