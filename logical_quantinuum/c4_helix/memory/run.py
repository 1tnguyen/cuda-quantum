# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Figure 1 Helix memory, from encoded CUDA-Q Logical gadgets to decoded shots.

Noah Berthusen et al., “Experimental validation of a compact fault-tolerant
architecture for trapped ions” (2026). https://arxiv.org/abs/2609.03194

Compare the two distances from the repository root with the branch bindings loaded.

    python3 logical_quantinuum/c4_helix/memory/run.py --distance 3 --rounds 20 --shots 8192 --p .001 --seed 816331
    python3 logical_quantinuum/c4_helix/memory/run.py --distance 6 --rounds 20 --shots 8192 --p .001 --seed 816332
"""
import argparse
from functools import reduce
import json
from operator import xor
from pathlib import Path

import cudaq
import cudaq.logical as cql
from cudaq.logical import ops, std
import cudaq_edem as edem
import cudaq_qec as qec


@cudaq.kernel
def memory(rounds: int) -> tuple[bool, bool]:
    q = cudaq.qvector(2)
    h(q)
    for _ in range(rounds):
        cudaq.idle(q[0])  # One extraction round on the shared encoded block.
    return mx(q[0]), mx(q[1])


def run_memory(distance, rounds, shots, p, seed, directory=None):
    if distance not in (3, 6):
        raise ValueError("expected distance 3 or 6")
    if rounds < 1 or shots < 1 or not 0 <= p <= .75:
        raise ValueError("expected positive rounds and shots, 0 <= p <= .75")
    # 1. Compile the application kernel for the shared two-logical Helix block.
    device, gadgets = memory_device(distance)
    target = cql.targets.Target.from_device("helix_memory", device)
    target.compile_target.stages[0].ir_output_profile.unroll_loops = "all"
    logical = cql.compiler.import_quake(cudaq.compile(memory,
                                                      rounds,
                                                      target=target),
                                        fold_preparation_h=True)
    encoded = cql.compile(logical,
                          pipeline=cql.compiler.pipelines.qec(),
                          device=device)
    by_name = {g.name: g for g in gadgets}
    selected = encoded.definitions[encoded.root.symbol].calls()
    contracts = tuple(by_name[name].contract for name in selected)

    # 2. Derive each gadget EDEM and compose the actual occurrences in order.
    # Use the same independent per-CX-operand noise law as memory_experiment.py.
    # A noiseless shot run still needs a nonempty model for decoder setup.
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=p or .001)
    models = {}
    for contract in contracts:
        gadget = contract.gadget
        if gadget not in models:
            models[gadget] = cql.analysis.edem_from_gadget(gadget,
                                                           contract=contract,
                                                           noise=noise)
    chain = edem.compose_chain([models[c.gadget] for c in contracts])
    dem, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(chain)))
    detectors = cql.compiler.detector_record_indices(contracts)

    config = decoder_configuration(dem, detectors)

    # 3. Execute the same compiled gadget calls used to build the decoder.
    physical = cql.compile(encoded,
                           pipeline=cql.compiler.pipelines.physical(),
                           device=device)
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "memory.edemb").write_bytes(dem.to_bytes())
        (directory / "logical.mlir").write_text(logical.to_mlir())
        (directory / "encoded.mlir").write_text(encoded.to_mlir())
        (directory / "physical.mlir").write_text(physical.to_mlir())
        (directory / "decoder.yaml").write_text(config.to_yaml_str(200))
    cudaq.set_target("stim")
    qec.qecrt.load_quantinuum_realtime_decoding()
    cudaq.set_random_seed(seed)
    shot_noise = cudaq.NoiseModel()
    if p:
        shot_noise.add_all_qubit_channel("x",
                                         qec.TwoQubitDepolarization(p),
                                         num_controls=1)
    try:
        if qec.configure_decoders(config) != 0:
            raise RuntimeError("CUDA-QX decoder configuration failed")
        pairs = cudaq.run(physical, shots_count=shots, noise_model=shot_noise)
    finally:
        qec.finalize_decoders()
    if len(pairs) != shots or any(len(pair) != 2 for pair in pairs):
        raise RuntimeError("expected two decoded logical results per shot")
    failures = sum(any(pair) for pair in pairs)
    return dict(
        distance=distance,
        basis="X",
        rounds=rounds,
        shots=shots,
        decoder="nv-qldpc-decoder",
        noise="independent_cx_depolarization",
        p=p,
        seed=seed,
        failures=failures,
        detectors=len(detectors),
        fault_columns=dem.faults[0].size,
        per_logical_per_round=(1 - (1 - failures / shots)**(1 / rounds)) / 2)


def memory_device(distance):
    """Bind the Helix preparation, extraction and readout circuits to one block."""
    decoders = tuple(
        cql.qec.DecoderSpec(f"logical_{i}",
                            session_id=i,
                            reset="reset_decoder_ui64",
                            submit="enqueue_syndromes_ui64",
                            correction="get_corrections_ui64")
        for i in range(2))
    code, gadgets = memory_gadgets(distance, decoders)
    architecture = cql.devices.QECArchitecture("helix_memory",
                                               code.default_encoding,
                                               link_roots=gadgets)
    builder = cql.devices.DeviceBuilder("helix", source_module=None)
    region = builder.qec.bind(builder.logical.add_compute(capacity=code.k),
                              architecture=architecture)
    builder.physical.bind(
        region,
        to=builder.physical.add_qubits(
            code.block.size,
            native_actions=cql.architecture.physical_actions.clifford_set(),
            native_instruments=(cql.architecture.physical_instruments.MZ,)))
    return builder.build(), gadgets


def helix_checks(distance):
    # Table I lists all five translated checks, including the redundant one.
    hx = ((0, 3, 6, 7), (1, 4, 7, 8), (0, 2, 8, 9), (1, 3, 5, 9), (2, 4, 5, 6))
    hz = ((1, 2, 5, 8), (2, 3, 6, 9), (3, 4, 5, 7), (0, 4, 6, 8), (0, 1, 7, 9))
    lx = ((2, 3, 5), (0, 6, 9))
    lz = ((1, 4, 5), (0, 7, 8))
    if distance == 3:
        n = 10
    elif distance == 6:
        # Pair j and j+5 inside the same [[4,2,2]] block (Appendix A).
        def lift(rows, inner):
            return tuple(
                tuple(
                    sorted(4 * (q % 5) + a
                           for q in row
                           for a in inner[q // 5]))
                for row in rows)

        inner_x = ((0, 3), (2, 3))
        inner_z = ((2, 3), (0, 3))
        inner_checks = tuple(tuple(range(i, i + 4)) for i in range(0, 20, 4))
        hx = inner_checks + lift(hx, inner_x)
        # H_X = H_Z in Table I, including the order of the redundant checks.
        hz = hx
        lx, lz = lift(lx, inner_x), lift(lz, inner_z)
        n = 20
    else:
        raise ValueError("the paper benchmarks distances 3 and 6")
    return n, hx, hz, lx, lz


def memory_gadgets(distance, decoders):
    """Build the preparation, storage and destructive readout of one two-logical block."""
    # Table I gives the CSS stabilizers and the two logical X and Z supports.
    n, hx, hz, lx, lz = helix_checks(distance)
    ancillas = 32 if distance == 6 else 1
    code = cql.codes.CSSCode(name=f"memory_d{distance}",
                             n=n,
                             k=2,
                             d=distance,
                             hx=hx,
                             hz=hz,
                             lx=lx,
                             lz=lz,
                             block=cql.codes.CSSBlock(data=n, sx=ancillas))
    checks = {"X": hx, "Z": hz}
    # Figure 8 refreshes two data carriers in each C4 block by exchanging their
    # roles with ancillas. Six alternating rounds return the carrier map to its
    # initial order. This gives the reusable storage EDEM a fixed code boundary.
    period = 6 if distance == 6 else 1

    def carrier(block, i):
        return block.data[i] if i < n else block.sx[i - n]

    def syndrome_round(block, layout, bases, prefix, odd=False):
        bits = []

        def at(i):
            return carrier(block, layout[i])

        def cx(a, b):
            nonlocal block
            block = ops.cx(at(a), at(b))

        def read_check(q, axis, name):
            nonlocal block
            if axis == "X":
                block = ops.h(at(q))
            block, bit = ops.mz(at(q), record=f"{prefix}_{name}")
            bits.append(bit)

        if distance == 6 and bases == "XZ":
            # Fig. 8a/b. Each C4 unit measures XXXX and ZZZZ and refreshes
            # two data carriers. Exchange the labels at compile time.
            for j in range(5):
                a, b, d, e = [4 * j + (k + 2 * odd) % 4 for k in range(4)]
                x, z = n + 2 * j, n + 2 * j + 1
                block = ops.reset(at(x))
                block = ops.reset(at(z))
                block = ops.h(at(x))
                for control, target in ((a, z), (x, b), (b, z), (x, a), (d, z),
                                        (x, e), (z, e), (d, x)):
                    cx(control, target)
                layout[d], layout[x] = layout[x], layout[d]
                layout[e], layout[z] = layout[z], layout[e]
                read_check(x, "X", f"X{j}")
                read_check(z, "Z", f"Z{j}")

        for axis in bases:

            def couple(control, target):
                if axis == "X":
                    cx(control, target)
                else:
                    cx(target, control)

            # The fifth outer generator is the product of the preceding four.
            for j, support in enumerate(checks[axis][:-1]):
                if distance == 6 and bases == "XZ" and j < 5:
                    continue  # These are the two C4 checks measured above.
                label = f"{axis}{j}"
                if len(support) == 4:
                    block = ops.reset(at(n))
                    if axis == "X":
                        block = ops.h(at(n))
                    for q in support:
                        couple(n, q)
                    read_check(n, axis, label)
                elif len(support) == 8:
                    # Fig. 8c. Four Shor ancillas give one check and three
                    # flags. The Z circuit is the Hadamard dual of the X circuit.
                    bank = n + 4 * (j - 5) + 16 * (axis == "Z")

                    for k in range(4):
                        block = ops.reset(at(bank + k))
                        if (k == 0) == (axis == "X"):
                            block = ops.h(at(bank + k))
                    for a, b in ((0, 1), (0, 2), (1, 3)):
                        couple(bank + a, bank + b)
                    for k, q in enumerate(support):
                        couple(bank + k % 4, q)
                    for a, b in ((0, 3), (1, 2), (0, 1)):
                        couple(bank + a, bank + b)
                    read_check(bank, axis, label)
                    for k in (1, 2, 3):
                        read_check(bank + k, "Z" if axis == "X" else "X",
                                   f"{label}_flag{k}")
                else:
                    raise ValueError(
                        "expected a weight-four or weight-eight Helix check")
        for decoder in decoders:
            ops.submit_syndrome(bits, decoder=decoder)
        return block

    frame = tuple(range(code.block.size))
    suffix = f"d{distance}_X"

    @cql.gadget(name="prepare_" + suffix,
                contract=lambda g: contract(g, 1, preparing=True),
                implements=std.prepare_plus)
    def prepare(block: cql.patch[code]) -> cql.patch[code]:
        for i in range(n):
            block = ops.reset(block.data[i])
            block = ops.h(block.data[i])
        # Project the all-plus data state onto the Z stabilizers.
        return syndrome_round(block, list(frame), "Z", "prep")

    @cql.gadget(name="extract_" + suffix,
                contract=lambda g: contract(g, period),
                implements=std.memory_cycle(period))
    def store(block: cql.patch[code]) -> cql.patch[code]:
        layout = list(frame)
        for r in range(period):
            block = syndrome_round(block, layout, "XZ", f"round{r}", odd=r % 2)
        if tuple(layout) != frame:
            raise ValueError("storage cycle did not restore the code boundary")
        return block

    def readout(tail):

        @cql.gadget(name=f"read_{suffix}_{tail}",
                    contract=lambda g: contract(g, tail, reading=True),
                    implements=std.block_readout("X", code.k, idle_rounds=tail))
        def read(block: cql.patch[code]) -> tuple[bool, bool]:
            layout = list(frame)
            for r in range(tail):
                block = syndrome_round(block,
                                       layout,
                                       "XZ",
                                       f"round{r}",
                                       odd=r % 2)
            data = []
            for i in range(n):
                block = ops.h(carrier(block, layout[i]))
                block, bit = ops.mz(carrier(block, layout[i]),
                                    record=f"data{i}")
                data.append(bit)
            measured = []
            for support, decoder in zip(lx, decoders, strict=True):
                # Both sessions see exactly the same records. Each returns one
                # correction bit for its own logical observable on this patch.
                ops.submit_syndrome(data[:-1], decoder=decoder)
                # decode_bit returns the final raw bit XOR the decoder correction.
                # XOR with the remaining parity to obtain the corrected logical.
                last = ops.decode_bit(data[-1],
                                      decoder=decoder,
                                      parity_indices=(0,))
                remaining = sorted(set(support) ^ {n - 1})
                measured.append(
                    ops.xor(last, ops.parity(*(data[i] for i in remaining))))
            ops.discard(block)
            return tuple(measured)

        return read

    def contract(gadget, count, *, preparing=False, reading=False):
        graph = cql.gadgets.GadgetContractBuilder(gadget.interface)
        zero = cql.gadgets.ProfileParity()
        projection = cql.compiler.project_clifford(cql.compile(gadget))
        records = {
            m.record.split(".")[0]: gadget.record(m.record)
            for m in projection.interface.measurements
        }
        signs = {}
        incoming = None if preparing else gadget.inputs.only().syndrome
        for b, rows in checks.items():
            for i, row in enumerate(rows):
                index = i + (len(hx) if b == "Z" else 0)
                signs[b, row] = zero if preparing else incoming[index]

        for r in range(count):
            prefix = "prep" if preparing else f"round{r}"
            inner = {}
            axes = "Z" if preparing else "XZ"
            for axis in axes:
                for j, row in enumerate(checks[axis][:-1]):
                    label = f"{prefix}_{axis}{j}"
                    record = cql.gadgets.ProfileParity.from_value(
                        records[label])
                    key = axis, row
                    if len(row) == 8:
                        for k in (1, 2, 3):
                            graph.detector(records[f"{label}_flag{k}"])
                    if distance == 6 and not preparing and j < 5:
                        # Compare the incoming C4 sign with its measured sign.
                        # The newly refreshed data have a known positive check.
                        graph.detector(record ^ signs[key])
                        inner[axis, j] = record
                        signs[key] = zero
                        continue
                    if not preparing:
                        predicted = signs[key]
                        # Transport the upper-check sign across the Fig. 8
                        # inner refresh. The second half-round exchanges the
                        # two data pairs. Z byproducts occur in the first.
                        if distance == 6 and (axis == "X" or r % 2 == 0):
                            position = 3 if axis == "Z" else (0 if r % 2 else 2)
                            for group in range(5):
                                if 4 * group + position in row:
                                    predicted = predicted ^ inner[axis, group]
                        graph.detector(record ^ predicted)
                    signs[key] = record
            # The last upper generator is the product of the four measured ones.
            for b in checks:
                signs[b, checks[b][-1]] = reduce(
                    xor, (signs[b, row] for row in checks[b][-5:-1]), zero)

        if reading:
            for row in hx[:-1]:
                measured = (records[f"data{i}"] for i in row)
                graph.detector(reduce(xor, measured, signs["X", row]))
        else:
            graph.bind(
                gadget.outputs.only().syndrome,
                tuple(signs[b, row] for b in ("X", "Z") for row in checks[b]))
        return graph.freeze()

    return code, (prepare, store, *(readout(tail) for tail in range(period)))


def decoder_configuration(dem, detectors):
    # Turn the composed model into the H and O matrices consumed by CUDA-QX.
    checks = [[] for _ in range(sum(dem.detectors))]
    logical_flips = [[], []]
    for matrix in dem.blocks:
        rows = {
            edem.PortKind.DETECTOR: checks,
            edem.PortKind.OBSERVABLE: logical_flips
        }[matrix.output.kind]
        for row, fault in matrix.matrix.entries:
            rows[row].append(fault)
    faults, = dem.faults
    distribution, = faults.groups
    configs = []
    for i, observable in enumerate(logical_flips):
        cfg = qec.decoder_config()
        cfg.id, cfg.type = i, "nv-qldpc-decoder"
        cfg.block_size, cfg.syndrome_size = faults.size, len(detectors)
        cfg.H_sparse = qec.d_sparse(checks)
        cfg.O_sparse = qec.d_sparse([observable])
        cfg.D_sparse = qec.d_sparse(detectors)
        cfg.error_rate_vec = list(distribution.probabilities)
        cfg.decoder_custom_args = {
            "use_sparsity": True,
            "max_iterations": 50,
            "bp_method": 3,
            "composition": 1,
            # If relay BP fails to converge, run combination-sweep OSD
            # inside the decoder callback before returning the logical bit.
            "use_osd": True,
            "osd_method": 3,
            "osd_order": 60,
            "gamma0": 0.0,
            "clip_value": 200.0,
            "repeatable": True,
            "srelay_config": {
                "pre_iter": 5,
                "num_sets": 10,
                "stopping_criterion": "All",
                "stop_nconv": 1
            },
            "gamma_dist": [0.1, 0.2],
        }
        configs.append(cfg)
    config = qec.multi_decoder_config()
    config.decoders = configs

    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=int, choices=(3, 6), default=6)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--p",
                        type=float,
                        default=.001,
                        help="depolarization on each CX operand")
    parser.add_argument("--seed", type=int, default=260903194)
    parser.add_argument("--artifact-dir", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run_memory(args.distance, args.rounds, args.shots, args.p,
                       args.seed, args.artifact_dir)))
