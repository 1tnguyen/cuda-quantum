# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Independent checks on the encoded operators, lowering, branching and DEM."""
from collections import Counter
import random
import cudaq
import pytest
import stim
from logical_quantinuum.c4_helix.compilation_cost.run import uniform_tableau, gates_from_kernel, volume
from logical_quantinuum.c4_helix import chain_map
from logical_quantinuum.c4_helix.clifford_rb.adaptive import check_trigger_coverage, triggers
from logical_quantinuum.c4_helix.clifford_rb.compiler import NATIVE, lookup
from logical_quantinuum.c4_helix.clifford_rb.run import benchmark
from logical_quantinuum.c4_helix.clifford_rb.runtime import run_adaptive, split_record
from logical_quantinuum.c4_helix.codes import helix, surface5
from logical_quantinuum.c4_helix.experiment import lower
from logical_quantinuum.c4_helix.fabric import source_ops
from logical_quantinuum.c4_helix.frontier import _active_width
from logical_quantinuum.c4_helix.gadgets import native, Schedule
from logical_quantinuum.c4_helix.interblock.run import repeated_map, repeated_transversal
from logical_quantinuum.c4_helix.memory.decoder import _fault_basis, _solve_syndrome
from logical_quantinuum.c4_helix.noise import (_schedule, check_marginals,
                                               cudaq_dem, independent,
                                               instrumented_kernel,
                                               physical_circuit, sample_records,
                                               write_circuit)
from logical_quantinuum.c4_helix.memory.run import memory
from logical_quantinuum.c4_helix.statistics import noisy_circuit, sample


def test_logical_action_and_disjoint_layers_of_chain_map():
    chain_map.check_map(surface5(), helix(6))
    assert [len(layer) for layer in chain_map.LAYERS] == [16, 14]


def test_lookup_table_matches_appendix_a():
    assert Counter(word.count("ss") for word, _ in lookup().values()) == {
        0: 36,
        1: 324,
        2: 324,
        3: 36
    }


@pytest.mark.parametrize("name", NATIVE)
def test_signed_encoded_choi_generators(name):
    # Entangle each logical slot with a reference qubit. The four stabilizers
    # of the resulting Choi state determine the signed action of each gate.
    code = helix(6)

    def pauli(basis, support):
        result = stim.PauliString(22)
        for q in support:
            result[q] = basis
        return result

    logical = [pauli("X", r) for r in code.lx
              ] + [pauli("Z", r) for r in code.lz]
    checks = [pauli("X", r) for r in code.hx] + [pauli("Z", r) for r in code.hz]
    initial = checks.copy()
    for i, op in enumerate(logical):
        p = op.copy()
        p[20 + i % 2] = "X" if i < 2 else "Z"
        initial.append(p)
    schedule = Schedule()
    native(schedule, name, 0, 22)
    sim = stim.TableauSimulator(seed=45)
    sim.set_state_from_stabilizers(initial, allow_redundant=True)
    for gate, *qs in schedule.gates:
        sim.do(stim.CircuitInstruction(gate, qs))
    expected = stim.Tableau.from_circuit(stim.Circuit(NATIVE[name]))
    for basis in ("X", "Z"):
        for i in range(2):
            op = (expected.x_output if basis == "X" else expected.z_output)(i)
            p = stim.PauliString(22)
            p.sign = op.sign
            p[20 + i] = basis
            for k in range(2):
                if op[k] in (1, 2):
                    p *= logical[k]
                if op[k] == 2:
                    p.sign *= 1j
                if op[k] in (2, 3):
                    p *= logical[k + 2]
            assert sim.peek_observable_expectation(p) == 1
    assert all(sim.peek_observable_expectation(c) == 1 for c in checks)


@pytest.mark.parametrize("kernel,pairs", [(repeated_map, {(0, 1)}),
                                          (repeated_transversal, {(0, 2),
                                                                  (1, 3)})])
def test_six_interblock_layers_survive_quake_optimization(kernel, pairs):
    counts = Counter(q for op, q in source_ops(kernel, ()) if op == "cx")
    assert counts == {pair: 6 for pair in pairs}


@pytest.mark.parametrize("distance", [3, 6])
def test_memory_single_faults_and_persisted_dem(distance, tmp_path):
    compiled = lower(memory, (20,), [helix(distance)])
    noisy, _, _ = noisy_circuit(compiled, .001)
    dem = noisy.detector_error_model()
    assert all(
        any(t.is_relative_detector_id()
            for t in error.targets_copy())
        for error in dem
        if error.type == "error")
    signatures = {}
    for error in dem:
        if error.type != "error":
            continue
        targets = error.targets_copy()
        syndrome = tuple(t.val for t in targets if t.is_relative_detector_id())
        logical = tuple(t.val for t in targets if t.is_logical_observable_id())
        assert signatures.setdefault(syndrome, logical) == logical
    result = sample(compiled, 0., 8, 47, dem_dir=tmp_path)
    assert result["failures"] == 0
    qir = (tmp_path / "circuit.ll").read_text()
    assert qir.count(
        "call void @__quantum__qis__mz__body(") == noisy.num_measurements
    assert stim.Circuit.from_file(
        tmp_path / "circuit.stim").detector_error_model(
        ) == stim.DetectorErrorModel.from_file(tmp_path / "circuit.dem")


def project_terminal(dem):
    """Prove redundancy on every DEM column before removing the last detector."""
    n = dem.num_detectors
    if n < 2 or not dem.num_errors:
        raise ValueError("expected a noisy memory DEM with a terminal detector")
    rows = [bytearray((dem.num_errors + 7) // 8) for _ in range(n)]
    reduced = stim.DetectorErrorModel()
    column = 0
    for fault in dem.flattened():
        if fault.type != "error":
            continue
        kept = []
        for target in fault.targets_copy():
            if target.is_relative_detector_id():
                rows[target.val][column // 8] ^= 1 << (column % 8)
                if target.val == n - 1:
                    continue
            kept.append(target)
        if not kept:
            raise ValueError(
                "terminal detector is not removable: found an isolated fault")
        reduced.append("error", fault.args_copy(), kept)
        column += 1

    # The same XORs applied to the identity matrix give a witness in terms
    # of detector IDs for the linear dependence of the final check.
    pivots = {}
    for i, packed in enumerate(rows):
        row, support = int.from_bytes(packed, "little"), 1 << i
        while row:
            pivot = row.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = row, support
                break
            other, witness = pivots[pivot]
            row ^= other
            support ^= witness
    if row or reduced.num_detectors != n - 1 or reduced.num_observables != dem.num_observables:
        raise ValueError(
            "terminal detector is not removable in this memory DEM")
    return reduced, [i for i in range(n - 1) if support & (1 << i)]


def test_memory_detector_projection_preserves_priors_and_logical_labels():
    dem = stim.DetectorErrorModel(
        "error(.1) D0 D2 L1\nerror(.2) D1 D2 L0\nerror(.3) D0 D1")
    projected, witness = project_terminal(dem)
    assert witness == [0, 1]
    assert projected == stim.DetectorErrorModel(
        "error(.1) D0 L1\nerror(.2) D1 L0\nerror(.3) D0 D1")
    dem.append("error", .01, [stim.target_relative_detector_id(2)])
    with pytest.raises(ValueError, match="not removable"):
        project_terminal(dem)


@pytest.mark.parametrize("distance", [3, 6])
def test_memory_detector_basis_and_cudaq_noise(distance, tmp_path):
    model = lower(memory, (2,), [helix(distance)])
    full, _, _ = noisy_circuit(model, .001)
    reduced, _ = project_terminal(full.detector_error_model())
    circuit, det, obs = physical_circuit(model, .001, 0., helios=False)

    # Projection changes Stim's lexicographic column order. Compare the
    # probability at every complete detector/logical signature.
    def columns(dem):
        return {
            tuple(f.targets_copy()): f.args_copy()[0]
            for f in dem
            if f.type == "error"
        }

    assert columns(circuit.detector_error_model()) == pytest.approx(
        columns(reduced), abs=1e-12, rel=0.)
    assert det == list(independent(det))
    assert len(obs) == 2
    hardware, _, _ = physical_circuit(model, .001, .017, helios=True)
    cudaq.set_target("stim")
    dem = cudaq_dem(instrumented_kernel(hardware), hardware)
    assert dem.num_errors > 0
    path = tmp_path / "memory.stim"
    write_circuit(hardware, path)
    assert stim.Circuit.from_file(path).detector_error_model().approx_equals(
        dem, atol=1e-12)


def test_apply_noise_is_executed_on_waiting_carrier():
    # Every phase error on |+> must flip both the detector and logical X.
    circuit = stim.Circuit("R 0\nH 0\nZ_ERROR(.25) 0\nH 0\nM 0\n"
                           "DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    cudaq.set_target("stim")
    det, obs = sample_records(instrumented_kernel(circuit), circuit, 4096, 120)
    assert (det == obs).all() and .20 < obs.mean() < .30
    checks = check_marginals(circuit.detector_error_model(), det, obs)
    assert checks["comparisons"] == 2 and checks["outside"] == 0


def test_memory_zone_limits_preserve_wire_order():
    # Independent pairs expose the four-entangler limit. Eight one-qubit
    # operations can use one shared slot.
    circuit = stim.Circuit("R " + " ".join(map(str, range(16))) + "\nCX " +
                           " ".join(map(str, range(16))))
    gates = _schedule(circuit, True)
    assert max(Counter(t for _, _, t in gates).values()) == 8
    assert max(Counter(t for name, _, t in gates if name == "CX").values()) == 4
    for q in range(16):
        first, second = [t for _, targets, t in gates if q in targets]
        assert first < second


def test_frontier_width_counts_parities_across_column_boundaries():
    # The final column closes D1 and is the only occurrence of D2.
    assert _active_width([(0b001, 0, .01), (0b011, 0, .01),
                          (0b110, 1, .01)]) == 1
    assert _active_width([]) == 0


def test_memory_exhausted_search_has_a_valid_correction():
    columns = [0b011, 0b110, 0b101]
    basis = _fault_basis(columns, [.01, .02, .03])
    assert _solve_syndrome(basis, 0b101) == [2]
    assert _solve_syndrome(basis, 0b011) == [1, 2]
    with pytest.raises(ValueError, match="column space"):
        _solve_syndrome(basis, 0b001)


def test_conditional_cudaq_executes_both_branches():
    # A logical S on one slot and its inverse require QEC between them.
    instructions = [2, 6, 2, 2, 2, 6]
    short, full = [
        lower(benchmark, (instructions,), [helix(6)],
              cliffords=True,
              decisions=d) for d in (False, True)
    ]
    expected = triggers(short)
    for branch in (short, full):
        _, det, _ = physical_circuit(branch, .001, None, helios=True)
        check_trigger_coverage(branch, expected, det)
        with pytest.raises(ValueError, match="trigger is missing"):
            check_trigger_coverage(branch, expected, [])
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x",
                                cudaq.Depolarization2(.002),
                                num_controls=1)
    cudaq.set_random_seed(98)
    records = run_adaptive(short, full, expected, 32, noise)
    visited = set()
    for record in records:
        path, raw = split_record(record, short, full)
        visited.update(path)
        assert len(raw) == sum(
            (b if tag == "upper" and choice else a).num_measurements
            for (tag, a), (_, b), choice in _branch_parts(short, full, path))
    assert visited == {False, True}


def _branch_parts(short, full, path):
    choices = iter(path)
    for a, b in zip(short.parts, full.parts, strict=True):
        yield a, b, next(choices) if a[0] == "upper" else False


def test_resource_estimate_from_imported_clifford():
    t = uniform_tableau(10, random.Random(42))
    assert gates_from_kernel(t)  # verifies full Clifford conjugation on import
    assert volume(4, [("cx", (0, 2))]) == {
        "helix": 80,
        "surface": 100,
        "color": 76
    }


def test_bare_clifford_lookup_minimizes_entanglers():
    assert Counter(
        sum(op.startswith("CX")
            for op in word)
        for word, _ in lookup(True).values()) == {
            0: 36,
            1: 324,
            2: 324,
            3: 36
        }


def test_scheduled_feedback_preserves_prep_signs_and_noise():
    from logical_quantinuum.c4_helix.clifford_rb.trajectory import run_windows
    # A random preparation sign, copied onto carrier 1. The measured sign
    # changes precisely when the explicit 25% X channel fires.
    prefix = stim.Circuit("R 0 1\nH 0\nCX 0 1\nM 0\nX_ERROR(.25) 1\nM 1")
    short = stim.Circuit("R 1\nM 1")
    full = stim.Circuit("R 1\nX 1\nM 1")
    cudaq.set_target("stim")
    shots = list(
        run_windows([[prefix, short], [prefix, full]], [[(1, False)]], 512, 431,
                    2))
    assert .16 < sum(path[0] for path, _ in shots) / len(shots) < .34
    for (decision,), raw in shots:
        assert decision == (raw[0] != raw[1]) == raw[2]


def test_feedback_barrier_charges_cross_window_exposure():
    from logical_quantinuum.c4_helix.noise import noisy_window
    prefix = stim.Circuit("R 0 1\nH 0\nM 1")
    # Carrier 0's H and the mid-circuit readout share slot 1. The surviving
    # carrier receives that flash once before the next window begins.
    model = dict(p=.001,
                 idle_ratio=.017,
                 helios=True,
                 crosstalk_ratio=.05,
                 width=2)
    noisy = noisy_window(prefix, mid=1, barrier=True, **model)
    noisy += noisy_window(stim.Circuit("H 0\nM 0"),
                          mid=0,
                          continuation=True,
                          **model)
    faults = [
        t.value for inst in noisy if inst.name == "DEPOLARIZE1" and
        inst.gate_args_copy()[0] == pytest.approx(.00005)
        for t in inst.targets_copy()
    ]
    assert faults.count(0) == 1


def test_helios_scratch_allocation_and_ghz_readout():
    from logical_quantinuum.c4_helix.codes import scratch_banks
    from logical_quantinuum.c4_helix.ghz.run import ghz
    from logical_quantinuum.c4_helix.noise import physical_circuit
    assert scratch_banks((helix(6), helix(6))) == ((40, 66), 58)
    blocks = [surface5(), helix(6)]
    assert scratch_banks(tuple(blocks)) == ((77, 45), 44)
    for basis in (False, True):
        compact, extra = [
            lower(ghz, (basis,), blocks, check_after_relabel=flag)
            for flag in (False, True)
        ]
        metrics = {}
        noisy, _, obs = physical_circuit(compact,
                                         .001,
                                         None,
                                         helios=True,
                                         metrics=metrics)
        assert len(obs) == (1 if basis else 2)
        assert metrics['mid_readouts'] == 99
        assert metrics['spectator_exposures'] > 0 and metrics[
            'idle_carrier_slots'] > 0
        assert extra.circuit.num_measurements - compact.circuit.num_measurements == 66
        assert all(
            any(t.is_relative_detector_id()
                for t in e.targets_copy())
            for e in noisy.detector_error_model()
            if e.type == "error")


def test_distinguishing_two_fault_explanations():
    from logical_quantinuum.c4_helix.interblock.check_faults import ambiguity, collision_bound
    dem = stim.DetectorErrorModel("error(.01) D0 L0\nerror(.02) D1")
    assert ambiguity(dem) is None
    dem.append("error", .03, [
        stim.target_relative_detector_id(0),
        stim.target_relative_detector_id(1)
    ])
    witness = ambiguity(dem)
    # For these three independent priors, each double or triple fault is
    # less probable than its complementary single- or zero-fault explanation.
    assert collision_bound(dem, witness) == pytest.approx(.001088)
    assert sorted(map(len, (witness["first"], witness["second"]))) == [1, 2]
    assert sorted(witness["first"] + witness["second"]) == [0, 1, 2]
    assert witness["logical_xor"] == 1


@pytest.mark.parametrize("kernel,first",
                         [(repeated_map, surface5),
                          (repeated_transversal, lambda: helix(6))])
def test_flag_records_distinguish_all_two_faults_in_six_layer_circuit(
        kernel, first):
    from logical_quantinuum.c4_helix.interblock.check_faults import ambiguity
    model = lower(kernel, (), [first(), helix(6)],
                  interblock=True,
                  flagged_preparation=True,
                  surface_flags=True)
    circuit, _, _ = physical_circuit(model, .001, None, helios=True)
    assert circuit.num_qubits == (97 if kernel is repeated_map else 98)
    assert ambiguity(circuit.detector_error_model()) is None


def test_rb_fit_conditional_on_sequence_and_sample_size():
    from logical_quantinuum.c4_helix.clifford_rb.run import fit_clifford_error
    for failures, expected in ((0, 0.), (5, (1 - .5**.2) / 2), (10, .5)):
        row = dict(length=5, shots=20, failures=failures)
        estimate, interval = fit_clifford_error([row])
        assert estimate == pytest.approx(expected)
        assert interval[0] <= estimate <= interval[1]
    with pytest.raises(ValueError):
        fit_clifford_error([])


@pytest.mark.parametrize("distance,rounds", [(3, 20), (6, 20), (6, 12), (6, 1)])
def test_composed_logical_memory_dem(distance, rounds):
    import cudaq.logical as cql
    import cudaq_edem as edem
    from logical_quantinuum.c4_helix.memory.run import memory_device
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
    selected = encoded.definitions[encoded.root.symbol].calls()
    period = 6 if distance == 6 else 1
    cycles, tail = divmod(rounds, period)
    suffix = f"d{distance}_X"
    assert selected == (f"prepare_{suffix}", *(cycles * [f"extract_{suffix}"]),
                        f"read_{suffix}_{tail}")
    block, = encoded.qec_selection.blocks
    assert [owner.logical_index for owner in block.owners] == [0, 1]
    by_name = {g.name: g for g in gadgets}
    contracts = [by_name[name].contract for name in selected]
    noise = cql.compiler.IndependentCXDepolarizingNoise(probability=.001)
    model = cql.analysis.derive_edem_chain(contracts, noise=noise)
    independent, _ = edem.coalesce_dem_columns(
        edem.factorize_dem(edem.project_DEM(model)))
    # Independent whole-circuit oracle for the composed model, including the
    # correlations between both observables and all cross-gadget detectors.
    circuit = stim.Circuit(cql.compiler.emit_stim(contracts, noise=noise))

    def signatures(dem):
        return {
            tuple(f.targets_copy()): f.args_copy()[0]
            for f in dem
            if f.type == "error" and f.targets_copy()
        }

    assert signatures(cql.analysis.to_stim_dem(independent)) == pytest.approx(
        signatures(circuit.detector_error_model()), abs=1e-12, rel=0)
    gates = stim.Circuit()
    for inst in circuit.without_noise():
        if inst.name not in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            gates.append(inst)
    assert gates == lower(memory, (rounds,), [helix(distance)]).circuit


def test_logical_memory_gpu_readout(monkeypatch):
    from logical_quantinuum.c4_helix.memory.run import run_memory
    run = cudaq.run
    # d=3 has one dedicated extraction ancilla. MZ noise on a data carrier
    # therefore flips just its terminal bit. The seeded near-unit channel also
    # works with Stim's geometric sampler, which requires probability < 1.
    flip = [5]
    outputs = []

    def inject(physical, *, shots_count, noise_model):
        for q in flip:
            noise_model.add_channel("mz", [q], cudaq.XError(.9999))
        pairs = run(physical, shots_count=shots_count, noise_model=noise_model)
        outputs.extend(tuple(map(bool, pair)) for pair in pairs)
        return pairs

    monkeypatch.setattr(cudaq, "run", inject)
    assert run_memory(3, 2, 4, 0., 47)["failures"] == 0
    assert outputs == [(False, False)] * 4
    for j, support in enumerate(helix(3).lz):
        flip[:] = support
        outputs.clear()
        assert run_memory(3, 2, 4, 0., 47)["failures"] == 4
        assert outputs == [(j == 0, j == 1)] * 4


@cudaq.kernel
def reversed_readout() -> tuple[bool, bool]:
    q = cudaq.qvector(2)
    h(q)
    cudaq.idle(q[0])
    return mx(q[1]), mx(q[0])


def test_block_readout_preserves_return_order():
    import cudaq.logical as cql
    from logical_quantinuum.c4_helix.memory.run import memory_device
    device, _ = memory_device(6)
    target = cql.targets.Target.from_device("helix_memory", device)
    logical = cql.compiler.import_quake(cudaq.compile(reversed_readout,
                                                      target=target),
                                        fold_preparation_h=True)
    encoded = cql.compile(logical,
                          pipeline=cql.compiler.pipelines.qec(),
                          device=device)
    root = encoded.definitions[encoded.root.symbol]
    assert root.calls() == ("prepare_d6_X", "read_d6_X_1")
    block = root.op.regions[0].blocks[0]
    read, ret = [op.operation for op in block.operations][-2:]
    assert list(ret.operands) == [read.results[1], read.results[0]]
