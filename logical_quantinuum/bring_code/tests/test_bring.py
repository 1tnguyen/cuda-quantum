# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Independent codespace, stabilizer-flow, resource-sign and fault-site checks."""
from itertools import combinations, product

import cudaq
import numpy as np
import pytest
import stim

from logical_quantinuum.bring_code.adapter import adapter_circuit, verify_adapter
from logical_quantinuum.bring_code.architecture import (LOGICAL_X, LOGICAL_Z)
from logical_quantinuum.bring_code.decoding import fault_columns
from logical_quantinuum.bring_code.gadgets import (CHECKS, automorphisms,
                                                   canonical_recoveries,
                                                   full_round, logical_action,
                                                   pauli, physical_action)
from logical_quantinuum.bring_code.surgery import magic_resource, RESOURCE_LABELS
from logical_quantinuum.bring_code.weight_eight.run import STEER, UNSTEER


def test_css_and_extraction():
    assert len(automorphisms()) == 120
    x, z = ([pauli(axis, row)
             for row in rows]
            for axis, rows in (("X", LOGICAL_X), ("Z", LOGICAL_Z)))
    assert all(p.commutes(q) for p in CHECKS for q in [*x, *z, *CHECKS])
    assert all(
        x[i].commutes(z[j]) == (i != j) for i, j in product(range(8), repeat=2))
    # CSS distance can be checked separately in the two Pauli families.
    for w in (1, 2):
        for support in combinations(range(30), w):
            for axis in ("X", "Z"):
                op = pauli(axis, support)
                assert any(not op.commutes(q) for q in CHECKS)
    assert len(LOGICAL_Z[4]) == 3
    gates = full_round(tuple(range(30)))
    assert sum(g[0] == "CX" for g in gates) == 110
    circuit = stim.Circuit()
    for kind, *ions in gates:
        circuit.append(kind, ions)
    for i, check in enumerate(CHECKS):
        assert circuit.has_flow(stim.Flow(input=check, measurements=[i]))
        assert circuit.has_flow(stim.Flow(output=check, measurements=[i]))
    for i, (kind, support) in enumerate(canonical_recoveries()):
        correction = pauli(kind[0], support)
        assert all(
            correction.commutes(s) == (j != i) for j, s in enumerate(CHECKS))
        assert all(correction.commutes(l) for l in x + z)


def test_signed_native_actions_and_axis():
    # Appendix A.3, the two non-factorizing slots and signs of the fixed S points.
    assert str(logical_action("h").x_output(6)) == "+______ZZ"
    assert str(logical_action("h").z_output(7)) == "+______XX"
    fold = logical_action("s")
    assert [str(fold.x_output(i))[0] for i in range(8)] == list("-++-++--")
    assert str(fold.x_output(7)) == "-______ZX"
    assert logical_action("S") == fold.inverse()
    for symbol in "abchsS":
        source = physical_action(symbol)
        prepped = stim.TableauSimulator()
        prepped.set_state_from_stabilizers(
            [*CHECKS, *(pauli("Z", row) for row in LOGICAL_Z)])
        assert all(
            prepped.peek_observable_expectation(source(p)) == 1 for p in CHECKS)

    def action(word):
        result = stim.Tableau(8)
        for symbol in word.replace("(", "").replace(")", ""):
            result = result.then(logical_action(symbol))
        return result

    assert action(STEER).inverse() == action(UNSTEER)
    assert action(UNSTEER)(
        stim.PauliString("IIIIZIII")) == stim.PauliString("-ZZZYXXXX")


def test_adapter_flow_and_counts():
    assert verify_adapter() == 59
    gates = adapter_circuit()
    assert sum(g[0] == "CX" for g in gates) == 3 * 45 + 110
    assert sum(g[0] == "M" for g in gates) == 68


@cudaq.kernel
def prepare_magic(labels: list[int], inverse: bool):
    q = cudaq.qvector(7)
    flags = cudaq.qvector(5)
    magic_resource(q, flags, labels, inverse)


@pytest.mark.parametrize("inverse", (False, True))
def test_resource_bloch_vector(inverse):
    cudaq.set_target("qpp-cpu")
    amplitudes = np.asarray(
        cudaq.get_state(prepare_magic, list(RESOURCE_LABELS), inverse))
    index = np.arange(4096)
    # Logical X=X^7, Z=Z^7, Y=iXZ. In this labeling Y is -Y^7.
    parity = np.array([(-1)**int(i & 127).bit_count() for i in index])
    x = np.vdot(amplitudes[index ^ 127], amplitudes)
    y = np.vdot(amplitudes[index ^ 127], 1j * parity * amplitudes)
    z = np.vdot(amplitudes, parity * amplitudes)
    np.testing.assert_allclose([x, y, z],
                               [2**-.5, (-1 if inverse else 1) * 2**-.5, 0],
                               atol=1e-10)


def test_faults_are_inserted_between_overlapping_gates():
    # An X on the middle ion after the first CNOT changes both measured bits.
    # Moving both channels to the end of the CNOT group loses this correlation.
    circuit = list(stim.Circuit("R 0 1 2"))
    circuit += [
        stim.CircuitInstruction("CX", [0, 1]),
        stim.CircuitInstruction("CX", [1, 2])
    ]
    circuit += list(stim.Circuit("M 1 2"))
    checks, outputs, priors = fault_columns(circuit, [(0,)], [(1,)], .015)
    both = set(checks[0]) & set(outputs[0])
    assert len(both) == 1
    # First site: 8/15 possible Paulis flip qubit 1 and hence qubit 2.
    # Second site: 4/15 flip both. Identical signatures combine by XOR.
    p, q = .015 * 8 / 15, .015 * 4 / 15
    assert priors[both.pop()] == pytest.approx(p + q - 2 * p * q)


@pytest.mark.parametrize("setting, support",
                         (("ZX", (3, 4, 5, 6, 7)), ("XZ", (0, 1, 2, 3))))
def test_mixed_observable_is_deterministic_on_each_surrogate_arm(
        monkeypatch, setting, support):
    """A fixed-path DEM must transport the intrinsically random merge sign."""
    from logical_quantinuum.bring_code import compiler
    from logical_quantinuum.bring_code.architecture import BringArchitecture
    import cudaq_qec as qec
    terminals = []

    def check(session, gates, detectors, observables, probability, **settings):
        if len(observables) == 8:
            circuit = stim.Circuit()
            for inst in gates:
                circuit.append(inst)
            end = circuit.num_measurements
            for row in detectors:
                circuit.append("DETECTOR",
                               [stim.target_rec(i - end) for i in row])
            parity = set()
            for i in support:
                parity.symmetric_difference_update(observables[i])
            circuit.append("OBSERVABLE_INCLUDE",
                           [stim.target_rec(i - end) for i in parity], 0)
            terminals.append(circuit.detector_error_model().num_observables)
        out = qec.decoder_config()
        out.id = session
        return out

    monkeypatch.setattr(compiler, "decoder_config", check)
    BringArchitecture().adaptive((STEER, "proxy", UNSTEER),
                                 setting,
                                 scale=.2,
                                 cap=50,
                                 final_cap=25,
                                 order=50)
    assert terminals == [1, 1]


def test_toffoli_physical_round_counts_on_all_128_paths(monkeypatch):
    """Exercise the schedule compiler and match the two Appendix C.1 resource formulas."""
    from collections import Counter
    from math import comb
    import cudaq_qec as qec
    from logical_quantinuum.bring_code import compiler
    from logical_quantinuum.bring_code.architecture import BringArchitecture
    from logical_quantinuum.bring_code.toffoli.run import SCHEDULE
    counts = Counter()

    def count(session, gates, detectors, observables, probability, **settings):
        if len(observables) == 8:
            counts[sum(g.name == "M" for g in gates)] += 1
        cfg = qec.decoder_config()
        cfg.id = session
        return cfg

    monkeypatch.setattr(compiler, "decoder_config", count)
    cfg, _ = BringArchitecture().adaptive(SCHEDULE,
                                          "ZZ",
                                          scale=.5,
                                          cap=49,
                                          final_cap=49,
                                          order=10)
    # Full rounds each return 22 checks, merges each return 9 checks + 3 flags,
    # splits return 10 X results, and fixed/conditional Clifford sources add one
    # parity flag. Thirty terminal data measurements finish every path.
    expected = {
        22 * (37 + k) + 12 * (27 + 3 * k) + 10 * (9 + k) + (2 + k) + 30:
            comb(7, k) for k in range(8)
    }
    assert counts == expected
    assert len(cfg.decoders) == 127 + 128
