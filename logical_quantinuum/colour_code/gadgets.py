# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""CUDA-Q Logical gadgets for a triangular colour-code patch.

The face circuits follow Figures 1b and 8a of Lavasani et al., "Quantum error
correction well below the color code threshold" (https://arxiv.org/abs/2610.24077).
"""
from functools import reduce
from operator import xor
from typing import NamedTuple

import cudaq.logical as cql
from cudaq.logical import ops, std


def lattice(distance):
    """Return the patch geometry for code distance 3, 5 or 7.

    The first result lists six data-qubit indices per face, counterclockwise
    from east. A missing vertex on a boundary face is None. The next two
    results map each data index and each face index to its position after a
    clockwise 120-degree rotation. The last result assigns each data qubit
    to sublattice 0 or 1 for the transversal phase gate.
    """
    if distance not in (3, 5, 7):
        raise ValueError("expected triangular colour-code distance 3, 5 or 7")
    width = (3 * distance - 1) // 2
    points = [(x, y) for y in range(width) for x in range(width - y)]
    faces = [p for p in points if (p[0] + 2 * p[1]) % 3 == 2]
    data = {p: i for i, p in enumerate(p for p in points if p not in faces)}
    offsets = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))
    vertices = [
        [data.get((x + dx, y + dy)) for dx, dy in offsets] for x, y in faces
    ]

    def rotate(x, y):
        """Rotate a lattice coordinate clockwise by one third of a turn."""
        return y, width - 1 - x - y

    return vertices, [data[rotate(*p)] for p in data
                     ], [faces.index(rotate(*p)) for p in faces
                        ], [(x + 2 * y) % 3 for x, y in data]


def face_pairs(faces, wires, letter):
    """Return (face index, data index) pairs for one diagram wire.

    The six letters in wires follow the vertex order from lattice().
    Boundary faces contribute a pair only when that vertex exists.
    """
    pos = wires.index(letter)
    return tuple(
        (j, face[pos]) for j, face in enumerate(faces) if face[pos] is not None)


class RoundStep(NamedTuple):
    """One layer on the named carrier banks, with local indices for paired gates."""
    gate: str
    source: str = ""
    target: str = ""
    pairs: tuple = ()


def extraction_schedule(faces, rotation):
    """Yield the physical operations of a SWAP-superdense round (Figure 1b).

    A cx_swap applies one CX and exchanges the two carrier roles in software.
    A frame_x records the data X byproduct controlled by the following sz
    measurement. The final swaps rotate coordinates for the next round.
    """
    wires = "becdaf"
    same = tuple((j, j) for j in range(len(faces)))
    yield RoundStep("reset", "sx")
    yield RoundStep("reset", "sz")
    yield RoundStep("h", "sx")
    yield RoundStep("cx", "sx", "sz", same)
    for top, bottom in ("af", "be"):
        for bank, letter in (("sx", top), ("sz", bottom)):
            pairs = tuple((q, j) for j, q in face_pairs(faces, wires, letter))
            yield RoundStep("cx", "data", bank, pairs)
    for top, bottom in ("cd", "be", "af"):
        for bank, letter in (("sx", top), ("sz", bottom)):
            yield RoundStep("cx_swap" if top == "c" else "cx", bank, "data",
                            face_pairs(faces, wires, letter))
    yield RoundStep("cx", "sx", "sz", same)
    for letter in "def":
        yield RoundStep("frame_x", "sz", "data",
                        face_pairs(faces, wires, letter))
    yield RoundStep("h", "sx")
    yield RoundStep("mz", "sx")
    yield RoundStep("mz", "sz")
    yield RoundStep("submit")
    triples = [(a, b, rotation[b])
               for a, b in enumerate(rotation)
               if a < min(b, rotation[b])]
    for end in (1, 2):
        swaps = tuple((cycle[0], cycle[end]) for cycle in triples)
        yield RoundStep("swap", "data", "data", swaps)


def clifford_projection(schedule):
    """Expand software operations for the gadget DEM and label their physical action.

    A CX followed by a role exchange has the coherent action of two opposite
    CXs. Only the forward physical CX receives a fault. A software SWAP is
    represented by three coherent CXs, all removed by physical lowering.
    Deferred measurement represents the measurement-controlled X frame.
    """
    for step in schedule:
        gate, source, target, pairs = step
        if gate in ("cx_swap", "swap"):
            reverse = tuple((b, a) for a, b in pairs)
            if gate == "swap":
                yield RoundStep("virtual", source, target, pairs), None
            yield RoundStep("virtual", target, source, reverse), None
            forward = "cx" if gate == "cx_swap" else "virtual"
            yield RoundStep(forward, source, target, pairs), "exchange"
        elif gate == "frame_x":
            yield step._replace(gate="virtual"), "feedback"
        else:
            yield step, None


def colour_code(distance, decoder):
    """Define the shared CSS encoding and its full Clifford gadget library.

    A single abstract decoder stream carries named preparation, extraction,
    and destructive readout records. The compiled kernel determines when its
    measurement consumers need prefix or final results.
    """
    faces, rotation, face_rotation, sublattice = lattice(distance)
    checks = tuple(
        tuple(sorted(q for q in face if q is not None)) for face in faces)
    n, f = len(rotation), len(faces)
    logical = (tuple(range(n)),)
    code = cql.codes.CSSCode(name=f"colour_d{distance}",
                             n=n,
                             k=1,
                             d=distance,
                             hx=checks,
                             hz=checks,
                             lx=logical,
                             lz=logical,
                             block=cql.codes.CSSBlock(data=n, sx=f, sz=f))
    patch = cql.patch[code]
    zero = cql.gadgets.ProfileParity()

    def contract(g):
        """Define detector parities and outgoing check signs for gadget g.

        A patch carries one sign bit per X check followed by one per Z check,
        both in face order. Preparation seeds those signs and exposes flags.
        Extraction compares its records with the incoming signs, then rotates
        the face indices for the next round. Clifford gates propagate the
        signs by conjugation. Destructive readout closes each Z check with
        the parity of its measured data qubits.
        """
        graph = cql.gadgets.GadgetContractBuilder(g.interface)
        kind = g.implements
        if kind in (std.idle, std.prepare_zero, std.measure_z, std.measure_x):
            projection = cql.compiler.project_clifford(cql.compile(g))
            records = [
                g.record(m.record) for m in projection.interface.measurements
            ]
        if kind == std.prepare_zero:
            syndrome, flags = records[:f], records[f:]
            for bit in flags:
                graph.detector(bit)
            graph.bind(g.outputs.only().syndrome, tuple(syndrome) + (zero,) * f)
        elif kind == std.idle:
            incoming = g.inputs.only().syndrome
            for i, record in enumerate(records):
                graph.detector(incoming[i] ^ record)
            inverse = sorted(range(f), key=face_rotation.__getitem__)
            graph.bind(
                g.outputs.only().syndrome,
                tuple(records[base + i] for base in (0, f) for i in inverse))
        elif kind in (std.measure_z, std.measure_x):
            first_check = f if kind == std.measure_z else 0
            for j, face in enumerate(checks):
                graph.detector(
                    reduce(xor, (records[i] for i in face),
                           g.inputs.only().syndrome[first_check + j]))
        elif kind == std.cx:
            control, target = (p.syndrome for p in g.inputs)
            a, b = g.outputs
            graph.bind(
                a.syndrome,
                tuple(control[i] ^ target[i] if i < f else control[i]
                      for i in range(2 * f)))
            graph.bind(
                b.syndrome,
                tuple(target[i] if i < f else target[i] ^ control[i]
                      for i in range(2 * f)))
        else:
            s = g.inputs.only().syndrome
            if kind == std.h:
                signs = tuple(s[(i + f) % (2 * f)] for i in range(2 * f))
            elif kind in (std.s, std.sdg):
                signs = tuple(s[i] ^ s[f + i] for i in range(f)) + tuple(
                    s[f + i] for i in range(f))
            elif kind in (std.x, std.z):
                signs = tuple(s[i] for i in range(2 * f))
            else:
                raise ValueError(f"missing syndrome contract for {kind.name}")
            graph.bind(g.outputs.only().syndrome, signs)
        return graph.freeze()

    def gadget(action):
        """Return a decorator binding this code's circuit and contract to action."""
        return cql.gadget(name=f"{code.name}_{action.name}",
                          implements=action,
                          contract=contract)

    # Each face has one sx and one sz ancilla, both indexed by that face.
    same_face_ancillas = tuple((j, j) for j in range(f))

    def controlled(block, source, target, pairs, *, virtual=False):
        """Apply CX to indexed pairs in the named source and target banks.

        For a virtual move or deferred frame update, emit H-CZ-H on the
        specified pairs (H on each target). Physical lowering implements these
        operations in software. The decoder uses the same extraction schedule
        to exclude these representatives from physical gate noise.
        """
        if not pairs:
            return block
        if not virtual:
            return ops.cx(getattr(block, source),
                          getattr(block, target),
                          pairs=pairs)
        targets = tuple(t for _, t in pairs)
        block = ops.h(getattr(block, target)[targets])
        block = ops.cz(getattr(block, source),
                       getattr(block, target),
                       pairs=pairs)
        return ops.h(getattr(block, target)[targets])

    def cz_via_cx(block, source, target, pairs):
        """Realize each preparation CZ as H-CX-H with H on the target.

        The explicit CX supplies the entangling fault site for the gadget's
        detector error model.
        """
        if not pairs:
            return block
        targets = tuple(t for _, t in pairs)
        block = ops.h(getattr(block, target)[targets])
        block = controlled(block, source, target, pairs)
        return ops.h(getattr(block, target)[targets])

    @gadget(std.prepare_zero)
    def prepare(block: patch) -> patch:
        """Prepare one logical zero using the Bell-flag circuit in Figure 8a.

        Hadamards on the data turn the figure's Z-check circuit into an
        X-check measurement. On each face the two ancillas return prep_x
        and flag. The possibly random prep_x bit sets the initial X-check
        sign in the Pauli frame. The flag bit is a detector. The initial
        Z-check signs are known from the data reset.
        """
        wires = "fbdcea"
        block = ops.reset(block.data)
        block = ops.h(block.data)
        block = ops.reset(block.sx)
        block = ops.reset(block.sz)
        block = ops.h(block.sx)
        block = ops.h(block.sz)
        block = cz_via_cx(block, "sx", "sz", same_face_ancillas)
        block = ops.h(block.sx)
        for top, bottom in ("af", "be", "cd"):
            for bank, letter in (("sx", top), ("sz", bottom)):
                block = cz_via_cx(block, bank, "data",
                                  face_pairs(faces, wires, letter))
        block = ops.h(block.sz)
        block = cz_via_cx(block, "sx", "sz", same_face_ancillas)
        block = ops.h(block.data)
        block = ops.h(block.sx)
        block = ops.h(block.sz)
        block, syndrome = ops.mz(block.sx, record="prep_x")
        block, flags = ops.mz(block.sz, record="flag")
        ops.submit_syndrome(syndrome, decoder=decoder)
        ops.submit_syndrome(flags, decoder=decoder)
        return block

    @gadget(std.idle)
    def extract(block: patch) -> patch:
        """Measure both banks of face checks in the order of Figure 1b.

        The Clifford projection represents each software operation coherently
        for gadget DEM composition. The physical lowering consumes the same
        schedule to realize role exchanges and feedback in software.
        """
        records = {}
        for step, _ in clifford_projection(extraction_schedule(faces,
                                                               rotation)):
            gate, source, target, pairs = step
            if gate == "submit":
                ops.submit_syndrome(records["sx"], decoder=decoder)
                ops.submit_syndrome(records["sz"], decoder=decoder)
            elif gate == "mz":
                block, records[source] = ops.mz(getattr(block, source),
                                                record="check_" + source[1])
            elif gate in ("reset", "h"):
                block = getattr(ops, gate)(getattr(block, source))
            elif gate in ("cx", "virtual"):
                block = controlled(block,
                                   source,
                                   target,
                                   pairs,
                                   virtual=gate == "virtual")
            else:
                raise ValueError(f"unknown extraction gate {gate}")
        return block

    @gadget(std.h)
    def hadamard(block: patch) -> patch:
        """Apply H to every data qubit, exchanging the logical X and Z axes."""
        return ops.h(block.data)

    def apply_phase(block, inverse):
        """Apply opposite phase gates on the two data sublattices.

        Their relative sizes determine which sublattice gets S so that the
        logical S conjugates logical X to +Y. For the inverse, exchange S
        and its adjoint on every data qubit.
        """
        sign = sublattice.count(0) - sublattice.count(1)
        for i, colour in enumerate(sublattice):
            gate = ops.s if ((sign %
                              4 == 1) == (colour == 0)) != inverse else ops.sdg
            block = gate(block.data[i])
        return block

    @gadget(std.s)
    def phase(block: patch) -> patch:
        """Apply logical S with the sublattice-dependent phase pattern."""
        return apply_phase(block, False)

    @gadget(std.sdg)
    def inverse_phase(block: patch) -> patch:
        """Apply logical S adjoint by reversing the transversal phase pattern."""
        return apply_phase(block, True)

    @gadget(std.x)
    def pauli_x(block: patch) -> patch:
        """Apply the chosen logical X representative, X on every data qubit."""
        return ops.x(block.data)

    @gadget(std.z)
    def pauli_z(block: patch) -> patch:
        """Apply the chosen logical Z representative, Z on every data qubit."""
        return ops.z(block.data)

    @gadget(std.cx)
    def cnot(control: patch, target: patch) -> tuple[patch, patch]:
        """Apply logical CX between patches by pairing equal data indices."""
        return ops.cx(control.data, target.data)

    def measurement(action):
        """Close the face checks in the measured basis and decode logical parity."""

        @gadget(action)
        def read(block: patch) -> bool:
            """Measure the data once and decode the requested logical parity."""
            if action == std.measure_x:
                block = ops.h(block.data)
            block, data = ops.mz(block.data, record="data")
            result = ops.decode_bit(data,
                                    decoder=decoder,
                                    parity_indices=logical[0])
            ops.discard(block)
            return result

        return read

    return code, (prepare, extract, hadamard, phase, inverse_phase, pauli_x,
                  pauli_z, cnot,
                  measurement(std.measure_z), measurement(std.measure_x))
