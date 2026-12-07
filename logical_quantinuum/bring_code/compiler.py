# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compile signed origami words and adaptive port teleportations on one block."""
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
import re

import cudaq.logical as cql
from cudaq.logical import ops, std
import cudaq_qec as qec
import stim

from .architecture import LOGICAL_X, LOGICAL_Z, X_CHECKS, Z_CHECKS, bring_code
from .decoding import decoder_config
from .encoded_kernel import GATES
from .gadgets import canonical_recoveries, full_round, logical_action, native_gate
from .surgery import RESOURCE_LABELS, clifford_resource, merge_round, merge_detectors, split_detectors


@lru_cache(maxsize=128)
def projected(gates):
    """Lower an open Clifford gadget and return its ordered physical instructions."""
    code = bring_code()
    sym = "bring_clifford_" + sha256(repr(gates).encode()).hexdigest()[:16]

    @cql.gadget(name=sym, implements=std.LogicalActionRef(sym, 1))
    def physical(block: cql.patch[code]) -> cql.patch[code]:

        def ion(i):
            if i < 30:
                return block.data[i]
            return block.sx[i - 30] if i < 41 else block.sz[i - 41]

        for name, *q in gates:
            if name == "M":
                block, _ = ops.mz(ion(q[0]))
            elif name in ("CX", "CZ"):
                block = (ops.cx if name == "CX" else ops.cz)(ion(q[0]),
                                                             ion(q[1]))
            else:
                action = {
                    "R": ops.reset,
                    "H": ops.h,
                    "S": ops.s,
                    "S_DAG": ops.sdg,
                    "X": ops.x,
                    "Z": ops.z
                }[name]
                block = action(ion(q[0]))
        return block

    projection = cql.compiler.project_clifford(cql.compile(physical))
    result = []
    for inst in projection.instructions:
        width = 2 if inst.kind in ("CX", "CZ") else 1
        for i in range(0, len(inst.carriers), width):
            result.append((inst.kind, *inst.carriers[i:i + width]))
    return tuple(result)


@dataclass
class PathTrace:
    """Clifford surrogate, measurement indices and pending branch-frame terms."""
    gates: list = field(default_factory=list)
    detectors: list = field(default_factory=list)
    records: int = 0
    frames: tuple = ()
    layout: tuple = tuple(range(30))

    def copy(self):
        return PathTrace(self.gates.copy(), self.detectors.copy(), self.records,
                         self.frames, self.layout)


class PathCompiler:
    """Emit physical CUDA-Q instructions and the corresponding causal decoder models."""

    def __init__(self, p, scale, cap, final_cap, order, final_order=None):
        self.p = p
        self.scale, self.cap, self.final_cap, self.order = scale, cap, final_cap, order
        self.final_order = order if final_order is None else final_order
        self.code = []
        self.configs = []
        self.capacity = 0

    def emit(self, gate, a=0, b=0):
        self.code.append((GATES.index(gate), a, b))

    def clifford(self, path, gates, *, model_only=False, shot_only=False):
        for gate, *q in projected(tuple(gates)):
            if not shot_only:
                path.gates.append(stim.CircuitInstruction(gate, q))
                path.records += gate == "M"
            if not model_only:
                self.emit(gate, *q)

    def feedback(self, path, kind, record, ion, *, shot_only=False):
        gate = "CX" if kind == "XC" else "CZ"
        if not shot_only:
            path.gates.append(
                stim.CircuitInstruction(
                    gate, [stim.target_rec(record - path.records), ion]))
        self.emit(kind, record, ion)

    def canonicalize(self, path, start):
        for i, (kind, support) in enumerate(canonical_recoveries()):
            for q in support:
                self.feedback(path, kind, start + i, path.layout[q])

    def full(self, path, basis=None):
        start = path.records
        self.clifford(path, full_round(path.layout))
        for i in range(22):
            if basis is None or (i < 11) == (basis == "X"):
                path.detectors.append((start + i,))
        self.canonicalize(path, start)

    def query(self, path, rows, *, final):
        idx = len(self.configs)
        self.capacity = max(self.capacity, path.records)
        self.configs.append(
            decoder_config(idx,
                           path.gates,
                           path.detectors,
                           rows,
                           self.p,
                           scale=self.scale,
                           cap=self.final_cap if final else self.cap,
                           order=self.final_order if final else self.order))
        self.emit("QUERY", idx, len(rows))

    def inject(self, path, exponent, proxy=None):
        """Return the three records comprising the raw merge decision."""
        if abs(exponent) == 1:
            self.emit("RESOURCE", exponent)
            self.clifford(path,
                          clifford_resource(2 * exponent, record_flag=False),
                          model_only=True)
        else:
            start = path.records
            if proxy is None or proxy == exponent:
                self.clifford(path, clifford_resource(exponent))
            else:
                self.clifford(path, clifford_resource(exponent), shot_only=True)
                self.clifford(path, clifford_resource(proxy), model_only=True)
            path.detectors.append((start,))
        self.clifford(path, [(g, q) for q in range(30, 33) for g in ("R", "H")])
        for r in range(3):
            start = path.records
            self.clifford(path, merge_round(path.layout))
            path.detectors.extend(merge_detectors(start, r))
        decision = (start + 3, start + 4, start + 5)
        split = path.records
        self.clifford(path,
                      [(gate, q) for q in range(30, 40) for gate in ("H", "M")])
        path.detectors.extend(split_detectors(split))
        # Inverting the triangle incidence matrix with w0=0 gives w1=xA0,
        # w2=xA2. Remove the two resulting data Zs. Logical XS touches S1,
        # hence its effective split parity is b_raw XOR xA0.
        self.feedback(path, "ZC", split, path.layout[21])
        self.feedback(path, "ZC", split + 2, path.layout[26])
        for record in (split, split + 4, split + 6, split + 8):
            for q in LOGICAL_Z[4]:
                self.feedback(path, "ZC", record, path.layout[q])
        self.full(path)
        return decision

    def z_byproduct(self, path, decision, *, shot_only=False):
        for bit in decision:
            for q in LOGICAL_Z[4]:
                self.feedback(path,
                              "ZC",
                              bit,
                              path.layout[q],
                              shot_only=shot_only)

    def compile_tail(self, path, schedule, basis):
        for i, token in enumerate(schedule):
            if isinstance(token, str):
                groups = re.findall(r"\(hs\)|[abchsS]", token)
                if "".join(groups) != token:
                    raise ValueError(f"invalid origami word: {token}")
                for group in groups:
                    pulses = []
                    for symbol in group.strip("()"):
                        path.frames = tuple(
                            (rec, taken, logical_action(symbol)(pauli))
                            for rec, taken, pauli in path.frames)
                        ops_, path.layout = native_gate(symbol, path.layout)
                        pulses.extend(ops_)
                    if pulses:
                        self.clifford(path, pulses)
                    if group not in ("a", "b", "c"):
                        self.full(path)
                continue
            exponent, adaptive = token
            decision = self.inject(path, exponent)
            # Every primary port phase has S or S† as its Clifford model.
            phase = stim.Circuit("S 4" if exponent > 0 else "S_DAG 4")
            path.frames = tuple((rec, taken, pauli.after(phase))
                                for rec, taken, pauli in path.frames)
            if not adaptive:
                self.z_byproduct(path, decision)
                continue
            self.query(path, [decision], final=False)
            for m in decision:
                self.emit("PARITY", m)
            jump = len(self.code)
            self.emit("BRANCH")
            taken = path.copy()
            # On a fixed Clifford-proxy path the ideal port action is
            # Z^(a XOR chosen_arm) S. Retain this affine Pauli frame in
            # the terminal observable, including when a is intrinsically random.
            port_z = stim.PauliString("IIIIZIII")
            taken.frames += ((decision, True, port_z),)
            path.frames += ((decision, False, port_z),)
            second = self.inject(taken,
                                 2 * exponent,
                                 proxy=4 if exponent > 0 else -4)
            if abs(exponent) == 1:
                # The real S correction has an additional conditional Z. In
                # the DEM it is a Z resource and is its own inverse.
                self.z_byproduct(taken, second, shot_only=True)
            self.compile_tail(taken, schedule[i + 1:], basis)
            self.code[jump] = (GATES.index("BRANCH"), len(self.code), 0)
            self.compile_tail(path, schedule[i + 1:], basis)
            return
        self.readout(path, basis)

    def readout(self, path, basis, incoming=None):
        if basis == "X":
            self.clifford(path, [("H", q) for q in path.layout])
        start = path.records
        self.clifford(path, [("M", q) for q in path.layout])
        checks = X_CHECKS if basis == "X" else Z_CHECKS
        for i, row in enumerate(checks):
            prefix = incoming[i] if incoming is not None else ()
            path.detectors.append(prefix + tuple(start + j for j in row))
        rows = [
            tuple(start + j
                  for j in support)
            for support in (LOGICAL_X if basis == "X" else LOGICAL_Z)
        ]
        observed = []
        for i, row in enumerate(rows):
            for bit in row:
                self.emit("PARITY", bit)
            self.emit("PACK", i)
            logical = stim.PauliString(8)
            logical[i] = basis
            support = set()
            offset = False
            for decision, arm, pauli in path.frames:
                if not pauli.commutes(logical):
                    support.symmetric_difference_update(decision)
                    offset ^= arm
            if support or offset:
                for bit in sorted(support):
                    self.emit("PARITY", bit)
                self.emit("FRAME", i, int(offset))
            observed.append(tuple(sorted(support.symmetric_difference(row))))
        self.query(path, observed, final=True)
        self.emit("END")

    def finish(self):
        """Pack the decoder matrices and the corresponding CUDA-Q arguments."""
        config = qec.multi_decoder_config()
        config.decoders = self.configs
        ops_, left, right = map(list, zip(*self.code))
        return config, (ops_, left, right, self.capacity, list(RESOURCE_LABELS))


def configure(schedule,
              setting,
              p,
              *,
              scale,
              cap,
              final_cap,
              order,
              final_order=None):
    """Build only causal decoder matrices and lower all bounded correction paths."""
    if not 0 < p < 1 or setting not in ("ZZ", "XX", "ZX", "XZ"):
        raise ValueError("invalid probability or preparation/readout basis")
    compiler = PathCompiler(p, scale, cap, final_cap, order, final_order)
    path = PathTrace()
    compiler.clifford(path, [("R", q) for q in path.layout])
    if setting[0] == "X":
        compiler.clifford(path, [("H", q) for q in path.layout])
    for i, row in enumerate(LOGICAL_Z if setting[0] == "X" else LOGICAL_X):
        for q in row:
            compiler.emit("INPUT", i, q + 30 if setting[0] == "X" else q)
    compiler.full(path, setting[0])
    compiler.compile_tail(path, schedule, setting[1])
    return compiler.finish()
