# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Schedule the paper's encoded blocks from logical QLX operations."""
from .codes import packed_code, helix, surface5, scratch_banks
from .fabric import Packing, source_ops
from .gadgets import Schedule, extract, native, surface_h


def lower(kernel,
          args,
          blocks,
          *,
          cliffords=False,
          interblock=False,
          bare=False,
          check_after_relabel=False,
          flagged_preparation=False,
          surface_flags=False,
          decisions=None):
    code = packed_code(tuple(blocks), surface_flags)
    fabric = Packing(code)
    if cliffords:
        # Import each sampled Clifford separately so optimization cannot cancel
        # gates across the boundaries used by the native Clifford synthesis.
        sequence, = args
        if not sequence:
            raise ValueError("expected at least one Clifford")
        programs = [list(source_ops(kernel, (gates,))) for gates in sequence]
        events = programs[0]
        clifford_gates = [[(op, qs)
                           for op, qs in program
                           if op not in ("prepare", "X", "Z")]
                          for program in programs]
    else:
        events = list(source_ops(kernel, args))
    slots = tuple(qs[0] for op, qs in events if op == "prepare")
    if slots != tuple(range(code.k)):
        raise ValueError(
            "logical kernel width does not match the encoded blocks")
    seen_measure = False
    for op, _ in events:
        if op in ("X", "Z"):
            seen_measure = True
        elif seen_measure:
            raise ValueError("only terminal logical measurements are supported")
    body = [(op, qs) for op, qs in events if op not in ("prepare", "X", "Z")]
    basis = [(op, qs[0]) for op, qs in events if op in ("X", "Z")]
    if [q for _, q in basis] != list(slots) or len(set(
            b for b, _ in basis)) != 1:
        raise ValueError("expected one terminal basis on all logical qubits")
    basis = basis[0][0]
    # Fig. 3 prepares encoded zero then executes a physical surface H.
    # For memory, absorb the leading Hadamard into logical plus preparation.
    mixed = surface5() in blocks and helix(6) in blocks

    ancillas, _ = scratch_banks(tuple(blocks), surface_flags)

    plus = set()
    while body and body[0][0] == "h" and not cliffords and not mixed:
        # Repeated leading Hadamards cancel on the same wire.
        plus.symmetric_difference_update(body.pop(0)[1])
    offset = 0
    slot = 0
    for block, anc in zip(blocks, ancillas, strict=True):
        included = set(range(slot, slot + block.k)) & plus
        if included and len(included) != block.k:
            raise ValueError("mixed preparation within one block")
        c = Schedule()
        for q in range(offset, offset + block.n):
            c.gate("R", q)
            if included:
                c.gate("H", q)
        extract(c,
                block,
                offset,
                anc,
                bases="Z" if included else "X",
                flagged_preparation=flagged_preparation,
                surface_flags=surface_flags)
        fabric.add(c, "prep")
        offset += block.n
        slot += block.k

    memory_round = 0

    def syndrome_round():
        nonlocal memory_round
        c = Schedule()
        if decisions is not None:
            if not cliffords or len(blocks) != 1 or blocks[0].n != 20:
                raise ValueError(
                    "adaptive extraction expects one C4-Helix RB block")
            extract(c,
                    blocks[0],
                    0,
                    code.n,
                    odd=memory_round % 2,
                    subset="inner")
            fabric.add(c, "decision")
            upper = Schedule()
            full = decisions if isinstance(decisions,
                                           bool) else decisions[memory_round]
            extract(upper,
                    blocks[0],
                    0,
                    code.n,
                    subset="full" if full else "short")
            fabric.add(upper, "upper")
            memory_round += 1
            return
        offset = 0
        for block, anc in zip(blocks, ancillas, strict=True):
            extract(c,
                    block,
                    offset,
                    anc,
                    odd=memory_round % 2,
                    surface_flags=surface_flags)
            offset += block.n
        fabric.add(c)
        memory_round += 1

    if bare and not cliffords:
        for op, qs in body:
            if op != "cx":
                raise ValueError("expected bare GHZ CNOT")
            c = Schedule()
            c.gate("CX", *qs)
            fabric.add(c)
    elif interblock:
        from .chain_map import append_cnot
        a, b = blocks
        layer = ([("cx", (0, 2)),
                  ("cx", (1, 3))] if a.k == 2 else [("cx", (0, 1))])
        for start in range(0, len(body), len(layer)):
            if body[start:start + len(layer)] != layer:
                raise ValueError(
                    "unexpected logical actions in interblock layer")
            c = Schedule()
            if a.k == 2:
                for q in range(a.n):
                    c.gate("CX", q, q + a.n)
            else:
                append_cnot(c, a, b)
            fabric.add(c)
            syndrome_round()
    elif cliffords:
        from .clifford_rb.compiler import schedule_cliffords
        schedule_cliffords(clifford_gates, fabric, syndrome_round, bare=bare)
    else:
        for op, qs in body:
            if op == "h" and qs == (0,) and mixed and blocks[0] == surface5():
                c = Schedule()
                surface_h(c)
                fabric.add(c)
            elif op == "idle" and qs == (0,):
                syndrome_round()
            elif op == "cx" and len(blocks) == 2:
                c = Schedule()
                a, b = blocks
                if qs == (0, 1):
                    from .chain_map import append_cnot
                    append_cnot(c, a, b)
                elif qs == (1, 2):
                    native(c, "cxswap", a.n, code.n)
                    native(c, "swap", a.n, code.n)
                else:
                    raise ValueError(f"unsupported inter-code gate {qs}")
                fabric.add(c)
                # The Helix automorphism changes addresses only. Its terminal
                # checks can be obtained in the destructive readout frame.
                if qs == (0, 1) or check_after_relabel:
                    syndrome_round()
            else:
                raise ValueError(f"unsupported experiment operation {op,qs}")

    c = Schedule()
    for q in range(code.n):
        c.measure(q, basis, "data")
    fabric.add(c)
    logical = code.lx if basis == "X" else code.lz
    if not cliffords and not interblock and (len(blocks) == 2 or bare):
        groups = [
            tuple(i + j
                  for j in row)
            for i in range(0, code.k, 3)
            for row in (((0, 1, 2),) if basis == "X" else ((0, 1), (1, 2)))
        ]
        logical = [
            tuple(q for i in group for q in logical[i]) for group in groups
        ]
    return fabric.finish(logical, code.hx if basis == "X" else code.hz, basis)


def arguments(description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--p",
        type=float,
        default=0.001,
        help=
        "Helios reference scale (nominal .001) or Appendix C two-qubit error probability"
    )
    parser.add_argument("--shots", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=260903194)
    parser.add_argument(
        "--idle-ratio",
        type=float,
        default=None,
        help=
        "idle Z probability per ASAP waiting tick in units of p; Appendix C uses 0.1"
    )
    parser.add_argument("--noise-profile",
                        choices=("helios", "appendix"),
                        default="helios")
    parser.add_argument(
        "--crosstalk-ratio",
        type=float,
        help="spectator Pauli probability per mid-circuit readout in units of p"
    )
    parser.add_argument(
        "--flagged-preparation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=
        "measure the mutually flagging inner X/Z checks in Helix preparation")
    parser.add_argument("--workers",
                        type=int,
                        default=1,
                        help="parallel decoder workers")
    from pathlib import Path
    parser.add_argument(
        "--dem-dir",
        "--artifact-dir",
        type=Path,
        help=
        "write physical QIR, the annotated Stim circuit and its decoder DEM for each run or branch path"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        help=
        "use Frontier and additionally report retained shots at this confidence gap"
    )
    parser.add_argument("--beam",
                        type=int,
                        default=2048,
                        help="Frontier beam width")
    return parser


def validate(args):
    if getattr(args, "bare", False) and args.flagged_preparation:
        raise ValueError("flagged preparation requires an encoded block")
    from .noise import exposure_ratios
    args.idle_ratio, args.crosstalk_ratio = exposure_ratios(
        args.noise_profile == "helios", args.idle_ratio, args.crosstalk_ratio)
    if not 0 <= args.crosstalk_ratio <= 1 or args.workers < 1:
        raise ValueError("invalid spectator probability or worker count")
    if args.beam < 1 or (args.gamma is not None and
                         not args.gamma >= 0) or not 0 <= args.idle_ratio <= 1:
        raise ValueError("invalid decoder or idle settings")
    if not 0 <= args.p < 0.5 or args.shots < 1 or args.seed < 0:
        raise ValueError(
            "expected 0 <= p < 0.5, positive shots, and a nonnegative seed")
