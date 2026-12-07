# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""CUDA-Q execution of bounded physical paths with in-shot CUDA-QX calls."""
import cudaq
from .surgery import magic_resource


@cudaq.kernel(external=True)
def reset_decoder_ui64(session: int) -> None:
    ...


@cudaq.kernel(external=True)
def enqueue_syndromes_ui64(session: int, count: int, bits: int,
                           tag: int) -> None:
    ...


@cudaq.kernel(external=True)
def get_corrections_ui64(session: int, count: int, tag: int) -> int:
    ...


# Integer opcodes are the ABI between the physical gadget trace and this kernel.
GATES = ("R", "H", "X", "Z", "S", "S_DAG", "CX", "CZ", "M", "XC", "ZC",
         "PARITY", "QUERY", "BRANCH", "END", "PACK", "RESOURCE", "INPUT",
         "FRAME")


@cudaq.kernel
def encoded(ops: list[int], left: list[int], right: list[int], capacity: int,
            labels: list[int], input_word: int) -> int:
    """Execute exactly one path. Each query receives only measurements to date."""
    q = cudaq.qvector(52)
    records = [False for _ in range(capacity)]
    n = 0
    pc = 0
    parity_bit = False
    logical = 0
    correction = 0
    frame = 0
    decisions = 0
    rejected = False
    while pc < len(ops):
        op, a, b = ops[pc], left[pc], right[pc]
        pc += 1
        if op == 0:
            reset(q[a])
        elif op == 1:
            h(q[a])
        elif op == 2:
            x(q[a])
        elif op == 3:
            z(q[a])
        elif op == 4:
            s(q[a])
        elif op == 5:
            s.adj(q[a])
        elif op == 6:
            x.ctrl(q[a], q[b])
        elif op == 7:
            z.ctrl(q[a], q[b])
        elif op == 8:
            records[n] = mz(q[a])
            n += 1
        elif op == 9:
            if records[a]:
                x(q[b])
        elif op == 10:
            if records[a]:
                z(q[b])
        elif op == 11:
            parity_bit ^= records[a]
        elif op == 12:
            reset_decoder_ui64(a)
            packet = 0
            size = 0
            for i in range(n):
                if records[i]:
                    packet += 1 << size
                size += 1
                if size == 32 or i + 1 == n:
                    enqueue_syndromes_ui64(a, size, packet, 0)
                    packet = 0
                    size = 0
            correction = get_corrections_ui64(a, b, 0)
        elif op == 13:
            decisions *= 2
            if parity_bit != ((correction & 1) == 1):
                decisions += 1
            else:
                pc = a
            parity_bit = False
        elif op == 14:
            pc = len(ops)
        elif op == 15:
            if parity_bit:
                logical += 1 << a
            parity_bit = False
        elif op == 16:
            flags = magic_resource(q[33:40], q[40:45], labels, a < 0)
            if flags != 0:
                rejected = True
        elif op == 17:
            if (input_word >> a) & 1:
                if b < 30:
                    x(q[b])
                else:
                    z(q[b - 30])
        elif op == 18:
            if parity_bit != (b == 1):
                frame ^= 1 << a
            parity_bit = False
    result = logical | ((logical ^ frame ^ correction) << 8) | (decisions << 16)
    if rejected:
        result += 1 << 24
    return result
