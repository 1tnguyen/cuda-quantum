# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Execute scheduled physical branches with CUDA-Q apply_noise and mid-circuit feedback."""
import cudaq

from ..statistics import positions

# The operation list is data, so one CUDA-Q kernel can execute any RB sequence.
# Indices 13--15 evaluate an inner check in the measured preparation frame.
GATES = ("R", "H", "S", "S_DAG", "X", "Z", "CX", "CZ", "M", "X_ERROR",
         "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2")


@cudaq.kernel
def trajectory(width: int, rounds: int, capacity: int, starts: list[int],
               kinds: list[int], left: list[int], right: list[int],
               probabilities: list[float]) -> list[bool]:
    q = cudaq.qvector(width)
    packet = [False for i in range(rounds + capacity)]
    cursor = rounds
    full = False
    for window in range(rounds + 1):
        variant = 2 * window
        if full:
            variant += 1
        full = False
        parity = False
        for i in range(starts[variant], starts[variant + 1]):
            op = kinds[i]
            a = left[i]
            b = right[i]
            if op == 0:
                reset(q[a])
            elif op == 1:
                h(q[a])
            elif op == 2:
                s(q[a])
            elif op == 3:
                s.adj(q[a])
            elif op == 4:
                x(q[a])
            elif op == 5:
                z(q[a])
            elif op == 6:
                x.ctrl(q[a], q[b])
            elif op == 7:
                z.ctrl(q[a], q[b])
            elif op == 8:
                packet[cursor] = mz(q[a])
                cursor += 1
            elif op == 9:
                cudaq.apply_noise(cudaq.XError, probabilities[i], q[a])
            elif op == 10:
                cudaq.apply_noise(cudaq.ZError, probabilities[i], q[a])
            elif op == 11:
                cudaq.apply_noise(cudaq.Depolarization1, probabilities[i], q[a])
            elif op == 12:
                cudaq.apply_noise(cudaq.Depolarization2, probabilities[i], q[a],
                                  q[b])
            elif op == 13:
                parity = packet[cursor - a] != (b != 0)
            elif op == 14:
                parity = parity != packet[rounds + a]
            else:
                full = full or parity
        if window < rounds:
            packet[window] = full
    return packet


def run_windows(variants, checks, shots, seed, width):
    starts = [0]
    instructions = []
    capacity = sum(window.num_measurements for window in variants[1])
    for i, pair in enumerate(zip(*variants, strict=True)):
        for circuit in pair:
            for inst in circuit:
                targets = [t.value for t in inst.targets_copy()]
                arity = 2 if inst.name in ("CX", "CZ", "DEPOLARIZE2") else 1
                probability = (inst.gate_args_copy() or [0.])[0]
                for j in range(0, len(targets), arity):
                    instructions.append((GATES.index(inst.name), targets[j],
                                         targets[j + arity - 1], probability))
            if i < len(checks):
                for j, (support, sign) in enumerate(checks[i]):
                    instructions.append((13, len(checks[i]) - j, int(sign), 0.))
                    instructions.extend(
                        (14, k, 0, 0.) for k in positions(support))
                    instructions.append((15, 0, 0, 0.))
            starts.append(len(instructions))
    columns = [list(c) for c in zip(*instructions, strict=True)]
    cudaq.set_random_seed(seed)
    packets = cudaq.run(trajectory,
                        width,
                        len(checks),
                        capacity,
                        starts,
                        *columns,
                        shots_count=shots,
                        noise_model=cudaq.NoiseModel())
    if len(packets) != shots:
        raise ValueError("wrong number of adaptive CUDA-Q records")
    for packet in packets:
        path = tuple(packet[:len(checks)])
        raw = packet[len(checks):]
        n = variants[0][0].num_measurements
        for i, full in enumerate(path):
            # Check branch decisions against the returned raw bits independently.
            actual = any(raw[n - len(checks[i]) + j] ^ sign ^
                         (sum(raw[k]
                              for k in positions(support)) % 2)
                         for j, (support, sign) in enumerate(checks[i]))
            if bool(actual) != full:
                raise ValueError("record and executed feedback branch disagree")
            n += variants[full][i + 1].num_measurements
        if len(raw) != capacity or any(raw[n:]):
            raise ValueError("invalid adaptive measurement packet")
        yield path, raw[:n]
