# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Build one physical CUDA-Q program with a real classical branch per QEC round."""
import cudaq
import cudaq.logical as cql
from cudaq.logical import ops
from ...surface_experiment import surface_device
from ..statistics import export_qir, positions


def run_adaptive(short,
                 full,
                 expected,
                 shots,
                 noise_model=None,
                 *,
                 output_dir=None,
                 name="adaptive"):
    code = short.code
    count = full.circuit.num_measurements + len(expected)

    def experiment():
        block = ops.allocate_patch(code, region="compute")
        results = []
        initial = []
        round_index = 0
        for (tag, _), (g, short_n), (g_full, full_n) in zip(short.parts,
                                                            short.gadgets,
                                                            full.gadgets,
                                                            strict=True):
            if tag == "upper":
                # Uniform-width return packet. Only the selected branch executes.
                zero = ops.xor(use_short, use_short)

                def minimal(live, *padding):
                    live, *raw = g(live)
                    return (live, *raw, *padding[:full_n - short_n])

                def complete(live, *padding):
                    return g_full(live)

                block, *raw = ops.cond(use_short,
                                       carries=(block, *([zero] * full_n)),
                                       then=minimal,
                                       else_=complete)
            elif short_n:
                block, *raw = g(block)
            else:
                block = g(block)
                raw = []
            results.extend(raw)
            if tag == "prep":
                initial.extend(raw)
            if tag == "decision":
                checks = []
                for bit, (support, sign) in zip(raw,
                                                expected[round_index],
                                                strict=True):
                    for j in positions(support):
                        bit = ops.xor(bit, initial[j])
                    checks.append(ops.all_false(bit) if sign else bit)
                use_short = ops.all_false(*checks)
                results.append(use_short)
                round_index += 1
        ops.discard(block)
        return tuple(results)

    experiment.__annotations__ = {"return": tuple[(bool,) * count]}
    gadget = cql.gadget(name="helix_adaptive_rb")(experiment)
    pb = cql.compiler.ProtocolBuilder("adaptive_rb",
                                      signature=(),
                                      results=(bool,) * count)
    result = pb.call(gadget)
    physical = cql.compile(
        pb.finish(*result),
        pipeline=cql.compiler.pipelines.physical(),
        device=surface_device(code,
                              tuple(g for g, _ in short.gadgets + full.gadgets),
                              1))
    cudaq.set_target("stim")
    if output_dir is not None:
        export_qir(physical, output_dir, f"{name}-conditional")
    options = {} if noise_model is None else {"noise_model": noise_model}
    return cudaq.run(physical, shots_count=shots, **options)


def split_record(record, short, full):
    path = []
    raw = []
    cursor = 0
    for (tag, _), (_, short_n), (_, full_n) in zip(short.parts,
                                                   short.gadgets,
                                                   full.gadgets,
                                                   strict=True):
        width = short_n if tag == "upper" and not path[-1] else full_n
        raw.extend(record[cursor:cursor + width])
        cursor += full_n
        if tag == "decision":
            path.append(not record[cursor])
            cursor += 1
    if cursor != len(record):
        raise ValueError("adaptive CUDA-Q result width changed")
    return tuple(path), raw
