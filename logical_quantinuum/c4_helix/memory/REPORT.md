# Two-logical-qubit Helix memory

The application is the `memory` P0 logical program in `run.py`. Following Figure 1, it prepares both logical qubits in the plus state, requests one shared-block idle per round, then returns the two logical X measurements. A shot fails if either decoded bit is one.

## Reproduce

With the branch Python bindings, Stim, CUDA-Q EDEM and the GPU decoder loaded, run from the repository root.

```bash
python3 logical_quantinuum/c4_helix/memory/run.py --distance 3 --rounds 20 --shots 8192 --p .001 --seed 816331
python3 logical_quantinuum/c4_helix/memory/run.py --distance 6 --rounds 20 --shots 8192 --p .001 --seed 816332
```

Add `--artifact-dir /tmp/helix-memory` to inspect the P0 program, compiler-selected gadgets, physical program, composed detector error model and decoder configuration.

## How the experiment connects

1. `memory_device` supplies one two-logical CSS block, its physical carriers and its available gadget implementations. The device holds enough logical slots for both qubits. `memory_gadgets` defines the check circuits, the two logical readout parities and each gadget’s detector contract.
2. `run_memory` constructs the P0 program for the requested round count. Logical places both logicals in the block and selects gadgets from the program’s preparations, idle operations and measurement basis. A distance-six extraction cycle restores the carrier layout after six rounds. For 20 rounds, the compiler emits preparation, three cycle calls and one readout that performs the remaining two rounds.
3. The runner reads the selected calls in program order, derives an extended detector error model for each distinct gadget and composes one model occurrence per call. It configures one CUDA-QX `nv-qldpc-decoder` stream whose detector columns follow the compiled submissions and whose two observable rows follow the logical readout order. The stream runs relay belief propagation on the GPU. If it fails to converge, CUDA-QX runs order-60 combination-sweep ordered-statistics decoding on the host inside the same callback.
4. CUDA-Q Logical lowers this same encoded build to the physical program passed to `cudaq.run`. The readout submits the terminal data once, reads both corrections, and applies each to its raw logical parity. The local quantum backend is Stim.

## Fixed-noise result

The model applies independent single-qubit depolarization with probability 0.001 on each CX operand. The archived X-basis results below used 20 rounds and one decoder session per observable. They count failures on the pair of logicals.

| Distance | Failed shots | Block failure probability | Per-logical per-round estimate |
|---|---:|---:|---:|
| 3 | 76 / 8,192 | 0.928% | 2.33 × 10⁻⁴ |
| 6 | 27 / 8,192 | 0.330% | 8.25 × 10⁻⁵ |

The per-logical per-round error rate falls by a factor of **2.82** from distance three to six. This column uses the experiment’s normalization `(1 - (1 - block_failure_probability)**(1/rounds)) / 2`. The block failure ratio is 2.81, with an approximate 95% interval of 1.82–4.36 from the two independent binomial samples.
