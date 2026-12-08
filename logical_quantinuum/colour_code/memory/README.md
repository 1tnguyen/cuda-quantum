# Logical memory

Figure 1 and Table 1 benchmark one logical qubit in each of the six Pauli eigenstates. The example prepares logical zero with the Bell-flag gadget, applies a logical X for the negative sign, and rotates into the selected basis. It extracts the X and Z face checks for 20 SWAP-superdense rounds, undoes the basis rotation, and measures logical Z. The expected decoded bit is zero for a positive eigenstate and one for a negative eigenstate. [Memory experiment and Table 1](https://arxiv.org/html/2610.24077v1#S1)

From the repository root, with the bindings loaded as described in the parent README:

```bash
python3 logical_quantinuum/colour_code/memory/run.py
python3 -m logical_quantinuum.colour_code.memory.run --target local --paper-counts --seed 261024077
```

The first command starts a private Selene Helios-alpha mock with leakage events replaced by full depolarization (PECOS `leak2depolar=True`), runs 64 shots per eigenstate at each distance, and saves `colour_code_memory.png` beside `run.py` with the hardware Tesseract rates from Table 1. For stock Helios-alpha with persistent leakage, pass `--selene-leakage persistent`. Both commands print the pooled counts. For an ideal smoke test use `--distance 3 --shots 1 --p 0`. To use an existing server, pass `--selene PORT`.

`--paper-counts` runs 15,840, 21,600 and 29,000 logical shots at distances 3, 5 and 7. The shots are balanced across the six eigenstates. At distance 7, +X and −Y each receive 4,834 shots and the other four states each receive 4,833. For a smaller run, `--shots` sets the number per eigenstate. For each distance, the command pools the six failure counts, divides by the total shots and then by `rounds + 0.5`, following the paper. It reports a one-sigma Wilson interval using the same normalization. A shot fails when the in-shot CUDA-QX decoder returns the wrong sign.

`run.py` constructs a P0 memory program and calls `configure_decoder`, installs the CUDA-QX configuration and executes the lowered kernel with `cudaq.run`. The shared implementation in `../architecture.py` selects gadgets, composes their error models and returns the physical kernel and matching decoder configuration. The shared gadgets and decoder settings are in `../gadgets.py` and `../device.py`. For Quantinuum, the gadget EDEMs use the Helios single-qubit, two-qubit, preparation and readout probabilities in `../../helios.py`. The local Stim configuration uses independent depolarization on each physical CX operand. This benchmark executes one patch at a time. Helios co-scheduled 6, 2 and 1 patches at distances 3, 5 and 7 respectively and included device noise such as leakage and transport errors. [Experimental setup](https://arxiv.org/html/2610.24077v1#S1)

The earlier leakage calibration ran all six states using the fixed-coordinate extraction circuit, which physically executed the coherent Clifford equivalents of software operations. [Counts and noise settings](../selene_calibration.md#leakage-as-depolarization-across-all-six-eigenstates)

## Plotted Selene run with software extraction frames

The saved plot uses `python3 logical_quantinuum/colour_code/memory/run.py --shots 512`, with 512 shots per signed eigenstate, 20 rounds and the default leakage-as-depolarization setting. Error rates are per cycle.

| Distance | Wrong sign / shots | Selene LER (68% Wilson) | Hardware LER (Table 1) |
| ---: | ---: | ---: | ---: |
| 3 | 21 / 3,072 | 0.0333% (0.0268–0.0414%) | 0.055% |
| 5 | 5 / 3,072 | 0.00794% (0.0051–0.0124%) | 0.0038% |
| 7 | 3 / 3,072 | 0.00476% (0.0027–0.00842%) | 0.0005% |

The d7 estimate comes from 3 wrong signs in 3,072 shots. The earlier fixed-coordinate circuit yielded 260, 73 and 32 failures at the same shot counts. The paper used Tesseract on hardware. [Table 1](https://arxiv.org/html/2610.24077v1#S1.T1)

## Local GPU result at the paper's shot counts

The local Stim command above produced these results with 20 extraction rounds and a per-operand CX depolarization probability of 0.000493872. The hardware columns use the paper’s Tesseract results. [Table 1](https://arxiv.org/html/2610.24077v1#S1)

| Distance | Local failures / shots | Local LER per cycle | Local 68% Wilson interval | Hardware failures | Hardware LER per cycle |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 33 / 15,840 | 0.000102 | 8.54e-05–0.000121 | 178 | 5.5 × 10⁻⁴ |
| 5 | 9 / 21,600 | 2.03e-05 | 1.46e-05–2.83e-05 | 17 | 3.8 × 10⁻⁵ |
| 7 | 1 / 29,000 | 1.68e-06 | 6.43e-07–4.4e-06 | 3 | 5 × 10⁻⁶ |

The initial 1,536-shot run at each distance observed zero failures at distances 5 and 7. At the full shot counts, the local GPU run observed failures at all three distances. The distance-7 rate has the largest relative statistical uncertainty.
