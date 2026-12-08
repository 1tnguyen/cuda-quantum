# Two-qubit colour-code randomized benchmarking

This example uses the Clifford sequences and recovery observable from Figure 5 of *Quantum error correction well below the color code threshold*. Each circuit prepares two logical zeros, applies uniformly sampled signed two-qubit Cliffords followed by their inverse, and measures both qubits in Z. Either nonzero result counts as one failed shot. Distances 3 and 5 use two triangular colour-code blocks with 26 and 74 total carriers. Distance 1 runs the same sequence on two bare qubits. [Figure 5 and Appendix E](https://arxiv.org/html/2610.24077v1#S1.F5)

## Run locally

Use the CUDA-Q Logical and cudaq-edem bindings built from this checkout, Stim, NumPy and CUDA-QX with its NVIDIA decoder. For the local Release build and user installs under `~/.cudaq` and `~/.cudaqx`, run these commands from the repository root.

```bash
export PYTHONPATH="$PWD/build/python:$PWD/build/edem/python/Release:$HOME/.cudaq:$HOME/.cudaqx${PYTHONPATH:+:$PYTHONPATH}"

python3 logical_quantinuum/colour_code/clifford_rb/run.py
python3 -m logical_quantinuum.colour_code.clifford_rb.compare --target local --circuits 4 --shots 512 --seed 24077
```

The first command starts a private Selene Helios-alpha mock with leakage as depolarization and samples 16 distinct circuits per length with 64 shots each (1,024 shots per length and encoding). For stock Helios-alpha leakage, pass `--selene-leakage persistent`. The second command runs the current circuit on local Stim. Each saves `colour_code_clifford_rb.png` beside `run.py` with the observed failure probabilities and the fitted per-Clifford rates alongside the hardware rates from Figure 5. To use an existing Selene server, pass `--selene PORT`.

Both commands run the same sampled sequences bare and encoded at distances 3 and 5. The fit uses a free preparation/readout intercept. A single length or a failure fraction at or above 0.75 leaves the fit undefined. The plot still shows the measured recovery failures. For an ideal single-sequence smoke test, pass `--distance 3 --length 69 --shots 1 --circuits 1 --p 0`. `--paper-counts` selects the paper's much larger ensemble of 2220, 1110 and 666 distinct circuits with one shot per circuit.

## Follow one shot

1. `cliffords.py` samples a symplectic representative and a Pauli, giving each of the 11,520 two-qubit Cliffords equal probability. It synthesizes the inverse of the entire signed sequence. Logical SWAP exchanges the two wire names.
2. `run.py` defines the application kernel `benchmark`. Its inner loop applies one Clifford. The recovery is followed immediately by readout. The current kernel requests no intermediate extraction.
3. `../gadgets.py` defines the CSS checks, Bell-flag preparation, transversal gates, SWAP-superdense extraction and destructive Z readout. The gadget contracts specify which raw records are flags or syndrome differences and how H, S and CX transport the incoming check signs. The gadget DEM represents the software wire moves and deferred Pauli feedback in Figure 1b by noiseless Clifford identities. For execution, `../frames.py` relabels carriers and propagates both Pauli-frame components through later Cliffords, including transversal CX between patches. For circuits with extraction, the decoder receives raw measurements and its detector map accounts for the X frame on each Z measurement. The orientation cycles over three extractions. [Figures 1b and 8](https://arxiv.org/html/2610.24077v1#A2.F8)
4. The shared `configure_decoder` in `../architecture.py` lowers the kernel for the device, derives an EDEM for each selected gadget, then composes them on the two patch wires with `cql.analysis.compose_gadget_layers`. The same encoded program lowers to the physical kernel passed to `cudaq.run`.
5. The gadgets submit both patches’ measurement records during the shot. At terminal readout CUDA-QX runs a whole-shot `nv-qldpc-decoder` with relay belief propagation and an ordered-statistics fallback. The kernel returns two corrected bits. `RELAY_BP` in `../device.py` contains the decoder settings. The shared `gadget_network.py` maps the gadget contracts to CUDA-QX detector and observable rows.

## Interpreting the comparison

The local Stim channel independently depolarizes each CX operand with probability 0.000494. The two-qubit average infidelity is `4[1−(1−p)²]/5`. The default sets this equal to the separately measured Helios value of 0.00079. Both the simulator and gadget EDEMs use that channel. Entanglers in Bell-flag preparation and syndrome extraction receive the same noise as transversal CX gates. Single-qubit pulses, resets, measurements and transport are ideal. The simulator omits leakage and crosstalk between simultaneous RB experiments. The paper used offline Tesseract for Figure 5. [Helios component benchmarking](https://arxiv.org/abs/2511.05465) · [Figure 5 protocol](https://arxiv.org/html/2610.24077v1#S1.F5)

The saved plot and the measurements below are historical. Those circuits included extraction after every seventh sampled Clifford. New runs use the gate-only circuit above.

### Plotted Selene run with shared extraction rounds

The saved plot uses the circuit and shot settings of `python3 logical_quantinuum/colour_code/clifford_rb/run.py --shots 256`. Each completed circuit was checkpointed before fitting with the example’s analysis. All three encodings use the same 16 signed circuits at each length, giving 4,096 shots per cell. Selene uses Helios-alpha with leakage as depolarization and the encoded shots use CUDA-QX relay BP + OSD.

| Encoding | Failures at 69 | Failures at 139 | Failures at 209 | Selene error per Clifford (conditional 95% interval) | Hardware (Fig. 5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare | 204 | 405 | 606 | 0.0809% (0.07–0.092%) | 0.095% |
| Distance 3 | 121 | 214 | 331 | 0.0395% (0.0319–0.0473%) | 0.070% |
| Distance 5 | 69 | 104 | 182 | 0.0205% (0.015–0.0263%) | 0.007% |

The measured bare/d3 suppression was 2.05× (95% interval 1.65–2.62×). The d3/d5 suppression was 1.92× (95% interval 1.28–3.00×). These intervals resample matched circuits within each length. The preceding software-frame run with separate single-patch idles gave point estimates of 0.0578%, 0.0585% and 0.0474% on the same sequences with 64 shots per circuit. Comparing separate and shared idles on those circuits gives a 1.48× reduction at d3 (paired 95% interval 0.98–2.17×) and a 2.31× reduction at d5 (1.32–3.85×).

The study extended the simulator’s local UDP receive deadline from 2 to 30 wall-clock seconds for the long d5 batches. This allowed the same GPU decoder to finish before the simulator stopped waiting. Incomplete batches were discarded. The paper reports about 1.36× bare/d3 and a d3/d5 suppression of 9× with a published range of 5–17× on hardware. [Figure 5](https://arxiv.org/html/2610.24077v1#S1.F5)

### Local GPU result

With the comparison command above, each table cell contains 2048 shots from four random circuits. The fit uses all three lengths. The paper sampled each random circuit once.

| Encoding | Failures at 69 | Failures at 139 | Failures at 209 | Local error per Clifford | Helios error per Clifford |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare | 103 | 193 | 291 | 7.53 × 10⁻⁴ | 9.5 × 10⁻⁴ |
| Distance 3 | 30 | 56 | 101 | 2.59 × 10⁻⁴ | 7 × 10⁻⁴ |
| Distance 5 | 7 | 9 | 15 | 2.81 × 10⁻⁵ | 7 × 10⁻⁵ |

The fitted distance-3 to distance-5 suppression is 9.2×. Figure 5 reports 9×. The absolute encoded rates are about 2.5–2.7× lower locally. At distance 5 the 95% shot-count interval for the unconstrained fit includes zero, so these data resolve the improvement more clearly than its precise factor. The intervals condition on the four circuits per length and omit variation across independently drawn circuit ensembles. [Published benchmark](https://arxiv.org/html/2610.24077v1#S1.F5)
