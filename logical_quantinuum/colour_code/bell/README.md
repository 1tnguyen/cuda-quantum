# Logical Bell pair

`run.py` prepares `(|00⟩ + |11⟩)/√2` with a logical H and CX on two triangular colour-code patches. It composes the DEM from the selected gadgets, runs the physical circuit with CUDA-QX decoding during the shot, and reports the two logical Z measurements as bitstring counts. Ideal outcomes are `00` and `11`, each with probability 1/2.

H is followed immediately by CX and destructive Z readout. The decoder uses the preparation records and final data measurements.

The example starts a local Selene Helios-alpha mock with leakage as depolarization. It takes 16,384 shots at distance 3 and 131,072 at distance 5, in batches of up to 4,096 shots. Use `--shots N` to override the total per distance. Remote Quantinuum defaults to one shot at distance 3.

```bash
python3 logical_quantinuum/colour_code/bell/run.py
python3 -m logical_quantinuum.colour_code.bell.run --target local --p 0 --shots 128
```

Both commands save `colour_code_bell.png` beside `run.py`. The left panel compares the observed bitstring frequencies with the ideal Bell distribution. The right panel counts odd-parity outcomes (`01` or `10`) and gives a 95% Wilson interval, including when the observed count is zero. Use `--selene-leakage persistent` for the stock Helios-alpha model. The optional gate study measures XX and YY as well to estimate Bell fidelity and compare it with the gate probes and Clifford RB data.

## Bell ZZ results on Selene

The plotted run used Helios-alpha with leakage as depolarization and CUDA-QX relay BP + OSD.

| Distance | Shots | 00 | 01 | 10 | 11 | ZZ failure rate (95% Wilson interval) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 16,384 | 8,152 | 4 | 2 | 8,226 | 0.0366% (0.0168–0.0799%) |
| 5 | 131,072 | 65,442 | 0 | 5 | 65,625 | 0.00381% (0.00163–0.00893%) |

A separate repeat at distance 5 saw four failures in 131,072 shots (two `01` and two `10`), or 0.00305% (95% Wilson interval 0.00119–0.00785%). ZZ readout is sensitive to bit-parity errors. A relative phase flip between the two Bell branches requires a complementary measurement to detect.

## Reproduce the study

Run these commands from the repository root with the environment in `../README.md`.

```bash
python3 -m logical_quantinuum.colour_code.bell.study --p 0 --shots 32
python3 -m logical_quantinuum.colour_code.bell.study --distance 3 --shots 20000 --seed 24077
python3 -m logical_quantinuum.colour_code.bell.study --distance 5 --shots 60000 --seed 24077
```

This example accepts `--selene [PORT]` to use the standalone loopback Helios mock. For a smoke test use `--shots 1 --p 0`. See the server launch command in `../README.md`.

`--shots` is per setting. Each distance runs four product-state gate probes and three independent Bell settings. The Bell kernel and all probes use the same two-block QEC definition in `../device.py`, gadget DEM composition, in-shot decoder, and CX noise strength as RB. The gate study uses the zero-round Bell circuit, which ends before the RB protocol's first syndrome-extraction round (one every seven random Cliffords). Bell-flag preparation and destructive readout still supply detector records. There is no postselection.

## From the gates to a prediction

The Figure 5 RB fit estimates the average error per random two-qubit Clifford with a free preparation/readout intercept. It cannot identify separate logical H and CX rates. Under the example's noise model each *physical CX* is noisy, including those in encoded preparation. A transversal H and the single-qubit basis changes introduce zero additional physical faults. The study disables quantum gate optimization so the H echo survives lowering. The H probe measures how well a prepared logical plus state survives an X readout, including preparation and decoding.

| Probe | Circuit and statistic |
| --- | --- |
| Preparation baseline | Prepare two logical zeros and measure Z. Record each patch's error separately. |
| H echo | Prepare logical plus on each patch with H and read each in X. Compare the control error with the Z baseline to estimate the excess from the H echo. |
| CX in the Z basis | Apply CX to logical 00. Measure ZZ parity. In the ideal circuit this observable depends only on the input target Z. Subtract the target preparation baseline to estimate excess parity error. |
| CX in the X basis | Apply CX to logical ++. Measure XX parity. In the ideal circuit this observable depends only on the input control X. Subtract the control H-echo baseline to estimate excess parity error. |

These excesses are state- and observable-specific differences of rates. Preparation, readout and decoder interactions enter them; finite samples can yield negative differences. An average process infidelity would require additional input states or a gate-specific process model.

For Bell preparation the input to CX is logical +0. Pulling output XX and ZZ back through the ideal CX gives input XI and IZ. The prediction transfers the two measured product-probe parity rates, `qX` and `qZ`, to this input and assumes their flips are independent. This gives **predicted Bell infidelity = qX + qZ − qX qZ**. Use the full probe rates so that preparation/readout are counted once. The assumption can fail when the decoder or correlated logical faults couple the two parities.

For the direct measurement, ideal Φ+ has XX and ZZ parity +1 (equal bits) and YY parity −1 (unequal bits). From the Bell projector `(I + XX − YY + ZZ)/4`, **measured Bell infidelity = (eXX + eYY + eZZ)/2**, where each `e` is the corresponding wrong-parity frequency. This operational fidelity includes preparation and basis-dependent decoded readout. Inferring the fidelity of a state before readout would additionally require a characterised measurement channel. A ZZ-only test would miss phase faults. The program reports both estimates and their difference with 95% equal-tailed credible intervals obtained from independent Jeffreys binomial posteriors for each setting. These intervals quantify shot uncertainty conditional on the model and decoder.

## Bell gate study on Selene

The Helios-alpha rerun used 20,000 shots per gate probe or Bell measurement basis at each distance, with leakage as depolarization and the Helios circuit-level decoder prior. Each entry counts wrong parities in an independent measurement basis.

| Distance | XX failures | YY failures | ZZ failures | Measured Bell infidelity |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 6 | 10 | 5 | 0.0525% |
| 5 | 1 | 2 | 0 | 0.0075% |

## Gate prediction, direct Bell measurement and RB

The GPU run used the default per-CX-operand noise probability `0.000493872`. The Bell and probe columns are decoded circuit observables. The RB columns report the error per uniformly random two-qubit Clifford from a decay fit. The local fit used four random circuits per length, and the paper used offline Tesseract on hardware. The product H followed by CX is itself one two-qubit Clifford. Its error could differ from the ensemble average, and the RB sequences also include periodic extraction. [Helios Figure 5](https://arxiv.org/html/2610.24077v1#S1.F5)

| Distance | Shots per setting | Gate-predicted Bell infidelity (95% credible interval) | Measured Bell infidelity (95% credible interval) | Local RB | Hardware RB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 20,000 | 3.00 × 10⁻⁴ (1.40–6.53 × 10⁻⁴) | 2.75 × 10⁻⁴ (1.64–5.06 × 10⁻⁴) | 2.59 × 10⁻⁴ | 7 × 10⁻⁴ |
| 5 | 60,000 | 3.33 × 10⁻⁵ (1.04–12.2 × 10⁻⁵) | 1.67 × 10⁻⁵ (0.69–6.69 × 10⁻⁵) | 2.81 × 10⁻⁵ | 7 × 10⁻⁵ |

| Distance | H echo control errors / Z baseline control errors | CX probe parity failures (X, Z) | Excess parity error per CX (X, Z) | Predicted Bell parity failures (XX, YY, ZZ) | Observed Bell parity failures (XX, YY, ZZ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 / 0 | 5, 1 | 1.50 × 10⁻⁴, 5.00 × 10⁻⁵ | 5, 6.0, 1 | 0, 11, 0 |
| 5 | 0 / 0 | 2, 0 | 3.33 × 10⁻⁵, 0 | 2, 2, 0 | 0, 2, 0 |

The model predicts a YY flip if exactly one of the two independent XX and ZZ signs flips. All 13 observed Bell failures were in YY. The aggregate prediction and measurement are statistically compatible at both distances, but their distribution by basis differs, especially at distance 3. The 95% credible intervals for measured minus predicted infidelity are [−3.75, +2.49] × 10⁻⁴ at distance 3 and [−9.69, +3.49] × 10⁻⁵ at distance 5. Only two Bell failures determine the distance-5 point estimate. The intervals for each baseline-subtracted gate excess include zero at both distances.

As a check on the basis-dependent result, direct full-circuit Clifford fault propagation and the composed gadget DEM agree on all detector and Bell-parity fault signatures and their probabilities in all six distance/basis combinations. The operational decoder can still have different performance in each measurement basis. All reported shot counts come from in-shot CUDA-QX decoding.
