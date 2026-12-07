# Colour-code calibration against Selene Helios-alpha

The calibration below predates the software-frame extraction lowering. Its Selene circuits physically executed the coherent Clifford equivalents of role swaps and feedback. The memory and RB experiment READMEs report the reruns with physical carrier relabeling and in-shot frame updates.

In the original calibration with stock Helios-alpha persistent leakage, the decoded memory error **increased with distance**. Across the six input states the error per cycle was 0.775% at distance 3, 1.435% at distance 5 and 2.020% at distance 7. This run validates end-to-end CUDA-Q Logical execution and in-shot CUDA-QX decoding on Selene. Reproducing the paper’s hardware error suppression remains an open calibration question.

## What the paper measured

Table 1 reports memory shots collected on Helios-1 hardware. The experiment used optical pulses to return leaked ions to the computational subspace and a syndrome-extraction schedule that exchanged every data carrier with a fresh syndrome carrier within three rounds, allowing the outgoing ion to be measured and reset. At the operating point used in the experiment, three repump cycles reduced the measured leaked population by a factor of 6.5(1). Figure 1c separately plots hardware and emulator results. [Paper, Figures 1–2 and Table 1](https://arxiv.org/html/2610.24077v1#S1.F2)

Tesseract and Frontier interpreted the measured syndromes offline using a Stim detector error model (DEM) derived from a simplified stochastic Pauli model of Helios noise. The Pauli approximation describes the information supplied to those decoders. In our stock Selene baseline, Helios-alpha generates the noisy shots with leakage enabled, and CUDA-QX uses a Pauli DEM and the measured syndrome during each shot. The emulator’s internal leakage labels are unavailable to the decoder. [Paper, decoding methods](https://arxiv.org/html/2610.24077v1#S1.F3)

## Local and stock Selene baseline runs

On 2 December 2026 the same CUDA-Q Logical examples were run on the local Stim target and the loopback Helios emulator (Selene NVIDIA 0.2.18, Cirdan, Anduril, Stim). Both encoded paths used the gadget-composed detector error model (DEM) and CUDA-QX relay belief propagation with OSD during the shot. The local simulator applied independent depolarization to each CX operand with probability 0.000493872. Selene used its Helios-alpha physical noise. The DEM used the local CX model on both paths. The seeded RB circuits were shared across backends. Physical noise samples were independent. These are emulator measurements.

### Memory

Each cell pools the six signed X, Y and Z eigenstates, 128 shots each, for 20 rounds. The example reports the wrong-sign fraction divided by 20.5. Zero counts at 768 shots give a two-sided 95% Wilson upper bound of 0.0243% per cycle.

| Distance | Local wrong / 768 | Selene wrong / 768 | Local error per cycle | Selene error per cycle (95% Wilson interval) |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 122 | 0.0318% | 0.775% (0.657–0.909%) |
| 5 | 0 | 226 | 0 observed | 1.435% (1.284–1.597%) |
| 7 | 0 | 318 | 0 observed | 2.020% (1.852–2.191%) |

### Two-qubit Clifford randomized benchmarking

Each entry is the number of wrong recoveries in 128 shots (two common circuits per length, 64 shots each). Counts within each column are ordered by sequence length 69, 139, 209.

| Encoding | Local failures | Selene failures | Local fitted error per Clifford | Selene fitted error per Clifford |
| --- | --- | --- | ---: | ---: |
| Bare | 4, 13, 12 | 5, 12, 25 | 0.0487% | 0.133% |
| Distance 3 | 1, 4, 4 | 49, 77, 85 | 0.0172% | 0.774% |
| Distance 5 | 0, 0, 0 | 75, 96, 92 | 0 observed | Undefined |

The distance-5 Selene jobs completed. At length 139 the failure fraction reached 0.75, where the example's logarithmic decay fit is undefined. Two circuits per length also limit inference about the Clifford ensemble.

### Bell preparation and gate probes

Each basis and each product-state probe used 4,096 shots. The prediction transfers the X- and Z-basis CX-probe parity frequencies to the Bell circuit assuming independent stabilizer flips. The measured infidelity is half the sum of the three observed wrong-parity fractions.

| Distance | Backend | Wrong parities (XX, YY, ZZ) | Probe-predicted infidelity | Measured infidelity |
| ---: | --- | --- | ---: | ---: |
| 3 | Local | 0, 3, 0 | 0.0244% | 0.0366% |
| 3 | Selene | 5, 5, 7 | 0.1709% | 0.2075% |
| 5 | Local | 0, 0, 0 | 0 observed | 0 observed |
| 5 | Selene | 0, 3, 0 | 0 observed | 0.0366% |

Baseline per-state, per-sequence and per-probe counts on the experiment host are in `/tmp/colour-matched-SCcQTHTp/paired_counts.csv`. The run used seed 24077 for the examples' circuit selection. The regular mock let Selene select its own shot seed.

## Where physical noise enters the memory experiment

1. **Local CUDA-Q and the decoder.** The memory kernel requests one `cudaq.idle` per round. CUDA-Q Logical replaces each request with the extraction gadget. The local noise model attaches a channel after a controlled X. The DEM applies independent, uniformly distributed X/Y/Z faults to each CX operand with the same probability. A memory round consequently includes noisy extraction gates even though the application kernel calls it an idle. See `memory/run.py:30`, `memory/run.py:81`, `execution.py:119` and `preview/logical/python/cudaq/logical/compiler/noise.py:41`.
2. **Extra entanglers in the submitted circuit.** The fixed-coordinate gadget spells a virtual CX as H–CZ–H. It uses this for parts of extraction, deferred frame updates and the data-coordinate rotation. CZ and the surrounding H gates receive zero noise under the default local policy. In this baseline Selene received an executable circuit containing those operations. See `gadgets.py:124`, `gadgets.py:174` and `gadgets.py:187`.
3. **Selene and the GPU.** The mock uploads the composed decoder YAML, then executes the original QIR with the NVIDIA Selene CLI. The CLI uses Cirdan, the Helios interface and the Anduril timing/transport runtime. It constructs the PECOS Helios-alpha error model and uses stochastic dephasing for Stim. Each shot fetches its corrected logical bit from the CUDA-QX server. See `logical_quantinuum/selene_mock/selene.py:93`. In the installed Selene environment, see `selene_nvidia/cli.py:129`, `selene_nvidia/model_config.py:200`, `pecos_selene/error_models/named.py:6` and `pecos_selene/error_models/general.py:231`.
4. **Alpha's error parameters.** The installed factory sets single- and two-qubit average infidelities to 0.000025 and 0.0008. Two-qubit noise depends on RZZ angle and includes a biased joint Pauli distribution and an emission branch with leakage outcomes. Preparation, measurement, and crosstalk have separate probabilities. Linear and quadratic memory terms use elapsed time. The linear term assigns 77% of its error distribution to leakage and 23% to Z. The plugin converts average infidelities to process-error parameters before execution. These are simulator parameters, and the model authors describe their hardware calibration as provisional. See `pecos_selene/error_models/named.py:43` and `:134`, and `pecos_selene/error_models/general.py:239`.

### One-shot circuit accounting

The following counts come from the gadget projections and Selene's native Anduril metrics for the same 20-round +Z circuits. Times are simulated shot times. All native RZZ angles had mean π/2 and zero reported variance.

| Distance | CX sites covered by original DEM | CZ sites outside original noise policy | Native RZZ | Native RXY | Measurements | Simulated shot time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 538 | 440 | 978 | 1,680 | 133 | 2.370 s |
| 5 | 1,820 | 1,420 | 3,240 | 5,304 | 397 | 4.926 s |

A local control held the original DEM, decoder, seed and physical CX rate fixed and applied the same independent-operand noise after controlled Z as well. On +Z, wrong signs rose from **4 to 122 out of 2,048** at d=3, and from **0 to 23 out of 2,048** at d=5. This isolates the effect of treating the CZ representation as noisy in the local simulator. Even with that change the local rates fell with distance.

The native RZZ count equals CX + CZ at both distances. The original CX-only noise policy omits an entangling fault location at about **45%** and **44%** of these sites, respectively. A count of sites alone cannot establish the fraction of logical failures originating there.

## Controlled memory experiments

The calibration starts from the CUDA-Q kernel in `memory/run.py:30`. A temporary private loopback mock captured its QIR and the uploaded decoder YAML. Each intervention replays the same bitcode on Selene with a freshly loaded GPU decoder, checks the decoder reply count, and scores the returned logical bit. The decoder runs inside each shot. The physical-noise interventions use Helios-alpha's own parameters. The runs in this subsection used the stock model unless an intervention is specified.

### Physical noise with the original decoder

Each entry below is the number of wrong signs in **256 shots** of a single positive eigenstate after 20 rounds. Seed 764001 was reused across settings. Changing the enabled error processes can change the sequence of random draws. Counts in different rows therefore need not correspond shot by shot.

| Physical errors enabled on Selene | d=3, +Z | d=3, +X | d=5, +Z |
| --- | ---: | ---: | ---: |
| Full Helios-alpha | 39 | 32 | 73 |
| Full except both idle terms | 26 | 32 | 43 |
| Only the two idle terms | 13 | 10 | 43 |
| Only native two-qubit errors, including emission | 27 | 26 | 40 |

At d=3, +Z, zeroing all nine physical rate parameters gave **0/256**. Keeping only preparation/measurement crosstalk also gave **0/256**. Removing crosstalk from the full model gave **40/256**. Disabling the native two-qubit channel in the full model gave **17/256**. These are interventions in the model. Adding the isolated failure counts would double-count shots and miss interactions. Both the two-qubit and time-dependent idle channels individually produced excess errors. On the d=5 +Z circuit each alone produced roughly one wrong decoded sign in six.

### Leakage and elapsed-time terms

The diagnostic `leak2depolar=true` replaces each would-be leakage event immediately with full depolarization. The ion then participates in subsequent gates as a computational qubit. The paper’s physical repump operates at scheduled times and leaves a measurable residual leaked population. The switch therefore tests sensitivity to persistent leakage. Using its logical error rate as the paper-reproduction result would require independent evidence that this substitution represents the experimental schedule and residual leakage.

The public NVIDIA CLI omits this switch from its argument allowlist, so the temporary driver passed it to the installed PECOS model factory. Its `get_init_args` forwards `--leak-to-depolar=true` to the plugin. This keeps the normal scheduling and configured physical rates. See `pecos_selene/error_models/named.py:151`, `pecos_selene/error_models/general.py:339`, and the temporary `leakage_proxy.py` (also supported in `checked_cli.py`).

| Selene intervention, original decoder | d=3, +Z wrong / 256 | d=5, +Z wrong / 256 |
| --- | ---: | ---: |
| Full noise, ordinary leakage | 39 | 73 |
| Full noise, substitute depolarization for leakage | 23 | 2 |
| Only two-qubit errors, ordinary leakage | 27 | 40 |
| Only two-qubit errors, substitute depolarization for leakage | 18 | 4 |
| Only idle errors, ordinary leakage | 13 | 43 |
| Only idle errors, substitute depolarization for leakage | 0 | 0 |
| Only the linear idle term, ordinary leakage | 9 | 40 |
| Only the quadratic idle term | 0 | 0 |
| Only two-qubit errors, emission fraction set to zero | 10 | 3 |

The **direction of distance scaling reverses** in the full-model leakage intervention. Normal leakage gives 15.2% → 28.5% wrong signs, while substituting depolarization gives 9.0% → 0.78%. This establishes sensitivity to the model's treatment of leakage for these circuits. Individual shots may experience multiple faults. Switching off emission also changes the mixture of Pauli errors and the model's infidelity conversion. The separate leakage-substitution test is the more direct comparison. A null result in 256 trials still permits a true failure probability of about 1.2% (one-sided 95% exact bound).

### Leakage as depolarization across all six eigenstates

The memory runner now defaults to leakage as depolarization on the Selene mock. Pass `--selene-leakage persistent` to reproduce the stock model. This calibration run enabled the PECOS `leak2depolar` option for the same 20-round CUDA-Q memory kernel, gadget DEM and in-shot CUDA-QX decoder. It ran 256 shots per signed eigenstate, for 1,536 shots per distance. The table compares logical error **per cycle**, computed as pooled failures divided by shots and by 20.5. The stock column uses the measurements from the original stock-model demo (64 shots per eigenstate).

| Distance | Stock Selene | Leakage as depolarization, failures / shots | Leakage as depolarization, LER (68% Wilson) | Helios-1 hardware, Tesseract |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.902% | 120 / 1,536 | 0.381% (0.349–0.416%) | 0.055% |
| 5 | 1.448% | 36 / 1,536 | 0.114% (0.097–0.135%) | 0.0038% |
| 7 | 2.096% | 17 / 1,536 | 0.0540% (0.0424–0.0687%) | 0.0005% |

The substitution gives a 3.3× reduction from distance 3 to 5 and 2.1× from 5 to 7. The point estimates are about 7×, 30× and 108× the published rates. The earlier 11.5× estimate used +Z only and two distance-5 failures. The six-state run establishes suppression under this substitution, with substantially higher absolute rates than on hardware. [Hardware reference, Table 1](https://arxiv.org/html/2610.24077v1#S1.T1)

The per-state counts are in `/tmp/colour-memory-leakage-yvktxrVj/counts.jsonl` on the experiment host. The following command repeats the 256-shot-per-state run.

```bash
python3 logical_quantinuum/colour_code/memory/run.py --shots 256
```

### Memory error versus shot count

Three separate Selene runs sampled all six eigenstates equally at each distance. Each used 20 extraction rounds, leakage as depolarization and the same CUDA-QX `nv-qldpc-decoder` configuration. Each cell gives the failure count and logical error probability per cycle. The shot total in the first column applies to each distance.

| Shots per distance | Shots per eigenstate | Distance 3 | Distance 5 | Distance 7 | Distance-5 / distance-7 rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 64 | 27 (0.343%) | 5 (0.0635%) | 5 (0.0635%) | 1.00× |
| 1,536 | 256 | 120 (0.381%) | 36 (0.114%) | 17 (0.0540%) | 2.12× |
| 3,072 | 512 | 260 (0.413%) | 73 (0.116%) | 32 (0.0508%) | 2.28× |

The 384-shot tie came from five observed failures at each distance. At 3,072 shots the distance-5 to distance-7 reduction was 2.28× (approximate 95% log risk-ratio interval 1.51–3.45×). The paper's Tesseract hardware counts imply a 7.6× reduction from 17/21,600 to 3/29,000. The larger samples resolve suppression on Selene, with higher error rates and a smaller observed reduction than on hardware. [Table 1](https://arxiv.org/html/2610.24077v1#S1.T1)

Run `python3 logical_quantinuum/colour_code/memory/run.py --shots 512` to repeat the largest sample on the local Selene mock. Selene draws a fresh noise seed for each job, so the counts will vary.

### A matched physical channel and gadget DEM

The temporary `alternate.py` keeps the original memory kernel, gadgets, detector definitions and decoder algorithm. In local CUDA-Q it attaches a uniform two-qubit depolarizing channel to controlled X and controlled Z. It constructs the corresponding gadget fault sets with `FaultSet.depolarize2` at each projected CX and CZ site, then uses `edem_from_gadget` and `compose_gadget_layers`. Each fault is a categorical choice among the 15 nonidentity two-qubit Paulis. The decoder configuration is generated from that composed model.

The Selene control retains only the native two-qubit channel, sets the emission fraction to zero, and gives the 15 Pauli outcomes equal weight. At the observed RZZ angle π/2 the alpha angle factor is 1. With no emission, the installed plugin maps average infidelity 0.0008 to total Pauli error probability **0.001** (5/4 × 0.0008). Uniform two-qubit depolarization is invariant under the surrounding single-qubit Clifford basis changes. This gives both paths a physically motivated common test channel without fitting a parameter to the memory results. The full-model decoder test below separately evaluates whether this DEM transfers to ordinary Helios-alpha.

| Distance, +Z | Local CUDA-Q wrong / shots | Local failure rate (95% Wilson) | Selene wrong / shots | Selene failure rate (95% Wilson) |
| --- | ---: | ---: | ---: | ---: |
| 3 | 926 / 16,384 | 5.65% (5.31–6.02%) | 114 / 2,048 | 5.57% (4.65–6.65%) |
| 5 | 49 / 8,192 | 0.598% (0.453–0.790%) | 4 / 1,024 | 0.391% (0.152–1.000%) |

The denominator is a full 20-round shot. The absolute local–Selene gaps are 0.085 and 0.208 percentage points, respectively. At distance 5 only four Selene shots failed, so the data resolve suppression on both paths much better than they resolve its precise factor. This control tests one state and two distances with entangler-only noise.

### Changing only the decoder under full Helios-alpha

For each state below, Selene ran the **same original QIR**, full physical model, seed 970401 and 384 shots twice. Only the uploaded decoder configuration changed. Both configurations used the same gadget detector definitions and CUDA-QX algorithm. The new DEM included all projected CX and CZ sites with the uniform channel above. Repeating the original d=3 +Z configuration reproduced the same 384 output bits.

| State | Wrong with original DEM | Wrong with uniform CX+CZ DEM | Wrong → correct | Correct → wrong |
| --- | ---: | ---: | ---: | ---: |
| d=3, +Z | 70 | 72 | 31 | 33 |
| d=3, +X | 62 | 60 | 33 | 31 |
| d=5, +Z | 117 | 123 | 62 | 68 |

The new DEM changed many individual decisions. It repaired roughly as many as it spoiled. These runs give no evidence that broadening the Pauli entangler model alone closes the full-alpha gap. They also give no reason to change the detector definitions for the tested uniform channel. Full-alpha detector correlations and the effect of a persistent leaked carrier on later rounds remain unmeasured here.

## Calibration decision and next measurement

Keep the example's independent-CX model labeled as its own simulation model. The uniform CX+CZ variant in the temporary driver is a validated common reference for +Z memory at d=3 and 5. Adopting it as a Helios-alpha calibration would leave out the process that changed the direction of distance scaling in the leakage intervention.

Before interpreting the baseline as a reproduction, trace the physical ion assigned to each data role across three lowered extraction rounds and verify when each ion is measured and reset. Then check whether the installed Selene configuration models the experimental repump timing and residual leakage. The installed model documents leakage assumptions inherited from H1/H2 in `pecos_selene/error_models/named.py:14`. The present runs establish sensitivity to those assumptions. They leave the effective leakage lifetime on the paper’s repumped Helios system unverified.

Once the physical schedule is verified, the paper provides a measurement independent of the logical error rate for checking the simulation. Hold the decoder fixed and compare detector correlations across rounds. In the distance-7 hardware data, detectors in round 10 correlated appreciably only with detectors in the same and adjacent rounds. [Paper, Figure 4b](https://arxiv.org/html/2610.24077v1#S1.F4)

## Reproducing the memory controls on this host

The calibration code, captured bitcode/YAML and per-shot Selene outputs are under `/tmp/colour-memory-calibration-Sq34hA1u`. The directory is temporary. The commands below use the local CUDA-Q build, loopback mock and installed CUDA-QX GPU decoder. These runs used zero remote Quantinuum credits.

```bash
source /tmp/colour-memory-calibration-Sq34hA1u/env.sh
unset CUDAQ_COLOUR_SELENE_PORT
python3 "$cal/capture.py" cx-3-Z cx-3-X cx-5-Z uniform-3-Z uniform-3-X uniform-5-Z
python3 "$cal/ablate.py" cx-3-Z full no_idle idle_only p2_only full_leak_to_depol --shots 256 --seed 764001
python3 "$cal/ablate.py" cx-5-Z full no_idle idle_only p2_only full_leak_to_depol --shots 256 --seed 764001
python3 "$cal/local_sites.py" 3 2048
python3 "$cal/alternate.py" 3 Z 16384 830001
python3 "$cal/ablate.py" cx-3-Z uniform --decoder uniform-3-Z --shots 2048 --seed 830001
python3 "$cal/batch.py" 5 --batch 128 --total 1024
python3 "$cal/ablate.py" cx-5-Z full --shots 384 --seed 970401
python3 "$cal/ablate.py" cx-5-Z full --decoder uniform-5-Z --shots 384 --seed 970401
```

The distance-5 uniform Selene count pools eight 128-shot batches with distinct seeds from 840001 through 910001 in increments of 10000. Their wrong-sign counts were 0, 0, 0, 2, 0, 0, 0, 2. Some larger or concurrent attempts returned fewer decoded bits than requested. Incomplete attempts were excluded. The accepted distance-5 uniform batches and decoder-only comparisons cover their full stated shot counts. The scratch driver checks the result stream and GPU request counts (45 requests and one result-bearing reply per shot for this 20-round circuit). Run `python3 "$cal/summarize.py"` to verify the saved shot vectors and QIR/YAML hashes and recompute the matched-channel intervals.
