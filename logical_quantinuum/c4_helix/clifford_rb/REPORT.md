# Two-logical-qubit randomized benchmarking

Fig. 2 benchmarks a signed two-qubit Clifford followed eventually by the inverse of the full sequence. Both decoded Z bits should return to zero. The experiment supplies each sampled Clifford as a separate gate list to the same CUDA-Q kernel. Quake-to-Logical lowering feeds a lookup-table compiler for the [[20,2,6]] block. The compiler minimizes flagged global phase gadgets and then total word length. Across all 720 symplectic Cliffords the counts requiring zero through three phase gadgets are **36, 324, 324 and 36**, as in Appendix A. Encoded Choi tests verify the signed action of all five native generators. [Kernel](run.py) · [Compiler](compiler.py) · [Verification](../tests/test_helix.py) · [Berthusen et al., Fig. 2](https://arxiv.org/pdf/2609.03194)

## Hardware comparison at the memory calibration

With the physical rates fixed by the memory experiment, Frontier recovered all 1,044 shots at the three hardware lengths. The published Helios rate lies within the conditional confidence bound below. The table shows the dependence on the whole-shot decoder.

These runs use the shared Helios channels, an independent detector basis and whole-shot Tesseract retries. Each row fixes one randomly drawn Clifford sequence and samples its physical noise and branch decisions. The lengths include the inverse. All shots enter the failure count.

| Length | QEC rounds | Full branches / decisions | Distinct paths | Raw / Tesseract / Frontier failures | Shots | Mean adaptive / fixed two-qubit gates |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 7 | 1,062/7,168 | 79 | 413 / 21 / 0 | 1,024 | 822.2 / 1,294 |
| 7 | 9 | 16/108 | 7 | 6 / 0 / 0 | 12 | 1,035.3 / 1,642 |
| 13 | 16 | 24/128 | 8 | 6 / 1 / 0 | 8 | 1,852.0 / 2,860 |

The paper's fit is `P(fail | m) = [1 − (1 − 2ε)^m]/2`. Applied to these three sequences, it gives **0.00422 per Clifford** (approximate 95% profile-likelihood interval 0.0027–0.0063, conditional on the chosen sequences). Helios reports **2.8 × 10⁻⁴**, interval **1.2–3.8 × 10⁻⁴**, with a fresh circuit for each shot and Frontier decoding. The local fit weights the length-five circuit most heavily. Its 1,024-shot ensemble samples the noisy CUDA-Q conditional kernel once, groups the records by their seven branch bits, and scores each group against its cross-validated path DEM. Tesseract scoring can be sharded into batches of 16 records without redrawing a shot. Its interval omits between-sequence uncertainty. [Run records](results.json) · [Paper, Fig. 2](https://arxiv.org/pdf/2609.03194)

A separate fresh-sequence-per-shot check at lengths 5, 7 and 13 produced 0/4, 0/4, 0/4 decoded failures, respectively. This checks the paper's sampling procedure over twelve independent circuits. Its statistical reach is limited. In the paired length-five fixed-extraction control, 7/200 shots failed, 45 required decoder retries and 11 exhausted both queue orders. All seven failures fell in those eleven fallback shots. On the exact same 200 fixed-extraction shots, Frontier at beam 2,048 and gap zero recovered all 200, including the seven Tesseract failures. Both decoders saw the same 102 raw failures. This paired comparison isolates the decoder's contribution for that schedule.

Frontier at beam 2,048 and zero gap gave **0/1024, 0/12, 0/8** failures at lengths 5, 7 and 13, respectively. The unresolved counts were 0, 0, 0. The conditional maximum-likelihood estimate is zero. The exact one-sided 95% upper bound on ε is 0.000565, obtained by setting the probability of observing no failures over the three lengths to 0.05. The precision is insufficient to resolve the Helios error rate. [Frontier controls](results.json)

Of the 21 Tesseract failures at length five, 17 occurred after both queue orders exhausted their search. Frontier resolved all 21 on the same syndromes. Across 420 shots taking only short branches both decoders succeeded. Each of the observed Tesseract failures had at least two full branches. The branch table below gives the denominators.

## How feedback changes physical exposure

Each flagged global phase gadget is followed by the ten inner X/Z checks. The measured signs are interpreted in the preparation frame. A trigger selects all ten upper checks. Otherwise two targeted upper X checks are sufficient for the dangerous fault supports in the paper's decision tree. The next physical window begins once the inner results are ready. Carriers accumulate idle dephasing and readout exposure through that boundary. The CUDA-Q conditional simulator applies noise at the selected operations, then the analysis recomputes the branch predicate from the raw records. [Conditional CUDA-Q execution](trajectory.py) · [Path-specific whole-shot decoder](adaptive.py) · [Logical feedback and QIR](runtime.py)

Across all 1,024 length-five shots, adaptive extraction averaged **822.2 entanglers, 377.8 schedule slots, 15,959.4 waiting carrier-slots and 10,207.1 spectator–readout exposures**. The reductions relative to fixed extraction were **36.5%, 15.1%, 2.6% and 33.2%** respectively. The feedback barrier leaves substantially more idle exposure than an estimate based only on the entangler count would suggest.

For the independently exported 32-shot length-five schedule, the shots averaged 374.9 occupied schedule slots along the critical path and 219.0 mid-circuit measurements, compared with 445 slots and 357 measurements for fixed extraction. Their two-qubit gate saving was 37.3%. The paper reports about 33% fewer entanglers per phase gadget and 23% shorter shots. Our counts include preparation and readout, and unit slots have no calibrated wall-clock duration.

The adaptive circuit accumulated 15,849.0 waiting carrier-slots and 10,037.4 spectator–readout exposures per shot, compared with 16,378 and 15,279 for fixed extraction. The reductions in waits (3.2%) and readout exposures (34.3%) differ because the branch is a synchronization point. Those 32 shots visited 14 paths. The all-short path gave 189 independent detectors and 3,604 DEM error terms. The observed path with four full branches gave 317 detectors and 6,448 terms. On each of these 14 DEMs every single fault affecting a logical witness produced a detector signal, and faults yielding the same syndrome agreed on the logical flip. This tests single-fault coverage. Higher fault orders and finite decoder search still contribute. Each observed path gets its own CUDA-Q DEM, cross-checked against Stim. The runner verifies by binary elimination that every inner-trigger parity lies in the span of the decoder's detector record. Once that record is given, the branch choice supplies no further independent evidence about the logical class. A single decoder configuration for the full ensemble would have to support differing detector records and fault priors. The accounting here dispatches paths offline. [Adaptive decoder](adaptive.py)

For the all-short length-five DEM, columns (2568, 3188) and (2567, 3241) give the same syndrome and opposite second logical outputs. Flagged preparation adds five measurement bits but leaves another indistinguishable pair in the corresponding DEM. With that preparation, 1/16 shots failed, and that shot exhausted the decoder's two queue orders. There were eight realized paths. These checks distinguish losses of syndrome information from losses due to finite decoding. [Two-fault checker](../interblock/check_faults.py) · [Flagged schedule](../gadgets.py)

For the eight length-13 shots, Tesseract's one failure occurred on the five-full-branch path (565 detectors). Its retry returned a syndrome-consistent correction in the wrong logical class. A Frontier replay of the same eight raw records and path DEMs at beam 2,048 recovered all eight logical outputs with zero gap threshold. This paired result establishes a decoder contribution on that particular shot. [Per-decoder results](results.json)

At length five, the two decoders saw exactly the same 1,024 trajectories. Conditioning on full branches also conditions on earlier syndrome triggers. A higher conditional failure rate in one row cannot by itself be attributed to executing the upper checks.

| Full branches out of seven | Shots | Raw failures | Tesseract failures | Frontier failures |
|---:|---:|---:|---:|---:|
| 0 | 420 | 12 | 0 | 0 |
| 1 | 302 | 181 | 0 | 0 |
| 2 | 182 | 132 | 3 | 0 |
| 3 | 90 | 65 | 10 | 0 |
| 4 | 26 | 21 | 8 | 0 |
| 5 | 2 | 1 | 0 | 0 |
| 6 | 2 | 1 | 0 | 0 |

## Unencoded control

The bare lowering compiles the same signed Clifford task with minimum CX count. The number of entanglers across the uniform group averages 1.5 per Clifford. H, S, residual Paulis and the directed CX operations receive the same rates as in encoded execution. Across 16 circuits per length and 2,000 shots per circuit, lengths 5, 7 and 13 gave respectively **230, 300 and 612 failures out of 32,000**. The fitted ε is **1.446 × 10⁻³** (conditional 95% profile interval 1.363–1.532 × 10⁻³). Fitting the exact bare DEM probabilities for those same circuits gives **1.433 × 10⁻³**. The measured physical reference quoted in Fig. 2 is about **1.2 × 10⁻³**. This residual persists after eliminating Monte Carlo noise for the sampled gate sequences. Our effective Clifford decomposition, SPAM, idle slots and fit assumptions enter this number. [Compilation and native operations](compiler.py) · [Helios component characterization](https://www.nature.com/articles/s41586-026-10676-4)

On those same **48 physical gate sequences**, exact DEM integration gives the following sensitivity. Keeping the original gate schedule and omitting idle Z alone gives **1.415 × 10⁻³** per Clifford. Omitting reset/readout flips alone gives **1.353 × 10⁻³**. Omitting single-qubit gate errors alone gives **1.266 × 10⁻³**. Keeping entangler errors alone gives **1.169 × 10⁻³**. Removing the entire idle contribution closes only about 7% of the full-model difference from the published 1.2 × 10⁻³. The cost assigned to the chosen H/S/Pauli decomposition has a larger effect on this physical control. These are counterfactuals on fixed sequences. The reference prediction for all experiments continues to use every channel. [Exact component comparison](bare_components.py) · [Channel results](results.json)

## Appendix simulation controls

The following runs use the paper's explicit generic Appendix C profile. At p = 0.0001, the fixed length-seven control had 0/200 decoded failures. At the same length and noise, Frontier with gap 3.9 and beam 256 retained all 8 adaptive shots, with 0 failures. Those counts exercise Fig. 12's low-noise and confidence-gap procedure.

| Appendix p | Length-five full branches / 112 | Mean two-qubit gates, adaptive | Adaptive failures / 16 | Fixed failures / 32 |
|---:|---:|---:|---:|---:|
| 0.0005 | 9 | 769.0 | 0 | 0 |
| 0.001 | 17 | 825.0 | 1 | 3 |

Fig. 13 fits a shared SPAM offset across adaptive and fixed curves at several lengths and reports 1.5× and 1.8× error suppression at p = 0.001 and 0.0005. The single-length comparison measures gate pruning and block outcomes. Resolving the reported suppression factors requires more independent sequences, lengths and failures. [Appendix C and Figs. 12–13](https://arxiv.org/pdf/2609.03194)

```bash
R=logical_quantinuum.c4_helix.clifford_rb.run
python3 -m "$R" --adaptive --lengths 5 --shots 1024 --workers 5
python3 -m "$R" --adaptive --lengths 7 --shots 12
python3 -m "$R" --adaptive --lengths 13 --shots 8
python3 -m "$R" --adaptive --lengths 5 --shots 1024 --gamma 0 --beam 2048 --workers 4
python3 -m "$R" --adaptive --lengths 7 --shots 12 --gamma 0 --beam 2048
python3 -m "$R" --adaptive --lengths 13 --shots 8 --gamma 0 --beam 2048
python3 -m "$R" --adaptive --flagged-preparation --lengths 5 --shots 16
python3 -m "$R" --adaptive --lengths 5 --shots 32
python3 -m "$R" --fixed --lengths 5 --shots 200 --workers 6
python3 -m "$R" --fixed --lengths 5 --shots 200 --gamma 0 --beam 2048 --workers 3
python3 -m "$R" --bare --lengths 5 7 13 --sequences 16 --shots 2000 --artifact-dir /tmp/helix-bare-rb
python3 -m logical_quantinuum.c4_helix.clifford_rb.bare_components /tmp/helix-bare-rb
for m in 5 7 13; do
  python3 -m "$R" --adaptive --lengths "$m" --sequences 4 --shots 1 --seed 960731
done
for p in .001 .0005; do
  python3 -m "$R" --noise-profile appendix --adaptive --lengths 5 --shots 16 --p "$p"
  python3 -m "$R" --noise-profile appendix --fixed --lengths 5 --shots 32 --p "$p"
done
python3 -m "$R" --noise-profile appendix --fixed --lengths 7 --shots 200 --p .0001
python3 -m "$R" --noise-profile appendix --adaptive --lengths 7 --shots 8 --p .0001 --gamma 3.9 --beam 256
```
