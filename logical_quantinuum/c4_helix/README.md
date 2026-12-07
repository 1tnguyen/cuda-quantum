# C₄-Helix experiments on the CUDA-Q Logical branch

Berthusen et al. ran three experiments on the 98-qubit Quantinuum Helios. This directory reconstructs all three from CUDA-Q kernels. It also includes the two-block comparison from the simulation appendix. The reports give the shots, failures, decoder and circuit assumptions behind each comparison. The local quantum-circuit runs used the CPU Stim simulator. [Paper and figures](https://arxiv.org/pdf/2609.03194) · [Author source and figures](https://arxiv.org/src/2609.03194)

| Paper | CUDA-Q kernel | Local result and comparison |
|---|---|---|
| Fig. 1, memory at two code distances | [memory/run.py](memory/run.py) | [Memory report](memory/REPORT.md) |
| Fig. 2 and Figs. 12–13, uniform two-logical-qubit Clifford RB with adaptive QEC | [clifford_rb/run.py](clifford_rb/run.py) | [RB report](clifford_rb/REPORT.md) |
| Fig. 3, surface-code to C₄-Helix GHZ and unencoded control | [ghz/run.py](ghz/run.py) | [GHZ report](ghz/REPORT.md) |
| Fig. 7, random Clifford compilation costs | [compilation_cost/run.py](compilation_cost/run.py) | [Compilation-cost report](compilation_cost/REPORT.md) |
| Fig. 14, six homomorphic or transversal CNOTs with interleaved QEC | [interblock/run.py](interblock/run.py) | [Interblock report](interblock/REPORT.md) |

The compiler also reproduces the Appendix A distribution of native phase gates across all 720 two-qubit symplectic Cliffords. Fig. 6 describes other interblock gate constructions. The proposed non-Clifford protocol in Fig. 9 and the larger code constructions in Appendix B are outside the hardware comparisons here. The rare-event power laws in Figs. 11–14 require much larger ensembles than the runs reported here. [Appendices A–C](https://arxiv.org/pdf/2609.03194)

## Run from the repository root

Use this branch's built Python bindings, Quake plugin, Stim target, CUDA-Q Logical, CUDA-Q EDEM and CUDA-Q QEC. The existing Quantinuum example device helper imports the latter two. The following setup matches the local build and installation paths used here.

```bash
export PATH="$PWD/build/bin:$HOME/.cudaqx/bin:$HOME/.cudaq/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/build/lib:$HOME/.cudaqx/lib:$HOME/.cudaq/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/build/python:$PWD/build/edem/python/Release:$HOME/.cudaqx:$HOME/.cudaq:$HOME/.cudaq/lib/python3.12/site-packages:${PYTHONPATH:-}"
export QLX_QUAKE_PLUGIN_LIB="$PWD/build/lib/libqlx-quake-plugin.so"
export OMP_NUM_THREADS=1
python3 -m pip install 'stim==1.16.0' 'numpy==2.2.6' 'scipy==1.17.1' 'tesseract-decoder==0.1.1.dev20261117025421'
# Optional for --gamma. Requires a C++17 compiler and Python development headers.
python3 -m pip install 'git+https://github.com/aleverrier/frontier.git@5d5a60968182eb17cdc12c5ac1949732ead0905b'

python3 -m logical_quantinuum.c4_helix.memory.run --distance 3 --rounds 2 --p 0 --shots 16
python3 -m logical_quantinuum.c4_helix.clifford_rb.run --adaptive --lengths 5 --shots 4
python3 -m logical_quantinuum.c4_helix.ghz.run --shots 64
python3 -m logical_quantinuum.c4_helix.interblock.run --shots 32
python3 -m logical_quantinuum.c4_helix.compilation_cost.run --widths 2 10 --circuits 2
python3 -m pytest -q logical_quantinuum/c4_helix/tests
```

The memory kernel returns two logical measurements per shot. CUDA-Q Logical packs both qubits into one Helix block, selects the QEC gadgets and uses their detector contracts to build the decoder model. The selected program runs on the local Stim target with GPU decoding. The optional artifact directory contains the imported kernel, encoded and physical programs, composed DEM and decoder configuration. See `memory/run.py` and `memory/REPORT.md`.

## Other experiments

The GHZ, RB and interblock examples print JSON. The reports give the shot counts and seeds for each comparison. This checkout was based on commit 9aaeca2434 of tnguyen/logical-quantinuum with its local Quake idle and logical-lowering changes. Add `--artifact-dir /tmp/helix-artifacts` to save each sampled circuit’s lowered adaptive-profile QIR (`.ll`), annotated physical Stim circuit (`.stim`), and matching decoder model (`.dem`) for each basis, circuit or observed branch. Fixed circuits and realized adaptive paths also export the simulator Quake with its explicit noise operations and a `*-records.npz` file alongside each DEM. Its two Boolean arrays, `detectors` and `observables`, have one row per shot. A decoder consumes the detector array. The observable array scores its predictions. Replaying the saved rows permits paired comparisons across decoders without rerunning the quantum program. Adaptive RB exports the QIR of the full conditional program. Use separate directories when changing noise, seed or RB mode. Add `--gamma 0` to select Frontier without a positive gap cutoff, or `--gamma 3.9 --beam 256` to apply a threshold. The Frontier checkout used here ran with its native extension built. [Frontier source](https://github.com/aleverrier/frontier/tree/5d5a60968182eb17cdc12c5ac1949732ead0905b)

## What executes

1. Each of these other experiments’ `run.py` defines an ordinary `@cudaq.kernel`. The entry point compiles and specializes it with `cudaq.compile` for the Clifford+T target and imports its Quake into Logical with `cql.compiler.import_quake`. Logical wire identities, gate direction, idle boundaries and terminal measurement bases come from that import. [Fabric adapter](fabric.py)
2. The example scheduler maps the imported slots to blocks with one or two logical qubits. It creates CUDA-Q Logical gadgets for the physical operations, allocates carriers, and compiles the composed experiment with the physical pipeline. A leading H on a zero-state wire can be absorbed into preparation of a logical plus state. Code permutations change the carrier map in software. [Scheduling](experiment.py) · [Codes and logical operators](codes.py) · [Physical realizations](gadgets.py)
3. Fixed circuits execute their ideal Logical physical programs with `cudaq.run` and check the returned bits against the projected detector and observable parities. Their noisy copies carry explicit CUDA-Q `apply_noise` calls and run on the Stim target. Adaptive RB uses the same scheduled operations inside a CUDA-Q kernel with measurement-dependent control flow. It verifies each decision from the returned measurements and assembles the corresponding path's circuit. For every fixed circuit and visited path, the CUDA-Q DEM must agree with the Stim DEM to absolute tolerance 10⁻¹². Decoding an ensemble of adaptive paths requires offline dispatch given the single-configuration CUDA-QX interface. [Physical noise](noise.py) · [Conditional trajectory](clifford_rb/trajectory.py) · [Decoder](statistics.py)
4. Projective initialization gives random stabilizer signs. The decoder consumes parities that cancel those signs, including differences of successive checks where available. Logical witnesses are built separately from the final data. An error is counted if any decoded witness disagrees with the ideal kernel. The reported raw count omits the decoder correction but includes the known ideal preparation frame. [Detector construction](statistics.py)

The physical QIR contains ideal operations and feedback intended for a target device. The simulator Quake, annotated Stim files and DEMs include the noise assumptions. QIR measurement calls and Stim record widths are checked on fixed paths. The conditional RB QIR contains a branch per adaptive round.

## Noise in the GHZ, RB and interblock comparisons

At the nominal scale `--p .001`, the GHZ, interblock and RB comparisons use the following probabilities. A change of schedule changes the number and location of the same physical channels. [Quantinuum hardware specifications](https://docs.quantinuum.com/systems/_static/assets/data_sheets/Quantinuum%20Helios%20Product%20Data%20Sheet.pdf)

| Modeled operation or exposure | Probability and placement |
|---|---|
| Single-qubit Clifford | Uniform nonidentity Pauli with probability 3.75 × 10⁻⁵ after the gate |
| Effective CX or CZ | Uniform nonidentity two-qubit Pauli with probability 9.875 × 10⁻⁴ after the entangler |
| Reset and readout | X flip with probability 1.65 × 10⁻⁴ after reset and before measurement, separately |
| Waiting ion | Z with probability 1.7 × 10⁻⁵ per idle carrier-slot |
| Spectator during mid-circuit readout | Uniform nonidentity Pauli with probability 5 × 10⁻⁵ per exposure |
| Resource constraints | 98 carriers, eight operation zones, up to four simultaneous entanglers |

Slots represent the dependencies of the reconstructed physical gates. They have no assigned duration in seconds. CUDA-Q Logical carrier permutations consume zero slots. RB waits for an inner-syndrome decision before issuing that branch's gates. There is no separately calibrated classical latency. The model approximates native gate decomposition and transport through effective gates and waits, and uses independent Pauli channels. Leakage persistence, zone-specific errors and correlated transport noise would require additional calibration. [Helios component characterization](https://www.nature.com/articles/s41586-026-10676-4) · [Source circuit and device details](https://arxiv.org/pdf/2609.03194)

Hardware reports use an independent detector basis and whole-shot Tesseract with a larger-queue retry for flagged syndromes and a syndrome-consistent fallback. `--gamma` selects Frontier and reports accepted and unresolved counts. The paper used Frontier. For the paper's generic simulation curves only, `--noise-profile appendix` selects its separate regime with two-qubit, preparation and measurement probabilities p, one-qubit and idle probabilities p/10, and unrestricted parallelism. Every experiment has access to this same explicit alternative. Figure 7 evaluates compilation depth × data qubits and requires no stochastic model. [Decoder](memory/decoder.py) · [Paper, Appendix C](https://arxiv.org/pdf/2609.03194)

## Results for the other experiments

| Measured endpoint | CUDA-Q with nominal Helios noise | Paper |
|---|---:|---:|
| Three-logical-qubit GHZ, fidelity lower bound | 99.956% | 99.925% |
| Bare parallel GHZ, exact DEM Z / X mismatch | 0.214% / 0.253% | 0.209% / 0.253% |
| Encoded RB, error per Clifford | 0 failures in 1,044 Frontier-decoded shots, conditional 95% upper bound 5.65 × 10⁻⁴ | 2.8 × 10⁻⁴ |
| Bare RB, error per Clifford | 1.446 × 10⁻³ | about 1.2 × 10⁻³ |

The encoded RB gate saving can be tested on the same signed Clifford sequence. With seven adaptive decisions at length five, 1,024 shots used 822.2 two-qubit gates per shot on average, compared with 1,294 under fixed extraction. This cuts whole-circuit entanglers by 36.5%. Waiting carrier-slots drop only 2.6% (16,378 to 15,959), while spectator–readout exposures fall 33.2% (15,279 to 10,207). The feedback barrier keeps some carriers waiting even when the branch is short. The paper reports about 33% per phase gadget. Decoding the same 200 fixed-extraction shots gave seven logical errors with Tesseract and zero with Frontier (beam 2,048, gap zero). Circuit choice, schedule and decoding therefore remain measurable sources of differences at fixed physical noise. [Memory](memory/REPORT.md) · [GHZ](ghz/REPORT.md) · [RB rates, intervals and sampling procedure](clifford_rb/REPORT.md)

On bare RB the full DEM predicts 1.433 × 10⁻³ per Clifford. Removing idle noise alone gives 1.415 × 10⁻³, while removing the errors assigned to single-qubit gates gives 1.266 × 10⁻³. The effective gate decomposition matters more than idle calibration for this residual. [Bare RB channel comparison](clifford_rb/REPORT.md)

The six-layer interblock comparison in Fig. 14 is a simulation in the paper. Its two-column fault check explains which preparations and extraction circuits can support the reported near-cubic suppression under an ideal decoder. [Interblock results](interblock/REPORT.md)

## Which faults the detector record can resolve

A syndrome collision between two explanations with different logical outputs limits even an optimal decoder. For a saved flat DEM, the checker compares every empty, one-column and two-column explanation. It verifies candidate collisions against the full detector bit vectors and returns the two lists of zero-based error-column indices and the XOR of their logical masks. For a collision, it also gives a lower bound on block failure from the prior probabilities of the colliding columns. A null result establishes distinguishability through two DEM columns for that circuit and its specified witnesses. It gives no failure probability or guarantee at higher orders. [Fault checker](interblock/check_faults.py)

The optional `--flagged-preparation` uses both inner ancillas when preparing the distance-six Helix. Mixed-code circuits also accept `--surface-flags` to flag propagated ancilla faults on weight-four surface checks. The six-layer Fig. 14 runner enables both by default to distinguish all one- and two-column logical Z effects. Its reference schedule is available with `--no-flagged-preparation --no-surface-flags`. GHZ and RB use the memory preparation by default. Changing a check modifies the physical program and its record while retaining the same QPU channels. For example, to reproduce the six-layer check:

```bash
python3 -m logical_quantinuum.c4_helix.interblock.run --flagged-preparation --surface-flags --shots 128 --workers 4 --artifact-dir /tmp/helix-six-layer
python3 -m logical_quantinuum.c4_helix.interblock.check_faults /tmp/helix-six-layer/{homomorphic,transversal}.dem
```
