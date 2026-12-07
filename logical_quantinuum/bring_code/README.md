# Bring’s code on CUDA-Q

These four examples implement the origami mirror, port T–T† mirror, weight-eight Pauli rotation and Toffoli truth table of Brown et al. The strongest hardware comparison is the origami experiment. The adaptive experiments have physical Clifford-proxy or ideal logical results, as identified below. All measured values in this report were obtained locally. [Paper, Figs. 3–7 and Appendices A–D](https://arxiv.org/html/2612.02257v1)

## Run the examples

From the repository root, use the Python bindings built from this branch and the CUDA-QX NVIDIA QLDPC decoder. The encoded Clifford runs require a visible CUDA GPU for decoding, even though the quantum simulator is Stim. The ideal reference uses the CPU. Python dependencies include Stim, NumPy, SciPy and Matplotlib.

```bash
export PYTHONPATH="$PWD:$PWD/build/python:$PWD/build/edem/python/Release:$HOME/.cudaq:$HOME/.cudaqx${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export CUDAQ_DEFAULT_SIMULATOR=stim
python3 logical_quantinuum/bring_code/origami/run.py --circuits 10 --shots 500
python3 logical_quantinuum/bring_code/t_mirror/run.py --mode proxy --shots 1000
python3 logical_quantinuum/bring_code/weight_eight/run.py --mode proxy --shots 5000
python3 logical_quantinuum/bring_code/toffoli/run.py --mode ideal --shots 128
python3 -m pytest -q logical_quantinuum/bring_code/tests
```

Each command above saves its comparison figure beside its `run.py`, except the tests. Origami uses shots **per random circuit**, weight-eight uses shots **per preparation/readout setting**, and Toffoli uses shots **per truth-table input**. To check the ideal T sign and coherence independently, run the T mirror or weight-eight script with `--mode ideal`. To check just the encoded Clifford circuit, use `--mode proxy --p 0` in those two scripts. At zero shot noise the decoder retains a nonzero reference prior so the same matrix layout can still be exercised.

## Shared QEC architecture

`architecture.py` defines one [[30,8,3]] CSS block, its 22 ancillas, the Steane resource and one noise probability. All four encoded programs use that architecture. The experiment scripts specify the native operations or phases, preparation/readout basis, decoder settings from Table 6 and how to score the resulting bits. The ideal reference implements the eight logical qubits and the port instrument separately, so it also checks the signs and branch semantics.

```text
+----------------------------+      +--------------------------------------+
| Experiment                 |----->| BringArchitecture                    |
| Native words, port phases, |      | CSS block, resource, gates, checks,  |
| basis, Table 6 BP settings |      | and entangler noise probability      |
+----------------------------+      +--------------------------------------+
                                                       |
                                                       v
                                    +--------------------------------------+
                                    | Compose a physical circuit and its  |
                                    | Clifford model for each live prefix |
                                    | and each complete branch            |
                                    +--------------------------------------+
                                         |                         |
                                         v                         v
                           +----------------------+     +---------------------+
                           | cudaq.run(encoded)   |     | CUDA-QX BP+OSD      |
                           | Measure physical ions|---->| H, D, O and priors  |
                           | Apply selected arm   |<----| Return corrections  |
                           +----------------------+     +---------------------+
```

* `gadgets.py` implements the signed native gates and full extraction. Automorphisms relabel carriers. The physical phase fold uses twelve CZs and six signed one-qubit phases. `surgery.py` implements the three-round reduced merge, split and flagged resource preparation. `adapter.py` checks the isolated instrument against 59 deterministic detector relations and the joint port measurement. The true resource preparation follows Figs. 2 and 3(b) of [Perlin et al.](https://arxiv.org/abs/2603.04584).
* `compiler.py` lowers open Clifford gadgets with CUDA-Q Logical, projects their physical instructions and builds a causal measurement history for each reachable query. `decoding.py` propagates the 15 possible Pauli faults at each two-qubit gate in the composed Clifford path. Columns give detector flips (`H`), logical flips (`O`) and priors. `D` maps the measurement record to detectors. True T paths use Clifford resource replacements for their decoder models, following the paper. The physical true-T kernel contains the actual flagged resource.
* `encoded_kernel.py` executes the physical gates and calls CUDA-QX **within the shot**. The corrected merge result selects which gates run next. A terminal model recovers the eight-bit output. Whole-path fault propagation and branching are implemented in this example directory. This is a limit on what the example demonstrates about the stock CUDA-Q Logical gadget DEM composer and automatic logical-kernel lowering.
* The shot simulator applies two-qubit depolarization with `p = 0.0012` after each CX, CZ or controlled H. All experiments use the same value. The model has ideal single-qubit gates, measurement, reset, idle periods and transport, and includes no leakage. The Clifford decoder uses matching entangler priors. Distinct Pauli errors at one site are mutually exclusive in the simulator. BP treats the resulting distinct fault columns as independent.

| Experiment | CUDA-QX models here | Paper, Table 6 |
|---|---|---|
| Origami | 1 final per circuit | 1 final per circuit |
| T mirror | 3 intermediate + 4 final | 6 intermediate + 4 final |
| Weight-eight | 1 intermediate + 2 final | 1 intermediate + 2 final |
| Toffoli | 127 intermediate + 128 final | 254 intermediate + 128 final, with an additional offline final pass |

The implementation defers Pauli-only corrections to the final measurement frame. It requests an intermediate correction when it needs to choose a physical arm. For Toffoli, the final models here use OSD order 300 directly. The paper used order 10 live and order 300 in its offline final pass. Timing and the effect of this change on noisy T paths have not been validated.

In the adaptive circuits the compiler also resets the *stabilizer signs* after a full round using conditional physical Paulis. The chosen Paulis flip individual checks and commute with all 16 logical representatives. They cost nothing in the local noise model. The origami circuit instead compares each measured check with its transported predecessor across gates. These conventions matter when comparing raw outputs or transferring the circuits to a backend with noisy single-qubit gates.

Appendix B.4 says the authors selected circuit-specific Pauli priors as decoder inference weights. It gives no per-fault vectors. Here the same physical noise law generates the prior for each circuit, so a decoder can have more accurate knowledge of the simulated faults than it would on hardware. The paper's detector firing rates and resource flags provide independent ways to test this modeling choice.

The reconstruction uses the ordered checks, signed gate actions, surgery tables and steering sequences in the paper. The public arXiv source includes Guppy interface fragments and figures. I did not find the full four submitted programs or their detector matrices in that archive.

## Results

**Origami mirror, Fig. 3.** Each depth uses ten random circuits and 500 shots per circuit. The paper also used ten circuits per depth. The random circuit draws can differ. The direction of both the raw and decoded survival curves agrees with hardware. The error bars in the figure are pooled-shot Wilson intervals. The individual dots show the additional variation between circuits.

| Forward depth | Local raw block survival | Local corrected block survival | Published raw | Published corrected |
|---|---:|---:|---:|---:|
| 1 | 82.02% | 99.26% | 82.73% | 99.26% |
| 3 | 59.88% | 97.20% | ≈53.85% | ≈95.78% |
| 5 | 38.08% | 93.56% | ≈32.23% | ≈94.16% |
| 7 | 22.90% | 89.68% | 20.9% | 90.85% |

The endpoints come from Sec. V.1. The two intermediate hardware values are approximate marker centers digitized from the vector figure in the arXiv source. The same extraction agrees with both published endpoints to rounding. All 20,000 local shots were accepted. Hardware retained 19,416 after leakage filtering.

![Measured origami block survival at four depths with hardware references](origami/origami.png)

**T–T† mirror, Fig. 4.** The encoded Clifford proxy gave 65.0% raw block agreement and 98.8% corrected agreement (988/1,000). The paper reports 92.1% corrected for its proxy and 83.5% for its true T mirror. Local corrected port and mean memory-bit agreement were 99.30% and 99.66%, compared with 95.8% and 97.6% for the hardware proxy. All four physical paths ran, with 276, 246, 237 and 241 shots. The noiseless logical reference passed 1,024/1,024 whole-block shots for each of the proxy and true T mirrors. The local proxy reproduces the ordering of memory, port and whole-block agreement. All 1,000 local shots were accepted. Hardware retained 966 proxy shots. A local physical measurement of the proxy-versus-T gap is still missing.

![Measured physical T-mirror Clifford proxy against hardware](t_mirror/t_mirror_proxy.png)

**Weight-eight rotation, Fig. 6.** The figure uses 5,000 encoded proxy shots per preparation/readout setting. Appendix B.3 randomizes L0 through L4 and fixes L5 through L7 to zero. This gives words 0 through 31 with L0 the least significant bit. The same local draw was reused in all four settings. The same-basis scores require all seven checks to pass. A mixed-basis proxy score tests one sign-aligned parity.

| Preparation and readout | Local raw pass | Local corrected pass | Hardware proxy |
|---|---:|---:|---:|
| ZZ | 2,078/5,000 | 4,959/5,000 (99.18%) | 90.2% |
| XX | 1,924/5,000 | 4,955/5,000 (99.10%) | 89.8% |
| ZX | 3,498/5,000 | 4,974/5,000 (99.48%) | 95.5% |
| XZ | 3,404/5,000 | 4,972/5,000 (99.44%) | 93.9% |

Mixed-basis proxy checks passed more often than same-basis checks. The pooled difference was **0.32 percentage points** locally (9,946 versus 9,914 passes in 10,000 shots per group, two-sided Fisher exact *p* = 0.0083). The equal-setting average of the published hardware values gives a **4.7-point** difference. The simulation resolves the direction, but substantially underestimates its size. The tiny ordering differences within each pair are unresolved. The full correction arm ran on 49.86% of local shots, against 49.05% of accepted hardware shots. The paper accepted 3,857/4,000 attempted proxy shots after leakage filtering.

At the original rate of `p = 0.001` and 1,000 shots per setting, corrected successes were 997, 996, 995 and 998. Those counts alone gave no clear basis ordering. Increasing to 5,000 shots at that rate gave 99.60%, 99.44%, 99.64% and 99.64%. The table above uses the single common rate determined from the independent origami detector statistic.

For the **true T** rotation the mixed-basis observable is a signed expectation, with ideal value 1/√2. The independent noiseless logical reference gave 0.695 (ZX) and 0.672 (XZ) from 512 shots each. Both same-basis settings passed 512/512. Hardware measured 0.629 and 0.668 for the two expectations. This checks the coherent rotation and its sign. It does not measure physical degradation.

![Measured physical weight-eight Clifford proxy for four settings](weight_eight/weight_eight_proxy.png)

**Toffoli, Fig. 7.** The ideal logical circuit returned the correct **whole eight-bit block on 1,024/1,024 shots**, 128 per truth-table input. All 128 seven-decision histories occurred. The encoded compiler built all 255 prefix and terminal models, with 1,149–1,569 detector rows and 32,645–42,361 fault columns across the 128 terminal paths. The path counts match Appendix C.1, with 37–44 full rounds and 27–48 reduced rounds. The paper reports 0.6% raw and 54.9% corrected whole-block agreement, and 64.6% corrected on the three active bits. The local figure is an ideal truth table. A physical noisy Toffoli rate remains unmeasured.

![Ideal logical Toffoli truth table with published active-qubit agreement](toffoli/toffoli_ideal.png)

## Investigating the discrepancies

1. **Syndrome order.** Running the X and Z circuits at the same Table 2 column produced random detector parities even at zero noise. The X and Z ancillas can interact through common data in inconsistent orders. Five conflict-free Z layers followed by five X layers preserve each check's listed interaction order. All 22 stabilizers then satisfy both the incoming and outgoing measurement flows. Related local Bring memory QASM uses the same ordering. Exact hardware interleaving for the four experiments was unavailable.
2. **Fault placement.** Stim can group adjacent instructions with the same gate name. Placing the channel after a group of overlapping CNOTs suppressed faults that should propagate through the second gate. The model now inserts faults after each individual entangler. A regression checks the joint detector/logical signature of a three-ion circuit.
3. **Conditional readout signs.** On a fixed Clifford continuation the port can carry a logical Z set by the raw merge parity XOR the chosen arm. Its effect on a terminal parity must travel through the remaining steering gates. Omitting it left some mixed-basis scores random in the fixed-path model, although noiseless same-basis tests passed. Including the term removed ambiguous first-order fault signatures for both terminal mixed-basis scores in an independent fault enumeration. Both arms now have an ideal deterministic test for the corresponding parity.
4. **Noise and resource flags.** An independent Stim run of the 40 origami circuits, 5,000 shots per circuit, gave 2.37% pooled pre-readout detector firing at `p = 0.001`. Increasing that single rate to `0.0012` gave 2.83%, close to the published measurement of 2.80%. The paper’s decoder model predicted 1.93%. The examples use `0.0012` for every experiment, chosen solely from detector firing. In an independent CUDA-Q noisy state-vector test of just the flagged resource at the shared `0.0012`, 31/1,000 T and 24/1,000 T† preparations raised a flag. Assuming independent preparations gives about a 5.4% chance of either flag in a two-resource mirror, versus 8.2% measured on hardware. These diagnostics identify measurable discrepancies before final decoding. They do not uniquely identify the missing noise channels. An exact hardware gate schedule, resource-flag locations and calibrated priors would help distinguish circuit and noise contributions.
5. **Physical non-Clifford execution.** The local Stim target runs the Clifford proxies. The encoded T circuit uses 52 ions and the experimental `--mode non-clifford` selects CUDA-Q's tensor-network target. A one-shot T-mirror probe did not return a result within 150 seconds, and no converged physical non-Clifford result is available. A separate local Selene mock check hit an adaptive-QIR verifier rejection on the kernel's instruction-array allocation before submission. Consequently the reported physical figures use local CUDA-Q Stim and CUDA-QX only.
