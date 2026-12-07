# Logical state teleportation

Run from the repository root with the [colour-code environment](../README.md#run-locally).

```bash
python3 logical_quantinuum/colour_code/teleport/run.py
```

The default starts a private Selene Helios-alpha mock with leakage as depolarization and saves `colour_code_teleport.png` beside the kernel. It runs the same teleportation kernel on three bare qubits and on three distance-3 colour-code patches, with 2,048 shots per input and encoding. The plot compares receiver sign errors and the four Bell measurement outcomes. Pass `--p 0` for ideal shots. Three patches occupy 39 carriers at distance 3. Distance 5 uses 111 carriers and can run with `--target local --distance 5`.

## Follow one shot

1. In `run.py`, `teleport` prepares the input on A and a Bell pair on B and C. It applies CX from A to B and H to A, then measures A and B in Z.
2. In the encoded run, the kernel applies the two CUDA-QX correction bits to the measured Bell parities while C is live. The kernel applies X to C when B's bit is one and Z to C when A's bit is one.
   In the bare run the two physical measurement bits drive the same gates directly.
3. The kernel rotates the verification basis into X, reads C and returns all three bits. The receiver succeeds when its sign matches the prepared input. The two Bell bits should be uniformly distributed for every input.

The physical circuit uses the shared preparation, transversal gates and destructive readout gadgets. It has no additional syndrome-extraction rounds between logical gates. The patch construction follows Lavasani et al. The teleportation plot compares with the ideal Bell outcome distribution. [Colour-code reference](https://arxiv.org/html/2610.24077v1)

## In-shot decoder models

The common `configure_decoder` in `../architecture.py` composes the selected gadget EDEMs for each Bell history under the selected decoder noise model. Session 0 sees the records through measurement of A and B. The kernel reads the two-bit correction mask once and XORs each flip into its raw Bell parity before the conditional gates. The selected receiver session receives those same raw records plus C's destructive readout. Both sessions use the CUDA-QX relay BP + OSD settings shared with memory, Bell and RB.

A sender readout error can change the Pauli applied to C. For a Z verification, an incorrect B bit reverses the sign through the conditional X. For X verification, an incorrect A bit reverses it through the conditional Z. Either can reverse a Y sign. The final decoder estimates one flip for the joint observable in each verification basis. The kernel applies that flip to its raw parity. Lowercase letters in the last column are the decoded bits actually used for the physical gates.

| Verification basis | Raw parity computed in the kernel | Compiler returns as receiver sign |
| --- | --- | --- |
| Z | B ⊕ C | decoded parity ⊕ b |
| X | A ⊕ C | decoded parity ⊕ a |
| Y | A ⊕ B ⊕ C | decoded parity ⊕ a ⊕ b |

CUDA-Q Logical propagates the measured control bits through the intervening Clifford gates into the receiver basis. It XORs the corresponding observable rows of the gadget DEM and combines their raw measurement supports. A fault that flips two constituents cancels in the joint observable. The compiler-generated final XOR removes the Bell bits already applied physically. Positive and negative inputs in a given basis produce identical decoder configurations. The prepared sign is used to score the returned bit. The plotted quantity is the logical sign error after destructive verification. It includes the additional information obtained when C is measured.

Each taken feedback gate acts transversally on the receiver and contributes its gadget EDEM. The Quantinuum circuit-level prior gives each executed single-qubit gate a depolarizing channel. At distance 3 the zero-, one- and two-correction paths give three distinct receiver configurations. X alone and Z alone share a configuration under the symmetric Pauli prior. The local CX-only sample yields one receiver configuration for all four outcomes.

## Plotted Selene run

The saved plot predates the circuit-level decoder prior and uses the CX-only decoder prior. It uses 8,192 shots per signed input per encoding, with the default Helios-alpha leakage-as-depolarization setting. To run the current decoder at this shot budget, run the following from the repository root.

```bash
python3 logical_quantinuum/colour_code/teleport/run.py --target selene --shots 8192
```

| Input | Bare failures | Distance-3 failures |
| --- | ---: | ---: |
| +Z | 16 | 8 |
| −Z | 11 | 4 |
| +X | 21 | 15 |
| −X | 12 | 11 |
| +Y | 22 | 17 |
| −Y | 22 | 15 |
| **All inputs** | **104 / 49,152** | **70 / 49,152** |

Pooled sign error and 95% Wilson intervals were 0.212% (0.175–0.256%) bare and 0.142% (0.113–0.180%) encoded. The encoded-to-bare risk ratio was 0.67 (approximate 95% interval 0.50–0.91). The X and Y intervals for their individual risk ratios each include 1. The plot shows intervals per input and the observed frequencies of the four sender outcomes. Selene samples fresh noise on each ordinary run. The Bell example measures a different observable, ZZ parity of a prepared pair, and saw 6 failures in 16,384 distance-3 shots. Teleportation adds a patch, a logical CX, two live controls and verification in three bases.

## Checking the receiver correction

- **Selene before and after.** The previous independent receiver estimate gave 120 / 12,288 failures. Repeating the original shot budget with the joint observable gave 19 / 12,288. The corresponding bare counts were 26 and 24. These are independently sampled runs.
- **Matched fault trajectories.** Local CUDA-Q Stim ran both versions on the same 24,576 seeded shots with the shared independent-CX model. Every shot returned identical sender bits across implementations. Receiver errors fell from 122 to 11. 3 shots failed in both. Both passes used in-shot CUDA-QX decoding.
- **Fault injections.** On four selected sender readout faults, tests check both the returned Bell bits and the verified sign. Two defects that the early decoder leaves uncorrected are recovered at final readout. Disabling both decoder correction outputs gives the wrong sign on every injected shot. Ideal runs verified all six states and exercised all four branches on Selene at distance 3 and local Stim at distance 5.
- **Decoder-model limit.** Exact enumeration of the distance-3 independent-CX DEM gives optimal final sign errors of 0.01294%, 0.01554% and 0.02803% in Z, X and Y at the default CX probability. Reducing that probability tenfold reduces these model predictions by about 100-fold. These are model predictions. The plotted data use the online GPU decoder and the full Selene noise model.
- **Selene noise control on +Y.** On 8,192 encoded shots per setting, at fixed Selene seed 819223, full Helios-alpha produced 21 failures. Setting both time-dependent idle rates to zero gave 16. Keeping only the native two-qubit noise channel gave 12. All three runs used leakage as depolarization, the same gadget DEM, and the same online decoder. One basis and seed do not identify a unique mechanism for every residual error.
