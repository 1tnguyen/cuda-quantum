# Random Clifford compilation cost

Fig. 7 estimates spacetime volume for random Clifford operators on 2 to 98 logical qubits. Its metric is compiled depth times the number of physical **data** qubits. Syndrome extraction and shot counts do not enter this metric. Here a seeded sampler draws a uniform signed symplectic basis, Stim synthesizes it as H/S/CX, and an ordinary CUDA-Q kernel executes those instructions. The analysis reads the gates back from Quake-to-Logical import and verifies their complete signed tableau against the sampled operator before assigning a cost. [Kernel and cost model](run.py) · [Paper, Fig. 7](https://arxiv.org/pdf/2609.03194)

For each architecture we schedule operations as early as their operands allow. Helix packs consecutive slots into [[20,2,6]] blocks, compiles gates local to each pair with the same 720-entry table used in RB, charges depth four for each global S, and charges two for each targeted interblock CNOT. Permutations and tracked Pauli corrections are free. Compatible one-qubit layers between global S gates are combined. The rotated distance-5 surface code uses 25 data qubits per slot and depth four for S or its inverse. For the color-code comparison we assumed a triangular distance-5 block with 19 data qubits per slot and depth-one transversal Cliffords. The authors did not provide their sampled operators or their minimal circuit synthesizer. Stim's elimination synthesis and our local cost rules can change both the depth and the ordering of the architectures.

A Fig. 7 depth layer has a different unit from a scheduled Helios slot. For example, a pair of [[20,2,6]] blocks implements its transversal layer with 20 physical CX operations. Four simultaneous entanglers require at least five hardware-model slots for those gates alone. Preparation, QEC, mid-circuit readout and waiting add exposure in the executed six-layer experiment. Its report gives the resulting counts. Width 98 in Fig. 7 means 98 **logical** qubits and extends beyond one Helios QPU. Applying an error probability to Fig. 7's data-qubit × depth would conflate these quantities. [Physical realization and measured costs](../interblock/REPORT.md) · [Helios zone limits](https://docs.quantinuum.com/systems/_static/assets/data_sheets/Quantinuum%20Helios%20Product%20Data%20Sheet.pdf)

## Measured compilation costs

The table gives mean data-qubit × depth across two independently drawn operators per width, with the seed reset for each width. The kernels compiled at every width in the paper. The 98-qubit width here counts logical qubits in a compilation study.

| Logical qubits | C₄-Helix | Surface | Color |
|---:|---:|---:|---:|
| 2 | 190 | 975 | 285 |
| 10 | 28,450 | 29,250 | 15,770 |
| 18 | 125,910 | 112,950 | 69,084 |
| 26 | 309,530 | 289,900 | 185,497 |
| 34 | 642,430 | 591,175 | 382,432 |
| 42 | 1,138,620 | 1,039,500 | 689,472 |
| 50 | 1,879,500 | 1,646,250 | 1,123,375 |
| 58 | 2,793,570 | 2,507,050 | 1,716,365 |
| 66 | 4,125,660 | 3,645,675 | 2,526,810 |
| 74 | 5,520,400 | 4,885,850 | 3,417,283 |
| 82 | 7,477,170 | 6,556,925 | 4,614,796 |
| 90 | 9,791,550 | 8,643,375 | 6,122,655 |
| 98 | 12,492,060 | 11,022,550 | 7,798,056 |

At width 98 the paper’s plotted endpoints are approximately 17.5 million for Helix, 22.2 million for surface and 5.2 million for color, read from Fig. 7 to plotting precision. This reconstruction gives 12.49, 11.02 and 7.80 million. Both rank color lowest at that width. The Helix/surface ordering reverses. Different input synthesis, interblock costs and treatment of cheap local gates can move those curves. These results test the compiler cost assumptions independently of the noise model and decoder. [Fig. 7](https://arxiv.org/pdf/2609.03194)

```bash
for k in 2 10 18 26 34 42 50 58 66 74 82 90 98; do
  python3 -m logical_quantinuum.c4_helix.compilation_cost.run --widths "$k" --circuits 2
done
```
