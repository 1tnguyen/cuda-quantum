# A three-logical-qubit GHZ state on two codes

With the Helios parameters fixed from memory, the CUDA-Q simulation gives an encoded fidelity lower-bound estimate of **99.956%**. Helios reported **99.925%**. Both estimates use two independently measured witnesses. Z fails if either adjacent logical pair disagrees. X fails for odd three-qubit parity. For mismatch probabilities z and x the bounds are `1 − z − x ≤ F ≤ 1 − z`. The witness bounds estimated from counts are distinct from confidence limits. [Berthusen et al., Fig. 3](https://arxiv.org/pdf/2609.03194) · [CUDA-Q kernel](run.py)

| Endpoint | CUDA-Q logical lowering and noisy Stim execution | Helios |
|---|---:|---:|
| Encoded Z mismatch | 5/16,000 = 0.0313% | 1/4,000 = 0.025% |
| Encoded X mismatch | 2/16,000 = 0.0125% | 2/4,000 = 0.050% |
| Encoded fidelity bounds | 99.9563% to 99.9688% | 99.925% to 99.975% |
| Bare Z mismatch, 32 parallel triplets | 82/32,000 = 0.2563% | 0.209% |
| Bare X mismatch, 32 parallel triplets | 81/32,000 = 0.2531% | 0.253% |
| Bare fidelity bounds | 99.4906% to 99.7438% | 99.537% to 99.791% |

The encoded Z and X exact 95% binomial intervals are 0.0101–0.0729% and 0.00151–0.0451%. The paper's X point estimate is just above the second interval and itself comes from only two failures. Two-sided Fisher exact tests comparing the two *samples* give p = 1.00 for Z and 0.181 for X. The rare counts admit a range of underlying hardware rates. [Counts and intervals](results.json) · [Fig. 3 counts and witness](https://arxiv.org/pdf/2609.03194)

## How the schedule enters the result

Both blocks start in logical zero. The surface [[25,1,5]] block applies 25 physical H gates and a quarter-turn carrier relabeling. The cross-code CNOT uses 30 CX gates in two matchings of 16 and 14. One QEC cycle follows on both blocks. The final CNOT between the two [[20,2,6]] logical slots consists entirely of carrier relabeling. Destructive readout supplies the terminal checks in that frame. The reconstructed surface schedule uses 12 ancillas, one per plaquette of a given basis, with X and Z reusing the bank. Different banks allow the surface and Helix schedules to overlap. Total allocation is 89 ions. The paper gives the cross-code gate depth and logical action. Its native pulse schedule and full edge list are unavailable. [Physical gadgets](../gadgets.py) · [CSS verification of chain map](../chain_map.py) · [Logical scheduling](../experiment.py)

| Quantity | Z readout | X readout |
|---|---:|---:|
| Effective two-qubit gates | 378 | 378 |
| Schedule slots | 131 | 132 |
| Waiting slots summed across carriers | 7,139 | 7,347 |
| Spectator–readout exposures summed across carriers | 5,479 | 5,757 |
| Mid-circuit / total measurements | 99 / 144 | 99 / 144 |
| Independent detectors / logical witnesses | 99 / 2 | 99 / 1 |
| Raw witness failures before decoding | 2,779/16,000 | 1,836/16,000 |

The default decoder takes every shot. A Frontier control at beam 2,048 and gap zero resolved 128/128 shots in each basis and recovered every logical parity. An additional syndrome cycle after the virtual CNOT costs 232 two-qubit gates and 66 readouts. With that cycle and the same parameters, decoded mismatches were **5/8,000 Z and 11/8,000 X**. It supplies more checks and more opportunities for faults. For the compact schedule, switching off idle dephasing alone gave 2/4,000 Z and 1/4,000 X. Switching off the spectator channel alone gave 0/4,000 in each basis. These are sensitivity runs. Neither coefficient was fitted to GHZ, and zero in 4,000 still permits a mismatch rate of 0.092% at the upper endpoint of a two-sided exact 95% interval. [Run results](results.json)

For the bare control one shot executes 32 GHZ triplets on 96 carriers, under the same zone limits and gate/SPAM channels. There are 64 entanglers and zero mid-circuit flashes. The exact DEM prediction averaged over triplets is **0.2139% Z and 0.2531% X**. The X probabilities vary across triplets because their waiting times vary. These values integrate each triplet's witness parities over the DEM, independent of Monte Carlo fluctuations. [Physical noise](../noise.py) · [Witness probability calculation](../statistics.py)

## Detector coverage with flagged checks

The standard Z and X circuits each have pairs of two-error explanations giving identical detector records and differing logical witnesses. Adding flagged Helix preparation and eight bulk surface-check flag ancillas uses 97 ions. At the same noise settings this circuit uses 446 entanglers, 128 mid-circuit measurements and 130 slots in each basis. It yielded **1/4,000 Z and 4/4,000 X** mismatches. This control increases the information collected and the number of noisy interactions. The samples provide little precision on the change in fidelity. [Run counts](results.json)

The flags protect the six-layer Z-memory interblock experiment through two DEM columns. They still leave a two-column ambiguity in both GHZ bases. For example, in the flagged GHZ Z DEM, columns (541, 604) yield the same syndrome as (516, 800), with a different first Z-pair witness. Physical representatives include faults on surface data participating in the cross-code CX and in surface extraction. In X the corresponding example is (1223, 1296) versus (1219, 1297). The prior masses of these particular ambiguous combinations bound nominal block failure below by 4.56 × 10⁻⁸ in Z and 7.87 × 10⁻⁸ in X. The bounds are much smaller than the measured mismatch rates. This identifies a structural limit of the reconstructed detector record while leaving the observed hardware agreement intact. [Exhaustive checker](../interblock/check_faults.py) · [Six-layer comparison](../interblock/REPORT.md)

```bash
G=logical_quantinuum.c4_helix.ghz.run
python3 -m "$G" --shots 16000 --workers 3
python3 -m "$G" --bare --triplets 32 --shots 1000
python3 -m "$G" --shots 128 --gamma 0 --beam 2048 --workers 2
python3 -m "$G" --check-after-relabel --shots 8000 --workers 3
python3 -m "$G" --flagged-preparation --surface-flags --shots 4000 --workers 3
python3 -m "$G" --idle-ratio 0 --shots 4000 --workers 2
python3 -m "$G" --crosstalk-ratio 0 --shots 4000 --workers 2
```
