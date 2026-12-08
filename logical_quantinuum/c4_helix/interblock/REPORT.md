# Six entangling layers between encoded blocks

The two CUDA-Q kernels prepare logical zero, execute six entangling layers with QEC on both blocks after each layer, and destructively read Z. The mixed circuit couples a distance-five surface block to one logical slot of a [[20,2,6]] Helix block. The transversal circuit couples two Helix blocks, applying two slotwise logical CNOTs in parallel. The experiment imports the unsimplified CNOT sequence. Its scheduler groups the slotwise CNOTs into entangling layers and inserts one extraction after each layer. A trial fails when any decoded logical Z disagrees with its ideal value. Figure 14 is a circuit simulation in the paper. The default flags the Helix preparation and the bulk surface checks, which allows the complete detector record to distinguish every logical Z effect through two DEM columns. The nominal Helios run here is a prediction with the same parameters used for memory, GHZ and RB. [Kernels](run.py) · [Berthusen et al., Fig. 14](https://arxiv.org/pdf/2609.03194)

## Which two-fault events are distinguishable?

For each six-layer circuit, we compared every empty, one-column and two-column explanation of the full detector record. If two explanations have identical syndromes and different output parities, every decoder must fail on at least one. Column indices below are zero-based indices into the nominal CUDA-Q DEM. The search verifies each candidate with the original detector bitsets. [Checker](check_faults.py) · [Regression tests](../tests/test_helix.py)

| Check schedule | Mixed circuit | Transversal circuit |
|---|---|---|
| Single-basis Helix preparation and directed surface checks | (1637, 1825) and (1641, 1903) collide | (542, 543) and (2336, 2520) collide |
| Flagged Helix preparation | (34, 939) and (33, 941) collide | All explanations through two columns agree on the logical result |
| Flagged Helix preparation and bulk surface checks | All explanations through two columns agree on the logical result | Same Helix-only circuit |

In the standard circuits, a single ancilla couples to all four data qubits when measuring an inner Helix check at preparation. One ancilla fault can propagate to several data qubits. Representatives of the colliding columns involve ancilla 45 in the mixed circuit and ancilla 66 in the transversal circuit. The alternate preparation uses the two mutually flagging ancillas from Fig. 8, collecting both inner signs. In the mixed circuit, a remaining collision has representatives involving an X fault on surface-check ancilla 83 when it interacts with data qubit 12. A second ancilla coupled before the second and fourth data interactions records this propagation. The eight additional flags are reused across surface X and Z checks, so the mixed circuit occupies 97 ions. These are reconstructions with different check circuits. The authors' Fig. 14 does not specify these exact ancilla assignments. [Physical schedules](../gadgets.py) · [Fig. 8](https://arxiv.org/pdf/2609.03194)

The example collision alone bounds the nominal mixed and transversal block failure probabilities below by **4.97 × 10⁻⁷ and 1.82 × 10⁻⁷**, respectively. For each independent assignment of the other DEM columns, toggling the four listed columns preserves the syndrome and flips a logical. Summing the smaller prior mass of each complementary pair gives the bound. It demonstrates a second-order failure mechanism but is far below the observed failure probabilities. Because all four of these column priors scale linearly with p at small p, this particular schedule has a quadratic lower bound on block failure. It cannot sustain cubic suppression asymptotically under the model. After both flag changes, a decoder choosing an explanation of minimum fault count can correct every event through two columns on these Z witnesses. For a fixed finite circuit with independent O(p) column probabilities its failure is then O(p³) or smaller. This does not determine the cubic coefficient, or the performance of a particular finite-search decoder.

| Schedule | Mixed failures, Helios | Transversal failures, Helios | Mixed failures, Appendix p = .0009 | Transversal failures, Appendix p = .0009 |
|---|---:|---:|---:|---:|
| Standard | 4/600 | 12/600 | 3/1000 | 2/1000 |
| Flagged Helix preparation | 0/128 | 1/128 | 2/500 | 3/500 |
| Flagged Helix preparation and surface checks | 1/128 | 1/128 | 0/500 | 3/500 |

At nominal Helios noise, the fully flagged mixed circuit uses 1,916 entanglers, 525 slots, 40,020 idle carrier-slots and 44,824 spectator exposures. The flagged transversal circuit uses 2,136 entanglers, 545 slots, 41,849 idle carrier-slots and 48,097 spectator exposures. The single failure in each 128-shot sample occurred after Tesseract exhausted both search orders and used its syndrome-consistent fallback. Full two-fault distinguishability and a finite-search decoder's measured success probability describe different properties. Flag cost, the sampled fault order and decoder limits all enter the latter.

The default flagged schedule under the paper's generic noise at p = 0.0009 gave **0/500 mixed and 2/500 transversal** with Frontier at beam 2,048 and gap zero. The respective unresolved counts were 0 and 0. Fig. 14 predicts about 0.14 and 0.05 failed six-layer shots at this sample size. This is a direct circuit and decoder comparison at a single noise level. The local transversal estimate is 6.68 × 10⁻⁴ per layer (95% Wilson interval, transformed from the 500 blocks, 1.83 × 10⁻⁴ to 2.43 × 10⁻³). The figure reads about 1.6 × 10⁻⁵. Taking that plotted value as fixed gives a binomial probability of about 0.0011 for two or more failed blocks in 500. The transversal endpoint therefore still disagrees at this noise level, even with flagged preparation and Frontier. The zero-event mixed sample includes the paper's rate in its interval. The exhaustive check establishes low-order distinguishability. At this p, the full mixed DEM averages 3.27 active error columns and has a 63.5% chance of at least three. For the transversal DEM these values are 4.41 and 81.7%. Most such events are corrected. These are exact probabilities under the independent DEM, obtained from the constant, linear and quadratic coefficients of ∏ᵢ(1 − pᵢ + pᵢ z). Thus a proof about up to two columns alone cannot predict the observed finite-p rate. The measured endpoints also depend on higher-order fault multiplicities, the exact schedule and finite decoder search.

## Reference schedule at nominal Helios noise

| Six-layer circuit quantity | Surface → Helix | Helix → Helix |
|---|---:|---:|
| Allocated ions | 89 | 98 |
| Two-qubit gates | 1,688 | 2,096 |
| Schedule slots | 472 | 554 |
| Idle carrier-slots | 33,671 | 44,260 |
| Spectator–readout exposures | 33,863 | 48,825 |
| Mid-circuit readouts | 429 | 546 |
| Total measurement bits | 474 | 586 |
| Independent detectors | 429 | 546 |
| Raw failures | 301 | 413 |
| Decoded failures | 4 | 12 |
| Tesseract retries | 28 | 81 |
| Both queue orders exhausted | 3 | 12 |

Each circuit ran **600 shots**. The observed six-layer block failure probabilities were 0.67% and 2.00%. Using the Appendix C normalization `1 − (1 − P_block)^(1/6)` gives **0.00111 and 0.00336 per entangling layer**, respectively. This normalization folds preparation, QEC and final readout into an effective layer rate. It does not isolate the intrinsic CNOT error. [Machine-readable counts and Wilson intervals](results.json)

The mixed-code map uses two disjoint CX matchings on the data. Parallel surface plaquettes reuse a 12-ion scratch bank, separate from the 32 Helix scratch ions. For two Helix blocks, 40 data ions leave 58 scratch positions on the same 98-ion machine. Their two 32-ion banks overlap by six, with reuse ordered on the affected carriers. Both schedules obey the same eight-zone and four-entangler limits. The transversal layer requires fewer entanglers on data (20 versus 30) but its two Helix extraction circuits require more readouts. The table quantifies the resulting exposure. Every single DEM error affecting a logical witness has a nonzero syndrome in both circuits, and single-error columns sharing a syndrome agree on its logical effect. [Carrier placement](../codes.py) · [Syndrome gadgets](../gadgets.py) · [Chain map and ideal verification](../chain_map.py)

## Reference schedule against the Appendix C simulation

For this comparison, both kernels use the paper's explicit generic Pauli profile and its p/10 idle channel with unrestricted ASAP parallelism. The same underlying gadgets, carrier maps, observables and decoder are used for both constructions. The table gives failures over full six-layer executions.

| Appendix p | Surface → Helix | Helix → Helix |
|---:|---:|---:|
| 0.0005 | 0/250 | 0/250 |
| 0.0009 | 3/1000 | 2/1000 |
| 0.001 | 0/250 | 1/250 |

At **p = 0.0009**, the plotted Fig. 14 points are approximately **4.8 × 10⁻⁵ per mixed CNOT and 1.6 × 10⁻⁵ per transversal CNOT**, read from the centers of the red and blue markers on the log axes. The local six-layer results correspond to **0.000501 and 0.000334** per layer. The respective transformed 95% Wilson intervals are 0.00017–0.0015 and 9.1e-05–0.0012. At the paper's plotted rates, 1,000 six-layer circuits would average only about 0.29 and 0.10 failed shots. These ensembles cannot establish the fitted exponent near three. The finite search budget, independently synthesized chain-map edges and physically scheduled check circuits are additional differences from the paper. [Fig. 14 and Appendix C](https://arxiv.org/pdf/2609.03194)

With the same seeds and gate schedules, Frontier at width 2,048 and gap zero gave **0/600 mixed and 2/600 transversal** at nominal Helios noise, and **0/1000 mixed and 3/1000 transversal** at Appendix p = 0.0009. Frontier returned a logical prediction for every shot in all four ensembles. This changes the decoder while preserving the sampled physical errors. [Paired-decoder results](results.json)

A forced-gap control at p = 0.0009 used Frontier at width 2,048 with gap cutoff 3.9. It retained 31/32 mixed and 32/32 transversal shots, with 0 and 0 failures among the retained shots. The unresolved counts were 0 and 0. This sample tests path-wide confidence selection. The published difference in rare-event suppression between the gates requires much greater exposure.

```bash
I=logical_quantinuum.c4_helix.interblock.run
python3 -m "$I" --no-flagged-preparation --no-surface-flags --shots 600 --workers 3
python3 -m "$I" --no-flagged-preparation --no-surface-flags --noise-profile appendix --p .0009 --shots 1000 --workers 2
python3 -m "$I" --no-flagged-preparation --no-surface-flags --noise-profile appendix --p .0009 --shots 32 --workers 2 --gamma 3.9 --beam 2048
python3 -m "$I" --flagged-preparation --no-surface-flags --shots 128 --workers 4
python3 -m "$I" --flagged-preparation --no-surface-flags --noise-profile appendix --p .0009 --shots 500 --workers 4
python3 -m "$I" --noise-profile appendix --p .0009 --shots 500 --gamma 0 --beam 2048 --workers 2
python3 -m "$I" --flagged-preparation --surface-flags --shots 128 --workers 4 --artifact-dir /tmp/helix-protected
python3 -m "$I" --flagged-preparation --surface-flags --noise-profile appendix --p .0009 --shots 500 --workers 3
python3 -m logical_quantinuum.c4_helix.interblock.check_faults /tmp/helix-protected/{homomorphic,transversal}.dem
python3 -m "$I" --no-flagged-preparation --no-surface-flags --gamma 0 --beam 2048 --shots 600 --workers 3
python3 -m "$I" --no-flagged-preparation --no-surface-flags --gamma 0 --beam 2048 --noise-profile appendix --p .0009 --shots 1000 --workers 3
for p in .0005 .001; do
  python3 -m "$I" --no-flagged-preparation --no-surface-flags --noise-profile appendix --p "$p" --shots 250 --workers 2
done
```
