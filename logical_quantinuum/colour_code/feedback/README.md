# How a decoded measurement controls syndrome extraction

In `conditional_round`, the first logical measurement decides whether the third
patch undergoes a CX gate and a syndrome extraction round. CUDA-Q Logical
prepares the physical kernel and the decoder models together. During a shot,
the kernel applies the CUDA-QX correction to the decision parity while the
other two patches are still live. The conditional gates and both final
measurements execute in that same shot.

## From the kernel to the decoder configuration

The example driver uses three steps. The target and seed are set immediately
above this excerpt in `run.py`.

```python
architecture = ColourCode(distance=3, blocks=3)
setup = configure_decoder(conditional_round, architecture=architecture,
                          noise_model=decoder_noise(args.p))
with configured_decoder(setup.config):
    results = cudaq.run(setup.kernel, shots_count=shots,
                        noise_model=shot_noise(args.p))
```

```text
              +-----------------------------------------------+
              |    @cudaq.kernel + colour-code architecture   |
              +-----------------------------------------------+
                                      |
                                      v
              +-----------------------------------------------+
              |      Select the gadgets used on each path     |
              +-----------------------------------------------+
                                      |
                  +-------------------+-------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
| Lower each path to physical gates |   |          Gadget contracts         |
|      and measurement records      |   |        and DEM noise model        |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  |                                       v
                  |                     +-----------------------------------+
                  |                     |    Compose gadget error models    |
                  |                     |  in execution order on each path  |
                  |                     +-----------------------------------+
                  |                                       |
                  |                                       v
                  |                     +-----------------------------------+
                  |                     |  Derive a decoder model for each  |
                  |                     |   point that needs a logical bit  |
                  |                     +-----------------------------------+
                  |                                       |
                  +-------------------+-------------------+
                                      |
                                      v
              +-----------------------------------------------+
              | Bind decoder calls and models to the same IDs |
              +-----------------------------------------------+
                                      |
                  +-------------------+-------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
|            setup.kernel           |   |            setup.config           |
|  Shared prefix and CUDA-Q branch  |   |  CUDA-QX models loaded before run |
+-----------------------------------+   +-----------------------------------+
```

A **measurement record** is a bit produced by a physical measurement. A
**detector** checks a parity of records. A **detector error model (DEM)**
specifies the modeled faults, their probabilities, and which detectors and
logical observables each fault flips. The decoder configuration also supplies
the map from the kernel's packed records to detector parities. The session ID
selects the model used to predict observable flips. The kernel applies those
flips to its raw logical parities.

## How two path DEMs become three session models

**The compiler builds a complete model for each path first. Then it derives the
smaller model available at each readout boundary.** In this example both paths
have the same history through the first logical measurement. They differ after
the decision.

```text
+--------------------------------+    +--------------------------------+
|             H path             |    |      CX + extraction path      |
| compose selected gadget EDEMs  |    | compose selected gadget EDEMs  |
+--------------------------------+    +--------------------------------+
                 |                                     |
                 v                                     v
+--------------------------------+    +--------------------------------+
|   Full DEM: 18 detector rows   |    |   Full DEM: 24 detector rows   |
| 3 logical outputs, 51 columns  |    | 3 logical outputs, 142 columns |
+--------------------------------+    +--------------------------------+
                 |                                     |
                 v                                     v
+--------------------------------+    +--------------------------------+
|    Project at both readouts    |    |    Project at both readouts    |
|  prefix: 22 cols | final: 48   |    |  prefix: 22 cols | final: 139  |
+--------------------------------+    +--------------------------------+
```

1. **Compose the gadgets.** Each path starts with three preparations, H on patch
   0, X on patch 1, and a Z readout of patch 0. One continuation adds H. The
   other adds CX and an extraction round. Both finish with Z readouts of patches
   1 and 2. For each distinct gadget, `edem_from_gadget` derives an error model
   from its Clifford circuit, detector and observable definitions, and the
   chosen noise model. `compose_gadget_layers` connects the models along the
   patch wires in execution order. A fault before the CX can therefore propagate
   through it into a later check on another patch.
2. **Form the full-path fault table.** The compiler projects the composed gadget
   model to a DEM, factorizes it into independent fault mechanisms, and
   coalesces columns with identical effects. Each remaining column has a
   probability, a column in **H** identifying which detectors flip, and a column
   in **O** identifying which logical outputs flip. Both paths have three output
   rows in O, ordered as decision, control, target. Separately, the gadget
   contracts supply **D**, the map that XORs physical measurement records to
   form those detector bits at runtime.
3. **Project at each session boundary.** For the first decision the compiler
   retains the first 12 rows of H and only the decision row of O. A fault column
   that is zero in both disappears. Columns with identical retained H and O
   entries merge. For example, on the H path one mechanism flips detector 3 and
   another flips detectors 3 and 12 (zero-based). Neither flips the decision.
   Detector 12 becomes available later, so at the first boundary both mechanisms
   have the same signature. For two independent mechanisms with probabilities
   `p` and `q`, the merged probability is `p(1−q) + q(1−p)`, since two identical
   flips cancel.
4. **Bind the models to decoder IDs.** Both prefix projections give the same 22
   fault signatures, equivalent probabilities, and the same record
   map. They share ID 0. For the final session, the compiler retains all
   detector rows on that path and selects the control and target rows of O. It
   projects the columns again. This yields two different final configurations,
   IDs 1 and 2. The earlier records still contribute detector information even
   though the decision bit has already been returned.

| CUDA-QX session | Physical records available | H shape (detectors × faults) | O shape (requested bits × faults) |
| --- | ---: | ---: | ---: |
| 0, shared decision | 25 | 12 × 22 | 1 × 22 |
| 1, final after H | 39 | 18 × 48 | 2 × 48 |
| 2, final after CX and extraction | 45 | 24 × 139 | 2 × 139 |

These dimensions come from compiling the distance-3 example with its default
decoder noise prior. Each column counts a distinct modeled fault signature after
projection. For the implementation, follow `_configure_layers` in
`colour_code/architecture.py`, then `decoder_configuration`, `_prefix_columns`,
and `merge_decoder_configurations` in `gadget_network.py`.

## Follow one shot

The kernel prepares `q[0]` in `|+⟩`, `q[1]` in `|1⟩`, and `q[2]` in `|0⟩`. The
diagram uses the session IDs generated for this distance-3 example. The compiler
assigns them.

```text
              +-----------------------------------------------+
              |    Preparation records + Z readout of q[0]    |
              +-----------------------------------------------+
                                      |
                                      v
              +-----------------------------------------------+
              |         Session 0 decodes the decision        |
              +-----------------------------------------------+
                                      |
                  +-------------------+-------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
|            decision = 0           |   |            decision = 1           |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
|              H(q[1])              |   |           CX(q[1], q[2])          |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  |                                       v
                  |                     +-----------------------------------+
                  |                     |          Extract on q[2]          |
                  |                     |          6 check records          |
                  |                     +-----------------------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
|          Read q[1], q[2]          |   |          Read q[1], q[2]          |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
|             Session 1             |   |             Session 2             |
|       Prefix + final records      |   |  Prefix + checks + final records  |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  +-------------------+-------------------+
                                      |
                                      v
              +-----------------------------------------------+
              |        Return decision, control, target       |
              +-----------------------------------------------+
```

**Each shot uses two of the three configured models.** Both arms need the same
information for the first decision, so they share session 0. For the final
readout, the CX arm has additional physical fault sites and six extra check
records from `cudaq.idle(q[2])`. The H arm goes directly to readout. Each final
session receives the earlier records as well as its own arm's records. The
kernel retains the packed words and submits the appropriate history when that
session first needs a decoded result.

## Run it and read the output

From the repository root, run ideal shots on the loopback Selene mock. Use
`--target local` for Stim.

```bash
python3 logical_quantinuum/colour_code/feedback/run.py --target selene --p 0 --shots 96
```

Read each printed string left to right as `decision, control, target`. With
decision 0, H puts the control into `|−⟩` and the target stays in `|0⟩`, giving
`000` or `010`. With decision 1, the control is `|1⟩` and CX flips the target,
giving `111`. The ideal probabilities are ¼, ¼, and ½ respectively. The shot
counts fluctuate.

## Where to follow the implementation

The `colour_code/` and `gadget_network.py` paths below are relative to `logical_quantinuum/`.

| Question | Source |
| --- | --- |
| Which kernel and gadgets execute? | `colour_code/feedback/run.py:27` defines the conditional. `colour_code/gadgets.py:292`, `:361`, and `:365` define extraction, CX, and readout. |
| How do the models get their IDs? | `colour_code/architecture.py:83` prepares each path. `gadget_network.py:230` merges equivalent decoder configurations and maps path-local IDs to runtime IDs. |
| How do the paths become one kernel? | In `preview/logical/python/cudaq/logical/compiler/adaptive_kernel.py`, `_trace` arranges each session's record submissions and `_join` emits the common prefix and the decoded conditional. |
| What verifies the connection? | `logical_quantinuum/tests/test_colour_adaptive.py:35` injects a physical CX fault on the taken arm. The test at line 91 changes the prefix decoder's correction and checks that the physical branch changes. |

The same mechanism handles successive measurement-controlled gates. Path
specialization requires a finite set of branch histories over supported gadgets.
The number of compiled paths can grow exponentially with the number of
decisions.
