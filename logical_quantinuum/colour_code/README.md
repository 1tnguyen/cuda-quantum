# Colour-code experiments

The memory and gate-only randomized benchmarking examples use protocols from *Quantum error correction well below the color code threshold*. The Bell example prepares an entangled pair on the same stack, with a separate gate-error study. The teleportation example adds decoded feed-forward between three patches. Memory starts at Logical P0. The gate experiments start from CUDA-Q kernels. They compose their detector error model from the selected CUDA-Q Logical gadgets and return CUDA-QX-decoded measurements inside each shot. [Paper](https://arxiv.org/html/2610.24077v1)

| Experiment | Kernel | Measurement |
| --- | --- | --- |
| Memory, Figure 1 and Table 1 | `memory/run.py` | Store each of the six signed Pauli eigenstates for 20 rounds on one patch at distance 3, 5 or 7. Report logical error per cycle. |
| Two-qubit Clifford RB, Figure 5 | `clifford_rb/run.py` | Apply random Cliffords and their recovery to two qubits. Fit error per Clifford for bare qubits and distances 3 and 5. |
| Bell preparation | `bell/run.py` | Plot the four decoded Z outcomes and the ZZ parity failure rate. The optional `bell/study.py` compares its measured infidelity with gate probes and RB. |
| State teleportation | `teleport/run.py` | Compare bare and encoded receiver errors and Bell outcomes for all six Pauli eigenstates. |
| Conditional gates | `feedback/run.py` | A decoded measurement selects CX or H on a live patch. Print the three decoded bits. |

`gadgets.py` defines the triangular CSS code, Bell-flag preparation, SWAP-superdense syndrome extraction, transversal Clifford gates and destructive readout. Its Figure 1b schedule specifies the physical CX, the data–ancilla role exchange and the measurement-controlled X frame. The gadget DEM uses their coherent Clifford equivalents. For each extraction, `frames.py` relabels the carriers and derives the Pauli frame from raw measurement events. The kernel submits those events to CUDA-QX. The decoder’s measurement-to-detector map includes the frame XORs, and the kernel applies the same frame to logical readout parities. `device.py` binds those gadgets to the required number of patches and supplies the shared noise and decoder settings.

## Configure and run a kernel

The scripts use the same `ColourCode` architecture. For example, this runs Bell preparation locally with two logical patches.

```python
import cudaq
from logical_quantinuum.colour_code.architecture import ColourCode, configure_decoder, decoder_noise
from logical_quantinuum.colour_code.device import ENTANGLER_P
from logical_quantinuum.colour_code.execution import configured_decoder, shot_noise
from logical_quantinuum.colour_code.bell.run import bell

cudaq.set_target("stim")
cudaq.set_random_seed(24077)
architecture = ColourCode(distance=3, blocks=2)
setup = configure_decoder(bell, architecture=architecture, noise_model=decoder_noise(ENTANGLER_P))
with configured_decoder(setup.config):
    bits = cudaq.run(setup.kernel, shots_count=128, noise_model=shot_noise(ENTANGLER_P))
```

Kernel arguments supplied to `configure_decoder` are specialized during lowering, so `cudaq.run` takes the resulting physical kernel and the shot count. The Quantinuum decoder uses a circuit-level Pauli prior with separate one-qubit, entangler, reset and measurement error rates. The local Stim sample uses independent CX noise. The runtime noise model supplies local Stim shot noise, and Selene supplies its own shot noise.

`setup.config` contains the CUDA-QX configuration and `setup.readout_plan` shows the session boundaries and earlier bits used in each measurement frame. The architecture selects the gadgets once for a compiled kernel and composes their EDEMs. Logical derives prefix decisions from uses of measured bits in the kernel and lowers the corresponding record submissions, getters, and frame corrections. For finite measurement-controlled branches it composes every executed gadget on each path, including conditional Pauli gates and syndrome extraction. Equivalent projected configurations share a decoder ID. For these kernels `setup.readout_plan` maps branch histories to their session boundaries. The lowered kernel uses the decoded predicates to select its physical gates and decoder configuration inside the shot.

`feedback/run.py` gives a three-patch example independent of teleportation. A decoded Z measurement selects either a logical CX or a logical H. The diagrams trace how the gadgets, DEMs, and decoder sessions connect during one shot. [Conditional feedback walkthrough](feedback/README.md)

Run the ideal example from the repository root.

```bash
python3 logical_quantinuum/colour_code/feedback/run.py --target local --p 0 --shots 128
```

The output order is decision, control, target. Ideal shots with decision 1 give `111`. Shots with decision 0 give `000` or `010`. The script defaults to the loopback Selene mock. Path specialization covers finite branch histories over the supported gadgets and destructive logical readouts. The number of distinct physical paths can grow exponentially with successive decisions. This implementation does not compile unbounded repeat-until loops.

## Choose the execution target

Memory, Clifford RB (including the comparison driver), Bell, teleportation and the feedback example accept the same
`--target` option. Each example builds its gadget DEM and configures CUDA-QX
before calling `cudaq.run` on the selected target.

| Option | CUDA-Q runtime target | Physical noise |
| --- | --- | --- |
| `--target local` | `cudaq.set_target("stim")` | Independent CX noise with probability `--p`. |
| `--target selene` | `cudaq.set_target("quantinuum", url=...)` on loopback | Ideal with `--p 0`, otherwise Selene Helios-alpha. |
| `--target quantinuum` | `cudaq.set_target("quantinuum", machine=..., project=...)` on Nexus | Hardware noise on the QPU. On the remote emulator, `--p 0` requests ideal shots. |

The memory, Clifford RB, Bell and teleportation plotting commands default to a private Selene mock with leakage as immediate depolarization. Use `--selene-leakage persistent` for stock Helios-alpha leakage. Each command starts its own server on a free loopback port and stops it when the run finishes. To use an existing server, pass `--selene PORT`. The separate Bell gate study defaults to local Stim.

Python callers can also select a CUDA-Q runtime target directly before invoking
the experiment. With `CUDAQ_COLOUR_SELENE_PORT` unset, the runner uses the
active Stim or Quantinuum target and configures the decoder from the gadget DEM:

```python
import cudaq
from logical_quantinuum.colour_code.memory.run import run_state

cudaq.set_target("stim")
failures = run_state(distance=3, rounds=20, basis="Z", minus=False,
                     shots=1, p=0.0, seed=24077)
```

For example, submit one encoded RB circuit with one shot to the remote emulator
using your configured Nexus credentials:

```bash
python3 -m logical_quantinuum.colour_code.clifford_rb.run --target quantinuum \
  --machine Helios-1E --project QIR-Demonstration --max-cost 1 \
  --distance 3 --length 7 --circuits 1 --shots 1
```

Use `--machine Helios-1` to select hardware. Remote runs default to one shot
per setting and a cost cap of 1 **per job**. The memory driver submits six jobs
per distance. Teleportation submits twelve jobs, one per input and encoding. The remote Bell example submits one job per distance and the gate study submits seven. Remote RB defaults to one distance and one length. With one circuit at each of the three lengths, running all three distances submits nine jobs. Increasing the number of settings increases the total
possible cost. A syntax checker validates programs without supplying the
measurement samples these experiments use.

## Run locally

From the repository root, with the local Release build and user-installed CUDA-Q and CUDA-QX bindings:

```bash
export PYTHONPATH="$PWD/build/python:$PWD/build/edem/python/Release:$HOME/.cudaq:$HOME/.cudaqx${PYTHONPATH:+:$PYTHONPATH}"

python3 logical_quantinuum/colour_code/memory/run.py
python3 logical_quantinuum/colour_code/clifford_rb/run.py
python3 logical_quantinuum/colour_code/bell/run.py
python3 logical_quantinuum/colour_code/teleport/run.py
```

These commands require the Selene installation described below and Matplotlib. Each saves its PNG beside its `run.py`. The Bell plot, `bell/colour_code_bell.png`, compares the measured ZZ distribution with ideal Bell probabilities after logical H and CX. It uses 16,384 shots at distance 3 and 131,072 at distance 5. Memory pools 64 shots per signed eigenstate at each distance and compares the error per cycle with Table 1. RB samples 16 distinct circuits per length and 64 shots per circuit (1,024 shots per length and encoding), then compares the fitted error per Clifford with Figure 5. The memory and RB plots include the hardware reference and its published uncertainties. To reproduce the saved plots’ shot budgets, pass `--shots 512` to memory and `--shots 256` to RB. Bell uses its default shot budgets. Pass `--target local` to use the independent-CX Stim model. See `memory/README.md`, `clifford_rb/README.md` and `bell/README.md` for the protocols and measured rates.

## Validate with the local Helios mock

The standalone server in `logical_quantinuum/selene_mock` implements the Nexus endpoints used by the CUDA-Q Helios client. It accepts CUDA-Q's Quantinuum job payload, passes the uploaded QIR to Selene 0.2.18 (Cirdan, Anduril and Stim), and loads the uploaded decoder YAML into a job-local CUDA-QX GPU server. Selene sends its in-shot decoder calls over loopback UDP. CUDA-Q reads the logical bits from Selene's labeled shot log.

Use the CUDA-Q environment from the preceding section with FastAPI, Uvicorn, PyYAML and llvmlite available to the server Python. Selene execution also needs a GPU for the encoded experiments, the Selene wheel from the local Helios distribution, and the staged CUDA-QX decoder server with its standard reset, syndrome submission and correction callbacks.

```bash
selene_env="$HOME/.local/share/cudaq-selene/venv"
python3 -m venv --without-pip "$selene_env"
python3 -m pip --python "$selene_env/bin/python" install \
  "$HOME/rt-cudaq-decoder/selene-nvidia/selene_nvidia-0.2.18-cp310-abi3-manylinux_2_28_x86_64.whl"
cmake --build "$HOME/cuda-qx/build" --target stage-quantinuum-decoding-server

python3 -m logical_quantinuum.selene_mock
```

The launcher binds to `127.0.0.1:62444`. Use `--port PORT` to change it. For installations outside the paths above, set `CUDAQ_MOCK_SELENE` to the Selene environment’s `bin/selene_nvidia` and `CUDAQ_MOCK_DECODER_ROOT` to the staged decoder directory. The leakage-as-depolarization adapter runs with the `bin/python` in that Selene environment.

In a second shell with the same CUDA-Q environment, run the ideal checks. The driver checks all six signed memory eigenstates after 20 rounds at distances 3, 5 and 7, one Clifford sequence and recovery at each Figure 5 length (69, 139 and 209) at distances 1, 3 and 5, all four gate probes and three Bell parities at distances 3 and 5, and all six teleportation inputs at distance 3. The expected outputs are the prepared sign for memory, 00 for RB and the gate probes, even parity for Bell XX and ZZ, and odd parity for YY. The default is one shot per setting. The client uses a temporary mock credential file and a loopback-only URL.

```bash
unset CUDAQ_QUANTINUUM_CREDENTIALS
python3 -m logical_quantinuum.colour_code.memory.run --selene 62444 --distance 3 --shots 1 --p 0
python3 -m logical_quantinuum.colour_code.clifford_rb.run --selene 62444 --distance 3 --length 69 --circuits 1 --shots 1 --p 0
python3 -m logical_quantinuum.colour_code.bell.run --target selene --distance 3 --shots 1 --p 0
python3 -m logical_quantinuum.colour_code.validate_selene --target selene --shots 1
```

All experiment commands, including `clifford_rb.compare`, accept `--selene` for port 62444 or `--selene PORT` for another loopback port. Set `CUDAQ_COLOUR_SELENE_PORT` to select the server across invocations or for Python callers. Use `--p 0` for ideal shots. A positive `--p` selects Selene's built-in Helios-alpha shot noise. The Quantinuum decoder prior uses fixed reference rates. The experiment seed fixes the RB circuit draw. Selene draws its own shot seed. Pass `--target local` for the independent-CX noise study. All mock jobs execute locally and consume zero Quantinuum credits.
