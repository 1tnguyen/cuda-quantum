# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Runtime targets and in-shot CUDA-QX decoding for the colour-code examples."""
from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import cudaq
import cudaq_qec as qec


def parse_execution_args(parser, *, default_target="local"):
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--target",
                          choices=("local", "selene", "quantinuum"),
                          help=f"execution backend (default: {default_target})")
    selector.add_argument(
        "--selene",
        nargs="?",
        type=int,
        const=62444,
        metavar="PORT",
        help="use an existing Selene mock (default port 62444)")
    parser.add_argument("--port", type=int, help="Selene loopback port")
    parser.add_argument("--machine",
                        default="Helios-1E",
                        help="Nexus machine name")
    parser.add_argument("--project",
                        default="QIR-Demonstration",
                        help="Nexus project")
    parser.add_argument("--max-cost",
                        type=int,
                        default=1,
                        help="maximum remote cost per job")
    args = parser.parse_args()
    old_port = os.environ.get("CUDAQ_COLOUR_SELENE_PORT")
    if args.target is None:
        args.target = "selene" if args.selene is not None or old_port is not None else default_target
    if args.port is not None and (args.selene is not None or
                                  args.target != "selene"):
        parser.error("--port is used with --target selene")
    if args.target == "selene":
        # Plotting drivers launch a private mock unless an endpoint was supplied.
        default_port = None if default_target == "selene" else 62444
        try:
            args.port = next((int(v)
                              for v in (args.port, args.selene, old_port)
                              if v is not None), default_port)
        except ValueError:
            parser.error("expected an integer Selene port")
        if args.port is not None and not 1 <= args.port <= 65535:
            parser.error("Selene port must be between 1 and 65535")
    if args.max_cost < 1:
        parser.error("--max-cost must be a positive integer")
    return args


@contextmanager
def experiment_target(args):
    """Give a command its own loopback Selene server, or use the selected endpoint."""
    if args.target != "selene":
        yield
        return
    # The SDK prioritizes this variable over set_target(credentials=...).
    credentials = os.environ.pop("CUDAQ_QUANTINUUM_CREDENTIALS", None)
    try:
        if args.port is not None:
            yield
            return
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            args.port = listener.getsockname()[1]
            fd = listener.fileno()
            cmd = [
                sys.executable, "-m", "logical_quantinuum.selene_mock", "--fd",
                str(fd)
            ]
            with subprocess.Popen(
                    cmd,
                    pass_fds=(fd,),
                    stdout=sys.stderr,
                    cwd=Path(__file__).resolve().parents[2]) as server:
                try:
                    deadline = time.monotonic() + 30
                    while server.poll() is None:
                        try:
                            with socket.create_connection(
                                    listener.getsockname(), timeout=1):
                                break
                        except ConnectionRefusedError:
                            if time.monotonic() >= deadline:
                                raise RuntimeError(
                                    "Selene mock startup timed out")
                            time.sleep(.1)
                    else:
                        raise RuntimeError(
                            f"Selene mock exited during startup ({server.returncode})"
                        )
                    yield
                finally:
                    args.port = None
                    server.terminate()
    finally:
        if credentials is not None:
            os.environ["CUDAQ_QUANTINUUM_CREDENTIALS"] = credentials


@lru_cache(maxsize=1)
def _mock_credentials():
    # The Nexus client refreshes this file during the job. Keep it for this process.
    directory = TemporaryDirectory(prefix="colour-selene-")
    (Path(directory.name) /
     "mock.config").write_text("key: mock\nrefresh: mock\n")
    return directory


def set_target(args, distance, blocks, p, *, leakage_as_depol=None):
    """Translate colour-code run settings into cudaq.set_target options.

    The CLI settings in args select local Stim, the loopback Selene mock, or
    a Quantinuum machine. Both the mock and Nexus use the Quantinuum target.
    For that target, max_qubits counts all data and syndrome carriers in one
    distance-d patch times the number of blocks. Distance one uses one bare
    qubit per block. Encoded runs attach the decoder
    payload provider, and max_cost comes from the backend settings.

    For Selene and Quantinuum emulators, p is an on/off switch for the
    emulator's own noise model. On local Stim, shot_noise(p) supplies the
    numeric error probability to cudaq.run. For noisy Selene runs,
    the leakage setting selects the mock endpoint that depolarizes leaked qubits.
    """
    if args is None:
        # Direct Python callers can select the runtime themselves with cudaq.set_target.
        port = os.environ.get("CUDAQ_COLOUR_SELENE_PORT")
        if port is None:
            if cudaq.get_target().name not in ("stim", "quantinuum"):
                cudaq.set_target("stim")
            return
        backend, port, max_cost = "selene", int(port), 1
    else:
        backend, port, max_cost = args.target, args.port, args.max_cost
    if backend == "local":
        cudaq.set_target("stim")
        return
    # At distance one, each block uses one bare physical qubit.
    options = dict(max_qubits=blocks * ((3 * distance**2 - 1) // 2),
                   max_cost=max_cost)
    if distance > 1:
        options["extra_payload_provider"] = "decoder"
    if backend == "selene":
        if "CUDAQ_QUANTINUUM_CREDENTIALS" in os.environ:
            raise ValueError(
                "unset CUDAQ_QUANTINUUM_CREDENTIALS for the Selene mock")
        url = f"http://127.0.0.1:{port}"
        if leakage_as_depol is None:
            leakage_as_depol = getattr(args, "selene_leakage", "depolarize") == "depolarize"
        if p and leakage_as_depol:
            url += "/leakage-as-depol"
        cudaq.set_target("quantinuum",
                         machine="Helios-1E",
                         project="MockProject",
                         url=url,
                         credentials=str(
                             Path(_mock_credentials().name) / "mock.config"),
                         noisy_simulation=p != 0,
                         **options)
    elif backend == "quantinuum":
        if args.machine.endswith("E"):
            options["noisy_simulation"] = p != 0
        cudaq.set_target("quantinuum",
                         machine=args.machine,
                         project=args.project,
                         **options)
    else:
        raise ValueError(f"unknown target {args.target!r}")


def shot_noise(p):
    """Only local Stim accepts a CUDA-Q shot noise model."""
    if cudaq.get_target().name == "quantinuum":
        return None
    noise = cudaq.NoiseModel()
    if p:
        noise.add_all_qubit_channel("x",
                                    qec.TwoQubitDepolarization(p),
                                    num_controls=1)
    return noise


@contextmanager
def configured_decoder(config):
    qec.qecrt.load_quantinuum_realtime_decoding()
    try:
        if qec.configure_decoders_from_str(config) != 0:
            raise RuntimeError("CUDA-QX decoder configuration failed")
        yield
    finally:
        qec.finalize_decoders()
