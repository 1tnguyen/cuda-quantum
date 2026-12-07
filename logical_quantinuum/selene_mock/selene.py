# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

"""Execute a Helios mock job with Selene and a job-local CUDA-QX UDP decoder."""
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager

from llvmlite import binding as llvm

LOG = logging.getLogger("uvicorn.error")


class IncompleteDecoderReadout(RuntimeError):
    """The local GPU server processed requests but missed expected replies."""


@contextmanager
def decoder_host(directory, config, expected_replies):
    if config is None:
        yield []
        return
    root = Path(os.environ["CUDAQ_MOCK_DECODER_ROOT"]).resolve()
    lib = root / "lib"
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(lib /
                            "libcudaq-qec-realtime-decoding-cudaq-stubs.so")
    env["LD_LIBRARY_PATH"] = str(lib) + os.pathsep + env.get(
        "LD_LIBRARY_PATH", "")
    (directory / "decoder.yaml").write_text(config)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = directory / "decoder.log"
    with log.open("w") as output, subprocess.Popen(
        [root / "bin/nvidia_gpu_server", "-i", "127.0.0.1", "-p",
         str(port)],
            cwd=directory,
            env=env,
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True) as server:

        def command(request):
            server.stdin.write(request + "\n")
            server.stdin.flush()
            end = time.monotonic() + 30
            ack = "ACK " + request.split()[0]
            while time.monotonic() < end:
                contents = log.read_text(errors="replace")
                if ack in contents.splitlines():
                    return contents
                if server.poll() is not None or "NACK " in contents:
                    break
                time.sleep(.05)
            raise RuntimeError(
                f"decoder did not acknowledge {ack}: {contents[-2000:]}")

        try:
            command(
                "LOAD libcudaq-qec-realtime-decoding-quantinuum-private.so decoder.yaml"
            )
            yield ["--host", f"127.0.0.1:{port}"]
            stats = command("STATS")
            counts = re.search(
                r"non-voidReqs: (\d+), DecoderLoaded: [^,]+, "
                r"DecoderReqs: (\d+), DecoderReqsFail: (\d+)", stats)
            if not counts:
                raise RuntimeError(f"missing GPU decoder counters: {stats[-1500:]}")
            replies, requests, failures = map(int, counts.groups())
            if 0 < replies < expected_replies and requests and not failures:
                raise IncompleteDecoderReadout(
                    f"received {replies} decoder replies, expected at least {expected_replies}")
            if replies < expected_replies or requests == 0 or failures:
                raise RuntimeError(
                    f"missing or failed decoder traffic: {stats[-1500:]}")
            LOG.info("CUDA-QX replies=%s requests=%s failures=%s",
                     *counts.groups())
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()


def execute(bitcode, config, qubits, shots, noisy, *, leakage_as_depol=False):
    """Run the local job, restarting it if the UDP readout ended mid-batch."""
    for attempt in range(3):
        try:
            return _execute_once(bitcode, config, qubits, shots, noisy,
                                 leakage_as_depol=leakage_as_depol)
        except IncompleteDecoderReadout as exc:
            if attempt == 2:
                raise
            LOG.warning("Discarding incomplete Selene batch (%s), retrying", exc)


def _execute_once(bitcode, config, qubits, shots, noisy, *, leakage_as_depol):
    """Execute one complete batch with a fresh Selene process and GPU decoder."""
    with tempfile.TemporaryDirectory(prefix="cudaq-selene-") as tmp:
        folder = Path(tmp)
        # The 0.2.18 CLI reads the input entry-point metadata at this path.
        program = folder / "artifacts/input.bc"
        program.parent.mkdir()
        program.write_bytes(bitcode)
        # Decoder-backed shots request an observable correction mask.
        # Other decoder-enabled kernels can make exclusively void calls.
        with llvm.parse_bitcode(bitcode) as module:
            reads_corrections = any(
                f.name == "get_corrections_ui64" for f in module.functions)
        if reads_corrections and config is None:
            raise ValueError(
                "correction retrieval requires an uploaded decoder config")
        expected_replies = shots if reads_corrections else 0
        with decoder_host(folder, config, expected_replies) as host:
            executable = os.environ["CUDAQ_MOCK_SELENE"]
            launcher = [executable]
            if noisy and leakage_as_depol:
                # Run the PECOS adapter inside the Selene installation.
                cli_path = Path(shutil.which(executable) or executable)
                launcher = [cli_path.with_name("python"),
                            Path(__file__).with_name("leakage_as_depol.py")]
            cmd = [
                *launcher, "--program",
                str(program), "--directory", tmp, "--simulator", "stim",
                "--n-qubits",
                str(qubits), "--n-shots",
                str(shots), "--error-model",
                "helios-alpha" if noisy else "ideal", *host
            ]
            env = os.environ.copy()
            env.pop("PYTHONPATH",
                    None)  # Selene has its own Python/LLVM installation.
            env.pop("LD_PRELOAD", None)
            env.pop("LD_LIBRARY_PATH", None)
            result = subprocess.run(cmd,
                                    capture_output=True,
                                    text=True,
                                    env=env,
                                    timeout=300)
            if result.returncode:
                raise RuntimeError(
                    f"Selene execution failed: {result.stderr[-3500:]}")
            records = result.stdout.splitlines()
            if (records.count("START") != shots or
                    records.count("END\t0") != shots):
                raise RuntimeError(
                    f"incomplete Selene shot log: {result.stdout[-1500:]}")
            return result.stdout
