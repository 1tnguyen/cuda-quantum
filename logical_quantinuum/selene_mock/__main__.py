# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Serve the local Selene implementation of the Helios Nexus endpoints."""
import argparse
import os
from pathlib import Path

import uvicorn

from . import app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--port", type=int, default=62444)
    endpoint.add_argument("--fd", type=int, help="inherited loopback socket")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    os.environ.setdefault(
        "CUDAQ_MOCK_SELENE",
        str(Path.home() / ".local/share/cudaq-selene/venv/bin/selene_nvidia"))
    os.environ.setdefault(
        "CUDAQ_MOCK_DECODER_ROOT",
        str(Path.home() / "cuda-qx/build/quantinuum_decoding_server"))
    uvicorn.run(app,
                host="127.0.0.1",
                port=args.port,
                fd=args.fd,
                log_level="warning" if args.fd is not None else "info")


if __name__ == "__main__":
    main()
