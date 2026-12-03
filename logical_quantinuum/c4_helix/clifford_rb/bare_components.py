# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Attribute the bare RB prediction using the same exported circuits at every setting."""
import argparse
import json
from pathlib import Path
import re

import stim

from ..statistics import bare_failure_probability
from .run import fit_clifford_error


def compare(directory):
    settings = {
        "nominal": (),
        "without_idle": ("Z_ERROR",),
        "without_spam": ("X_ERROR",),
        "without_single_qubit_gate_errors": ("DEPOLARIZE1",),
        "entanglers_only": ("X_ERROR", "Z_ERROR", "DEPOLARIZE1")
    }
    rows = {key: [] for key in settings}
    for file in sorted(directory.glob("rb-*.stim")):
        name = re.fullmatch(r"rb-(\d+)-\d+", file.stem)
        circuit = stim.Circuit.from_file(file)
        # Bare RB has no mid-circuit readout and therefore no spectator
        # depolarization. Its DEPOLARIZE1 instructions represent only 1Q gates.
        if (name is None or circuit.num_qubits != 2 or
                circuit.num_measurements != 2 or circuit.num_detectors or
                circuit.num_observables != 2):
            raise ValueError(f"expected a bare two-qubit RB artifact: {file}")
        for label, omitted in settings.items():
            selected = stim.Circuit()
            for inst in circuit:
                if inst.name not in omitted:
                    selected.append(inst)
            probability = bare_failure_probability(
                selected.detector_error_model(), 1)
            # Fit to expected failures with equal weight per compiled sequence.
            rows[label].append(
                dict(length=int(name[1]), shots=1, failures=probability))
    if not rows["nominal"]:
        raise ValueError("directory contains no bare RB artifacts")
    return dict(circuits=len(rows["nominal"]),
                error_per_clifford={
                    k: fit_clifford_error(v)[0] for k, v in rows.items()
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory)))
