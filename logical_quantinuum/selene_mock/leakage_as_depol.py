# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Run the NVIDIA Selene CLI with the PECOS leakage substitution enabled."""
from functools import partial

from selene_nvidia import cli, model_config


if __name__ == "__main__":
    # Selene 0.2.18's CLI does not expose leak2depolar as an error-model
    # argument. Pass it to the same Helios-alpha factory the CLI already uses.
    model_config.qsystem_model_alpha = partial(model_config.qsystem_model_alpha,
                                              leak2depolar=True)
    cli.main()
