# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Resolve the decoder kernel declarations against CUDA-QX on the active target."""

from cudaq.mlir import ir

RESET = "cudaq_qec.reset_decoder"
SUBMIT = "cudaq_qec.enqueue_syndromes"
CORRECTIONS = "cudaq_qec.get_corrections"
KERNELS = (RESET, SUBMIT, CORRECTIONS)


def decoder_vector_limit():
    # CUDA-QX's Quantinuum provider transports up to 64 events or corrections
    # per call. The simulation provider accepts arbitrary-length sequences.
    import cudaq
    return 64 if cudaq.get_target().name == "quantinuum" else 0


def link_decoder_kernels(module):
    declarations = {
        op.name.value: op
        for op in module.body.operations
        if op.operation.name == "func.func" and op.name.value in KERNELS
    }
    if not declarations:
        return module

    import cudaq_qec
    from cudaq import cudaq_runtime

    with module.context:
        for name, declaration in declarations.items():
            key = cudaq_qec.qec.__name__ + "." + name.split(".")[-1]
            registered = cudaq_runtime.checkRegisteredCppDeviceKernel(
                module, key)
            if registered is None:
                raise RuntimeError(
                    f"CUDA-QX has no registered device kernel for {key}")
            symbol, code = registered
            try:
                library = ir.Module.parse(code, context=module.context)
            except ir.MLIRError as error:
                raise RuntimeError(
                    f"Cannot parse the registered CUDA-QX kernel {key}. "
                    "Check that its target library was built with a compatible CUDA-Q compiler."
                ) from error
            definition = ir.SymbolTable(library.operation)[symbol]
            if definition.type != declaration.type:
                raise TypeError(
                    f"{name} requires {declaration.type}, got {definition.type}"
                )
            ir.SymbolTable.replace_all_symbol_uses(symbol, name,
                                                   library.operation)
            ir.SymbolTable.set_symbol_name(definition, name)
            if "cudaq-entrypoint" in definition.attributes:
                del definition.attributes["cudaq-entrypoint"]
            definition.attributes["sym_visibility"] = ir.StringAttr.get(
                "private")
            cudaq_runtime.updateModule(name, module, library)
        module.operation.verify()
    return module
