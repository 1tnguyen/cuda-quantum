/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace qlx::cudaq_qec {
/// Check the constraints imposed by the provider's measurement packet ABI.
mlir::LogicalResult validateRecord(mlir::Operation *op, mlir::Value handle,
                                   bool inverted);
mlir::LogicalResult validateWidth(mlir::Operation *op, uint64_t width);

void reset(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value stream);
/// Submit ordered raw Quake measurements to each stream. Routed packets can
/// outlive the branch that produced them and need function-scoped storage.
void submit(mlir::OpBuilder &builder, mlir::Location loc,
            mlir::ValueRange streams, mlir::ValueRange records, int64_t tag,
            mlir::Block *storage = nullptr);
/// Return scalar correction bits in model order, releasing provider storage.
llvm::SmallVector<mlir::Value> corrections(mlir::OpBuilder &builder,
                                           mlir::Location loc,
                                           mlir::Value stream, unsigned count,
                                           bool resetAfterRead = false);
bool isSubmission(mlir::func::CallOp call);
mlir::LogicalResult declareKernels(mlir::ModuleOp module,
                                   mlir::func::FuncOp entry);
} // namespace qlx::cudaq_qec
