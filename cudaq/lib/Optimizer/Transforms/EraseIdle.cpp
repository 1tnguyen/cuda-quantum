/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "cudaq/Optimizer/Dialect/Quake/QuakeOps.h"
#include "cudaq/Optimizer/Transforms/Passes.h"

namespace cudaq::opt {
#define GEN_PASS_DEF_ERASEIDLE
#include "cudaq/Optimizer/Transforms/Passes.h.inc"
} // namespace cudaq::opt

namespace {
class EraseIdlePass : public cudaq::opt::impl::EraseIdleBase<EraseIdlePass> {
  void runOnOperation() override {
    getOperation()->walk([](cudaq::quake::IdleOp idle) {
      auto wires = idle.getWires().begin();
      for (mlir::Value target : idle.getTargets())
        if (mlir::isa<cudaq::quake::WireType>(target.getType()))
          (*wires++).replaceAllUsesWith(target);
      idle.erase();
    });
  }
};
} // namespace
