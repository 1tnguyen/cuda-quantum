/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#include "CudaQecKernels.h"
#include "cudaq/Optimizer/Builder/Intrinsics.h"
#include "cudaq/Optimizer/Dialect/CC/CCOps.h"
#include "cudaq/Optimizer/Dialect/Quake/QuakeTypes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;

namespace qlx::cudaq_qec {
namespace {
constexpr unsigned maxPacketWidth = 64;
constexpr StringLiteral resetDecoder = "cudaq_qec.reset_decoder";
constexpr StringLiteral enqueueSyndromes = "cudaq_qec.enqueue_syndromes";
constexpr StringLiteral getCorrections = "cudaq_qec.get_corrections";

} // namespace

LogicalResult validateRecord(Operation *op, Value handle, bool inverted) {
  if (!handle || !isa<cudaq::quake::MeasureType>(handle.getType()) || inverted)
    return op->emitOpError(
        "CUDA-QX submissions require raw measurement records");
  return success();
}

LogicalResult validateWidth(Operation *op, uint64_t width) {
  if (width > maxPacketWidth)
    return op->emitOpError("decoder supports at most 64 observables");
  return success();
}

void reset(OpBuilder &builder, Location loc, Value stream) {
  func::CallOp::create(builder, loc, resetDecoder, TypeRange{},
                       ValueRange{stream});
}

bool isSubmission(func::CallOp call) {
  return call.getCallee() == enqueueSyndromes;
}

void submit(OpBuilder &builder, Location loc, ValueRange streams,
            ValueRange records, int64_t tag, Block *storage) {
  auto word = [&](int64_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc, value, 64);
  };
  auto handle = cudaq::quake::MeasureType::get(builder.getContext());
  for (size_t offset = 0; offset < records.size(); offset += maxPacketWidth) {
    auto batch = records.slice(
        offset, std::min<size_t>(maxPacketWidth, records.size() - offset));
    auto array =
        cudaq::cc::ArrayType::get(builder.getContext(), handle, batch.size());
    Value buffer;
    {
      OpBuilder::InsertionGuard guard(builder);
      if (storage)
        builder.setInsertionPointToStart(storage);
      buffer = cudaq::cc::AllocaOp::create(builder, loc, array);
    }
    for (auto [index, event] : llvm::enumerate(batch)) {
      Value slot = cudaq::cc::ComputePtrOp::create(
          builder, loc, cudaq::cc::PointerType::get(handle), buffer,
          ArrayRef<cudaq::cc::ComputePtrArg>{static_cast<int32_t>(index)});
      cudaq::cc::StoreOp::create(builder, loc, event, slot);
    }
    Value events = cudaq::cc::SequenceInitOp::create(
        builder, loc, cudaq::cc::SequenceType::get(handle), buffer,
        word(batch.size()));
    Value round = word(tag);
    for (Value stream : streams)
      func::CallOp::create(builder, loc, enqueueSyndromes, TypeRange{},
                           ValueRange{stream, events, round});
  }
}

SmallVector<Value> corrections(OpBuilder &builder, Location loc, Value stream,
                               unsigned count, bool resetAfterRead) {
  auto bit = builder.getI1Type();
  auto byte = builder.getIntegerType(8);
  auto ptr = cudaq::cc::PointerType::get(byte);
  Value width = arith::ConstantIntOp::create(builder, loc, count, 64);
  Value clear = arith::ConstantIntOp::create(builder, loc, 0, 1);
  Value result =
      func::CallOp::create(builder, loc, getCorrections,
                           TypeRange{cudaq::cc::SequenceType::get(bit)},
                           ValueRange{stream, width, clear})
          .getResult(0);
  Value data = cudaq::cc::SequenceDataOp::create(builder, loc, ptr, result);
  Value array = cudaq::cc::CastOp::create(
      builder, loc,
      cudaq::cc::PointerType::get(cudaq::cc::ArrayType::get(byte)), data);
  SmallVector<Value> flips;
  for (unsigned i = 0; i < count; ++i) {
    Value address = cudaq::cc::ComputePtrOp::create(
        builder, loc, ptr, array,
        ArrayRef<cudaq::cc::ComputePtrArg>{static_cast<int32_t>(i)});
    Value value = cudaq::cc::LoadOp::create(builder, loc, address);
    flips.push_back(arith::TruncIOp::create(builder, loc, bit, value));
  }
  func::CallOp::create(builder, loc, "free", TypeRange{}, ValueRange{data});
  // The provider's read flag only clears accumulated corrections. A new
  // decoding window also needs fresh syndrome history and protocol state.
  if (resetAfterRead)
    reset(builder, loc, stream);
  return flips;
}

LogicalResult declareKernels(ModuleOp module, func::FuncOp entry) {
  SymbolTable symbols(module);
  entry.walk([&](func::CallOp call) {
    if ((call.getCallee() != resetDecoder &&
         call.getCallee() != enqueueSyndromes &&
         call.getCallee() != getCorrections) ||
        symbols.lookup(call.getCallee()))
      return;
    auto declaration = func::FuncOp::create(
        call.getLoc(), call.getCallee(),
        FunctionType::get(module.getContext(), call.getOperandTypes(),
                          call.getResultTypes()));
    declaration.setPrivate();
    symbols.insert(declaration);
  });
  if (module.lookupSymbol(getCorrections) &&
      failed(cudaq::IRBuilder::atBlockEnd(module.getBody())
                 .loadIntrinsic(module, "free"))) {
    return failure();
  }
  return success();
}
} // namespace qlx::cudaq_qec
