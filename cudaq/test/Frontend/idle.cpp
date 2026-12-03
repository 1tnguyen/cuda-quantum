/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

// RUN: cudaq-quake %s | cudaq-opt | FileCheck %s
// RUN: cudaq-quake %s | cudaq-opt --erase-idle | FileCheck %s --check-prefix=ERASE --implicit-check-not=quake.idle

#include "cudaq/qis/qubit_qis.h"

struct Idle {
  bool operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    cudaq::idle(q);
    return mz(q);
  }
};

// CHECK-LABEL: func.func @__nvqpp__mlirgen__Idle()
// CHECK: quake.x %[[Q:[a-zA-Z0-9_]+]]
// CHECK: quake.idle %[[Q]] : (!quake.ref) -> ()
// CHECK: quake.mz %[[Q]]
// ERASE-LABEL: func.func @__nvqpp__mlirgen__Idle()
// ERASE: quake.x %[[Q:[a-zA-Z0-9_]+]]
// ERASE: quake.mz %[[Q]]

struct SharedIdle {
  void operator()() __qpu__ {
    cudaq::qvector q(2);
    cudaq::idle(q[0], q[1]);
  }
};

// CHECK-LABEL: func.func @__nvqpp__mlirgen__SharedIdle()
// CHECK: quake.idle %{{.*}}, %{{.*}} : (!quake.ref, !quake.ref) -> ()
// ERASE-LABEL: func.func @__nvqpp__mlirgen__SharedIdle()
