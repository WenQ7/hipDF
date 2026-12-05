/*
 * SPDX-License-Identifier: Apache-2.0
 */

#include "simple.cuh"

// Isolate these common device reductions so they keep Release optimization.
#define CUDF_GFX936_SUM_INSTANTIATION template
#include "gfx936_sum_instantiations.cuh"
#undef CUDF_GFX936_SUM_INSTANTIATION
