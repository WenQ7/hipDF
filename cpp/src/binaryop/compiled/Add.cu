/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2022, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "binary_ops.cuh"

#include <thrust/transform.h>

#include <cstdint>

namespace cudf::binops::compiled {
void apply_add(mutable_column_view& out,
               column_view const& lhs,
               column_view const& rhs,
               bool is_lhs_scalar,
               bool is_rhs_scalar,
               rmm::cuda_stream_view stream)
{
  if (!is_lhs_scalar && !is_rhs_scalar && out.type().id() == type_id::INT32 &&
      lhs.type() == out.type() && rhs.type() == out.type()) {
    thrust::transform(rmm::exec_policy_nosync(stream),
                      lhs.begin<std::int32_t>(),
                      lhs.end<std::int32_t>(),
                      rhs.begin<std::int32_t>(),
                      out.begin<std::int32_t>(),
                      ops::Add{});
    return;
  }

  apply_binary_op<ops::Add>(out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, stream);
}
}  // namespace cudf::binops::compiled
