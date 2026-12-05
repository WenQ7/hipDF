/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

namespace cudf::reduction::simple::detail {

using sum_init = std::optional<std::reference_wrapper<scalar const>>;
using sum_op   = reduction::detail::op::sum;

CUDF_GFX936_SUM_INSTANTIATION std::unique_ptr<scalar> simple_reduction<int64_t, int64_t, sum_op>(
  column_view const&, sum_init, rmm::cuda_stream_view, rmm::device_async_resource_ref);
CUDF_GFX936_SUM_INSTANTIATION std::unique_ptr<scalar> simple_reduction<float, float, sum_op>(
  column_view const&, sum_init, rmm::cuda_stream_view, rmm::device_async_resource_ref);
CUDF_GFX936_SUM_INSTANTIATION std::unique_ptr<scalar> simple_reduction<double, double, sum_op>(
  column_view const&, sum_init, rmm::cuda_stream_view, rmm::device_async_resource_ref);

}  // namespace cudf::reduction::simple::detail
