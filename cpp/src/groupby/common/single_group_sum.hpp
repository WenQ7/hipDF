/*
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction/detail/reduction.hpp>
#include <cudf/utilities/traits.hpp>

namespace cudf::groupby::detail {

inline std::unique_ptr<column> single_group_sum(column_view const& input,
                                               data_type output_type,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  auto sum = cudf::reduction::detail::reduce(
    input, *make_sum_aggregation<reduce_aggregation>(), output_type, std::nullopt, stream, mr);
  auto result = make_column_from_scalar(*sum, 1, stream, mr);
  // The group result retains a validity mask if there were any null input values,
  // including when this group also contains non-null values.
  if (input.has_nulls() && !result->nullable()) {
    result->set_null_mask(create_null_mask(1, mask_state::ALL_VALID, stream, mr), 0);
  }
  return result;
}

inline std::unique_ptr<column> single_group_sum(column_view const& input,
                                               rmm::cuda_stream_view stream,
                                               rmm::device_async_resource_ref mr)
{
  return single_group_sum(input, input.type(), stream, mr);
}

}  // namespace cudf::groupby::detail
