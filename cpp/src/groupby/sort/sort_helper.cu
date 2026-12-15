/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// MIT License
//
// Modifications Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "common_utils.cuh"
#include "stream_compaction/stream_compaction_common.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/algorithms/copy_if.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/gather.cuh>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/groupby/sort_helper.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/labeling/label_segments.cuh>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/detail/scatter.hpp>
#include <cudf/detail/sequence.hpp>
#include <cudf/detail/sorting.hpp>
#include <cudf/strings/string_view.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/iterator>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/unique.h>

#include <algorithm>
#include <numeric>
#include <tuple>

namespace cudf {
namespace groupby {
namespace detail {
namespace sort {

sort_groupby_helper::sort_groupby_helper(table_view const& keys,
                                         null_policy include_null_keys,
                                         sorted keys_pre_sorted,
                                         std::vector<null_order> const& null_precedence)
  : _keys(keys),
    _num_keys(-1),
    _keys_pre_sorted(keys_pre_sorted),
    _include_null_keys(include_null_keys),
    _null_precedence(null_precedence)
{
  // Cannot depend on caller's sorting if the column contains nulls,
  // and null values are to be excluded.
  // Re-sort the data, to filter out nulls more easily.
  if (keys_pre_sorted == sorted::YES and include_null_keys == null_policy::EXCLUDE and
      has_nulls(keys)) {
    _keys_pre_sorted = sorted::NO;
  }
};

size_type sort_groupby_helper::num_keys(rmm::cuda_stream_view stream)
{
  if (_num_keys > -1) return _num_keys;

  if (_include_null_keys == null_policy::EXCLUDE and has_nulls(_keys)) {
    // The number of rows w/o null values `n` is indicated by number of valid bits
    // in the row bitmask. When `_include_null_keys == NO`, then only rows `[0, n)`
    // in the sorted keys are considered for grouping.
    _num_keys = keys_bitmask_column(stream).size() - keys_bitmask_column(stream).null_count();
  } else {
    _num_keys = _keys.num_rows();
  }

  return _num_keys;
}

column_view sort_groupby_helper::key_sort_order(rmm::cuda_stream_view stream)
{
  auto sliced_key_sorted_order = [stream, this]() {
    return cudf::detail::slice(this->_key_sorted_order->view(), 0, this->num_keys(stream), stream);
  };

  if (_key_sorted_order) { return sliced_key_sorted_order(); }

  if (_keys_pre_sorted == sorted::YES) {
    _key_sorted_order = cudf::detail::sequence(
      _keys.num_rows(),
      numeric_scalar<size_type>(0, true, stream, cudf::get_current_device_resource_ref()),
      numeric_scalar<size_type>(1, true, stream, cudf::get_current_device_resource_ref()),
      stream,
      cudf::get_current_device_resource_ref());
    return sliced_key_sorted_order();
  }

  if (_include_null_keys == null_policy::INCLUDE || !cudf::has_nulls(_keys)) {  // SQL style
    auto const precedence = _null_precedence.empty()
                              ? std::vector(_keys.num_columns(), null_order::AFTER)
                              : _null_precedence;
    _key_sorted_order     = cudf::detail::stable_sorted_order(
      _keys, {}, precedence, stream, cudf::get_current_device_resource_ref());
  } else {  // Pandas style
    // Temporarily prepend the keys table with a column that indicates the
    // presence of a null value within a row. This allows moving all rows that
    // contain a null value to the end of the sorted order.

    auto const augmented_keys = table_view({table_view({keys_bitmask_column(stream)}), _keys});
    auto const precedence     = [&]() {
      auto precedence = _null_precedence.empty()
                              ? std::vector<null_order>(_keys.num_columns(), null_order::AFTER)
                              : _null_precedence;
      precedence.insert(precedence.begin(), null_order::AFTER);
      return precedence;
    }();

    _key_sorted_order = cudf::detail::stable_sorted_order(
      augmented_keys, {}, precedence, stream, cudf::get_current_device_resource_ref());

    // All rows with one or more null values are at the end of the resulting sorted order.
  }

  return sliced_key_sorted_order();
}

#ifdef __HIP_PLATFORM_AMD__
template <typename T>
std::unique_ptr<sort_groupby_helper::index_vector> dense_sorted_offsets(column_view keys,
                                                                       rmm::cuda_stream_view stream)
{
  auto const n = keys.size();
  auto const values = keys.data<T>();
  T first, last;
  CUDF_CUDA_TRY(cudaMemcpyAsync(&first, values, sizeof(T), cudaMemcpyDeviceToHost, stream.value()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(&last, values + n - 1, sizeof(T), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  bool const ascending = first <= last;
  auto const span = ascending ? uint64_t(last) - uint64_t(first) : uint64_t(first) - uint64_t(last);
  if (span > 1023) { return {}; }
  auto const possible = static_cast<size_type>(span + 1);
  auto result = std::make_unique<sort_groupby_helper::index_vector>(possible + 1, stream);
  thrust::transform(rmm::exec_policy_nosync(stream), cuda::counting_iterator<size_type>{0},
                    cuda::counting_iterator<size_type>{possible}, result->begin(),
                    [values, first, n, ascending] __device__(size_type step) {
                      T const key = ascending ? first + static_cast<T>(step) : first - static_cast<T>(step);
                      size_type lo = 0, hi = n;
                      while (lo < hi) {
                        auto const mid = lo + (hi - lo) / 2;
                        if (ascending ? values[mid] < key : values[mid] > key) { lo = mid + 1; }
                        else { hi = mid; }
                      }
                      return lo;
                    });
  auto end = thrust::unique(rmm::exec_policy_nosync(stream), result->begin(), result->begin() + possible);
  auto const groups = static_cast<size_type>(end - result->begin());
  result->set_element_async(groups, n, stream);
  result->resize(groups + 1, stream);
  return result;
}
#endif

sort_groupby_helper::index_vector const& sort_groupby_helper::group_offsets(
  rmm::cuda_stream_view stream)
{
  if (_group_offsets) return *_group_offsets;

  auto const size = num_keys(stream);
#ifdef __HIP_PLATFORM_AMD__
  if (is_presorted() && size >= (1 << 20) && _keys.num_columns() == 1) {
    auto const key = _keys.column(0);
    if (key.size() == size && !key.has_nulls()) {
      index_vector_ptr result;
      if (key.type().id() == type_id::INT32) result = dense_sorted_offsets<int32_t>(key, stream);
      if (key.type().id() == type_id::INT64) result = dense_sorted_offsets<int64_t>(key, stream);
      if (result) {
        _group_offsets = std::move(result);
        return *_group_offsets;
      }
    }
  }
#endif
  // Create a temporary variable and only set _group_offsets right before the return.
  // This way, a 2nd (parallel) call to this will not be given a partially created object.
  auto group_offsets = std::make_unique<index_vector>(size + 1, stream);

  auto const comparator = cudf::detail::row::equality::self_comparator{_keys, stream};

  auto const find_group_starts = [&](auto sorted_order) {
    if (cudf::detail::has_nested_columns(_keys)) {
      auto const d_key_equal = comparator.equal_to<true>(
        cudf::nullate::DYNAMIC{cudf::has_nested_nulls(_keys)}, null_equality::EQUAL);
      // Precompute nested row comparisons to keep the compaction kernel small.
      auto result       = rmm::device_uvector<bool>(size, stream);
      auto const itr    = cuda::counting_iterator<size_type>{0};
      auto const row_eq = permuted_row_equality_comparator(d_key_equal, sorted_order);
      auto const ufn    = cudf::detail::unique_copy_fn<decltype(itr), decltype(row_eq)>{
        itr, duplicate_keep_option::KEEP_FIRST, row_eq, size - 1};
      thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                        itr,
                        itr + size,
                        result.begin(),
                        ufn);
      return cudf::detail::copy_if(
        itr, itr + size, result.begin(), group_offsets->begin(), cuda::std::identity{}, stream);
    }
    auto const d_key_equal = comparator.equal_to<false>(
      cudf::nullate::DYNAMIC{cudf::has_nested_nulls(_keys)}, null_equality::EQUAL);
    return thrust::unique_copy(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      cuda::counting_iterator<size_type>{0},
      cuda::counting_iterator<size_type>{size},
      group_offsets->begin(),
      permuted_row_equality_comparator(d_key_equal, sorted_order));
  };

  // For presorted keys, group offsets are already in input row order.
  auto const result_end = is_presorted()
                            ? find_group_starts(cuda::counting_iterator<size_type>{0})
                            : find_group_starts(key_sort_order(stream).data<size_type>());

  auto const num_groups = cuda::std::distance(group_offsets->begin(), result_end);
  group_offsets->set_element_async(num_groups, size, stream);
  group_offsets->resize(num_groups + 1, stream);

  _group_offsets = std::move(group_offsets);
  return *_group_offsets;
}

sort_groupby_helper::index_vector const& sort_groupby_helper::group_labels(
  rmm::cuda_stream_view stream)
{
  if (_group_labels) return *_group_labels;

  // Create a temporary variable and only set _group_labels right before the return.
  // This way, a 2nd (parallel) call to this will not be given a partially created object.
  auto group_labels = std::make_unique<index_vector>(num_keys(stream), stream);

  if (num_keys(stream)) {
    auto const& offsets = group_offsets(stream);
    cudf::detail::label_segments(
      offsets.begin(), offsets.end(), group_labels->begin(), group_labels->end(), stream);
  }

  _group_labels = std::move(group_labels);
  return *_group_labels;
}

column_view sort_groupby_helper::unsorted_keys_labels(rmm::cuda_stream_view stream)
{
  if (_unsorted_keys_labels) return _unsorted_keys_labels->view();

  column_ptr temp_labels = make_numeric_column(data_type(type_to_id<size_type>()),
                                               _keys.num_rows(),
                                               mask_state::ALL_NULL,
                                               stream,
                                               cudf::get_current_device_resource_ref());

  auto group_labels_view = cudf::column_view(data_type(type_to_id<size_type>()),
                                             group_labels(stream).size(),
                                             group_labels(stream).data(),
                                             nullptr,
                                             0);

  auto scatter_map = key_sort_order(stream);

  std::unique_ptr<table> t_unsorted_keys_labels =
    cudf::detail::scatter(table_view({group_labels_view}),
                          scatter_map,
                          table_view({temp_labels->view()}),
                          stream,
                          cudf::get_current_device_resource_ref());

  _unsorted_keys_labels = std::move(t_unsorted_keys_labels->release()[0]);

  return _unsorted_keys_labels->view();
}

column_view sort_groupby_helper::keys_bitmask_column(rmm::cuda_stream_view stream)
{
  if (_keys_bitmask_column) return _keys_bitmask_column->view();

  auto [row_bitmask, null_count] =
    cudf::detail::bitmask_and(_keys, stream, cudf::get_current_device_resource_ref());

  auto const zero =
    numeric_scalar<int8_t>(0, true, stream, cudf::get_current_device_resource_ref());
  // Create a temporary variable and only set _keys_bitmask_column right before the return.
  // This way, a 2nd (parallel) call to this will not be given a partially created object.
  auto keys_bitmask_column = cudf::detail::sequence(
    _keys.num_rows(), zero, zero, stream, cudf::get_current_device_resource_ref());
  keys_bitmask_column->set_null_mask(std::move(row_bitmask), null_count);

  _keys_bitmask_column = std::move(keys_bitmask_column);
  return _keys_bitmask_column->view();
}

sort_groupby_helper::column_ptr sort_groupby_helper::sorted_values(
  column_view const& values, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  column_ptr values_sort_order =
    cudf::detail::stable_sorted_order(table_view({unsorted_keys_labels(stream), values}),
                                      {},
                                      std::vector<null_order>(2, null_order::AFTER),
                                      stream,
                                      mr);

  // Zero-copy slice this sort order so that its new size is num_keys()
  column_view gather_map =
    cudf::detail::slice(values_sort_order->view(), 0, num_keys(stream), stream);

  auto sorted_values_table = cudf::detail::gather(table_view({values}),
                                                  gather_map,
                                                  cudf::out_of_bounds_policy::DONT_CHECK,
                                                  cudf::negative_index_policy::NOT_ALLOWED,
                                                  stream,
                                                  mr);

  return std::move(sorted_values_table->release()[0]);
}

sort_groupby_helper::column_ptr sort_groupby_helper::grouped_values(
  column_view const& values, rmm::cuda_stream_view stream, rmm::device_async_resource_ref mr)
{
  auto gather_map = key_sort_order(stream);

  auto grouped_values_table = cudf::detail::gather(table_view({values}),
                                                   gather_map,
                                                   cudf::out_of_bounds_policy::DONT_CHECK,
                                                   cudf::negative_index_policy::NOT_ALLOWED,
                                                   stream,
                                                   mr);

  return std::move(grouped_values_table->release()[0]);
}

std::unique_ptr<table> sort_groupby_helper::unique_keys(rmm::cuda_stream_view stream,
                                                        rmm::device_async_resource_ref mr)
{
  auto const& offsets = group_offsets(stream);
  if (is_presorted()) {
    return cudf::detail::gather(
      _keys, offsets.begin(), offsets.end() - 1, out_of_bounds_policy::DONT_CHECK, stream, mr);
  }

  auto idx_data = key_sort_order(stream).data<size_type>();
  auto gather_map_it =
    thrust::make_transform_iterator(offsets.begin(),
                                    cuda::proclaim_return_type<size_type>(
                                      [idx_data] __device__(size_type i) { return idx_data[i]; }));

  return cudf::detail::gather(_keys,
                              gather_map_it,
                              gather_map_it + num_groups(stream),
                              out_of_bounds_policy::DONT_CHECK,
                              stream,
                              mr);
}

std::unique_ptr<table> sort_groupby_helper::sorted_keys(rmm::cuda_stream_view stream,
                                                        rmm::device_async_resource_ref mr)
{
  return cudf::detail::gather(_keys,
                              key_sort_order(stream),
                              cudf::out_of_bounds_policy::DONT_CHECK,
                              cudf::negative_index_policy::NOT_ALLOWED,
                              stream,
                              mr);
}

}  // namespace sort
}  // namespace detail
}  // namespace groupby
}  // namespace cudf
