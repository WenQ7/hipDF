/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compute_groupby.hpp"
#include "extract_single_pass_aggs.hpp"
#include "groupby/common/utils.hpp"
#include "helpers.cuh"

#ifdef CUDF_GFX938_SINGLE_GROUP_SUM
#include "single_group_sum.hpp"

#include <cudf/detail/copy.hpp>

#include <rmm/device_scalar.hpp>

#include <rocprim/device/device_reduce.hpp>
#include <rocprim/iterator/transform_iterator.hpp>

#include <cuda/std/bit>
#endif

#include <cudf/aggregation.hpp>
#include <cudf/detail/aggregation/result_cache.hpp>
#include <cudf/detail/groupby.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.cuh>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace cudf::groupby::detail::hash {
namespace {

#ifdef CUDF_GFX938_SINGLE_GROUP_SUM
bool has_one_fp64_key(column_view const& column, rmm::cuda_stream_view stream)
{
  auto const* keys = column.begin<double>();
  // A short prefix rejects ordinary mixed groups before allocating reduction scratch.
  // Matching the prefix never suffices: the device reduction below still verifies every row.
  double prefix[8];
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    prefix, keys, sizeof(prefix), cudaMemcpyDeviceToHost, stream.value()));
  stream.synchronize();
  if (!std::all_of(std::begin(prefix) + 1, std::end(prefix),
                   [&](double value) { return value == prefix[0]; })) {
    return false;
  }

  auto const matches_first = [keys] __device__(double value) {
    // Leave NaN keys and mixed signed zeroes to the row hash/equality implementation.
    auto const first = keys[0];
    return value == first &&
           cuda::std::bit_cast<uint64_t>(value) == cuda::std::bit_cast<uint64_t>(first);
  };
  auto const matches = rocprim::make_transform_iterator(keys, matches_first);
  auto const all     = [] __device__(bool left, bool right) { return left && right; };
  rmm::device_scalar<bool> uniform(stream, cudf::get_current_device_resource_ref());
  std::size_t bytes = 0;
  auto const reduce = [&](void* storage) {
    return rocprim::reduce(storage,
                           bytes,
                           matches,
                           uniform.data(),
                           true,
                           static_cast<std::size_t>(column.size()),
                           all,
                           stream.value());
  };
  CUDF_CUDA_TRY(reduce(nullptr));
  rmm::device_buffer scratch(bytes, stream, cudf::get_current_device_resource_ref());
  CUDF_CUDA_TRY(reduce(scratch.data()));
  return uniform.value(stream);
}
#endif

std::unique_ptr<table> dispatch_groupby(table_view const& keys,
                                        host_span<aggregation_request const> requests,
                                        cudf::detail::result_cache* cache,
                                        bool const keys_have_nulls,
                                        null_policy const include_null_keys,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr)
{
#ifdef CUDF_GFX938_SINGLE_GROUP_SUM
  // For large, potentially uniform FP64 keys, proving equality is cheaper than
  // allocating a hash table sized for the input and then extracting its single key.
  if (keys.num_rows() >= (1 << 20) && keys.num_columns() == 1 && requests.size() == 1 &&
      requests.front().aggregations.size() == 1 &&
      requests.front().aggregations.front()->kind == aggregation::SUM &&
      is_floating_point(requests.front().values.type()) &&
      keys.column(0).type().id() == type_id::FLOAT64 && !keys.column(0).nullable()) {
    if (has_one_fp64_key(keys.column(0), stream)) {
      auto const& request = requests.front();
      cache->add_result(request.values, *request.aggregations.front(),
                        single_group_sum(request.values, stream, mr));
      return std::make_unique<table>(cudf::detail::slice(keys, {0, 1}, stream).front(), stream, mr);
    }
  }
#endif

  auto const null_keys_are_equal  = null_equality::EQUAL;
  auto const has_null             = nullate::DYNAMIC{cudf::has_nested_nulls(keys)};
  auto const skip_rows_with_nulls = keys_have_nulls and include_null_keys == null_policy::EXCLUDE;

  auto preprocessed_keys = cudf::detail::row::hash::preprocessed_table::create(keys, stream);
  auto const comparator  = cudf::detail::row::equality::self_comparator{preprocessed_keys};
  auto const row_hash    = cudf::detail::row::hash::row_hasher{std::move(preprocessed_keys)};
  auto const d_row_hash  = row_hash.device_hasher(has_null);

  if (cudf::detail::has_nested_columns(keys)) {
    auto const d_row_equal = comparator.equal_to<true>(has_null, null_keys_are_equal);
    return compute_groupby<nullable_row_comparator_t>(
      keys, requests, skip_rows_with_nulls, d_row_equal, d_row_hash, cache, stream, mr);
  } else {
    auto const d_row_equal = comparator.equal_to<false>(has_null, null_keys_are_equal);
    return compute_groupby<row_comparator_t>(
      keys, requests, skip_rows_with_nulls, d_row_equal, d_row_hash, cache, stream, mr);
  }
}

// check if the target_type of the aggregation/type pair supports atomic operations
struct can_use_hash_groupby_fn {
  template <typename T, aggregation::Kind K>
    requires(cudf::is_nested<T>())
  bool operator()() const
  {
    // Currently, input values (not keys) of STRUCT and LIST types are not supported in any of
    // hash-based aggregations. For those situations, we fallback to sort-based aggregations.
    return false;
  }

  template <aggregation::Kind k>
  constexpr static bool uses_underlying_type()
  {
    return k == aggregation::MIN or k == aggregation::MAX or k == aggregation::SUM;
  }

  template <typename T, aggregation::Kind K>
    requires(cudf::is_fixed_point<T>())
  bool operator()() const
  {
    if constexpr (std::is_same_v<T, numeric::decimal128> && K == aggregation::SUM) { return true; }

    using TargetType       = cudf::detail::target_type_t<T, K>;
    using DeviceTargetType = std::
      conditional_t<uses_underlying_type<K>(), cudf::device_storage_type_t<TargetType>, TargetType>;
    if constexpr (not std::is_void_v<DeviceTargetType>) {
      return cudf::has_atomic_support<DeviceTargetType>();
    }
    return false;
  }

  template <typename T, aggregation::Kind K>
    requires(not cudf::is_nested<T>() and not cudf::is_fixed_point<T>())
  bool operator()() const
  {
    using TargetType = cudf::detail::target_type_t<T, K>;
    if constexpr (not std::is_void_v<TargetType>) { return cudf::has_atomic_support<TargetType>(); }
    return false;
  }
};

}  // namespace

/**
 * @brief Indicates if a set of aggregation requests can be satisfied with a
 * hash-based groupby implementation.
 *
 * @param requests The set of columns to aggregate and the aggregations to
 * perform
 * @return true A hash-based groupby should be used
 * @return false A hash-based groupby should not be used
 */
bool can_use_hash_groupby(host_span<aggregation_request const> requests)
{
  return std::all_of(requests.begin(), requests.end(), [](aggregation_request const& r) {
    auto const v_type = is_dictionary(r.values.type())
                          ? cudf::dictionary_column_view(r.values).keys().type()
                          : r.values.type();

    return std::all_of(r.aggregations.begin(), r.aggregations.end(), [v_type](auto const& a) {
      if (not is_hash_aggregation(a->kind)) { return false; }
      // compound aggregations are made up of simple aggregations
      auto const agg_kinds = get_simple_aggregations(*a, v_type);
      return std::all_of(agg_kinds.begin(), agg_kinds.end(), [v_type = v_type](auto k) {
        return cudf::detail::dispatch_type_and_aggregation(v_type, k, can_use_hash_groupby_fn{});
      });
    });
  });
}

// Hash-based groupby
std::pair<std::unique_ptr<table>, std::vector<aggregation_result>> groupby(
  table_view const& keys,
  host_span<aggregation_request const> requests,
  null_policy include_null_keys,
  rmm::cuda_stream_view stream,
  rmm::device_async_resource_ref mr)
{
  cudf::detail::result_cache cache(requests.size());

  std::unique_ptr<table> unique_keys =
    dispatch_groupby(keys, requests, &cache, cudf::has_nulls(keys), include_null_keys, stream, mr);

  return std::pair(std::move(unique_keys), extract_results(requests, cache, stream, mr));
}
}  // namespace cudf::groupby::detail::hash
