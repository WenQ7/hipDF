/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compute_groupby.hpp"
#include "extract_single_pass_aggs.hpp"
#include "groupby/common/utils.hpp"
#include "helpers.cuh"

#ifdef CUDF_ENABLE_GROUPBY_SUM_FAST_PATHS
#include "groupby/common/single_group_sum.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/utilities/device_atomics.cuh>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <rocprim/device/device_reduce.hpp>
#include <rocprim/iterator/transform_iterator.hpp>

#include <cuda/atomic>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <limits>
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

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf::groupby::detail::hash {
namespace {

#ifdef CUDF_ENABLE_GROUPBY_SUM_FAST_PATHS
bool has_one_floating_key(column_view const& column, rmm::cuda_stream_view stream)
{
  auto const* keys = column.begin<double>();
  // Compare against the first key on the device. Preserve the hash path for
  // NaNs and mixed signed zeroes without synchronizing to sample a prefix.
  auto const matches_first = [keys] __device__(double value) {
    auto const first = keys[0];
    return value == first &&
           cuda::std::bit_cast<std::uint64_t>(value) == cuda::std::bit_cast<std::uint64_t>(first);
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

struct key_bounds {
  std::int32_t lo;
  std::int32_t hi;
};

key_bounds integer_key_bounds(column_view const& keys, rmm::cuda_stream_view stream)
{
  auto const scratch = cudf::get_current_device_resource_ref();
  return thrust::transform_reduce(
    rmm::exec_policy_nosync(stream, scratch),
    keys.begin<std::int32_t>(),
    keys.end<std::int32_t>(),
    [] __device__(std::int32_t key) { return key_bounds{key, key}; },
    key_bounds{std::numeric_limits<std::int32_t>::max(), std::numeric_limits<std::int32_t>::min()},
    [] __device__(key_bounds a, key_bounds b) {
      return key_bounds{a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
    });
}

// A bounded key range allows direct addressing instead of a hash table sized
// for the input. Keep presence separate from the sum so zero sums survive.
std::unique_ptr<table> try_dense_sum(column_view const& keys,
                                     key_bounds range,
                                     aggregation_request const& request,
                                     cudf::detail::result_cache* cache,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{
  auto const scratch = cudf::get_current_device_resource_ref();
  auto const width   = std::int64_t{range.hi} - range.lo + 1;
  // Spread hot keys over several partial sums. Keep the total scratch bounded
  // even for ranges with many gaps, using at most one bin per 16 input rows.
  if (width > keys.size() / 16) { return nullptr; }
  auto const size    = static_cast<size_type>(width);
  auto const stride  = size | 1;  // Avoid a power-of-two stride between partials.
  size_type partials = 1;
  while (partials < 32 && 2 * partials <= keys.size() / 16 / stride) { partials *= 2; }

  struct bin {
    std::int64_t total;
    std::int32_t present;
  };
  rmm::device_uvector<bin> bins(partials * stride, stream, scratch);
  CUDF_CUDA_TRY(cudaMemsetAsync(bins.data(), 0, bins.size() * sizeof(bin), stream.value()));
  auto const first = cuda::counting_iterator<size_type>{0};
  thrust::for_each_n(
    rmm::exec_policy_nosync(stream, scratch),
    first,
    keys.size(),
    [keys   = keys.begin<std::int32_t>(),
     values = request.values.begin<std::int32_t>(),
     bins   = bins.data(),
     lo     = range.lo,
     stride,
     partials] __device__(size_type row) {
      auto const partial = (row / 64) & (partials - 1);
      auto& b            = bins[partial * stride + (keys[row] - lo)];
      cuda::atomic_ref<std::int32_t, cuda::thread_scope_device> present{b.present};
      if (!present.load(cuda::std::memory_order_relaxed)) {
        present.store(1, cuda::std::memory_order_relaxed);
      }
      cudf::detail::atomic_add(&b.total, std::int64_t{values[row]});
    });

  if (partials > 1) {
    thrust::for_each_n(
      rmm::exec_policy_nosync(stream, scratch),
      first,
      size,
      [bins = bins.data(), stride, partials] __device__(size_type i) {
        auto sum = bins[i];
        for (size_type part = 1; part < partials; ++part) {
          auto const& next = bins[part * stride + i];
          sum.total += next.total;
          sum.present |= next.present;
        }
        bins[i] = sum;
      });
  }

  rmm::device_uvector<size_type> indices(size, stream, scratch);
  auto const end = thrust::copy_if(rmm::exec_policy_nosync(stream, scratch),
                                   first,
                                   first + size,
                                   indices.begin(),
                                   [bins = bins.data()] __device__(size_type i) {
                                     return bins[i].present != 0;
                                   });
  auto const groups = static_cast<size_type>(end - indices.begin());
  auto result_keys   = make_numeric_column(keys.type(), groups, mask_state::UNALLOCATED, stream, mr);
  auto sums =
    make_numeric_column(data_type{type_id::INT64}, groups, mask_state::UNALLOCATED, stream, mr);
  thrust::for_each_n(
    rmm::exec_policy_nosync(stream, scratch),
    first,
    groups,
    [indices = indices.data(),
     keys    = result_keys->mutable_view().data<std::int32_t>(),
     sums    = sums->mutable_view().data<std::int64_t>(),
     bins    = bins.data(),
     lo      = range.lo] __device__(size_type i) {
      auto const slot = indices[i];
      keys[i]         = lo + slot;
      sums[i]         = bins[slot].total;
    });
  cache->add_result(request.values, *request.aggregations.front(), std::move(sums));
  std::vector<std::unique_ptr<column>> columns;
  columns.emplace_back(std::move(result_keys));
  return std::make_unique<table>(std::move(columns));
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
#ifdef CUDF_ENABLE_GROUPBY_SUM_FAST_PATHS
  // For large, potentially uniform primitive keys, proving equality is cheaper than
  // allocating a hash table sized for the input and then extracting its single key.
  if (keys.num_rows() >= (1 << 20) && keys.num_columns() == 1 && requests.size() == 1 &&
      requests.front().aggregations.size() == 1 &&
      requests.front().aggregations.front()->kind == aggregation::SUM && !keys.column(0).nullable()) {
    auto const& request = requests.front();
    auto const keys_col = keys.column(0);
    auto const key_type = keys_col.type().id();
    auto const val_type = request.values.type();
    bool uniform = false;
    if (key_type == type_id::INT32 && val_type.id() == type_id::INT32) {
      // One range reduction proves both uniformity and the direct-addressing bounds.
      auto const range = integer_key_bounds(keys_col, stream);
      uniform          = range.lo == range.hi;
      if (!uniform && !request.values.nullable()) {
        if (auto result = try_dense_sum(keys_col, range, request, cache, stream, mr)) {
          return result;
        }
      }
    } else if (key_type == type_id::FLOAT64 && is_floating_point(val_type)) {
      uniform = has_one_floating_key(keys_col, stream);
    }
    if (uniform) {
      auto const output_type = cudf::detail::target_type(val_type, aggregation::SUM);
      cache->add_result(request.values, *request.aggregations.front(),
                        single_group_sum(request.values, output_type, stream, mr));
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
