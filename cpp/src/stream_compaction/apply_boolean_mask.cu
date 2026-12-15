/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/copy_if.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/stream_compaction.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <algorithm>

#ifdef CUDF_GFX938_FILTER
#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <hipcub/hipcub.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#endif

namespace {
// Returns true if the mask is `true` and valid (non-null) for index i
template <bool has_nulls = true>
struct retention_mask_filter {
  cudf::column_device_view mask;

  __device__ inline bool operator()(cudf::size_type i) const noexcept
  {
    if constexpr (has_nulls) {
      return mask.is_valid(i) and mask.data<bool>()[i];
    } else {
      return mask.data<bool>()[i];
    }
  }
};

// Returns true if the mask is `false` and valid (non-null) for index i
template <bool has_nulls = true>
struct deletion_mask_filter {
  cudf::column_device_view mask;

  __device__ inline bool operator()(cudf::size_type i) const noexcept
  {
    if constexpr (has_nulls) {
      return mask.is_valid(i) and not mask.data<bool>()[i];
    } else {
      return not mask.data<bool>()[i];
    }
  }
};


#ifdef CUDF_GFX938_FILTER
constexpr int filter_threads = 256;
constexpr int items_per_thread = 4;
constexpr int max_fused_columns = 2;

struct filter_mask_view {
  bool const* values;
  cudf::bitmask_type const* validity;
  cudf::size_type offset;
  cudf::size_type rows;
  bool retain;

  // Each lane owns adjacent rows, so its exclusive block prefix preserves row order.
  __device__ unsigned selected(cudf::size_type row) const noexcept
  {
    unsigned bits = 0;
    if (validity == nullptr && row <= rows - items_per_thread) {
#pragma unroll
      for (int j = 0; j < items_per_thread; ++j) {
        bits |= static_cast<unsigned>(values[row + j] == retain) << j;
      }
      return bits;
    }
#pragma unroll
    for (int j = 0; j < items_per_thread; ++j) {
      auto const i = row + j;
      if (i < rows && (validity == nullptr || cudf::bit_is_set(validity, offset + i)) &&
          values[i] == retain) {
        bits |= 1u << j;
      }
    }
    return bits;
  }
};

__global__ void __launch_bounds__(filter_threads)
  count_filter_tiles(filter_mask_view mask, cudf::size_type* counts)
{
  using reduce = hipcub::BlockReduce<cudf::size_type, filter_threads>;
  __shared__ typename reduce::TempStorage storage;
  auto const first = static_cast<cudf::size_type>((blockIdx.x * blockDim.x + threadIdx.x) *
                                                  items_per_thread);
  auto const count = reduce(storage).Sum(__popc(mask.selected(first)));
  if (threadIdx.x == 0) { counts[blockIdx.x] = count; }
}

__global__ void __launch_bounds__(filter_threads)
  prefix_filter_tiles(cudf::size_type* counts, cudf::size_type tiles)
{
  using scan = hipcub::BlockScan<cudf::size_type, filter_threads>;
  __shared__ typename scan::TempStorage storage;
  // Scan one subtotal per thread, then expand the local offsets in registers.
  // ExclusiveSum supplies the same chunk total to every thread.
  constexpr int tiles_per_thread = 8;
  cudf::size_type base           = 0;
  for (cudf::size_type chunk = 0; chunk < tiles; chunk += filter_threads * tiles_per_thread) {
    auto const i = chunk + static_cast<cudf::size_type>(threadIdx.x) * tiles_per_thread;
    cudf::size_type values[tiles_per_thread];
    cudf::size_type count = 0;
#pragma unroll
    for (int j = 0; j < tiles_per_thread; ++j) {
      values[j] = i + j < tiles ? counts[i + j] : 0;
      count += values[j];
    }
    cudf::size_type prefix, total;
    scan(storage).ExclusiveSum(count, prefix, total);
#pragma unroll
    for (int j = 0; j < tiles_per_thread; ++j) {
      if (i + j < tiles) { counts[i + j] = base + prefix; }
      prefix += values[j];
    }
    base += total;
    __syncthreads();
  }
  if (threadIdx.x == 0) { counts[tiles] = base; }
}

struct filter_columns {
  char const* source[max_fused_columns];
  char* dest[max_fused_columns];
  int count;
};

__global__ void __launch_bounds__(filter_threads)
  scatter_filter_tiles(filter_mask_view mask, cudf::size_type const* offsets, filter_columns cols)
{
  using scan = hipcub::BlockScan<cudf::size_type, filter_threads>;
  __shared__ typename scan::TempStorage storage;
  auto const first = static_cast<cudf::size_type>((blockIdx.x * blockDim.x + threadIdx.x) *
                                                  items_per_thread);
  auto const bits = mask.selected(first);
  cudf::size_type prefix;
  scan(storage).ExclusiveSum(__popc(bits), prefix);
  auto pos = offsets[blockIdx.x] + prefix;
#pragma unroll
  for (int j = 0; j < items_per_thread; ++j) {
    if ((bits & (1u << j)) != 0) {
#pragma unroll
      for (int c = 0; c < max_fused_columns; ++c) {
        if (c >= cols.count) { break; }
        memcpy(cols.dest[c] + static_cast<size_t>(pos) * sizeof(int32_t),
               cols.source[c] + static_cast<size_t>(first + j) * sizeof(int32_t),
               sizeof(int32_t));
      }
      ++pos;
    }
  }
}

std::unique_ptr<cudf::table> filter_fixed_width(cudf::table_view input,
                                                cudf::column_view mask,
                                                bool retain,
                                                rmm::cuda_stream_view stream,
                                                rmm::device_async_resource_ref mr)
{
  // For larger fixed-width inputs, a tile prefix is much smaller than a gather map.
  // Use the generic path when input validity masks must be propagated.
  if (input.num_rows() < 65536 || input.num_columns() == 0 ||
      input.num_columns() > max_fused_columns) {
    return nullptr;
  }

  // Removing the gather map benefits the synchronizing hipMalloc/hipFree resource.
  // Pool and async resources retain the higher-throughput gather kernels.
  rmm::mr::cuda_memory_resource direct_resource{};
  auto const direct = rmm::device_async_resource_ref{direct_resource};
  if (mr != direct || cudf::get_current_device_resource_ref() != direct) { return nullptr; }

  constexpr auto width = sizeof(int32_t);
  for (auto const& col : input) {
    if (col.nullable() || !cudf::is_fixed_width(col.type()) || cudf::size_of(col.type()) != width) {
      return nullptr;
    }
  }

  auto const tiles = 1 + (input.num_rows() - 1) / (filter_threads * items_per_thread);
  rmm::device_uvector<cudf::size_type> offsets(tiles + 1, stream);
  filter_mask_view predicate{mask.data<bool>(), mask.null_mask(), mask.offset(), mask.size(), retain};
  count_filter_tiles<<<tiles, filter_threads, 0, stream.value()>>>(predicate, offsets.data());
  prefix_filter_tiles<<<1, filter_threads, 0, stream.value()>>>(offsets.data(), tiles);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  auto const rows = offsets.element(tiles, stream);
  if (rows == 0) { return cudf::empty_like(input); }
  if (rows == input.num_rows()) { return std::make_unique<cudf::table>(input, stream, mr); }

  filter_columns cols{};
  cols.count = input.num_columns();
  std::vector<std::unique_ptr<cudf::column>> result;
  result.reserve(cols.count);
  for (int c = 0; c < cols.count; ++c) {
    auto col = input.column(c);
    result.push_back(
      cudf::make_fixed_width_column(col.type(), rows, cudf::mask_state::UNALLOCATED, stream, mr));
    cols.source[c] = static_cast<char const*>(col.head()) + static_cast<size_t>(col.offset()) * width;
    cols.dest[c] = static_cast<char*>(result.back()->mutable_view().head());
  }
  scatter_filter_tiles<<<tiles, filter_threads, 0, stream.value()>>>(predicate, offsets.data(), cols);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return std::make_unique<cudf::table>(std::move(result));
}
#endif

}  // namespace

namespace cudf {
namespace detail {
/*
 * Filters a table_view using a column_view of boolean values as a mask. Masking behavior
 * (retentions or deletions) is specified by the `mask_kind` parameter.
 *
 * calls copy_if() with the `boolean_mask_filter` functor.
 */
std::unique_ptr<table> apply_mask(table_view const& input,
                                  column_view const& boolean_mask,
                                  mask_type mask_kind,
                                  rmm::cuda_stream_view stream,
                                  rmm::device_async_resource_ref mr)
{
  if (boolean_mask.is_empty()) { return empty_like(input); }

  CUDF_EXPECTS(boolean_mask.type().id() == type_id::BOOL8, "Mask must be Boolean type");
  CUDF_EXPECTS(input.num_rows() == 0 || input.num_rows() == boolean_mask.size(),
               "Column size mismatch");

#ifdef CUDF_GFX938_FILTER
  if (auto result =
        filter_fixed_width(input, boolean_mask, mask_kind == mask_type::RETENTION, stream, mr)) {
    return result;
  }
#endif
  auto device_boolean_mask = cudf::column_device_view::create(boolean_mask, stream);

  auto const is_retention = (mask_kind == mask_type::RETENTION);
  if (boolean_mask.has_nulls()) {
    if (is_retention) {
      return detail::copy_if(input, retention_mask_filter<true>{*device_boolean_mask}, stream, mr);
    } else {
      return detail::copy_if(input, deletion_mask_filter<true>{*device_boolean_mask}, stream, mr);
    }
  } else {
    if (is_retention) {
      return detail::copy_if(input, retention_mask_filter<false>{*device_boolean_mask}, stream, mr);
    } else {
      return detail::copy_if(input, deletion_mask_filter<false>{*device_boolean_mask}, stream, mr);
    }
  }
}

}  // namespace detail

/*
 * Filters a table_view using a column_view of boolean values as a mask.
 */
std::unique_ptr<table> apply_boolean_mask(table_view const& input,
                                          column_view const& boolean_mask,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();
  return detail::apply_mask(input, boolean_mask, detail::mask_type::RETENTION, stream, mr);
}

std::unique_ptr<table> apply_deletion_mask(table_view const& input,
                                           column_view const& deletion_mask,
                                           rmm::cuda_stream_view stream,
                                           rmm::device_async_resource_ref mr)
{
  CUDF_FUNC_RANGE();
  return detail::apply_mask(input, deletion_mask, detail::mask_type::DELETION, stream, mr);
}

}  // namespace cudf
