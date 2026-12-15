/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "retrieve_impl.cuh"

#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>

#include <rmm/error.hpp>

#include <cuda/atomic>
#include <hip/hip_cooperative_groups.h>
#include <hipcub/hipcub.hpp>
#include <thrust/sequence.h>

namespace cudf::detail {
namespace {

struct match_summary {
  std::size_t pairs;
  int multiple;
};

// Cache one build index per probe row while counting. This avoids reading the hash table
// a second time when no probe has multiple matches. Keep a separate flag for that case:
// the number of pairs alone cannot distinguish a miss plus two matches from two single hits.
template <typename Ref>
CUDF_KERNEL void count_word_matches(single_word_hasher hash,
                                    size_type n,
                                    Ref ref,
                                    match_summary* summary,
                                    size_type* match_indices)
{
  constexpr int cg_size = Ref::cg_size;
  auto const row        = grid_1d::global_thread_id() / cg_size;
  auto const group      = cooperative_groups::tiled_partition<cg_size>(
    cooperative_groups::this_thread_block());
  uint32_t matches = 0;
  if (row < n) {
    auto const key = cuco::pair{hash(row), static_cast<size_type>(row)};
    auto index     = JoinNoMatch;
    ref.for_each(group, key, [&](auto const& slot) {
      index = slot.second;
      ++matches;
    });
    // A group processes one probe row. The row index only matters for a single match.
#pragma unroll
    for (int step = cg_size / 2; step > 0; step /= 2) {
      auto const other = group.shfl_down(index, step);
      matches += group.shfl_down(matches, step);
      if (index == JoinNoMatch) { index = other; }
    }
    if (group.thread_rank() == 0) {
      match_indices[row] = index;
    } else {
      matches = 0;
    }
  }

  using reduce = hipcub::WarpReduce<std::size_t, warp_size>;
  __shared__ typename reduce::TempStorage tmp;
  auto const total = reduce{tmp}.Sum(matches);
  auto const wave  = cooperative_groups::tiled_partition<warp_size>(
    cooperative_groups::this_thread_block());
  auto const multiple = wave.any(matches > 1);
  if (wave.thread_rank() == 0 && total != 0) {
    cuda::atomic_ref<std::size_t, cuda::thread_scope_device>{summary->pairs}.fetch_add(
      total, cuda::memory_order_relaxed);
    if (multiple) {
      cuda::atomic_ref<int, cuda::thread_scope_device>{summary->multiple}.store(
        1, cuda::memory_order_relaxed);
    }
  }
}

// A wave reserves a contiguous output range for the rows that have a match.
CUDF_KERNEL void compact_matches(size_type const* matches,
                                 size_type n,
                                 size_type* count,
                                 size_type* left,
                                 size_type* right)
{
  auto const row  = grid_1d::global_thread_id();
  auto const idx  = row < n ? matches[row] : JoinNoMatch;
  auto const wave = cooperative_groups::tiled_partition<warp_size>(
    cooperative_groups::this_thread_block());
  using scan = hipcub::WarpScan<size_type, warp_size>;
  __shared__ typename scan::TempStorage tmp;
  size_type prefix;
  size_type total;
  scan{tmp}.ExclusiveSum(idx != JoinNoMatch, prefix, total);
  if (total == 0) { return; }
  size_type start{};
  if (wave.thread_rank() == 0) {
    start = cuda::atomic_ref<size_type, cuda::thread_scope_device>{*count}.fetch_add(
      total, cuda::memory_order_relaxed);
  }
  auto const offset = wave.shfl(start, 0) + prefix;
  if (idx != JoinNoMatch) {
    left[offset] = row;
    right[offset] = idx;
  }
}

}  // namespace

template <typename Hasher>
std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
          std::unique_ptr<rmm::device_uvector<size_type>>>
hash_join<Hasher>::inner_join(cudf::table_view const& left,
                              std::optional<std::size_t> output_size,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr) const
{
  if (!output_size && !_is_empty && left.num_rows() != 0 && is_single_word_join_key(_right) &&
      is_single_word_join_key(left)) {
    CUDF_FUNC_RANGE();
    validate_hash_join_probe(_right, left, _has_nulls);
    try {
      auto const n    = left.num_rows();
      auto const grid = grid_1d{static_cast<thread_index_type>(n) * DEFAULT_JOIN_CG_SIZE, warp_size};
      auto summary    = device_scalar<match_summary>{match_summary{}, stream};
      auto matches    = std::make_unique<rmm::device_uvector<size_type>>(n, stream, mr);
      cudf::prefetch::detail::prefetch(*matches, stream);
      count_word_matches<<<grid.num_blocks, warp_size, 0, stream.value()>>>(
        single_word_hasher{left.column(0).data<uint32_t>()},
        n,
        _impl->_hash_table.ref(cuco::op::for_each).rebind_key_eq(single_word_equal{}),
        summary.data(),
        matches->data());
      CUDF_CHECK_CUDA(stream.value());
      auto const result = summary.value(stream);
      output_size       = result.pairs;

      if (!result.multiple) {
        auto lhs = std::make_unique<rmm::device_uvector<size_type>>(result.pairs, stream, mr);
        cudf::prefetch::detail::prefetch(*lhs, stream);
        if (result.pairs == static_cast<std::size_t>(n)) {
          // Every row has exactly one match. The cache is already the right gather map.
          thrust::sequence(rmm::exec_policy_nosync(stream), lhs->begin(), lhs->end());
          return std::pair(std::move(lhs), std::move(matches));
        }
        auto rhs = std::make_unique<rmm::device_uvector<size_type>>(result.pairs, stream, mr);
        cudf::prefetch::detail::prefetch(*rhs, stream);
        if (result.pairs != 0) {
          auto count              = device_scalar<size_type>{0, stream};
          auto const compact_grid = grid_1d{n, warp_size};
          compact_matches<<<compact_grid.num_blocks, warp_size, 0, stream.value()>>>(
            matches->data(), n, count.data(), lhs->data(), rhs->data());
          CUDF_CHECK_CUDA(stream.value());
        }
        return std::pair(std::move(lhs), std::move(rhs));
      }
    } catch (rmm::bad_alloc const&) {
      // Retry without the per-row cache when there is only room for the exact output.
    }
  }
  return this->template join_retrieve<join_kind::INNER_JOIN>(left, output_size, stream, mr);
}

template std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
                   std::unique_ptr<rmm::device_uvector<size_type>>>
hash_join<hash_join_hasher>::inner_join(cudf::table_view const& left,
                                        std::optional<std::size_t> output_size,
                                        rmm::cuda_stream_view stream,
                                        rmm::device_async_resource_ref mr) const;

}  // namespace cudf::detail
