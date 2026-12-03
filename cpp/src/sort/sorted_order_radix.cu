/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

#include "sort_radix.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#ifdef __HIP_PLATFORM_AMD__
#include <hipcub/device/device_radix_sort.hpp>
#ifdef CUDF_INT32_RADIX_MERGE_LIMIT
#include <cudf/detail/utilities/integer_utils.hpp>
#include <rmm/aligned.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/iterator/counting_iterator.hpp>
#endif
#include <rocprim/rocprim_version.hpp>
#include <rocprim/types/tuple.hpp>
#else
#include <cub/device/device_radix_sort.cuh>
#endif
#include <cuda/iterator>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <type_traits>

namespace cudf {
namespace detail {
namespace {

template <typename F>
struct float_pair {
  size_type s;  // index bias for sorting nan
  F f;          // actual float value to sort
};

template <typename F>
struct float_decomposer {
  // NOTE(HIP/AMD): rocPRIM/hipCUB requires rocprim::tuple<T&, U&> for radix sort decomposers.
  // Other tuple types cause SFINAE failures in radix_key_codec's is_tuple_of_references check.
  // NOTE(HIP/AMD): gate on the rocPRIM version, not the HIP/ROCm version - rocPRIM is resolved
  // via find_package and is not pinned to the ROCm release, so the two can disagree. rocPRIM 5
  // adopts the CCCL 3.0 conformant API; until then radix_key_codec only accepts rocprim::tuple.
#if defined(__HIP_PLATFORM_AMD__) && defined(ROCPRIM_VERSION_MAJOR) && (ROCPRIM_VERSION_MAJOR < 5)
  __device__ rocprim::tuple<size_type&, F&> operator()(float_pair<F>& key) const
  {
    return rocprim::tuple<size_type&, F&>{key.s, key.f};
  }
#else
  __device__ CUDF_TUPLE_TYPE<size_type&, F&> operator()(float_pair<F>& key) const
  {
    return {key.s, key.f};
  }
#endif
};

template <typename F>
struct float_to_pair_and_seq {
  F const* fs;
  // NOTE(HIP/AMD): thrust::pair is used as libhipcxx 2.7.0 types are not compatible with Thrust operations.
  __device__ CUDF_PAIR_TYPE<float_pair<F>, size_type> operator()(cudf::size_type idx) const
  {
    auto const f = fs[idx];
    auto const s = (isnan(f) * (idx + 1));  // multiplier helps keep the sort stable for NaNs
    return {float_pair<F>{s, f}, idx};
  }
};

#if defined(__HIP_PLATFORM_AMD__) && defined(CUDF_INT32_RADIX_MERGE_LIMIT)
template <unsigned int ItemsPerThread>
using gfx938_int32_order_config = rocprim::radix_sort_config<
  rocprim::default_config,
  rocprim::default_config,
  rocprim::radix_sort_onesweep_config<rocprim::kernel_config<256, 16>,
                                       rocprim::kernel_config<512, ItemsPerThread>,
                                       8,
                                       rocprim::block_radix_rank_algorithm::match>,
  CUDF_INT32_RADIX_MERGE_LIMIT>;

template <typename Config = rocprim::default_config, bool CombineBuffers = false, typename T>
void sort_with_row_indices(T const* keys,
                           size_type* indices,
                           size_type n,
                           bool ascending,
                           rmm::cuda_stream_view stream)
{
  auto const rows = rocprim::counting_iterator<size_type>{0};
  auto const end_bit = sizeof(T) * 8;
  auto const sort_pairs = [&](void* storage, std::size_t& bytes, T* sorted_keys) {
    return ascending ? rocprim::radix_sort_pairs<Config>(
                         storage, bytes, keys, sorted_keys, rows, indices, n, 0, end_bit, stream.value())
                     : rocprim::radix_sort_pairs_desc<Config>(
                         storage, bytes, keys, sorted_keys, rows, indices, n, 0, end_bit, stream.value());
  };
  std::size_t bytes = 0;
  if constexpr (CombineBuffers) {
    CUDF_CUDA_TRY(sort_pairs(nullptr, bytes, nullptr));
    // Both the sorted keys and the radix scratch die when this sort completes.
    // Keep the scratch start aligned just as it would be in a separate allocation.
    auto const key_bytes = static_cast<std::size_t>(n) * sizeof(T);
    auto const offset = cudf::util::round_up_safe(key_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
    auto workspace = rmm::device_buffer(offset + bytes, stream);
    auto* temp = static_cast<char*>(workspace.data()) + offset;
    CUDF_CUDA_TRY(sort_pairs(temp, bytes, static_cast<T*>(workspace.data())));
  } else {
    auto keys_out = rmm::device_uvector<T>(n, stream);
    CUDF_CUDA_TRY(sort_pairs(nullptr, bytes, keys_out.begin()));
    auto tmp = rmm::device_buffer(bytes, stream);
    CUDF_CUDA_TRY(sort_pairs(tmp.data(), bytes, keys_out.begin()));
  }
}
#endif

/**
 * @brief Sorts fixed-width columns using faster thrust sort
 *
 * Should not be called if `input.has_nulls()==true`
 */
struct sorted_order_radix_fn {
  column_view const& input;      // keys to sort
  mutable_column_view& indices;  // output of sort
  bool ascending;                // true for ascending sort
  rmm::cuda_stream_view stream;  // for allocation and kernel launches

  template <typename T>
  void radix_sort()
  {
    auto d_in = input.begin<T>();
#if defined(__HIP_PLATFORM_AMD__) && defined(CUDF_INT32_RADIX_MERGE_LIMIT)
    auto const n = input.size();
    auto dv_out = indices.begin<size_type>();
    if constexpr (std::is_same_v<T, int32_t>) {
      if (n > CUDF_INT32_RADIX_MERGE_LIMIT) {
        constexpr size_type small_onesweep_limit = 1 << 20;
        if (n <= small_onesweep_limit) {
          sort_with_row_indices<gfx938_int32_order_config<8>>(d_in, dv_out, n, ascending, stream);
        } else {
          sort_with_row_indices<gfx938_int32_order_config<12>, true>(
            d_in, dv_out, n, ascending, stream);
        }
        return;
      }
    }
    sort_with_row_indices(d_in, dv_out, n, ascending, stream);
#else
    auto output = rmm::device_uvector<T>(input.size(), stream);
    auto d_out  = output.begin();  // not returned
    auto seqs   = rmm::device_uvector<cudf::size_type>(input.size(), stream);
    thrust::sequence(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     seqs.begin(),
                     seqs.end(),
                     0);
    auto dv_in  = seqs.begin();
    auto dv_out = indices.begin<cudf::size_type>();

    auto const n       = input.size();
    auto const sv      = stream.value();
    auto const end_bit = sizeof(T) * 8;

    // cub radix sort implementation is always stable
    std::size_t tmp_bytes = 0;
    if (ascending) {
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairs(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv));
      auto tmp_stg = rmm::device_buffer(tmp_bytes, stream);
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairs(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv));
    } else {
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairsDescending(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv));
      auto tmp_stg = rmm::device_buffer(tmp_bytes, stream);
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairsDescending(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv));
    }
#endif
  }

  template <typename T>
  void operator()()
    requires(cudf::is_floating_point<T>())
  {
    auto pair_in = rmm::device_uvector<float_pair<T>>(input.size(), stream);
    auto d_in    = pair_in.begin();
    // pair_out/d_out is not returned to the caller but used as an intermediate
    auto pair_out = rmm::device_uvector<float_pair<T>>(input.size(), stream);
    auto d_out    = pair_out.begin();
    auto vals     = rmm::device_uvector<size_type>(indices.size(), stream);
    auto dv_in    = vals.begin();
    auto dv_out   = indices.begin<cudf::size_type>();

    auto zip_out = thrust::make_zip_iterator(d_in, dv_in);
    thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{input.size()},
                      zip_out,
                      float_to_pair_and_seq<T>{input.begin<T>()});

    auto const decomposer = float_decomposer<T>{};
    auto const end_bit    = sizeof(float_pair<T>) * 8;
    auto const sv         = stream.value();
    auto const n          = input.size();
    // cub radix sort implementation is always stable
    std::size_t tmp_bytes = 0;
    if (ascending) {
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairs(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv));
      auto tmp_stg = rmm::device_buffer(tmp_bytes, stream);
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairs(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv));
    } else {
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairsDescending(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv));
      auto tmp_stg = rmm::device_buffer(tmp_bytes, stream);
      CUDF_CUDA_TRY(hipcub::DeviceRadixSort::SortPairsDescending(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv));
    }
  }

  template <typename T>
  void operator()()
    requires(cudf::is_chrono<T>())
  {
    using rep_type = typename T::rep;
    radix_sort<rep_type>();
  }

  template <typename T>
  void operator()()
    requires(cudf::is_fixed_width<T>() and !cudf::is_chrono<T>() and !cudf::is_floating_point<T>())
  {
    radix_sort<T>();
  }

  template <typename T>
  void operator()()
    requires(not cudf::is_fixed_width<T>())
  {
    CUDF_UNREACHABLE("invalid type for radix sort");
  }
};
}  // namespace

/**
 * @brief Sort indices of a single column.
 *
 * This API offers fast sorting for most primitive types.
 *
 * @param input Column to sort
 * @param indices The result of the sort
 * @param ascending Sort order
 * @param stream CUDA stream used for device memory operations and kernel launches
 */
void sorted_order_radix(column_view const& input,
                        mutable_column_view& indices,
                        bool ascending,
                        rmm::cuda_stream_view stream)
{
  cudf::type_dispatcher<dispatch_storage_type>(
    input.type(), sorted_order_radix_fn{input, indices, ascending, stream});
}
}  // namespace detail
}  // namespace cudf
