/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// MIT License
//
// Modifications Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "nvcomp_adapter.cuh"

#include "snappy.cuh"

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/std/tuple>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/transform.h>

namespace cudf::io::detail::nvcomp {

#ifdef CUDF_HIPCOMP_LEGACY_22
namespace {

// Feed rejected chunks a valid empty Snappy block so the batched call can proceed.
alignas(16) __device__ uint8_t const empty_snappy[16]{};
constexpr auto snappy_wave_size = cudf::detail::warp_size;
constexpr int snappy_block_size = 256;

struct snappy_window_summary {
  size_t next;       // Next compressed byte offset, relative to the tile. Zero indicates failure.
  uint32_t written;  // Output bytes produced by the symbols in this window.
  uint32_t history;  // Output bytes required before this window starts.
};

__device__ snappy_window_summary summarize_snappy_window(uint8_t const* cur,
                                                        uint8_t const* end,
                                                        uint32_t length,
                                                        unsigned thread)
{
  auto const lane       = thread % snappy_wave_size;
  auto const window_end = min(static_cast<size_t>(end - cur),
                              static_cast<size_t>(thread - lane + snappy_wave_size));
  size_t position       = 0;
  uint32_t next_lane    = 0;
  uint32_t written      = 0;
  uint32_t history      = 0;
  if (thread < window_end) {
    auto symbol_data = cur + thread;
    auto const symbol = read_snappy_symbol(symbol_data, end);
    if (symbol.length != 0 && symbol.length <= length) {
      position  = symbol_data - cur;
      if (symbol.distance == 0) { position += symbol.length; }
      // The wave's first lane cannot be a successor because every tag advances the cursor.
      // Add the wave size to an exit lane to carry the actual byte offset in that lane.
      next_lane = position < window_end ? position % snappy_wave_size : snappy_wave_size + lane;
      written   = symbol.length;
      history   = symbol.distance;
    }
  }

  // Follow successors and double the number of symbols summarized on each iteration.
  // A copy needs only the history that the preceding symbols did not produce. Each symbol
  // consumes at least two bytes, so wave_size / 2 symbols suffice to reach the window end.
  for (int count = 1; count < snappy_wave_size / 2; count *= 2) {
    auto const successor         = next_lane % snappy_wave_size;
    auto const following         = __shfl(next_lane, successor);
    auto const following_written = __shfl(written, successor);
    auto const following_history = __shfl(history, successor);
    if (next_lane != 0 && next_lane < snappy_wave_size) {
      next_lane = following_written <= length - written ? following : 0;
      history   = max(history, following_history - min(written, following_history));
      written   = next_lane == 0 ? 0 : written + following_written;
    }
  }
  auto const next = __shfl(position, next_lane % snappy_wave_size);
  return {next_lane == 0 ? 0 : next, written, history};
}

CUDF_KERNEL void __launch_bounds__(snappy_block_size)
  create_validated_snappy_args_kernel(device_span<device_span<uint8_t const> const> inputs,
                                      device_span<device_span<uint8_t> const> outputs,
                                      void const** input_ptrs,
                                      size_t* input_sizes,
                                      void** output_ptrs,
                                      size_t* output_sizes)
{
  __shared__ snappy_window_summary summaries[snappy_block_size];
  __shared__ uint8_t const* cur;
  __shared__ uint32_t length, produced;
  __shared__ bool valid;
  auto const index  = blockIdx.x;
  auto const thread = threadIdx.x;
  auto const input  = inputs[index];
  auto const output = outputs[index];
  auto const end    = input.data() + input.size();
  if (thread == 0) {
    auto start = input.data();
    valid      = !input.empty() && read_snappy_length(start, end, length) && length <= output.size();
    cur        = start;
    produced   = 0;
  }
  __syncthreads();

  // Each wave handles one window within the current tile. Thread zero follows the
  // actual token stream using the summaries at offsets reached from the tile start.
  // A literal may skip one or more windows, including the rest of the tile.
  while (valid && cur != end) {
    auto const start  = cur;
    auto const limit  = min(static_cast<size_t>(end - start), size_t{snappy_block_size});
    summaries[thread] = summarize_snappy_window(start, end, length, thread);
    __syncthreads();
    if (thread == 0) {
      size_t offset = 0;
      while (offset < limit) {
        auto const [next, written, history] = summaries[offset];
        if (next == 0 || history > produced || written > length - produced) {
          valid = false;
          break;
        }
        offset = next;
        produced += written;
      }
      cur += offset;
    }
    __syncthreads();
  }
  if (thread == 0) {
    auto const complete = valid && length == produced;
    input_ptrs[index]   = complete ? input.data() : empty_snappy;
    input_sizes[index]  = complete ? input.size() : 1;
    output_ptrs[index]  = output.data();
    output_sizes[index] = output.size();
  }
}

}  // namespace

batched_args create_validated_snappy_args(device_span<device_span<uint8_t const> const> inputs,
                                          device_span<device_span<uint8_t> const> outputs,
                                          rmm::cuda_stream_view stream)
{
  auto const size = inputs.size();
  batched_args args{rmm::device_uvector<void const*>(size, stream),
                    rmm::device_uvector<size_t>(size, stream),
                    rmm::device_uvector<void*>(size, stream),
                    rmm::device_uvector<size_t>(size, stream)};
  create_validated_snappy_args_kernel<<<size, snappy_block_size, 0, stream.value()>>>(
    inputs,
    outputs,
    args.input_data_ptrs.data(),
    args.input_data_sizes.data(),
    args.output_data_ptrs.data(),
    args.output_data_sizes.data());
  return args;
}

void update_snappy_decompression_results(batched_args const& args,
                                          device_span<nvcompStatus_t const> statuses,
                                          device_span<size_t const> actual_sizes,
                                          device_span<codec_exec_result> results,
                                          rmm::cuda_stream_view stream)
{
  auto const inputs =
    thrust::make_zip_iterator(args.input_data_ptrs.begin(), statuses.begin(), actual_sizes.begin());
  thrust::transform_if(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    inputs,
    inputs + results.size(),
    results.begin(),
    results.begin(),
    [] __device__(auto const& input) {
      auto const [ptr, status, size] = input;
      return ptr == empty_snappy || status != nvcompStatus_t::nvcompSuccess
               ? codec_exec_result{0, codec_status::FAILURE}
               : codec_exec_result{size, codec_status::SUCCESS};
    },
    [] __device__(auto const& result) { return result.status != codec_status::SKIPPED; });
}
#endif

batched_args create_batched_nvcomp_args(device_span<device_span<uint8_t const> const> inputs,
                                        device_span<device_span<uint8_t> const> outputs,
                                        rmm::cuda_stream_view stream)
{
  auto const num_comp_chunks = inputs.size();
  rmm::device_uvector<void const*> input_data_ptrs(num_comp_chunks, stream);
  rmm::device_uvector<size_t> input_data_sizes(num_comp_chunks, stream);
  rmm::device_uvector<void*> output_data_ptrs(num_comp_chunks, stream);
  rmm::device_uvector<size_t> output_data_sizes(num_comp_chunks, stream);

  // Prepare the input vectors
  auto ins_it = thrust::make_zip_iterator(input_data_ptrs.begin(), input_data_sizes.begin());
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    inputs.begin(),
    inputs.end(),
    ins_it,
    // FIXME(HIP/AMD, <ROCTHRUST-TUPLE>): rocThrust's zip_iterator deref proxy is a thrust::tuple of
    // refs; return a thrust::tuple (not cuda::std::tuple) so the proxy assignment resolves.
    [] __device__(auto const& in) { return thrust::make_tuple(in.data(), in.size()); });

  // Prepare the output vectors
  auto outs_it = thrust::make_zip_iterator(output_data_ptrs.begin(), output_data_sizes.begin());
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    outputs.begin(),
    outputs.end(),
    outs_it,
    [] __device__(auto const& out) { return thrust::make_tuple(out.data(), out.size()); });

  return {std::move(input_data_ptrs),
          std::move(input_data_sizes),
          std::move(output_data_ptrs),
          std::move(output_data_sizes)};
}

std::pair<rmm::device_uvector<void const*>, rmm::device_uvector<size_t>> create_get_temp_size_args(
  device_span<device_span<uint8_t const> const> inputs, rmm::cuda_stream_view stream)
{
  rmm::device_uvector<void const*> input_data_ptrs(inputs.size(), stream);
  rmm::device_uvector<size_t> input_data_sizes(inputs.size(), stream);

  auto ins_it = thrust::make_zip_iterator(input_data_ptrs.begin(), input_data_sizes.begin());
  thrust::transform(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    inputs.begin(),
    inputs.end(),
    ins_it,
    // FIXME(HIP/AMD, <ROCTHRUST-TUPLE>): see above; thrust::make_tuple matches the rocThrust zip
    // proxy.
    [] __device__(auto const& in) { return thrust::make_tuple(in.data(), in.size()); });

  return {std::move(input_data_ptrs), std::move(input_data_sizes)};
}

void update_compression_results(device_span<nvcompStatus_t const> nvcomp_stats,
                                device_span<size_t const> actual_output_sizes,
                                device_span<codec_exec_result> results,
                                rmm::cuda_stream_view stream)
{
  thrust::transform_if(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    nvcomp_stats.begin(),
    nvcomp_stats.end(),
    actual_output_sizes.begin(),
    results.begin(),
    results.begin(),
    [] __device__(auto const& nvcomp_status, auto const& size) {
      return codec_exec_result{size,
                               nvcomp_status == nvcompStatus_t::nvcompSuccess
                                 ? codec_status::SUCCESS
                                 : codec_status::FAILURE};
    },
    [] __device__(auto const& cudf_status) { return cudf_status.status != codec_status::SKIPPED; });
}

void update_compression_results(device_span<size_t const> actual_output_sizes,
                                device_span<codec_exec_result> results,
                                rmm::cuda_stream_view stream)
{
  thrust::transform_if(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    actual_output_sizes.begin(),
    actual_output_sizes.end(),
    results.begin(),
    results.begin(),
    [] __device__(auto const& size) { return codec_exec_result{size}; },
    [] __device__(auto const& results) { return results.status != codec_status::SKIPPED; });
}

void skip_unsupported_inputs(device_span<size_t> input_sizes,
                             device_span<codec_exec_result> results,
                             std::optional<size_t> max_valid_input_size,
                             rmm::cuda_stream_view stream)
{
  if (max_valid_input_size.has_value()) {
    auto status_size_it = thrust::make_zip_iterator(input_sizes.begin(), results.begin());
    thrust::transform_if(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      results.begin(),
      results.end(),
      input_sizes.begin(),
      status_size_it,
      [] __device__(auto const& status) {
        // FIXME(HIP/AMD, <ROCTHRUST-TUPLE>): output is a rocThrust zip proxy (thrust::tuple of
        // refs); return a thrust::tuple so the assignment resolves (was cuda::std::pair).
        return thrust::make_tuple(size_t{0}, codec_exec_result{0, codec_status::SKIPPED});
      },
      [max_size = max_valid_input_size.value()] __device__(size_t input_size) {
        return input_size > max_size;
      });
  }
}
std::pair<size_t, size_t> max_chunk_and_total_input_size(device_span<size_t const> input_sizes,
                                                         rmm::cuda_stream_view stream)
{
  auto const max =
    thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   input_sizes.begin(),
                   input_sizes.end(),
                   0ul,
                   cuda::maximum<size_t>());
  auto const sum =
    thrust::reduce(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                   input_sizes.begin(),
                   input_sizes.end());
  return {max, sum};
}

}  // namespace cudf::io::detail::nvcomp
