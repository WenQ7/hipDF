/* SPDX-License-Identifier: Apache-2.0 */
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/sorting.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>

#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/iterator/counting_iterator.hpp>

#include <algorithm>
#include <cstdint>

namespace cudf::detail {
namespace {
__global__ void pack_int32_pairs(int32_t const* first,
                                 int32_t const* second,
                                 size_type const* permutation,
                                 uint32_t high_mask,
                                 uint32_t low_mask,
                                 size_type n,
                                 uint64_t* packed)
{
  auto const i = int64_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < n) {
    auto const row  = permutation == nullptr ? i : permutation[i];
    auto const high = static_cast<uint32_t>(first[row]) ^ high_mask;
    auto const low  = static_cast<uint32_t>(second[row]) ^ low_mask;
    packed[i]       = (uint64_t{high} << 32) | low;
  }
}
}  // namespace

std::unique_ptr<column> int32_tuple_order(table_view const& input,
                                          std::vector<order> const& orders,
                                          std::vector<null_order> const& nulls,
                                          rmm::cuda_stream_view stream,
                                          rmm::device_async_resource_ref mr)
{
  auto const width = input.num_columns();
  auto const n     = input.num_rows();
  if (n < 16384 || (width != 2 && width != 3) ||
      (!orders.empty() && orders.size() != static_cast<std::size_t>(width)) ||
      (!nulls.empty() && nulls.size() != static_cast<std::size_t>(width)))
    return {};
  for (auto const& key : input) {
    if (key.type().id() != type_id::INT32 || key.has_nulls()) return {};
  }
  auto result =
    make_numeric_column(data_type{type_id::INT32}, n, mask_state::UNALLOCATED, stream, mr);
  auto* out          = result->mutable_view().data<size_type>();
  auto const temp_mr = cudf::get_current_device_resource_ref();
  rmm::device_uvector<uint64_t> packed(n, stream, temp_mr), sorted(n, stream, temp_mr);
  rmm::device_uvector<size_type> by_third(width == 3 ? n : 0, stream, temp_mr);
  rocprim::counting_iterator<size_type> ids{0};
  // XOR converts each signed component to lexicographically ordered unsigned bits.
  auto const mask = [&](int column) {
    return orders.empty() || orders[column] == order::ASCENDING ? 0x80000000u : 0x7fffffffu;
  };
  auto const order_only = [&](void* storage, std::size_t& bytes) {
    if (!orders.empty() && orders[2] == order::DESCENDING) {
      return rocprim::radix_sort_pairs_desc(storage,
                                            bytes,
                                            input.column(2).data<int32_t>(),
                                            reinterpret_cast<int32_t*>(sorted.data()),
                                            ids,
                                            by_third.data(),
                                            n,
                                            0,
                                            32,
                                            stream.value());
    }
    return rocprim::radix_sort_pairs(storage,
                                     bytes,
                                     input.column(2).data<int32_t>(),
                                     reinterpret_cast<int32_t*>(sorted.data()),
                                     ids,
                                     by_third.data(),
                                     n,
                                     0,
                                     32,
                                     stream.value());
  };
  auto const pair_order = [&](void* storage, std::size_t& bytes) {
    if (width == 3)
      return rocprim::radix_sort_pairs(storage,
                                       bytes,
                                       packed.data(),
                                       sorted.data(),
                                       by_third.data(),
                                       out,
                                       n,
                                       0,
                                       64,
                                       stream.value());
    return rocprim::radix_sort_pairs(
      storage, bytes, packed.data(), sorted.data(), ids, out, n, 0, 64, stream.value());
  };
  std::size_t first_bytes = 0, pair_bytes = 0;
  if (width == 3) CUDF_CUDA_TRY(order_only(nullptr, first_bytes));
  CUDF_CUDA_TRY(pair_order(nullptr, pair_bytes));
  rmm::device_buffer scratch(std::max(first_bytes, pair_bytes), stream, temp_mr);
  if (width == 3) CUDF_CUDA_TRY(order_only(scratch.data(), first_bytes));
  constexpr int threads = 256;
  pack_int32_pairs<<<(int64_t{n} + threads - 1) / threads, threads, 0, stream.value()>>>(
    input.column(0).data<int32_t>(),
    input.column(1).data<int32_t>(),
    width == 3 ? by_third.data() : nullptr,
    mask(0),
    mask(1),
    n,
    packed.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  CUDF_CUDA_TRY(pair_order(scratch.data(), pair_bytes));
  return result;
}
}  // namespace cudf::detail
