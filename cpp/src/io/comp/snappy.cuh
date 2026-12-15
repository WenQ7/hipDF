/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "io/utilities/block_utils.cuh"

#include <cuda/std/cstdint>
#include <cuda/std/limits>

namespace cudf::io::detail {

// The raw Snappy preamble encodes a uint32_t uncompressed length in at most five bytes.
inline __device__ bool read_snappy_length(uint8_t const*& cur, uint8_t const* end, uint32_t& length)
{
  length = 0;
  for (auto shift = 0; shift <= 28 && cur != end; shift += 7) {
    uint32_t const byte = *cur++;
    if (shift == 28 && byte > 0x0f) { return false; }
    length |= (byte & 0x7f) << shift;
    if (byte < 0x80) { return true; }
  }
  return false;
}

struct snappy_symbol {
  uint32_t length{};
  uint32_t distance{};  // Zero for literals.
};

inline __device__ uint32_t read_snappy_value(uint8_t const* cur, uint8_t const* end, int bytes)
{
  if (end - cur >= 4) {
    auto const word = unaligned_load<uint32_t>(cur);
    return bytes == 4 ? word : word & ((uint32_t{1} << (8 * bytes)) - 1);
  }
  uint32_t value = 0;
  for (auto i = 0; i < bytes; ++i) {
    value |= static_cast<uint32_t>(cur[i]) << (8 * i);
  }
  return value;
}

// Advance to the literal payload or past the copy header, respectively.
inline __device__ snappy_symbol read_snappy_symbol(uint8_t const*& cur, uint8_t const* end)
{
  auto const tag  = *cur++;
  auto const kind = tag & 3;
  uint32_t count  = 1 + (tag >> 2);
  if (kind == 0) {
    if (count > 60) {
      auto const bytes = count - 60;
      if (end - cur < bytes) { return {}; }
      auto const count_minus_one = read_snappy_value(cur, end, bytes);
      if (count_minus_one == cuda::std::numeric_limits<uint32_t>::max()) { return {}; }
      count = 1 + count_minus_one;
      cur += bytes;
    }
    return end - cur < count ? snappy_symbol{} : snappy_symbol{count, 0};
  }

  auto const bytes = 1 << (kind - 1);
  if (end - cur < bytes) { return {}; }
  auto distance = read_snappy_value(cur, end, bytes);
  cur += bytes;
  if (kind == 1) {
    count = 4 + ((tag >> 2) & 7);
    distance |= (tag & 0xe0) << 3;
  }
  return distance == 0 ? snappy_symbol{} : snappy_symbol{count, distance};
}

}  // namespace cudf::io::detail
