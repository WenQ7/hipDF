// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __has_include(<format>)
#include <format>
namespace cudf::jit {
using std::format;
}
#else
#define FMT_HEADER_ONLY
#include <fmt/format.h>
namespace cudf::jit {
using fmt::format;
}
#endif
