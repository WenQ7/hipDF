/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/join/sort_merge_join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

struct DuplicateIndexPairs : public cudf::test::BaseFixture {};

TEST_F(DuplicateIndexPairs, InnerJoinReturnsOriginalNullableRowIndices)
{
  constexpr int n = 1024;
  std::vector<int32_t> left(n), right(n);
  std::vector<bool> valid_left(n), valid_right(n);
  for (int i = 0; i < n; ++i) {
    left[i]        = i % 15 == 0 ? -1 : i % 7;
    right[i]       = (3 * i + 1) % 7;
    valid_left[i]  = i % 11 != 0;
    valid_right[i] = i % 13 != 0;
  }
  using wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;
  wrapper l(left.begin(), left.end(), valid_left.begin());
  wrapper r(right.begin(), right.end(), valid_right.begin());
  auto const stream = cudf::get_default_stream();
  cudf::sort_merge_join join(cudf::table_view{{r}}, cudf::sorted::NO,
                             cudf::null_equality::UNEQUAL, stream);
  auto indices = join.inner_join(cudf::table_view{{l}}, cudf::sorted::NO, stream);
  auto lhs = cudf::detail::make_host_vector_async(*indices.first, stream);
  auto rhs = cudf::detail::make_host_vector_async(*indices.second, stream);
  stream.synchronize();
  ASSERT_EQ(lhs.size(), rhs.size());
  std::vector<std::pair<int32_t, int32_t>> actual, expected;
  for (std::size_t i = 0; i < lhs.size(); ++i) { actual.emplace_back(lhs[i], rhs[i]); }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (valid_left[i] && valid_right[j] && left[i] == right[j]) { expected.emplace_back(i, j); }
    }
  }
  std::sort(actual.begin(), actual.end());
  EXPECT_EQ(actual, expected);
}
