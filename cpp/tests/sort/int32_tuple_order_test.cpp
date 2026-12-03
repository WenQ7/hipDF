/*
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/sorting.hpp>
#include <cudf/table/table_view.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

struct Int32TupleOrder : public cudf::test::BaseFixture {};

TEST_F(Int32TupleOrder, StableMixedDirectionsWithSignedExtremes)
{
  constexpr int n = 32768;
  std::vector<int32_t> a(n), b(n), c(n), order(n);
  for (int i = 0; i < n; ++i) {
    a[i] = i % 3 == 0 ? std::numeric_limits<int32_t>::min() : i % 7 - 3;
    b[i] = i % 5 == 0 ? std::numeric_limits<int32_t>::max() : i % 9 - 4;
    c[i] = i % 11 - 5;
  }
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
    if (a[x] != a[y]) { return a[x] > a[y]; }
    if (b[x] != b[y]) { return b[x] < b[y]; }
    return c[x] > c[y];
  });
  using wrapper = cudf::test::fixed_width_column_wrapper<int32_t>;
  wrapper x(a.begin(), a.end()), y(b.begin(), b.end()), z(c.begin(), c.end());
  wrapper expected(order.begin(), order.end());
  auto actual = cudf::stable_sorted_order(
    cudf::table_view{{x, y, z}},
    {cudf::order::DESCENDING, cudf::order::ASCENDING, cudf::order::DESCENDING});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, actual->view());
}
