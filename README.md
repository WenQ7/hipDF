<!---
    MIT License

    Modifications Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
-->

# hipDF-das

## Overview

hipDF-das is a DataFrame library for Hygon HCUs based on AMD hipDF. It uses the
Apache Arrow columnar format to filter rows, group and aggregate data, join
tables, and sort columns on the HCU. It can read and write CSV, JSON, Parquet,
and ORC files.

- [libcudf](cpp/include/cudf) provides the C++ data structures and algorithms.
- [pylibcudf](python/pylibcudf) exposes the C++ library to Python through Cython.
- [hipdf](python/cudf/hipdf) exposes the pandas-like [cudf](python/cudf/cudf) API.

## Upstream Project

- The upstream repository is [AMD-Ecosystem/hipDF](https://github.com/AMD-Ecosystem/hipDF).
- The baseline is commit [`2cc228cde4513e6df9768ca00610896136b53f17`](https://github.com/AMD-Ecosystem/hipDF/commit/2cc228cde4513e6df9768ca00610896136b53f17)
  on `amd-develop`.
- AMD hipDF is a HIP port of [NVIDIA RAPIDS cuDF](https://github.com/rapidsai/cudf).
  See the [hipDF documentation](https://rocm.docs.amd.com/projects/hipDF/en/latest/)
  for upstream API details.

## HCU Adaptation

Modified by Hygon Information Technology Co., Ltd.

- Supports AICC builds on Linux for `gfx936` and `gfx938` with DTK 26.10.
- Uses [hipCollections-das](https://github.com/HYGON-AI/hipCollections-das)
  for hash tables and sets used in joins and grouped aggregations.
- Optimizes grouping, joins, sorting, filtering, string searches, and file I/O.
  For example, a sum over a single group can use a whole-column reduction.
- Adapts decimal conversions, runtime compilation, and memory allocation to DTK.

## Build and Integration

Use a Linux x86-64 DTK 26.10 development container with access to the HCU devices
and the host's `/opt/hyhal` directory. The C++ build has been tested on Ubuntu
22.04 with AICC, GCC 11.4, CMake 3.29, and Ninja. See the
[HCU build guide](cpp/dtk-hcu.md) for the container command and prerequisites.

The first build downloads [pinned dependencies](cpp/scripts/dtk-hcu/dependencies.txt).
If hipCollections-das requires authentication, configure Git read access inside
the container or set `HIPCOLLECTIONS_SOURCE` to an existing checkout.

Choose the architecture that matches your device and run these commands from
the repository root.

```bash
arch=gfx938  # or gfx936
bash cpp/build-hcu.sh "$arch"
source "cpp/build/hcu-$arch/install/env.sh"
hipdf-smoke
```

The smoke test prints `hipDF sum(1..1000) = 500500`. Source `env.sh` again in
each new shell to use the installed library and the `hipdf-cxx` compiler wrapper.

## Examples

The [sample CSV](cpp/examples/basic/4stock_5day.csv) contains five trading days
of prices for four companies. Both examples compute the mean closing price for
each company. Run them from the repository root.

### C++

After loading `env.sh`, compile and run the [CSV example](cpp/examples/basic/src/process_csv.cpp).
The program reads the CSV from its working directory and writes one row per
company to `4stock_5day_avg_close.csv`. Its memory pool reserves half of the
free device memory at startup.

```bash
(
  cd cpp/examples/basic
  hipdf-cxx src/process_csv.cpp -o hipdf-csv
  ./hipdf-csv
  cat 4stock_5day_avg_close.csv
)
```

### Python

This example requires the separately installed hipDF Python bindings.

```python
import hipdf

prices = hipdf.read_csv("cpp/examples/basic/4stock_5day.csv")
print(prices.groupby("Company")["Close"].mean().sort_index())
```

The Python example sorts the results by company. Both examples give a mean
closing price of approximately `229.412` for MSFT.

## Testing

The [pull request workflow](.github/workflows/hipdf-pr.yml) selects C++ and
Python checks based on the files changed. See the [CI guide](ci/README.md)
for test coverage and runner requirements. For a full CTest run, follow the
[manual test build instructions](cpp/dtk-hcu.md#configure-and-test).

## Current Limitations

- The HCU build targets Linux x86-64 and wave64. Build `gfx936` and `gfx938`
  separately. A single build cannot target both architectures.
- `cpp/build-hcu.sh` installs the C++ library, headers, CMake exports, and
  smoke test. Python bindings, the full test suite, and benchmarks require
  separate builds.
- On `gfx936`, hash GroupBy uses global memory for nested keys, and membership
  tests use scalar probes for nested rows.

## License

This project is distributed under the [Apache License 2.0](LICENSE).
[NOTICE.txt](NOTICE.txt) records AMD's MIT-licensed modifications and additions.
See the individual source files for additional copyright notices and license terms.
