# hipDF pull request checks

[hipdf-pr.yml](../.github/workflows/hipdf-pr.yml) checks the PR merge commit.
New commits cancel the previous run for that PR.

GitHub-hosted jobs check whitespace in the diff (excluding patch files) and
review dependency changes against existing advisories. Newly added dependencies
with high or critical advisories fail the review. Enable the GitHub dependency
graph and dependency review on the repository. The review only covers packages
GitHub can identify. It does not inspect the contents of a DTK image.

## Selecting tests

The planner compares the PR merge commit with its first parent. It combines
the checks for every changed file, including both paths of a rename. The
default target is gfx938. The workflow prints the selected suites before any
HCU job starts.

| Changed files | Checks |
| --- | --- |
| Only documentation, `img/`, LICENSE or NOTICE.txt | GitHub-hosted checks only |
| `cpp/src/groupby/`, `rolling/`, `quantiles/`, `strings/` or `join/` | The corresponding test executable, e.g. `GROUPBY_TEST` |
| `cpp/src/sort/` | `SORT_TEST` and `IS_SORTED_TEST` |
| `cpp/src/io/orc/`, `csv/` or `comp/` | ORC, CSV or compression tests, respectively |
| `cpp/src/io/parquet/` | Parquet, hybrid scan and deletion vector tests |
| `cpp/src/io/statistics/` | Both ORC and Parquet tests |
| `cpp/tests/` | All executables that list the file in [ConfigureTest](../cpp/tests/CMakeLists.txt). Helpers fall back to their module or the core suite |
| Public C++ headers, CMake files, HCU build scripts, CI or dependency manifests | Core suite on both architectures, plus any matching module tests |
| Architecture-specific paths or changed HCU guards under `cpp/src` or `cpp/tests` | Run the selected tests on both architectures |
| Python only | Build the Python packages and run the import, reduction, GroupBy and string checks. Polars and Dask changes add package-specific tests. Skip C++ test binaries |
| Benchmark sources only | Compile the C++ benchmarks without running them or building C++ test binaries |
| Unrecognized code paths | Core suite |

The [selector](hcu-plan.py) maps source paths to CTest targets. The
[runner](test-hcu.sh) builds the selected executables and their prerequisites.
For example, a GroupBy-only change builds libcudf and GROUPBY_TEST with its
test helpers. It skips both JOIN_TEST and PARQUET_TEST.

The core suite covers columns, tables, reductions, grouping, sorting,
compaction, search, strings, CSV and JSON. It adds three Join regressions
and one Parquet regression unless the corresponding full target is selected.
On gfx938, selecting STREAM_COMPACTION_TEST also runs FILTER_DIRECT_TEST
using the same binary. Manual dispatch runs the core suite on both targets.

GitHub retains the job logs and JUnit reports as artifacts for 14 days.
The runner removes the temporary files after upload.

## Runner setup

Use dedicated Linux x64 runners with labels `self-hosted`, `linux`, `x64`,
`hipdf-ephemeral` and either `gfx938` or `gfx936`. These labels only route
jobs. Provision a new isolated VM or equivalent for each job, register it
with `--ephemeral`, then destroy it. PRs can run arbitrary code. Do not
attach a persistent developer machine, host Docker socket, credentials,
shared writable caches or access to private services. Configure approval
for external contributors in repository Actions settings.

Prepare the [AICC build environment](../cpp/dtk-hcu.md) in the runner image.
Expose one matching HCU. Set absolute paths for HIPMM_SOURCE (with the DTK
managed-pool compatibility patch already applied), HIPCOLLECTIONS_SOURCE and
LIBHIPCXX_SOURCE. Include DTK 26.10 with libhiprtc.so.1 and amd_comgr, GCC 13,
CMake 3.30.4+, Ninja, Git and Python 3.11+. Optional settings:

- DTK defaults to /opt/dtk. Set GCC_INSTALL_DIR if the compiler cannot locate
  GCC. Supply the matching library paths via LIBRARY_PATH and LD_LIBRARY_PATH.
- HIPDF_CMAKE_INIT points to a CMake initial cache file for site-specific
  package locations, CPM overrides and offline dependency paths.
- CMAKE_BUILD_PARALLEL_LEVEL defaults to 8. If available, ccache is used.
- For Python-only PRs, HIPDF_BASE_BUILD_ROOT can point to a read-only
  collection of trusted libcudf build trees. The runner looks for
  `<root>/<PR base SHA>/<architecture>/` with the shared library, CMake
  exports and their dependencies at the original build paths. Without a
  matching build, it compiles libcudf from the checkout. Mixed C++ and Python
  changes always build from source.
- For Python jobs include venv, pytest-timeout, the Python build backends,
  and the project build and test dependencies in the image. Use CMake 3.30.4+
  for the Python packages. HIPDF_PYTHON_CMAKE_ARGS accepts additional
  semicolon-separated CMake arguments for scikit-build. Keep old cudf and
  pylibcudf installations off PYTHONPATH.

To reproduce the core job from the repository root in that environment:

```bash
work=$(mktemp -d)
TARGET_ARCH=gfx938 bash ci/test-hcu.sh "$work"
```

Preview a selection without a device or compiler using the same temporary directory.

```bash
python3 ci/test_hcu_plan.py
HIPDF_SUITES="GROUPBY_TEST ORC_TEST" bash ci/test-hcu.sh "$work" --plan-only
```

Omit `--plan-only` to run the selected tests. HIPDF_SUITES accepts CTest
target names, `core` (the default), `benchmarks`, `python`, `cudf_polars` and
`dask_cudf`. The aliases `join` and `parquet` select the corresponding full
executable. For a mixed change, combine these names with spaces.
