#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a disposable DTK environment. See ci/README.md for the runner contract.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=${1:?Pass a temporary output directory}
mkdir -p "$work/reports"
work=$(cd "$work" && pwd)
build=$work/build
reports=$work/reports
arch=${TARGET_ARCH:-gfx938}
case "$arch" in gfx936|gfx938) ;; *) echo "Unsupported target $arch" >&2; exit 2 ;; esac
read -ra requested <<< "${HIPDF_SUITES:-core}"
selected() { [[ " ${requested[*]} " == *" $1 "* ]]; }
tests=()
core=OFF
bench=OFF
python_tests=OFF
add_test() {
  if [[ " ${tests[*]} " != *" $1 "* ]]; then tests+=("$1"); fi
}
for suite in "${requested[@]}"; do
  case "$suite" in
    core)
      core=ON
      for target in COLUMN_TEST TABLE_TEST REDUCTIONS_TEST GROUPBY_TEST SORT_TEST \
                    STREAM_COMPACTION_TEST SEARCH_TEST STRINGS_TEST CSV_TEST JSON_TEST; do
        add_test "$target"
      done ;;
    FILTER_DIRECT_TEST) add_test STREAM_COMPACTION_TEST ;;
    join) add_test JOIN_TEST ;;
    parquet) add_test PARQUET_TEST ;;
    python|cudf_polars|dask_cudf) python_tests=ON ;;
    benchmarks) bench=ON ;;
    *)
      [[ $suite =~ ^[A-Z][A-Z0-9_]*_TEST$ || $suite == STREAM_INTEROP ]] ||
        { echo "Unknown suite: $suite" >&2; exit 2; }
      add_test "$suite" ;;
  esac
done
(( ${#requested[@]} )) || { echo "Empty test plan" >&2; exit 2; }
has_test() { [[ " ${tests[*]} " == *" $1 "* ]]; }
cpp_tests=OFF
test_utils=$bench
targets=(cudf)
if (( ${#tests[@]} )); then
  cpp_tests=ON
  test_utils=ON
  targets+=(generate_ctest_json cudf_identify_stream_usage_mode_cudf "${tests[@]}")
  for test in "${tests[@]}"; do
    if [[ $test == STREAM_* && $test != STREAM_COMPACTION_TEST ]]; then
      targets+=(cudf_identify_stream_usage_mode_testing)
      break
    fi
  done
  if [[ $core == ON ]]; then
    for test in JOIN_TEST PARQUET_TEST; do
      if ! has_test "$test"; then targets+=("$test"); fi
    done
  fi
  # FILTER_DIRECT_TEST reuses the stream compaction binary.
  if [[ $arch == gfx938 ]] && has_test STREAM_COMPACTION_TEST; then add_test FILTER_DIRECT_TEST; fi
fi
if [[ $bench == ON ]]; then targets+=(benchmarks/all); fi
echo "Architecture: $arch | Build: ${targets[*]} | CTest: ${tests[*]:-none} | Python: $python_tests"

# Print the exact build and test list on a host without DTK.
if [[ ${2:-} == --plan-only ]]; then exit 0; fi

# Only a Python-only PR may use a trusted build of its exact base revision.
reuse=OFF
if [[ $cpp_tests == OFF && $bench == OFF && $python_tests == ON &&
      -n ${HIPDF_BASE_BUILD_ROOT:-} && ${HIPDF_BASE_SHA:-} =~ ^[0-9a-f]{40}$ ]]; then
  cached="$HIPDF_BASE_BUILD_ROOT/$HIPDF_BASE_SHA/$arch"
  if [[ -s $cached/libcudf.so && -s $cached/cudf-config.cmake ]]; then
    build=$cached
    reuse=ON
    echo "Reusing base libcudf from $build"
  fi
fi

export ROCM_PATH=${DTK:-/opt/dtk}
export HIP_PATH="$ROCM_PATH/hip"
export PATH="$ROCM_PATH/aillvm/bin:$ROCM_PATH/bin:$PATH"
export CC="$ROCM_PATH/aillvm/bin/clang" CXX="$ROCM_PATH/aillvm/bin/clang++" HIPCXX="$ROCM_PATH/aillvm/bin/clang++"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export AMDGPU_TARGETS=$arch GPU_TARGETS=$arch CUDF_CMAKE_HIP_ARCHITECTURES=$arch
export RAPIDS_CMAKE_HIP_ARCHITECTURES=$arch JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES=$arch
export LIBCUDF_KERNEL_CACHE_PATH="$work/jit"
export LD_LIBRARY_PATH="$build:$work/rtc:$ROCM_PATH/lib:$ROCM_PATH/hip/lib:$ROCM_PATH/aillvm/lib:$ROCM_PATH/dcc/lib:/opt/hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-8}

: "${HIPMM_SOURCE:?Set HIPMM_SOURCE to the prepared hipMM checkout}"
: "${HIPCOLLECTIONS_SOURCE:?Set HIPCOLLECTIONS_SOURCE to hipCollections-das}"
: "${LIBHIPCXX_SOURCE:?Set LIBHIPCXX_SOURCE to upstream libhipcxx}"
"$CXX" --version
cmake --version
"$ROCM_PATH/bin/rocminfo" > "$work/devices"
grep -Eq "Name:[[:space:]]+$arch([[:space:]:]|$)" "$work/devices" || {
  echo "No $arch device visible on this runner" >&2
  exit 1
}

mkdir -p "$work/rtc" "$work/jit"
g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I"$ROCM_PATH/include" \
  "$root/cpp/scripts/dtk-gfx938/dtk-rtc.cpp" -Wl,--no-as-needed "$ROCM_PATH/lib/libhiprtc.so.1" \
  -L"$ROCM_PATH/lib" -lamd_comgr -ldl -o "$work/rtc/libhiprtc.so.7"

flags="-DRMM_NO_HIP_MANAGED_POOL_API -mcode-object-version=5"
if [[ -n ${GCC_INSTALL_DIR:-} ]]; then flags+=" --gcc-install-dir=$GCC_INSTALL_DIR"; fi
hip_flags="--rocm-path=$ROCM_PATH --hip-path=$HIP_PATH -include hip/hip_runtime.h $flags"
jit="--gpu-architecture=$arch;--rocm-device-lib-path=$ROCM_PATH/dcc/dccgcn/bitcode"
jit+=";-I$HIPMM_SOURCE/cpp/include;-I$build/_deps/rmm-build/include;-I$LIBHIPCXX_SOURCE/include/libhipcxx"
if [[ $reuse == OFF ]]; then
  options=()
  if [[ -n ${HIPDF_CMAKE_INIT:-} ]]; then options+=(-C "$HIPDF_CMAKE_INIT"); fi
  if command -v ccache >/dev/null; then
    options+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
  fi
  cmake -S "$root/cpp" -B "$build" -G Ninja "${options[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS="$cpp_tests" -DCUDF_BUILD_TESTUTIL="$test_utils" \
    -DCUDF_BUILD_STREAMS_TEST_UTIL="$cpp_tests" -DBUILD_BENCHMARKS="$bench" \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_HIP_COMPILER="$HIPCXX" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" -DCMAKE_HIP_ARCHITECTURES="$arch" \
    -DCMAKE_CXX_FLAGS="$flags" -DCMAKE_HIP_FLAGS="$hip_flags" \
    -DCUDF_USE_WARPSIZE_32=OFF -DCUDF_USE_SYSTEM_HIPCOMP=ON -Dhipcomp_DIR="$ROCM_PATH/lib/cmake/hipcomp" \
    -DCPM_cuco_SOURCE="$HIPCOLLECTIONS_SOURCE" -DCPM_rmm_SOURCE="$HIPMM_SOURCE" \
    -DCPM_libhipcxx_SOURCE="$LIBHIPCXX_SOURCE" -DCUDF_DTK_JIT_FLAGS="$jit"

  cmake --build "$build" --target "${targets[@]}"
fi

if [[ $cpp_tests == ON ]]; then
  pattern=$(IFS='|'; echo "${tests[*]}")
  ctest --test-dir "$build" -R "^($pattern)$" --no-tests=error --output-on-failure \
    --timeout 1200 --output-junit "$reports/ctest.xml"

  # Use the real test binaries for the narrow regressions. A stale filter must fail CI.
  smoke() {
    local target=$1 filter=$2
    "$build/gtests/$target" --gtest_filter="$filter" --gtest_output="xml:$reports/$target.xml"
  }
  if [[ $core == ON ]] && ! has_test JOIN_TEST; then smoke JOIN_TEST 'JoinTest.HashJoinSingleWord*'; fi
  if [[ $core == ON ]] && ! has_test PARQUET_TEST; then smoke PARQUET_TEST 'ParquetChunkedWriterTest.PartitionedHostBuffers'; fi
  python3 - "$reports" "$core" "${tests[@]}" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

reports = Path(sys.argv[1])
required = set(sys.argv[3:])
ran = {c.get("name") for c in ET.parse(reports / "ctest.xml").iter("testcase")
       if c.get("status") == "run" and c.find("skipped") is None}
if required - ran:
    sys.exit(f"Missing CTest targets: {required - ran}")
for target, names in {
    "JOIN_TEST": {"HashJoinSingleWordProbe", "HashJoinSingleWordLimitedMemory",
                  "HashJoinSingleWordMultipleMatches"},
    "PARQUET_TEST": {"PartitionedHostBuffers"},
}.items():
    if sys.argv[2] == "ON" and target not in required:
        passed = {c.get("name") for c in ET.parse(reports / f"{target}.xml").iter("testcase")
                  if c.get("result") == "completed"}
        if names - passed:
            sys.exit(f"Missing {target} regressions: {names - passed}")
PY
fi

if [[ $python_tests == ON ]]; then
  # Install the PR's extensions against the freshly built libcudf.
  python3 -m venv --system-site-packages "$work/venv"
  source "$work/venv/bin/activate"
  export CMAKE_PREFIX_PATH="$build:$build/_deps/rmm-build:$ROCM_PATH${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  export SKBUILD_CMAKE_ARGS="-Dcudf_DIR=$build;-DCMAKE_HIP_ARCHITECTURES=$arch;-DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH;-DCMAKE_HIP_FLAGS=$hip_flags;-DCMAKE_CXX_FLAGS=$flags;-DCMAKE_CXX_COMPILER_LAUNCHER=$root/cpp/scripts/dtk-gfx938/dtk-cython.py${HIPDF_PYTHON_CMAKE_ARGS:+;$HIPDF_PYTHON_CMAKE_ARGS}"
  cd "$work"
  packages=(pylibcudf cudf)
  files=(cudf/hipdf/tests/test_import.py pylibcudf/tests/test_reduce.py
         cudf/cudf/tests/groupby/test_agg.py cudf/cudf/tests/series/methods/test_contains.py)
  if selected cudf_polars; then packages+=(cudf_polars); files+=(cudf_polars/tests/test_filter.py); fi
  if selected dask_cudf; then packages+=(dask_cudf); files+=(dask_cudf/dask_cudf/tests/test_dispatch.py); fi
  for package in "${packages[@]}"; do
    python -m pip install --no-deps --no-build-isolation --force-reinstall "$root/python/$package"
  done
  python - "$build" <<'PY'
import sys
from pathlib import Path

import cudf
import pylibcudf

for package in (cudf, pylibcudf):
    if not Path(package.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        sys.exit(f"Unexpected installed package: {package.__file__}")
lib = Path(sys.argv[1]) / "libcudf.so"
mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
          if "/libcudf.so" in line}
if not mapped or not all(lib.samefile(path) for path in mapped):
    sys.exit(f"Expected {lib}, loaded {mapped}")
PY
  for file in "${files[@]}"; do
    # Import compiled extensions from the installed wheel before the source tree.
    python -m pytest -q --import-mode=append --timeout=240 --tb=short \
      --junitxml="$reports/${file//\//_}.xml" "$root/python/$file"
  done
fi
