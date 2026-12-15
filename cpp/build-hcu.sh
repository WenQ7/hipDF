#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Native Release build for DTK 26.10. No compiler or CMake upgrades.
set -Eeuo pipefail
fail() { echo "hipDF: $*" >&2; exit 1; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  cat <<'HELP'
bash cpp/build-hcu.sh [gfx936|gfx938]
Build and install libcudf with the container's AICC, GCC, CMake >= 3.29 and Ninja.
TARGET_ARCH overrides detection. HIPDF_HOME defaults to cpp/build/hcu-<arch>.
PREFIX defaults to HIPDF_HOME/install. Set JOBS to limit parallelism.
Git read access to HYGON-AI/hipCollections-das is required unless you set
HIPCOLLECTIONS_SOURCE to a local checkout.
HIPDF_CACHE selects a dependency archive cache. CONFIGURE_ONLY=1 stops after CMake.
CHECK=1 requires a device test. CHECK=0 skips it. Default: test if a matching HCU is visible.
HELP
  exit 0
fi
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
(( $# <= 1 )) || fail "See --help."
[[ $(uname -sm) == "Linux x86_64" ]] || fail "Linux x86_64 required."
dtk=$(realpath -m "${DTK:-/opt/dtk}")
export ROCM_PATH=$dtk HIP_PATH=$dtk/hip
hyhal=/opt/hyhal
if [[ ! -r $dtk/include/hsa/hsa.h && ! -r $hyhal/include/hsa/hsa.h ]]; then
  hyhal="$dtk/.hyhal"
  [[ -r $hyhal/include/hsa/hsa.h ]] || fail "HSA headers missing. Mount /opt/hyhal:/opt/hyhal:ro from the HCU host."
  echo "Using SDK HSA headers from $hyhal. Use the host /opt/hyhal mount for device tests."
fi
export CMAKE_PREFIX_PATH="$dtk:$dtk/hip:$hyhal${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export PATH="$dtk/aillvm/bin:$dtk/bin:$PATH"
export LD_LIBRARY_PATH="$dtk/lib:$dtk/hip/lib:$dtk/aillvm/lib:$dtk/dcc/lib:$hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC=$dtk/aillvm/bin/clang CXX=$dtk/aillvm/bin/clang++ HIPCXX=$dtk/aillvm/bin/clang++
[[ -x $CXX && -x $CC && -f $dtk/lib/cmake/hipcomp/hipcomp-config.cmake && -f $dtk/lib/libhiprtc.so.1 ]] ||
  fail "Missing AICC, hipCOMP or HIPRTC in $dtk. Use a DTK 26.10 development image."
for tool in cmake ninja curl patch tar sha256sum awk sed grep mktemp nproc git g++ python3 flock timeout tail sort tee ldd; do
  command -v "$tool" >/dev/null || fail "Missing $tool. Install build-essential git curl patch ninja-build python3 zlib1g-dev util-linux."
done
[[ -f /usr/include/zlib.h ]] || fail "Install zlib1g-dev."
check=${CHECK:-auto}
case "$check" in 0|1|auto) ;; *) fail "CHECK must be 0, 1 or auto" ;; esac
devices=""
if [[ -w /var/log && ! -d /var/log/hylog ]]; then mkdir -p /var/log/hylog; fi
if [[ -x $dtk/bin/rocminfo ]]; then
  devices=$(timeout 25 "$dtk/bin/rocminfo" 2>/dev/null | awk '$1=="Name:" && $2~/^gfx[0-9]/ {sub(/:.*/,"",$2);print $2}' | sort -u || :)
fi
arch=${1:-${TARGET_ARCH:-$devices}}
case "$arch" in gfx936|gfx938) ;; *) fail "Detected [$devices]. Specify gfx936 or gfx938 (see --help)." ;; esac
if ! grep -qx "$arch" <<< "$devices"; then
  [[ $check != 1 ]] || fail "No $arch device visible."
  check=0
fi
export AMDGPU_TARGETS=$arch GPU_TARGETS=$arch JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES=$arch
export CUDF_CMAKE_HIP_ARCHITECTURES=$arch RAPIDS_CMAKE_HIP_ARCHITECTURES=$arch
jobs=${JOBS:-$(nproc)}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "JOBS must be a positive integer."
if [[ -z ${JOBS:-} && $jobs -gt 8 ]]; then jobs=8; fi
home=$(realpath -m "${HIPDF_HOME:-$src/cpp/build/hcu-$arch}")
prefix=$(realpath -m "${PREFIX:-$home/install}")
build=$home/build

for path in "$home" "$prefix" "$src" "$dtk"; do
  [[ $path =~ ^/[a-zA-Z0-9._/+-]+$ ]] || fail "Use a simple absolute path without whitespace or shell metacharacters: $path"
done
[[ $prefix != "$dtk" && $prefix != "$dtk/"* && $prefix != "$home/deps-"* ]] || fail "Choose a separate PREFIX."
mkdir -p "$home" "$prefix"
exec 9>"$home/.lock"
flock -n 9 || fail "Another build is running under $home"
log=$home/install.log
exec > >(tee -a "$log") 2>&1
trap 'rc=$?; echo "hipDF failed at line $LINENO (exit $rc). See $log. Re-run with the same settings to resume." >&2; exit "$rc"' ERR
echo "=== hipDF $arch $(date -Is) jobs=$jobs prefix=$prefix ==="
"$CXX" --version
cmake --version
ninja --version
g++ --version | sed -n '1p'
version=$(cmake --version | awk 'NR==1 {print $3}')
[[ $(printf '%s\n' 3.29.0 "$version" | sort -V | sed -n '1p') == 3.29.0 ]] || fail "CMake 3.29 or newer is required."
source "$src/cpp/scripts/dtk-hcu/dependencies.sh"
collections=$(realpath -m "${HIPCOLLECTIONS_SOURCE:-$dep/collections}")
[[ -f $collections/include/cuco/static_map.cuh ]] || fail "Invalid hipCollections source: $collections"
export RAPIDS_CMAKE_MODULE_PATH=$dep/rocmds/rapids-cmake
gcc=${GCC_INSTALL_DIR:-$(dirname "$(g++ -print-file-name=libgcc.a)")}
[[ -f $gcc/libgcc.a && -f $gcc/libstdc++.so ]] || fail "Install g++ with matching libstdc++ development headers."
export CPLUS_INCLUDE_PATH="$dtk/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LD_LIBRARY_PATH="$home/rtc:$LD_LIBRARY_PATH"
mkdir -p "$home/rtc"
if [[ ! -s $home/rtc/libhiprtc.so.7 || $src/cpp/scripts/dtk-gfx938/dtk-rtc.cpp -nt $home/rtc/libhiprtc.so.7 ]]; then
  g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I"$dtk/include" \
    "$src/cpp/scripts/dtk-gfx938/dtk-rtc.cpp" -Wl,--no-as-needed "$dtk/lib/libhiprtc.so.1" \
    -L"$dtk/lib" -lamd_comgr -ldl -o "$home/rtc/libhiprtc.so.7.tmp"
  mv "$home/rtc/libhiprtc.so.7.tmp" "$home/rtc/libhiprtc.so.7"
fi
flags="-I$hyhal/include -DRMM_NO_HIP_MANAGED_POOL_API --gcc-install-dir=$gcc"
hipflags="--rocm-path=$dtk --hip-path=$HIP_PATH -include hip/hip_runtime.h -mcode-object-version=5 $flags"
jit="--gpu-architecture=$arch;--rocm-device-lib-path=$dtk/dcc/dccgcn/bitcode"
jit+=";-I$dep/hipmm/cpp/include;-I$build/_deps/rmm-build/include;-I$dep/libhipcxx/include/libhipcxx"
cmake -S "$src/cpp" -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_HIP_COMPILER="$HIPCXX" \
  -DCMAKE_HIP_ARCHITECTURES="$arch" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$dtk" \
  -DCMAKE_HIP_FLAGS="$hipflags" -DCMAKE_CXX_FLAGS="$flags" \
  -DHIP_CLANG_INCLUDE_PATH="$("$CXX" -print-resource-dir)/include" \
  -DCMAKE_TRY_COMPILE_PLATFORM_VARIABLES=HIP_CLANG_INCLUDE_PATH \
  -DCMAKE_PREFIX_PATH="$dtk;$HIP_PATH;$hyhal" -DCMAKE_FIND_NO_INSTALL_PREFIX=ON \
  -DRAPIDS_CMAKE_MODULE_PATH="$RAPIDS_CMAKE_MODULE_PATH" "-Drapids-cmake-dir=$RAPIDS_CMAKE_MODULE_PATH" \
  -DBUILD_SHARED_LIBS=ON -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DCUDF_BUILD_TESTUTIL=OFF \
  -DCUDF_BUILD_STREAMS_TEST_UTIL=OFF -DUSE_NVTX=OFF -DGPU_WARNINGS_AS_ERRORS=OFF \
  -DCUDF_USE_SYSTEM_HIPCOMP=ON -Dhipcomp_DIR="$dtk/lib/cmake/hipcomp" -DCUDF_USE_WARPSIZE_32=OFF \
  -DCUDF_DTK_JIT_FLAGS="$jit" -DCUCO_DOWNLOAD_ROARING_TESTDATA=OFF -DROARING_USE_CPM=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCPM_DOWNLOAD_LOCATION="$dep/CPM_0.40.2.cmake" \
  -DCPM_bs_thread_pool_SOURCE="$dep/bs-thread-pool-tar" -DCPM_cuco_SOURCE="$collections" \
  -DCPM_dlpack_SOURCE="$dep/dlpack" -DCPM_flatbuffers_SOURCE="$dep/flatbuffers" \
  -DCPM_fmt_SOURCE="$dep/fmt" -DCPM_jitify_SOURCE="$dep/jitify" -DCPM_libhipcxx_SOURCE="$dep/libhipcxx" \
  -DCPM_nanoarrow_SOURCE="$dep/nano-dev" -DCPM_rapids_logger_SOURCE="$dep/logger" \
  -DCPM_rmm_SOURCE="$dep/hipmm" -DCPM_roaring_SOURCE="$dep/roaring" \
  -DCPM_spdlog_SOURCE="$dep/spdlog" -DCPM_zstd_SOURCE="$dep/zstd-tar"
if [[ ${CONFIGURE_ONLY:-0} == 1 ]]; then echo "Configuration OK: $build"; exit 0; fi
cmake --build "$build" --parallel "$jobs"
cmake --install "$build" >"$home/cmake-install.log" || { tail -40 "$home/cmake-install.log"; fail "Installation failed"; }
test -s "$prefix/lib/libcudf.so"
test -s "$prefix/include/cudf/table/table.hpp"
test -s "$prefix/include/rmm/cuda_stream_view.hpp"
test -s "$prefix/include/rapids/libhipcxx/cuda/std/limits"
mkdir -p "$prefix/bin" "$prefix/share/hipdf" "$prefix/lib/hipdf" "$prefix/share/hipdf/examples"
cp -a "$home/rtc/libhiprtc.so.7" "$prefix/lib/hipdf/"
cp -a "$dep/fmt/include/fmt" "$prefix/include/"
cp -a "$collections/include/cuco" "$prefix/include/"
cp -a "$dep/dlpack/include/dlpack" "$prefix/include/"
cp -a "$dep/roaring/include/roaring" "$prefix/include/"
cat >"$prefix/env.sh" <<ENV
# Source this file from Bash to use this hipDF installation.
export HIPDF_PREFIX="$prefix"
export ROCM_PATH="$dtk" HIP_PATH="$dtk/hip"
export HIPDF_GCC_DIR="$gcc"
export HIPDF_HYHAL="$hyhal"
export HIPDF_ARCH="$arch" JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES="$arch"
export PATH="$prefix/bin:$dtk/aillvm/bin:$dtk/bin:\$PATH"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib/hipdf:$dtk/lib:$dtk/hip/lib:$dtk/aillvm/lib:$dtk/dcc/lib:$hyhal/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$prefix:$prefix/lib/rapids/cmake:$dtk:$dtk/hip\${CMAKE_PREFIX_PATH:+:\$CMAKE_PREFIX_PATH}"
ENV
cat >"$prefix/bin/hipdf-cxx" <<'CXX'
#!/usr/bin/env bash
set -euo pipefail
p=$(cd "$(dirname "$0")/.." && pwd)
source "$p/env.sh"
p=$HIPDF_PREFIX
exec "$ROCM_PATH/aillvm/bin/clang++" -std=c++20 -O2 -DNDEBUG \
  --gcc-install-dir="$HIPDF_GCC_DIR" \
  -x hip --offload-arch="$HIPDF_ARCH" --rocm-path="$ROCM_PATH" --hip-path="$HIP_PATH" \
  -mcode-object-version=5 -include hip/hip_runtime.h -DRMM_NO_HIP_MANAGED_POOL_API \
  -I"$p/include" -I"$p/include/rapids/libhipcxx" -I"$p/include/rapids/libhipcxx/libhipcxx" \
  -I"$ROCM_PATH/include" -I"$HIPDF_HYHAL/include" -L"$p/lib" -Wl,-rpath,"$p/lib" "$@" -lcudf
CXX
chmod +x "$prefix/bin/hipdf-cxx"
cat >"$prefix/share/hipdf/examples/sum.cpp" <<'CPP'
#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cstdint>
#include <iostream>

int main() {
  auto start = cudf::make_fixed_width_scalar<int32_t>(1);
  auto values = cudf::sequence(1000, *start);
  auto sum = cudf::reduce(values->view(),
                          *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                          cudf::data_type{cudf::type_id::INT64});
  auto const value = static_cast<cudf::numeric_scalar<int64_t> const&>(*sum).value();
  std::cout << "hipDF sum(1..1000) = " << value << std::endl;
  return value == 500500 ? 0 : 1;
}
CPP
source "$prefix/env.sh"
hipdf-cxx "$prefix/share/hipdf/examples/sum.cpp" -o "$prefix/bin/hipdf-smoke"
ldd "$prefix/bin/hipdf-smoke" > "$home/linked-libraries.txt"
if grep -q 'not found' "$home/linked-libraries.txt"; then
  cat "$home/linked-libraries.txt"; fail "Runtime dependencies missing."
fi
grep -F "libcudf.so => $prefix/lib/" "$home/linked-libraries.txt" || fail "Unexpected libcudf selected."
if [[ $check == 0 ]]; then
  echo "Device test skipped. Run hipdf-smoke on a matching GPU."
else
  hipdf-smoke
fi
printf '\nhipDF C++ installed for %s\nsource %q/env.sh\nhipdf-smoke\nLog: %s\n' "$arch" "$prefix" "$log"
