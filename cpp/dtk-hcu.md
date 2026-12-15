# Building hipDF on Hygon HCU

Use DTK 26.10 with the AICC toolchain and wave64. Configure one build directory
per target, either `gfx936` or `gfx938`. Host-side dispatch and some translation
units differ between targets. A combined target list is rejected. A target ID
with feature qualifiers keeps those qualifiers when passed to the compiler.

## Quick start with DTK 26.10

In a Linux x86-64 DTK development container, mount the host HCU devices and
`/opt/hyhal` when creating the container. For example, set `IMAGE` to your
DTK 26.10 image and start a container from the root of a writable checkout:

```bash
docker run --rm -it --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal:ro -v "$PWD:/work/hipDF" -w /work/hipDF \
  --entrypoint /bin/bash "$IMAGE"
```

Run these commands inside the container:

```bash
arch=gfx938  # or gfx936
bash cpp/build-hcu.sh "$arch"
source "cpp/build/hcu-$arch/install/env.sh"
hipdf-smoke
```

The script uses AICC, the container's CMake (3.29 or newer), Ninja and GCC
C++ headers. It does not install or upgrade system packages. The Ubuntu 22.04
DTK images provide GCC 11.4. The JIT host sources use fmt when the standard
library lacks `<format>`. Keep Git, curl, patch, Python 3, GNU build tools,
zlib development headers, hipCOMP and HIPRTC available.

This entry point installs the C++ shared library, headers, CMake exports and
a small example. The example sums 1 through 1000 and checks for 500500.
The script runs it automatically when a matching device is visible. To build
without device access, pass an architecture explicitly and set `CHECK=0`.
Use `CHECK=1` to require a device test. For another C++ program, run
`hipdf-cxx my_program.cpp -o my_program` after sourcing the environment.

The first build fetches [hipCollections-das at be5a544](https://github.com/HYGON-AI/hipCollections-das/tree/be5a5444fbbddb36a832af721ee4c5664dfbbdca)
using Git and verifies the pinned commit. For a private repository, configure
Git read access inside the container or set `HIPCOLLECTIONS_SOURCE` to the
path of an existing checkout to skip that download. There is no fallback to
a personal fork.

Other [pinned dependencies](scripts/dtk-hcu/dependencies.txt) and CPM are
downloaded from GitHub and checked against their SHA-256 digests. The script
adapts private copies of hipMM and the logger for DTK and CMake 3.29.
Set `HIPDF_CACHE` to a trusted directory to reuse the Git and archive cache.
Use `JOBS` to adjust parallelism (default up to 8), `HIPDF_HOME` for the
work directory and `PREFIX` for the install directory. Re-running the same
command resumes an interrupted build. See `install.log` in the work directory.

## Manual build and test dependencies

The quick start builds only the C++ library. The full upstream test tooling
and Python packages have separate dependencies and may require newer CMake.
For manual test builds use CMake 3.30.4 or later and the matching packages.
The previous full test builds used GCC 13 headers, FlatBuffers 24.3.25,
the DTK hipCOMP package and these dependency overrides:

- [hipCollections-das](https://github.com/HYGON-AI/hipCollections-das) via
  `CPM_cuco_SOURCE`. Check out a known revision for reproducible builds.
- Upstream libhipcxx at `90b6a2b5768fecb243d30fb3c0f34223031bd355` via
  `CPM_libhipcxx_SOURCE`. AICC does not require the old Clang 17 workarounds.
- hipMM via `CPM_rmm_SOURCE`. The tested DTK HIP headers lack the managed
  memory pool API used by the ROCm 10 hipMM sources. For this combination,
  apply the [compatibility patch](cmake/thirdparty/patches/hipmm_optional_managed_pool.diff)
  once to a private hipMM checkout. Set `-DRMM_NO_HIP_MANAGED_POOL_API` on
  C++ and HIP compilation, including downstream consumers of these headers.
  Ordinary device memory pools remain available. Omit the patch and definition
  when using a compatible hipMM and SDK.

## Configure and test

Run from the repository root. The example assumes those dependencies are
available, the host toolchain is discoverable, and the indicated source
directories are set. Provide any additional package overrides required by
your build environment. CMake may download other dependencies.

```bash
export ROCM_PATH=/opt/dtk HIP_PATH=/opt/dtk/hip
export PATH="$ROCM_PATH/aillvm/bin:$ROCM_PATH/bin:$PATH"
arch=gfx936  # or gfx938
build="$PWD/build-$arch"
export AMDGPU_TARGETS="$arch" GPU_TARGETS="$arch"
export JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES="$arch"

# Apply once per hipMM checkout, even when building both architectures.
patch="$PWD/cpp/cmake/thirdparty/patches/hipmm_optional_managed_pool.diff"
if ! git -C "$HIPMM_SOURCE" apply --reverse --check "$patch" 2>/dev/null; then
  git -C "$HIPMM_SOURCE" apply "$patch" || exit 1
fi
flags="-DRMM_NO_HIP_MANAGED_POOL_API -mcode-object-version=5"
jit="--gpu-architecture=$arch;--rocm-device-lib-path=$ROCM_PATH/dcc/dccgcn/bitcode"
jit="$jit;-I$HIPMM_SOURCE/cpp/include;-I$build/_deps/rmm-build/include;-I$LIBHIPCXX_SOURCE/include/libhipcxx"

cmake -S cpp -B "$build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON \
  -DCMAKE_C_COMPILER="$ROCM_PATH/aillvm/bin/clang" \
  -DCMAKE_CXX_COMPILER="$ROCM_PATH/aillvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/aillvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DCMAKE_HIP_ARCHITECTURES="$arch" -DCUDF_USE_WARPSIZE_32=OFF \
  -DCMAKE_CXX_FLAGS="$flags" \
  -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH --hip-path=$HIP_PATH -include hip/hip_runtime.h $flags" \
  -DCUDF_USE_SYSTEM_HIPCOMP=ON -Dhipcomp_DIR="$ROCM_PATH/lib/cmake/hipcomp" \
  -DCPM_cuco_SOURCE="$HIPCOLLECTIONS_SOURCE" \
  -DCPM_libhipcxx_SOURCE="$LIBHIPCXX_SOURCE" -DCPM_rmm_SOURCE="$HIPMM_SOURCE" \
  -DCUDF_DTK_JIT_FLAGS="$jit"
cmake --build "$build" --parallel 8
ctest --test-dir "$build" --output-on-failure
```

The gfx938 test suite also runs `FILTER_DIRECT_TEST` with the direct device
allocator. The default pool would bypass the fused filter. On gfx936,
nested-key GroupBy uses global memory and nested membership uses scalar probes.

## Runtime compilation and Python

Some DTK releases ship HIP 7 headers with `libhiprtc.so.1`. For JIT tests
that require the DTK name lookup and launch option workarounds, build a
private forwarding library before preprocessing kernels or running tests:

```bash
mkdir -p "$build/rtc"
g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/dtk/include \
  cpp/scripts/dtk-gfx938/dtk-rtc.cpp -Wl,--no-as-needed /opt/dtk/lib/libhiprtc.so.1 \
  -L/opt/dtk/lib -lamd_comgr -ldl -o "$build/rtc/libhiprtc.so.7"
export LD_LIBRARY_PATH="$build/rtc:${LD_LIBRARY_PATH:-}"
```

When Cython emits incompatible HIP enum or union spellings, use
`cpp/scripts/dtk-gfx938/dtk-cython.py` as the CMake C++ compiler launcher
for the Python bindings. It handles generated Cython sources in any build
directory. The optional `numba-dtk.patch` in the same directory belongs to
the legacy numba-hip 0.1.6 environment. It is independent of the C++ build.
