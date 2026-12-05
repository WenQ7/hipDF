# Building libcudf for BW1101 with DTK 26.10

The same source branch also builds for BW151. See the [gfx936 build
notes](dtk-gfx936.md) for its settings and the shared hipCollections dependency.

This port starts from hipDF `amd-develop` at `2cc228c`. Use the matching
`release/26.10` ROCmDS-CMake, hipMM, hipCollections and libhipcxx sources.
Keep the build, install prefix and any dependency overrides outside the DTK
installation.

The build on BW1101 uses the DTK HIP compiler, `CMAKE_HIP_ARCHITECTURES=gfx938`,
wave64 (`CUDF_USE_WARPSIZE_32=OFF`), and `CUDF_USE_SYSTEM_HIPCOMP=ON` with
`hipcomp_DIR` pointing at DTK's hipcomp 2.2 package. For the DTK compiler,
`CUDF_DTK_LOW_OPT_SORT=ON` selects lower optimization for `sort.cu`,
`stable_sort.cu` and `is_sorted.cu`. The default compiler workarounds also
compile streaming GroupBy's `insert_subsequent.cu` at `-O0` on gfx938.
Set `CUDF_DTK_JIT_FLAGS` to a CMake list containing
`--gpu-architecture=gfx938` and `--rocm-device-lib-path=<DTK device bitcode directory>`.
Use FlatBuffers 24.3.25 with the checked-in Parquet IPC schema headers.

DTK's HIP 7.2 headers omit the managed-memory pool API consumed by hipMM's
ROCm 10 path. When using this SDK, apply the included compatibility patch
to an isolated copy of hipMM before configuring hipDF:

```sh
git -C "$HIPMM_SOURCE" apply "$HIPDF_SOURCE/cpp/cmake/thirdparty/patches/hipmm_optional_managed_pool.diff"
```

Set `CPM_rmm_SOURCE` to that hipMM source path. Add
`-DRMM_NO_HIP_MANAGED_POOL_API` to both the C++ and HIP flags, including when
compiling downstream consumers against these hipMM headers. The managed
pool capability probe then returns false. Ordinary device pools are unaffected.

For libhipcxx on gfx936 and gfx938, apply the matching address-space query patch:

```sh
git -C "$LIBHIPCXX_SOURCE" apply "$HIPDF_SOURCE/cpp/cmake/thirdparty/patches/libhipcxx_gfx938_address_space.diff"
git -C "$LIBHIPCXX_SOURCE" apply "$HIPDF_SOURCE/cpp/cmake/thirdparty/patches/libhipcxx_clang17_iter_swap.diff"
```

Point `CPM_libhipcxx_SOURCE` at the resulting tree. The first patch uses the DTK
device library's local/private address predicates on both targets. The second patch keeps the
classic `iter_swap` customization point usable alongside reverse iterators'
hidden friend with the DTK Clang 17 frontend.

Jitify looks up the HIPRTC library by the HIP SDK's major version. For DTK
with HIP 7 headers and a `libhiprtc.so.1` runtime, provide a private
`libhiprtc.so.7` symlink to that runtime on the preprocessor's and
application's `LD_LIBRARY_PATH`. Set `JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES=gfx938`.

### Validation on BW1101

The native build at `6ce1630` linked the full `libcudf.so` using DTK's
`libhipcomp.so`. On a single BW1101, all 39 application-level C++ acceptance
cases passed, followed by an independent PyArrow check of Parquet metadata.
The cases include numeric operations, sorting, joins, nulls, strings and
Parquet/ORC round trips. A separate device probe checked decimal128-to-double
rounding on both sides of a tie, for positive and negative inputs.
The follow-up DTK validation used the fixes in this branch and the private
compatibility sources in `scripts/dtk-gfx938/`. The final shared library
(SHA-256 `3ce9a36404729bba89a6404a474e39903fee212a79121cb21043b56b7d9737c2`)
passed all 116 CTest executables after retrying one GroupBy lock timeout.
Of 29,358 registered GoogleTest cases, 29,324 passed, 12 skipped at runtime
and 22 were disabled upstream. All 39 application checks, the PyArrow metadata
check and the 65 benchmark configurations completed.

For JIT tests use the private HIPRTC forwarding library in place of the symlink
described above. From the cpp directory, build it in a separate directory:

```sh
mkdir -p build-dtk-rtc
g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/opt/dtk/include \
  scripts/dtk-gfx938/dtk-rtc.cpp -Wl,--no-as-needed /opt/dtk/lib/libhiprtc.so.1 \
  -L/opt/dtk/lib -lamd_comgr -ldl -o build-dtk-rtc/libhiprtc.so.7
export LD_LIBRARY_PATH="$PWD/build-dtk-rtc:${LD_LIBRARY_PATH:-}"
```

Python 3.12 passed imports of rmm, pylibcudf, cudf and hipdf, nullable filtering,
grouped sums and a Parquet round trip. The DTK build used Cython 3.2.2 and
`dtk-cython.py` as a CMake C++ compiler launcher with generated sources under
`pybuild/`. The tested runtime used numba-hip 0.1.6, Numba 0.61.2 and Clang
17 Python bindings. Apply `numba-dtk.patch` in that virtual environment's
site-packages and set `NUMBA_HIP_LIBCLANG_FILE` to the DTK libclang and
`NUMBA_HIP_CLANG_RESOURCE_DIR` to the result of
`/opt/dtk/llvm/bin/clang -print-resource-dir`. This runtime combination is
outside the upstream numba-hip minimum of 0.2.1. The Python smoke test covered
DataFrame operations and I/O; Python UDF compilation was outside its scope.
