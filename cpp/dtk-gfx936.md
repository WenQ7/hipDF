# Building libcudf for gfx936 and gfx938 with DTK

The same hipDF source tree supports BW151 (`gfx936`) and BW1101 (`gfx938`).
Configure a separate build directory for each architecture. Both validated
devices use wave64. Apply the hipMM and libhipcxx patches in the
[DTK build notes](dtk-gfx938.md) to independent dependency checkouts.

## hipCollections dependency

Use the tested hipCollections revision
`7d83e957f7e459817843a5f5fc34d0a84b38c8b5` from the WenQ7 fork. Apply the
compatibility patch to a clean checkout of that revision:

```sh
git -C "$HIPCOLLECTIONS_SOURCE" apply --ignore-whitespace \
  "$HIPDF_SOURCE/cpp/cmake/thirdparty/patches/hipcollections_7d83e95_dtk.diff"
```

Pass `-DCPM_cuco_SOURCE="$HIPCOLLECTIONS_SOURCE"` when configuring hipDF.
The patch retains hipDF's stream-aware RMM allocations and libhipcxx iterator
and tuple support. It keeps the existing HyperLogLog register mapping so that
hipDF can continue using its earlier sketches. The generic cuco retrieval path
also passes the operation stream to its temporary allocations, including on
gfx936.

## Target settings

Use DTK's HIP compiler and its system hipcomp package. Within a configured DTK
dependency environment, the target-specific CMake options are:

```sh
arch=gfx936   # use gfx938 for BW1101
cmake -S "$HIPDF_SOURCE/cpp" -B "build-$arch" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES="$arch" \
  -DCUDF_USE_WARPSIZE_32=OFF \
  -DCUDF_USE_SYSTEM_HIPCOMP=ON \
  -Dhipcomp_DIR=/opt/dtk/lib/cmake/hipcomp \
  -DCUDF_DTK_LOW_OPT_SORT=ON \
  -DCPM_cuco_SOURCE="$HIPCOLLECTIONS_SOURCE" \
  "-DCUDF_DTK_JIT_FLAGS=--gpu-architecture=$arch;--rocm-device-lib-path=/opt/dtk/dcc/dccgcn/bitcode"
cmake --build "build-$arch" --target cudf
```

Set `JITIFY_DEFAULT_PREPROCESSING_ARCHITECTURES` to the same architecture when
building and running JIT workloads. For JIT tests on both architectures, build
and load the private HIPRTC forwarding library described in the
[DTK build notes](dtk-gfx938.md#validation-on-bw1101).

Both targets enable the fixed-point conversion and wide-atomic compatibility
paths. The single-group floating-point SUM path operates on both targets,
while the existing gfx938-specific launch and layout tuning retains its gfx938
architecture guard. The gfx936 build isolates common SUM and row deduplication
kernel instantiations to preserve optimization. Both targets compile table
membership kernels with optimization enabled. On gfx936, table membership
uses scalar probing for nested rows, and hash GroupBy uses the global-memory
aggregation path for nested keys. Where the Clang workaround is
enabled, a small set of template-heavy translation units uses lower optimization.

## Validated configurations

- On BW151, the adapted source at `b68e1d9` passed all 39 native application
  checks, Parquet metadata verification, and six decimal128 rounding checks.
  All 65 benchmark configurations ran on one idle gfx936 device with 650
  wall-clock and HIP event sample pairs.
- On BW1101, the gfx938 priority-kernel source at `344f273` with the adapted
  hipCollections dependency completed the same 65 workloads. The integration
  passed 40 approximate-distinct-count and five Roaring Bitmap tests.
