# SPDX-License-Identifier: Apache-2.0

# These workarounds affect host dispatch and whole translation units. A single
# build cannot select different host implementations for different HCU targets.
set(CUDF_HCU_ARCH "")
foreach(target_id IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(target_id MATCHES "^(gfx93[68])(:.*)?$")
    set(CUDF_HCU_ARCH "${CMAKE_MATCH_1}")
    list(LENGTH CMAKE_HIP_ARCHITECTURES target_count)
    if(target_count GREATER 1)
      message(FATAL_ERROR "Configure a separate build directory for each HCU target.")
    endif()
    if(CUDF_USE_WARPSIZE_32)
      message(FATAL_ERROR "HCU targets require wave64. Set CUDF_USE_WARPSIZE_32=OFF.")
    endif()
  endif()
endforeach()
