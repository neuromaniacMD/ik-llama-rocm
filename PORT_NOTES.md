# ik_llama.cpp ROCm HIP Port — Progress Notes

**Date:** 2026-03-27
**Commit:** 93ae47e1
**Environment:** Fedora 43, ROCm 7.2.0, hipBLAS 3.2.0, amdclang++ 22.0.0
**GPUs:** W7900 (gfx1100), R9700 (gfx1201), RX 7900 XT (gfx1100)

## Build Command

```bash
CMAKE_PREFIX_PATH=/opt/rocm ROCM_PATH=/opt/rocm cmake -B build-rocm \
  -DGGML_HIPBLAS=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DAMDGPU_TARGETS="gfx1100;gfx1201" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++
```

**Key:** Use `GGML_HIPBLAS=ON`, NOT `GGML_HIP=ON`. ik_llama.cpp uses the legacy flag name.

## Fixes Applied (all in `ggml/src/ggml-cuda/vendors/hip.h` unless noted)

### Fix 1: Missing compile definitions in CMakeLists.txt
**File:** `ggml/src/CMakeLists.txt`, HIPBLAS section (~line 555)
```cmake
add_compile_definitions(GGML_CUDA_MIN_BATCH_OFFLOAD=${GGML_CUDA_MIN_BATCH_OFFLOAD})
add_compile_definitions(GGML_CUDA_FUSION=${GGML_CUDA_FUSION})
add_compile_definitions(GGML_CUDA_PEER_MAX_BATCH_SIZE=${GGML_CUDA_PEER_MAX_BATCH_SIZE})
```

### Fix 2: bfloat16 type compatibility
```c
typedef __hip_bfloat16  nv_bfloat16;
typedef __hip_bfloat162 nv_bfloat162;
```

### Fix 3: 64-bit warp sync masks (ROCm 7.x enforces 64-bit via static_assert)
```c
#undef __all_sync
#define __all_sync(mask, predicate) __all(predicate)
#undef __any_sync
#define __any_sync(mask, predicate) __any(predicate)
#undef __ballot_sync
#define __ballot_sync(mask, predicate) __ballot(predicate)
#undef __shfl_sync
#define __shfl_sync(mask, var, laneMask, width) __shfl(var, laneMask, width)
#undef __shfl_up_sync
#define __shfl_up_sync(mask, var, laneMask, width) __shfl_up(var, laneMask, width)
#undef __shfl_down_sync
#define __shfl_down_sync(mask, var, laneMask, width) __shfl_down(var, laneMask, width)
```

### Fix 4: __reduce_add_sync 64-bit mask
**File:** `ggml/src/ggml-cuda/mmq_id_common.cuh` line 271
```c
// Change: __reduce_add_sync(0xffffffff, x)
// To:     __reduce_add_sync((unsigned long long)0xffffffffull, x)
```

### Fix 5: cudaStreamWaitEvent 2-arg vs 3-arg
**File:** `ggml/src/ggml-cuda/reduce.cu`
Some calls use 2 args (CUDA default flags=0). HIP macro requires 3. Fix: add `, 0` to all 2-arg calls.

### Fix 6: cublas_v2.h not found
**File:** `ggml/src/ggml-cuda/solve_tri.cu`
```c
#if !defined(GGML_USE_HIPBLAS)
#include <cublas_v2.h>
#endif
```

### Fix 7: cuBLAS API mappings
```c
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cublasMath_t hipblasMath_t
#define cublasGetMathMode(handle, mode) CUBLAS_STATUS_SUCCESS
#define cublasStrsmBatched hipblasStrsmBatched
#define cublasDtrsmBatched hipblasDtrsmBatched
#define CUBLAS_SIDE_LEFT HIPBLAS_SIDE_LEFT
#define CUBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#define CUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define CUBLAS_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER
#define CUBLAS_DIAG_UNIT HIPBLAS_DIAG_UNIT
#define CUBLAS_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#define CUDA_R_16BF HIP_R_16BF
```

### Fix 8: Deprecated hipBLAS types (ROCm 7.x)
```c
// Replace original deprecated mappings:
#define cublasComputeType_t hipblasComputeType_t  // was hipblasDatatype_t
#define cudaDataType_t hipDataType                // was hipblasDatatype_t
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F    // was HIPBLAS_R_16F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F    // was HIPBLAS_R_32F
#define CUBLAS_COMPUTE_32F_FAST_16F HIPBLAS_COMPUTE_32F_FAST_16F
```

### Fix 9: cudaFuncSetAttribute function pointer cast
**File:** `ggml/src/ggml-cuda/solve_tri.cu`
```c
// HIP's hipFuncSetAttribute takes const void*, not a function pointer
cudaFuncSetAttribute((const void*)function_name, ...)
```

### Fix 10: Missing tile argument in load_generic fallback
**File:** `ggml/src/ggml-cuda/mma_new.cuh` line 181
```c
// Bug: load_generic(xs0, stride);        // missing tile arg
// Fix: load_generic(t, xs0, stride);     // add tile argument
```
This is a latent bug in ik_llama.cpp masked by INT8_MMA_AVAILABLE on NVIDIA.

## Remaining Blocker

### MMA template specializations (mma_new.cuh)
```
error: static assertion failed: 'template specialization not implemented'
```
ik_llama.cpp's `load_generic` and `store_generic` in `mma_new.cuh` have NVIDIA-only template specializations using `ldmatrix` PTX instructions. The generic fallback path has static_asserts for unimplemented tile sizes (lines 80, 94).

**This requires writing AMD-specific MMA implementations** — either using:
- WMMA intrinsics (available on gfx1100 RDNA3)
- Manual element-wise load/store fallbacks for each tile size

This is the final compilation blocker. The core CUDA→HIP translation works; only the MMA kernel specializations need AMD implementations.

## What Compiles Successfully
- All standard CUDA kernels (convert, copy, softmax, norm, reduce, etc.)
- Flash attention vec and tile kernels
- MoE topk kernels
- solve_tri TRSM kernels
- All hipBLAS GEMM operations
- The main ggml-cuda.cu backend

## What Doesn't Compile
- `mmq-instance-*_id.cu` files — they use `mma_new.cuh` which requires NVIDIA MMA intrinsics
- These are the quantized matrix multiply kernels used in split-mode graph

## Next Steps
1. Implement AMD fallback `load_generic`/`store_generic` for tile sizes 16x4, 16x8, 16x16
2. Or: disable the MMA codepath and fall back to standard matrix multiply on AMD
3. Submit findings + patches to Discussion #562
