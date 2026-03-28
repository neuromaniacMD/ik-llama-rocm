# ik_llama.cpp ROCm HIP Port -- Progress Notes

**Date:** 2026-03-28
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

### With RCCL (multi-GPU)

```bash
CMAKE_PREFIX_PATH=/opt/rocm ROCM_PATH=/opt/rocm cmake -B build-rocm \
  -DGGML_HIPBLAS=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DGGML_NCCL=ON \
  -DAMDGPU_TARGETS="gfx1100;gfx1201" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++
```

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

### Fix 11: Missing tile<16,4,T> get_i/get_j specialization
**File:** `ggml/src/ggml-cuda/mma_new.cuh` lines 72-96
```c
// The generic tile<I,J,T> template had get_i/get_j for: 8x4, 8x8, 16x8, 16x16
// Missing: 16x4 (needed when load_ldmatrix falls back to load_generic on HIP)
// tile<16,4,half2> had it, but tile<16,4,int> did not
// Fix: add constexpr cases matching the half2 pattern:
//   get_i(l) = l * 8 + threadIdx.x / 4
//   get_j(l) = threadIdx.x % 4
```

### Fix 12: ggml_cuda_movmatrix HIP fallback
**File:** `ggml/src/ggml-cuda/mma_new.cuh` line 20
```c
// Change: #if CUDART_VERSION >= 11080
// To:     #if CUDART_VERSION >= 11080 && !defined(GGML_USE_HIPBLAS)
// This ensures HIP uses the shuffle-based software fallback (line 37-53)
// instead of entering the INT8_MMA_AVAILABLE block that leads to NO_DEVICE_CODE
```

### Fix 13: load_ldmatrix_trans software fallback
**File:** `ggml/src/ggml-cuda/mma_new.cuh` lines 209-213
```c
// Replace NO_DEVICE_CODE with software transposed load:
#pragma unroll
for (int l = 0; l < t.ne; ++l) {
    t.x[l] = xs0[t.get_j(l)*stride + t.get_i(l)];
}
```

### Fix 14: Exclude _id mmq-instance files from HIPBLAS build
**File:** `ggml/src/CMakeLists.txt`, HIPBLAS section
```cmake
file(GLOB SRCS "ggml-cuda/template-instances/mmq*.cu")
list(FILTER SRCS EXCLUDE REGEX "_id")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
```
The `_id` (integer dot-product) mmq kernels use `mma_new.cuh` which requires NVIDIA
INT8 tensor core intrinsics (ldmatrix PTX, mma.sync). The `#else` paths have
`NO_DEVICE_CODE` (runtime abort). Non-_id mmq kernels use `mma.cuh` which provides
proper software fallback loops. Performance impact: the backend falls back to
dequantize + hipBLAS GEMM for quantized matmul, producing identical results.

### Fix 15: RCCL support for split-mode graph
**File:** `ggml/src/CMakeLists.txt`, HIPBLAS section
```cmake
if (GGML_NCCL)
    find_package(rccl QUIET)
    if (rccl_FOUND)
        set(GGML_EXTRA_LIBS ${GGML_EXTRA_LIBS} rccl)
        add_compile_definitions(GGML_USE_NCCL)
    endif()
endif()
```
RCCL is AMD's drop-in NCCL replacement. Uses the same `GGML_USE_NCCL` macro
since the API is compatible.

## What Compiles Successfully

- All standard CUDA kernels (convert, copy, softmax, norm, reduce, etc.)
- Flash attention vec and tile kernels (fattn-wmma variants)
- MoE topk kernels
- solve_tri TRSM kernels
- All hipBLAS GEMM operations
- Non-_id mmq (quantized matrix multiply) kernels
- The main ggml-cuda.cu backend

## What Is Excluded (by design)

- `mmq-instance-*_id.cu` files -- these use NVIDIA INT8 MMA tensor core intrinsics
  via `mma_new.cuh`. Excluded at CMake level with `list(FILTER ... EXCLUDE REGEX "_id")`.
  The backend automatically falls back to dequantize + hipBLAS GEMM.
- `fattn-mma*` files -- already excluded by upstream HIPBLAS CMakeLists (not globbed)

## Key Analysis: mma.cuh vs mma_new.cuh

Understanding why non-_id mmq works but _id doesn't:

| | `mma.cuh` (used by mmq) | `mma_new.cuh` (used by mmq_id) |
|---|---|---|
| Load fallback | Software loops with get_i/get_j | Was `NO_DEVICE_CODE`, now fixed |
| MMA fallback | Software loops | `NO_DEVICE_CODE` (runtime abort) |
| HIP compatible | Yes (with patches) | Only load/store (MMA still needs NVIDIA) |

The critical difference: `mma.cuh` provides complete software fallbacks for all operations
when `INT8_MMA_AVAILABLE` is not defined. `mma_new.cuh` only has fallbacks for load
operations, while the actual `mma()` (matrix multiply) functions use `NO_DEVICE_CODE`.

## Future Work: AMD WMMA Integration

To re-enable _id mmq kernels on AMD, the `mma()` functions in `mma_new.cuh` need
AMD WMMA implementations. RDNA3 (gfx1100) WMMA intrinsics:

```c
// int8 -> int32 MMA (16x16x16)
__builtin_amdgcn_wmma_i32_16x16x16_iu8(signA, A, signB, B, C, clamp)

// fp16 -> fp16 MMA (16x16x16)
__builtin_amdgcn_wmma_f16_16x16x16_f16(A, B, C, opSel)

// fp16 -> fp32 MMA (16x16x16)
__builtin_amdgcn_wmma_f32_16x16x16_f16(A, B, C)
```

Challenges:
- AMD uses 16x16 tiles vs NVIDIA's m16n8 tiles -- different data distribution
- AMD's wave32 WMMA distributes 16 elements per thread, NVIDIA distributes differently
- Register layout mapping between the two formats requires careful implementation
- gfx1201 (RDNA4) may have different WMMA capabilities

## Changelog

### 2026-03-28 (v2)
- Resolved MMA compilation blocker: exclude _id mmq files from HIP build
- Added RCCL support for multi-GPU split-mode graph
- Fixed mma_new.cuh: get_i/get_j for tile<16,4,T>, movmatrix fallback, load_ldmatrix_trans
- Removed duplicate compile defs bug in original CUDA section patch
- Total fixes: 10 -> 15

### 2026-03-27 (v1)
- Initial 10-fix patch set
- 90% compilation, blocked on mma_new.cuh MMA template specializations
