# ik_llama.cpp ROCm HIP Port

Patches to compile [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) with AMD ROCm HIP, targeting the split-mode graph feature for multi-GPU AMD setups.

## Status: Full Compilation Expected

All standard CUDA-to-HIP translation works. The MMA (Matrix Multiply Accumulate) kernel blocker has been resolved by excluding the NVIDIA-specific `_id` (integer dot-product MMA) mmq kernels from the HIP build. The non-`_id` mmq kernels use `mma.cuh` which has proper software fallbacks for non-NVIDIA hardware. RCCL support has been added for multi-GPU split-mode graph.

## What This Fixes

14 patches that address ROCm HIP compilation issues on ik_llama.cpp commit `93ae47e1`:

| Fix | File | Issue |
|-----|------|-------|
| 1 | `CMakeLists.txt` | Missing HIPBLAS compile definitions (FUSION, MIN_BATCH_OFFLOAD, PEER_MAX_BATCH_SIZE) |
| 2 | `vendors/hip.h` | `nv_bfloat16` -> `__hip_bfloat16` typedef |
| 3 | `vendors/hip.h` | 64-bit warp sync mask overrides (ROCm 7.x `static_assert`) |
| 4 | `mmq_id_common.cuh` | `__reduce_add_sync` 64-bit mask cast |
| 5 | `reduce.cu` | `cudaStreamWaitEvent` 2-arg -> 3-arg |
| 6 | `solve_tri.cu` | `cublas_v2.h` include guard |
| 7 | `vendors/hip.h` | cuBLAS TRSM/math mode API mappings |
| 8 | `vendors/hip.h` | Deprecated hipBLAS types (`hipblasComputeType_t`, `hipDataType`) |
| 9 | `solve_tri.cu` | `cudaFuncSetAttribute` `void*` cast |
| 10 | `mma_new.cuh` | Missing tile argument in `load_generic` fallback (latent bug) |
| 11 | `mma_new.cuh` | Missing `tile<16,4,T>` get_i/get_j specialization (static_assert on HIP) |
| 12 | `mma_new.cuh` | `ggml_cuda_movmatrix` HIP fallback (use shuffle-based software path) |
| 13 | `mma_new.cuh` | `load_ldmatrix_trans` software fallback (was `NO_DEVICE_CODE`) |
| 14 | `CMakeLists.txt` | Exclude `_id` mmq-instance files from HIPBLAS (require NVIDIA INT8 MMA) |

Plus: RCCL integration for split-mode graph multi-GPU support.

## How to Apply

```bash
git clone https://github.com/ikawrakow/ik_llama.cpp.git
cd ik_llama.cpp
git apply ../ik-llama-rocm.patch

CMAKE_PREFIX_PATH=/opt/rocm ROCM_PATH=/opt/rocm cmake -B build-rocm \
  -DGGML_HIPBLAS=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DAMDGPU_TARGETS="gfx1100;gfx1201" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++

cmake --build build-rocm --config Release -j$(nproc)
```

**Note:** Use `GGML_HIPBLAS=ON`, NOT `GGML_HIP=ON`. ik_llama.cpp uses the legacy flag name.

### With RCCL (multi-GPU split-mode graph)

```bash
CMAKE_PREFIX_PATH=/opt/rocm ROCM_PATH=/opt/rocm cmake -B build-rocm \
  -DGGML_HIPBLAS=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DGGML_NCCL=ON \
  -DAMDGPU_TARGETS="gfx1100;gfx1201" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/bin/amdclang++
```

## Architecture

### Why exclude `_id` mmq kernels?

ik_llama.cpp has two sets of quantized matrix multiply kernels:

- **`mmq*.cu`** (non-_id): Use `mma.cuh` which provides software fallback loops when `INT8_MMA_AVAILABLE` is not defined. These compile and run on AMD via hipBLAS.
- **`mmq*_id*.cu`**: Use `mma_new.cuh` which requires NVIDIA-specific `ldmatrix` PTX instructions and `mma.sync` tensor core intrinsics. The `#else` paths use `NO_DEVICE_CODE` (runtime abort).

The `_id` variant is an optimization using integer dot-product MMA instructions. Without it, the backend falls back to dequantize + hipBLAS GEMM, which produces identical results at slightly lower throughput.

### Future: AMD WMMA integration

`mma_new.cuh` now includes foundational fixes (get_i/get_j for tile<16,4,T>, load_ldmatrix_trans fallback, movmatrix fallback) that prepare for future AMD WMMA intrinsic support. RDNA3 (gfx1100) supports:
- `__builtin_amdgcn_wmma_i32_16x16x16_iu8` (int8 MMA)
- `__builtin_amdgcn_wmma_f16_16x16x16_f16` (fp16 MMA)
- `__builtin_amdgcn_wmma_f32_16x16x16_f16` (mixed precision)

These use a 16x16 tile shape (vs NVIDIA's m16n8k16), so the data layout mapping requires careful implementation.

## Environment Tested

- Fedora 43, kernel 6.19.8
- ROCm 7.2.0 (rocm-core, rocBLAS 5.2.0, hipBLAS 3.2.0, rocWMMA 2.2.0)
- GPUs: W7900 (gfx1100), R9700 (gfx1201), RX 7900 XT (gfx1100)
- ik_llama.cpp commit: 93ae47e1

## Why This Matters

ik_llama.cpp's split-mode graph achieves 3-4x multi-GPU speedup over llama.cpp's layer split on NVIDIA hardware. On AMD, llama.cpp's layer split incurs ~14GB of host RAM spillover for compute graph staging, even with 37GB free across GPUs. Split-mode graph eliminates this by distributing compute graph nodes across GPUs simultaneously.

## Related

- [ik_llama.cpp Discussion #562](https://github.com/ikawrakow/ik_llama.cpp/discussions/562) -- AMD GPU backend discussion
- [ik_llama.cpp Issue #1113](https://github.com/ikawrakow/ik_llama.cpp/issues/1113) -- RCCL feature request

## License

Same as ik_llama.cpp (MIT)
