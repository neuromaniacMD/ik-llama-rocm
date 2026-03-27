# ik_llama.cpp ROCm HIP Port

Patches to compile [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) with AMD ROCm HIP, targeting the split-mode graph feature for multi-GPU AMD setups.

## Status: 90% Compiled — MMA Kernels Blocking

All standard CUDA→HIP translation works. The final blocker is NVIDIA-specific MMA (Matrix Multiply Accumulate) template specializations in `mma_new.cuh` that use `ldmatrix` PTX instructions with no AMD fallback.

## What This Fixes

10 patches that address ROCm HIP compilation issues on ik_llama.cpp commit `93ae47e1`:

| Fix | File | Issue |
|-----|------|-------|
| 1 | `CMakeLists.txt` | Missing HIPBLAS compile definitions (FUSION, MIN_BATCH_OFFLOAD, PEER_MAX_BATCH_SIZE) |
| 2 | `vendors/hip.h` | `nv_bfloat16` → `__hip_bfloat16` typedef |
| 3 | `vendors/hip.h` | 64-bit warp sync mask overrides (ROCm 7.x `static_assert`) |
| 4 | `mmq_id_common.cuh` | `__reduce_add_sync` 64-bit mask cast |
| 5 | `reduce.cu` | `cudaStreamWaitEvent` 2-arg → 3-arg |
| 6 | `solve_tri.cu` | `cublas_v2.h` include guard |
| 7 | `vendors/hip.h` | cuBLAS TRSM/math mode API mappings |
| 8 | `vendors/hip.h` | Deprecated hipBLAS types (`hipblasComputeType_t`, `hipDataType`) |
| 9 | `solve_tri.cu` | `cudaFuncSetAttribute` `void*` cast |
| 10 | `mma_new.cuh` | Missing tile argument in `load_generic` fallback (latent bug) |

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

## What Still Needs Work

### MMA Template Specializations (`mma_new.cuh`)
The `load_generic` and `store_generic` functions have NVIDIA-only specializations using `ldmatrix` PTX for tile sizes 16x4, 16x8, 16x16. On AMD (no `INT8_MMA_AVAILABLE`), the generic fallback hits `static_assert("template specialization not implemented")`.

**Options:**
1. Implement AMD fallback using element-wise loads for each tile size
2. Implement using WMMA intrinsics (available on gfx1100 RDNA3)
3. Disable the MMA codepath for HIP and fall back to hipBLAS GEMM

### NCCL → RCCL for Split-Mode Graph
Not yet reached (compilation fails before linking). The `GGML_NCCL` section links NCCL libraries. For ROCm, this needs RCCL (API-compatible drop-in).

## Environment Tested

- Fedora 43, kernel 6.19.8
- ROCm 7.2.0 (rocm-core, rocBLAS 5.2.0, hipBLAS 3.2.0, rocWMMA 2.2.0)
- GPUs: W7900 (gfx1100), R9700 (gfx1201), RX 7900 XT (gfx1100)
- ik_llama.cpp commit: 93ae47e1

## Why This Matters

ik_llama.cpp's split-mode graph achieves 3-4x multi-GPU speedup over llama.cpp's layer split on NVIDIA hardware. On AMD, llama.cpp's layer split incurs ~14GB of host RAM spillover for compute graph staging, even with 37GB free across GPUs. Split-mode graph eliminates this by distributing compute graph nodes across GPUs simultaneously.

## Related

- [ik_llama.cpp Discussion #562](https://github.com/ikawrakow/ik_llama.cpp/discussions/562) — AMD GPU backend discussion
- [ik_llama.cpp Issue #1113](https://github.com/ikawrakow/ik_llama.cpp/issues/1113) — RCCL feature request

## License

Same as ik_llama.cpp (MIT)
