# rtSpMSpM: sparse matrix multiplication on NVIDIA RT cores

rtSpMSpM computes **C = A × B** for two sparse matrices (SpGEMM) on the ray-tracing (RT) cores of NVIDIA GPUs, through OptiX. Its interface is cuSPARSE's SpGEMM interface: the same call sequence, the same arguments, cuSPARSE matrix descriptors and status codes. Code that uses `cusparseSpGEMM_*` switches by renaming the calls:

| cuSPARSE | rtSpMSpM |
|---|---|
| `cusparseCreate(&handle)` | `rtSpMSpMCreate(&handle)` |
| `cusparseSpGEMM_createDescr(&desc)` | `rtSpMSpM_createDescr(&desc)` |
| `cusparseSpGEMM_workEstimation(...)` (twice) | `rtSpMSpM_workEstimation(...)` (same arguments) |
| `cusparseSpGEMM_compute(...)` (twice) | `rtSpMSpM_compute(...)` (same arguments) |
| `cusparseSpMatGetSize(matC, ...)` | `rtSpMSpMSpMatGetSize(matC, ...)` |
| `cusparseCsrSetPointers(matC, ...)` | unchanged |
| `cusparseSpGEMM_copy(...)` | `rtSpMSpM_copy(...)` (same arguments) |
| `cusparseSpGEMM_destroyDescr(desc)` | `rtSpMSpM_destroyDescr(desc)` |
| `cusparseDestroy(handle)` | `rtSpMSpMDestroy(handle)` |

```c
rtSpMSpMSpGEMMDescr_t desc;  rtSpMSpM_createDescr(&desc);
rtSpMSpM_workEstimation(handle, opA, opB, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                        CUSPARSE_SPGEMM_DEFAULT, desc, &bufferSize1, NULL);        // size query
cudaMalloc(&dBuffer1, bufferSize1);
rtSpMSpM_workEstimation(..., desc, &bufferSize1, dBuffer1);                         // pass 1 on RT cores
rtSpMSpM_compute(..., desc, &bufferSize2, NULL);  cudaMalloc(&dBuffer2, bufferSize2);
rtSpMSpM_compute(..., desc, &bufferSize2, dBuffer2);                                // pass 2 on RT cores
rtSpMSpMSpMatGetSize(matC, &rows, &cols, &nnzC);
cudaMalloc(&dC_columns, nnzC * sizeof(int));  cudaMalloc(&dC_values, nnzC * sizeof(float));
cusparseCsrSetPointers(matC, dC_offsets, dC_columns, dC_values);
rtSpMSpM_copy(handle, opA, opB, &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, desc);
rtSpMSpM_destroyDescr(desc);
```

## How it works (in one paragraph)
B becomes a 3D scene. Each non-zero B(k, j) is a small triangle at height y = j above a grid cell that belongs to row k. Each non-zero A(i, k) becomes a ray shot upward from row k's cell, so the ray passes through exactly the triangles of B's row k. Every time it hits one, an any-hit program adds A(i, k) × B(k, j) into C(i, j). The RT cores do the "which B entries match this A entry" search in hardware.

The library runs this twice. The first pass only counts how many entries each row of C has, so C can be allocated at its exact size. The second pass writes every value straight into its final, sorted position. Long rows of B are cut into chunks so that no single ray does too much work, and each triangle stands for 16 B entries to cut the number of hits.

## Requirements
* An NVIDIA GPU with RT cores (RTX 20xx / Turing or newer)
* CUDA Toolkit 11.6 or newer (`nvcc`, cuSPARSE)
* NVIDIA OptiX SDK 8 (tested with 8.0.0); only its headers are needed
* GNU make 4.3 or newer, and a C++17 compiler

## Build and run
```bash
cd rtSpMSpM                       # this directory, inside the RTSpMSpM repository
make CUDA_PATH=/usr/local/cuda
./rtSpMSpM_bench A.mtx            # C = A * A
./rtSpMSpM_bench A.mtx B.mtx      # C = A * B
```
The build uses the OptiX 8.0.0 headers in `third_party/optix/include` by default; to use another OptiX SDK, add `OPTIX_PATH=/path/to/NVIDIA-OptiX-SDK-8.0.0-linux64-x86_64`. The build compiles the GPU kernels for the GPU in the build machine. To build for another GPU, add for example `GPU_ARCH=sm_86` (RTX 30xx) or `GPU_ARCH=sm_89` (RTX 40xx).

`rtSpMSpM_bench` (source: [main.cpp](main.cpp)) is a complete example. It loads the Matrix Market files and multiplies them twice: once with rtSpMSpM and once with cuSPARSE. The two functions that do this, `rtSpMSpMSpGEMM` and `cusparseSpGEMM`, are line-for-line the same apart from the names. The example then checks every entry and prints:
```
C = A * B: 10260 x 10260, nnz 83182632 (cuSPARSE 83182632)
Compared ... entries: 0 mismatched, 0 missing, 0 extra; max relative error 3e-06

SUCCESS: OptiX RT Cores matched cuSPARSE SpGEMM!
rtSpMSpM time, cuSPARSE time, speedup
<seconds>, <seconds>, <ratio>
```
Both times cover work estimation plus compute, buffer allocations included; the final copy is not timed.
Matrix files can be `real`, `integer` or `pattern`, and `general`, `symmetric` or `skew-symmetric` (for example any matrix from the [SuiteSparse collection](https://sparse.tamu.edu)). The program exits with status 0 when the check passes.

`make test_small` runs the example on each small SuiteSparse matrix in [data/](data/). `make test_tiny`, `test_medium` and `test_large` use full-size SuiteSparse matrices under `DATASET` (default `./dataset`); `tools/download_dataset.sh` downloads them there.

`make check` runs the CPU-only unit tests. They need no GPU.

## Using the library in your code
1. Link `rtSpMSpM/rtSpMSpM.a` and add `rtSpMSpM/` to your include path. Copy `shaders.ptx` next to your executable, or point the `RTSPMSPM_PTX` environment variable at it.
2. Put A and B on the GPU as cuSPARSE CSR descriptors (`cusparseCreateCsr`, 32-bit indices, zero-based, `CUDA_R_32F`).
3. Make the calls in the table at the top, as you would for cuSPARSE. C comes back as a CSR matrix with sorted columns.

Good to know:
* **Reuse the handle for repeated multiplications.** The handle keeps B's ray-tracing structure (its BVH). A later multiplication on the same handle whose B has the same sparsity pattern skips rebuilding it, even if B's values changed. `rtSpMSpMReleaseGeometry(handle)` frees it early; `rtSpMSpMDestroy` always does.
* Supported: C = A × B with `CUSPARSE_OPERATION_NON_TRANSPOSE`, `CUDA_R_32F`, 32-bit indices, `alg = CUSPARSE_SPGEMM_DEFAULT`, `beta = 0`. Anything else returns `CUSPARSE_STATUS_NOT_SUPPORTED`, as cuSPARSE does.
* rtSpMSpM manages its own working memory. It reports small external buffer sizes so that the cuSPARSE protocol still works (a NULL buffer means a size query), but it does not use the buffers.
* `rtSpMSpMSpMatGetSize` stands in for `cusparseSpMatGetSize` on matC, because cuSPARSE has no public call that would let another library set matC's nnz. For any other descriptor it just calls `cusparseSpMatGetSize`.
* Destroy SpGEMM descriptors before the handle, and use one handle per host thread.

## Performance
These figures come from the author's GPU with the release settings (Rev 10 runs; the time is one call, against cuSPARSE work estimation plus compute):

| Matrix (C = A × A) | nnz(A) | nnz(C) | rtSpMSpM | cuSPARSE | speedup |
|---|---|---|---|---|---|
| hangGlider_3 | 92,703 | 83.2 M | 10.6 ms | 29.2 ms | 2.75x |
| TSOPF_RS_b300_c2 | 2.94 M | 13.3 M | 33.1 ms | 18.0 ms | 0.54x |

rtSpMSpM does best when C is much denser than A and B, so each A entry meets many B entries (hangGlider_3). When A and B are large but each row has only a few matches (TSOPF), building the ray-tracing structure for 2.9 M B entries dominates, and cuSPARSE is faster on a single call. Reusing the structure across calls narrows that gap.

## Repository layout
| Path | What it is |
|---|---|
| `main.cpp` | The example program (`rtSpMSpM_bench`) |
| `hostUtils.h` | Example helpers: Matrix Market loader, result check |
| `rtSpMSpM/` | The library: API (`rtSpMSpM.h`), OptiX shaders (`shaders.cu`), the two-pass algorithm, BVH building |
| `tools/rtSpMSpM_modes.cpp` | Benchmark tool (`rtSpMSpM_modes`) for every algorithm and tuning option |
| `tests/` | CPU-only unit tests and a CPU replay of the algorithm (no GPU needed) |
| `docs/ADVANCED.md` | Lower-level API, other algorithms, tuning options, profiling |
| `revision.md` | Revision history and the measurements behind each design choice |

## License
This project is open-source and available under the MIT License.
