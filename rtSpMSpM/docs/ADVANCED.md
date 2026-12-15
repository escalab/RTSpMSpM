# rtSpMSpM: advanced use

The [README](../README.md) covers normal use: the cuSPARSE-style SpGEMM calls with the release defaults. This page describes what those calls do, the original single-pass call, the tuning options and the tools used to choose the defaults. [revision.md](../revision.md) holds the measurements behind each choice.

## Geometry
* Each non-zero B(k, j) becomes a triangle in the plane y = j, about 0.4 × 0.4, flat in y. It sits on the grid cell of its row (or row chunk): (x, z) = (cell mod 65536, cell / 65536).
* Each non-zero A(i, k) launches a ray from just below its cell, travelling +y. The ray crosses exactly the triangles of B's row k.
* The any-hit program does the arithmetic for each hit and then calls `optixIgnoreIntersection`, so traversal continues to the next triangle.
* Triangles never overlap, and their bounding boxes have no thickness along the ray.
* Column indices must stay below 2^24, since y is a float.

## API details
All calls take cuSPARSE CSR descriptors with 32-bit zero-based indices and `CUDA_R_32F` values. Operations must be non-transposed. `beta` must be 0. Anything else returns `CUSPARSE_STATUS_NOT_SUPPORTED`.

### SpGEMM (cuSPARSE call sequence)
The full sequence is shown in the [README](../README.md). Here is what each call does:
* `rtSpMSpM_workEstimation` (non-NULL buffer) runs pass 1 and keeps C's exact row offsets in the SpGEMM descriptor.
* `rtSpMSpM_compute` runs pass 2 into arrays held by the descriptor. After it, `rtSpMSpMSpMatGetSize(matC, ...)` reports nnz(C).
* `rtSpMSpM_copy` copies the row offsets, columns and values into the arrays set on matC with `cusparseCsrSetPointers`.
* Calling either function with a NULL buffer is a size query. The reported size is small and the buffer is not used.

* **Pass 1 (symbolic).** Every hit records column j in a private set for row i and counts it the first time it appears. Dense rows use an N-bit bitmap (`atomicOr`); sparse rows use a small open-addressing set (`atomicCAS`). A prefix sum of the counts gives C's exact row offsets.
* **Between the passes.** Each row's set is compacted into C's column array, one warp per row. Bitmap rows come out sorted. Only hash-set rows are sorted, with CUB segmented sort.
* **Pass 2 (numeric).** It reuses pass 1's BVH and adds each product into its exact slot. The slot comes from an O(1) rank lookup in the pass-1 sets.

### Single pass into an output table
```c
rtSpMSpM(handle, opA, opB, &alpha, matA, matB, &beta, matC, CUDA_R_32F, algorithm, nullptr);
```
Here `matC` describes an output *table* of `nnz(matC)` slots, not a CSR matrix. Slot s holds C(rows[s], cols[s]) = vals[s]; empty slots have row -1.
* `algorithm = RTSPMSPM_ALG_DEFAULT` accumulates with atomics into one of two tables:
  * a **hash table**: open addressing, with a 64-bit CAS on (row, col);
  * a **direct table**, used when `nnz(matC)` equals rows × cols: slot = row × cols + col.
* Size the table with `rtSpMSpMHashTableSize(upperBoundOnNnzC, rows, cols)`. If the table is too small, the call returns `CUSPARSE_STATUS_INSUFFICIENT_RESOURCES`.
* `algorithm = RTSPMSPM_ALG_EXPAND` (expand-sort-reduce) works differently:
  * every product goes to its own slot, with no atomics;
  * a Thrust sort and reduce-by-key then combines the products and writes C, sorted, into the first nnz(C) slots;
  * it needs about 12 bytes per product.

### Handle and PTX
* `shaders.ptx` is found through `$RTSPMSPM_PTX`, then next to the executable, then in the working directory.
* With the default `RTSPMSPM_GAS=reuse`, the handle keeps B's BVH between calls. `rtSpMSpMReleaseGeometry` frees it.
* One handle must not be used from two host threads at once.

## Tuning options
Each option is an environment variable, read on every call. None of them is needed for normal use.

| Variable | Default | Effect |
|---|---|---|
| `RTSPMSPM_SPLIT=S` | 256 | Cut B rows longer than S entries into chunks, one cell and one ray each, so no ray walks a whole long row. `0` turns it off. |
| `RTSPMSPM_GROUP=g` | 16 | One triangle per g consecutive B entries of a chunk. The any-hit loops over them, so there are g× fewer hits and triangles. `1` restores one triangle per entry. |
| `RTSPMSPM_GAS=reuse\|refit\|rebuild` | reuse | `reuse` keeps B's BVH and reuses it when the next B has the same structure. `refit` also refits it in place when the new structure is a subset (dropped entries collapse); in tests this was slower than rebuilding. `rebuild` builds a new BVH every call. |
| `RTSPMSPM_REFIT_MIN=f` | 0.5 | With `refit`, rebuild instead once fewer than this fraction of the triangles would stay live. |
| `RTSPMSPM_FUSED=off\|auto\|on` | off | Pass 1 also accumulates the values, so pass 2 only gathers them and there is no second RT launch. It needs a float per bitmap bit, and it was slower in tests. |
| `RTSPMSPM_RAYSORT=on` | off | List rays chunk by chunk, so a warp traces the same triangles. |
| `RTSPMSPM_TMAX=on` | off | Clip each ray to its chunk's y range. |
| `RTSPMSPM_LOOKUP=bsearch` | rank | Pass 2 finds the slot by binary search in C's columns (Rev 6). |
| `RTSPMSPM_PROFILE=1` | off | Print a per-step time breakdown and a line on what was done with the BVH. |

How the defaults were chosen (hangGlider_3 / TSOPF_RS_b300_c2, one call, ms, from [revision.md](../revision.md)):
* **Group size.** 1 → 4 → 16 → 64 gave 14.3 → 11.5 → 10.6 → 10.6 on hangGlider_3, and 106 → 48 → 33 → 33 on TSOPF.
* **Ray sort and tmax.** Each was neutral on its own. Combined with group 16 they gave 9.9 on hangGlider_3 but 44 on TSOPF.
* **Refit.** After a 30% drop in B, refitting took 93 ms on TSOPF against 77 for a rebuild.
* **Fused.** 17.9 against 14.3 for not fused (hangGlider_3).

## Benchmark tool
`rtSpMSpM_modes` (source: `tools/rtSpMSpM_modes.cpp`) is the full benchmark driver. It covers every algorithm:
```bash
./rtSpMSpM_modes A.mtx B.mtx [twopass|twopass_fused|twopass_bsearch|auto|hash|direct|expand]
make bench_modes A=a.mtx B=b.mtx     # every mode, plus sweeps of the options above
```
Two variables exist only for this tool:
* `RTSPMSPM_BENCH_WARMUP=1` makes one untimed call first, so BVH reuse shows up.
* `RTSPMSPM_BENCH_DROP=p` makes the timed call, and cuSPARSE, use B with a fixed pseudo-random fraction p of its entries removed. Combined with a warm-up, this models an iteration in which C gets sparser.

## CPU-only checking (no GPU)
* `make check` runs the unit tests: loader, size bounds, float precision of the layout, the hash-insert race, row splitting, grouped triangles, the subset remap and ray lists.
* `make tests/cpu_emulate`, then `./tests/cpu_emulate A.mtx B.mtx [twopass|hash|direct|expand]`, replays one call on the CPU with the library's own layout code and the same per-hit logic as the shaders, then validates the result. It honours the options above. With `RTSPMSPM_GAS=refit` and `RTSPMSPM_BENCH_DROP=p` it replays a refit.
