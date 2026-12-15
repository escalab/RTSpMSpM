# RTSpMSpM revision history

The snapshot this file was written from had no version-control history. Revisions 0 to 2 are reconstructed from code that had been commented out or disabled and from "FIX" comments left in the source, so their order and boundaries are approximate. Revision 3 is the change set described in detail below.

## Rev 0: custom primitives (inferred)
* B's non-zeros were AABB custom primitives with an intersection program (`__intersection__spmspm`, still referenced in a commented-out hit-group line). The comment "Instead of AABBs" in `buildSpM.cpp` marks the switch away from this.
* The ray started at (col_A, 0, 0) with direction (0, B_cols, 0) and used `OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT`.

## Rev 1: triangles and first hash table (inferred)
* B's non-zeros became one triangle each in the plane y = col, centered at x = row, built with `REQUIRE_SINGLE_ANYHIT_CALL`.
* Ray origin moved to (col_A + 0.01, -1, 0.01) with a unit +y direction and tmax = B_cols + 2 ("FIX 1 & 2": avoid BVH culling at the zero planes and t = 0 for column 0).
* Any-hit inserted into a hash table starting at bucket `row * max_A_rows` (`max_A_rows = C_nnz / A_rows`), with volatile pointers and linear probing.
* Pipeline stack size set explicitly to 2 KB ("NEW FIX").

## Rev 2: the snapshot received on 2026-12-14
* Any-hit uses an XOR spatial hash of (row, col) with a non-atomic fast path for matching slots.
* The library moved into `rtSpMSpM/` as a static library with a cuSPARSE-style API (`rtSpMSpMCreate`, `rtSpMSpM`, `rtSpMSpMDestroy`).
* The driver sizes the table as max(longest A row, sqrt(nnz A)) x B_cols, validates against cuSPARSE SpGEMM and prints timings. Optional `PROFILING` phase timers.

## Rev 3: correctness and robustness fixes (2026-12-14)
Status: everything compiles and links with nvcc 12.6 and the OptiX 8.0.0 headers (no warnings in the project's own files with `-Wall -Wextra`). It has **not been run on a GPU**. The CPU-only tests in `tests/host_tests.cpp` pass (`make host_tests`).

| # | Problem in Rev 2 | Fix | How it was checked |
|---|---|---|---|
| 1 | **Race between the two CASes.** A thread could see a slot's row claimed while its column was still -1, probe past it, and insert the same (row, col) in a second slot. Validation hid it because it summed duplicates. | The (row, col) pair is packed into one 64-bit key and claimed with a single `atomicCAS` on a new key array (`C_hash_table_keys`, kept in the handle). Only the winner writes the row and column output arrays. Matching is done on the key alone. The hash is now MurmurHash3 fmix64 on the key with unsigned arithmetic (the old signed multiply could overflow, which is undefined behavior). The driver now fails if any (row, col) appears in two slots. | A CPU model of both schemes with 8 threads: the old scheme produced 78 to 104 duplicate slots over 5 runs, the new one produced 0, with exact sums. The CPU test adds a yield to widen the race window. PTX contains `atom.global.cas.b64`. |
| 2 | **Partial initialization.** `cudaMemset(dC_rows, -1, C_nnz)` set only C_nnz bytes, and values were never zeroed. It only worked because `main.cpp` cleared everything first. | `rtSpMSpM` now clears keys, rows, cols (0xFF bytes) and values (0) over the full byte size. The driver no longer initializes the table. | Code review. |
| 3 | **Full table silently dropped products.** The size estimate was also an `int` product that could overflow. | Any-hit counts dropped products in a device counter. `rtSpMSpM` prints a warning and returns `CUSPARSE_STATUS_INSUFFICIENT_RESOURCES`. The driver sizes the table from an upper bound on nnz(C): the sum over rows of min(products in the row, B_cols). It then adds 50% headroom (`rtSpMSpMHashTableSize`), using 64-bit math and refusing sizes over 2^32-1. | CPU test: the bound is at least the exact nnz(C) and at most M x N on 50 random matrices. |
| 4 | **Float coordinates.** Rows were stored as x = row. Above about 2^22 rows the ±0.2 triangle extent rounds away, so rays miss or hit the wrong row. | Row k is now placed on a 2-D grid cell, (x, z) = (k mod 65536, k / 65536), shared by `buildSpM.cpp` and the ray generator through `rtSpMSpM_struct.h`. Matrices with at most 65,536 rows get exactly the old layout. tmax is now 1e16, so large column counts can't round past it. | CPU float model of the triangle test: the old layout fails from row 4,194,305 (2^22 + 1). The new layout hits its own row and misses its neighbors for all probes up to 2^31 - 2. |
| 5 | **Ignored arguments.** `opA`/`opB`, `alpha`/`beta`, the compute type, index types and the index base were ignored. | `alpha` is now applied in any-hit. Transposes, beta ≠ 0, non-fp32 types, non-32-bit indices, one-based indexing and dimension mismatches now return `NOT_SUPPORTED` or `INVALID_VALUE` with a message. | Code review. |
| 6 | **Leaks and error handling.** The module and program groups were never stored or destroyed. A failed create leaked the handle. Most OptiX and CUDA calls were unchecked. | The module and program groups are stored in the context and destroyed in `rtSpMSpMDestroy`. A failed create cleans up and returns a null handle. OptiX and CUDA calls are checked with messages. The GAS builder returns an `OptixResult`, syncs before freeing its inputs, and frees everything on error. Empty A or B returns an empty C. | Compile and code review. |
| 7 | **`shaders.ptx` was only read from the working directory.** | Lookup order: `$RTSPMSPM_PTX`, then next to the executable, then the working directory. The error message lists every path tried. | Compile and code review. |
| 8 | **`.mtx` loader.** It ignored the header, so symmetric files lost half their entries and pattern files were misparsed. It didn't sort columns, and the longest-row computation skipped the last row. | The loader moved to `hostUtils.h`. It handles real, integer and pattern fields and general, symmetric, skew-symmetric and hermitian (treated as symmetric) symmetry. It rejects array and complex formats, bounds-checks entries, sorts columns within rows, sums duplicates, and computes the longest row after the CSR is built. Files without a banner are read as before. | CPU tests on symmetric, skew-symmetric, pattern, duplicate and unsorted inputs, and a file with no banner. |
| 9 | **README out of date.** It said OptiX 7 and claimed CSR sorting that the code didn't do. | The README now covers OptiX 8, the real build and test commands, the API contract, the geometry layout, and the PTX lookup. | Code review. |
| 10 | **Timing.** `clock()` measures CPU time, there was no sync after the cuSPARSE compute, and `PROFILING` used `clock()` too. | Both measurements use `std::chrono::steady_clock` wall time with `cudaDeviceSynchronize()` before and after. `PROFILING` phases sync and use wall time. The output now labels what each number includes. The RT side still includes table init, COO expansion and the GAS build; that scope is a choice and is stated in the output. | Compile. |
| 11 | **Makefiles.** The top level rebuilt the library only when `main.cpp` changed. The library Makefile passed `-c rtSpMSpM.a` to nvcc. `ADD_OPTS` was unquoted. | The library compiles each `.cpp` to a `.o` (depending on the headers) and archives them. The PTX depends on `shaders.cu` and the struct header. The top level rebuilds through one grouped sub-make when any library file changes, passes `OPTIX_PATH`/`CUDA_PATH`/`ADD_OPTS` through quoted, and adds `make host_tests`. | Built from clean, and `touch shaders.cu` triggers only the PTX rebuild. |

Other changes found along the way:
* `main.cpp` called `cudaFree` on three uninitialized pointers (`dC_row_offsets`, `dC_col_indices`, `dC_values`) and never freed the hash table arrays. It now frees the right buffers.
* The usage message printed the `argv` pointer instead of `argv[0]`.
* `main.cpp` checks that A's column count matches B's row count, checks the return codes of `rtSpMSpMCreate` and `rtSpMSpM`, and exits with a non-zero status on validation failure.
* The disabled older shader variants (the `#if 0` any-hit and the commented-out ray generator) were removed from `shaders.cu`. They are described above under Rev 0 and Rev 1.

Still open after Rev 3:
* The CSR-to-COO row expansion still runs on the host, and the GAS is rebuilt on every call.
* The hit-group SBT record is patched on every call, so a handle must not be shared across host threads.
* Validation used an absolute tolerance of 1e-3, which can be too strict for large values (fixed in Rev 4).

## Rev 4: hangGlider_3 failure (2026-12-14)
Status: compiles and links with nvcc 12.6 and the OptiX 8.0.0 headers. Not run on a GPU. Checked on hangGlider_3 x hangGlider_3 with the new CPU emulator and with `make host_tests`.

**What failed.** On the first GPU run, `hangGlider_3.mtx` x itself stopped with `cusparseCreateCsr(): dimension mismatch, nnz (125733644) > matrix size (105267600)`. Rev 3 sized the table at 1.5 x the nnz(C) bound (83,822,429). The output is 79% dense, so 1.5 x the bound exceeded rows x cols, and `cusparseCreateCsr` refuses an nnz larger than the matrix. The driver then kept going with an invalid descriptor.

Why it showed up now: the file is `real symmetric` with 49,201 stored entries. The Rev 2 loader read only the stored triangle, so the product was much sparser. Rev 3 mirrors the entries (92,703 non-zeros), which gives the true A x A with about 83 million non-zeros.

| # | Fix | How it was checked |
|---|---|---|
| 1 | **Table size never exceeds rows x cols.** New `rtSpMSpM_common.h` (no CUDA dependency, shared by the library, shader and tests) holds the sizing. `rtSpMSpMHashTableSize(maxNnzC, rows, cols)` returns a hash table at load factor 2/3, or exactly rows x cols when that needs no more memory: 12 bytes per slot without a key versus 20 bytes per hash slot. | `host_tests`: 10,000 random cases never exceed rows x cols; hangGlider_3 gets 105,267,600 slots instead of 125,733,644. |
| 2 | **Direct-indexed mode.** When nnz(matC) = rows x cols, the library sets `direct_cols` and any-hit writes slot row x cols + col directly, with no key array, CAS or probing. The library skips allocating the 64-bit key array in this mode, which saves 840 MB on hangGlider_3. | CPU emulation on hangGlider_3: 83,899,119 products, 83,182,632 structural non-zeros, 0 missing, extra or duplicate. Forcing hash mode also gives correct values (average probe 0.98, max 138), but that size fails the `cusparseCreateCsr` check, which confirms the cause. |
| 3 | **Driver stops if a descriptor can't be created**, instead of passing an invalid `matC` to `rtSpMSpM` and later destroying it. | Compile and code review. |
| 4 | **Validation tolerance and speed.** The absolute 1e-3 check was too strict for this matrix (entries are large). In the emulation, 139 entries differed from a correctly rounded reference by more than 1e-3, with a maximum relative error of only 2.5e-6. Validation now uses 1e-4 x max(1, \|expected\|). It also replaces a `std::map` of all entries (about 83 million nodes here) with a sort-and-merge against cuSPARSE's CSR in `hostUtils.h` (`validateCooAgainstCsr`), and prints counts of mismatched, missing, extra and duplicate entries. | `host_tests` covers each outcome. On hangGlider_3 it compares 83,086,844 entries, the same non-zero count cuSPARSE reported in the failing GPU run, in 4.2 s on the CPU and passes. |
| 5 | **New `tests/cpu_emulate`** (`make tests/cpu_emulate`): loads two .mtx files and runs the same sizing and any-hit insertion logic as the library on the CPU, then validates. | Run on hangGlider_3 as above. |

GPU memory for hangGlider_3 x hangGlider_3 in Rev 4: about 1.26 GB for the output table, plus cuSPARSE's own output and buffers for validation.

## Rev 5: race-free expand-sort-reduce mode (2026-12-14)
Status: compiles and links with nvcc 12.6, Thrust/CUB 12.6 and the OptiX 8.0.0 headers. Not run on a GPU; the Thrust sort/reduce stage in particular has not run anywhere. The slot assignment and the CPU model of the whole mode are tested.

**Question asked:** would an RCU-style update on an array beat the hash table?

**Assessment.**
* Literal RCU does not fit. RCU makes reads cheap: writers copy, modify, and publish with an atomic pointer swap. This kernel has no reads until the end, and every hit is a write. Writers to one region would still serialize on the publish, and a copy costs far more than one float `atomicAdd`, which the GPU executes as a single fire-and-forget reduction at L2.
* The hard race was in claiming a hash slot. Rev 4's direct mode is already an array with no claiming. On hangGlider_3, 83.9M products land on 83.2M outputs (1.01 writes per address), so its atomics are nearly uncontended.
* The array scheme that really removes synchronization is expand-sort-reduce (ESC). It costs memory proportional to the number of products, plus a sort. Published GPU SpGEMM studies generally find ESC competitive only at low compression ratios (products / nnz(C)) and slower than hashing otherwise. So it is added as a selectable mode for benchmarking, not as a replacement.

| # | Change | How it was checked |
|---|---|---|
| 1 | **`RTSPMSPM_ALG_EXPAND`** through `rtSpMSpM`'s `algorithm` argument, which was previously unused. A(i,k), the e-th non-zero of A, owns slots [start_e, start_e + nnz(B row k)), where start_e is a prefix sum computed on the host (`rtSpMSpMExpandBases`). The GAS keeps B's triangles in CSR order, so the hit triangle's primitive index q gives slot = base_e + q. Ray generation passes base_e in two new payload registers (4 payload values in total). Any-hit stores the (row, col) key and the product with plain stores: no atomics, CAS or probing. | `host_tests`: on 30 random structures, every (e, q) maps to a distinct slot in [0, total). CPU emulation on hangGlider_3: 0 collisions and 0 unwritten slots across 83,899,119 products. |
| 2 | **`expandReduce.cu`**: Thrust `stable_sort_by_key` on the 64-bit keys, a distinct-key count with capacity check, `reduce_by_key` into matC's values, and a small kernel that unpacks keys into rows and cols. Output is compacted and sorted by (row, col). Too few matC slots returns `INSUFFICIENT_RESOURCES`. Thrust allocation and system errors are mapped to cuSPARSE statuses. | Compiles and is archived into `rtSpMSpM.a`. The CPU emulator replays the same sort and reduce. On hangGlider_3 it passes validation: 83,086,844 entries compared, 0 mismatched, missing, extra or duplicate. |
| 3 | **Driver modes**: `./rtSpMSpM_bench A B [auto|hash|direct|expand]`, `make test_* MODE=...` and `make bench_modes A=... B=...`. Forced hash mode uses min(1.5 x bound + 1, rows x cols - 1) slots. Expand mode sizes matC to the bound only. | Run without a GPU up to `rtSpMSpMCreate`: hangGlider_3 gets direct (105,267,600), hash (105,267,599, load 0.80) and expand (83,822,429). An unknown mode is rejected. CPU emulation passes in all three modes. Hash at load 0.80 averages 1.9 probes, with a maximum of 472. |
| 4 | **Faster validation sort**: coordinates are packed into 64-bit keys before sorting. On hangGlider_3 in hash mode (random output order), host-side validation went from 35.7 s to 11.9 s. | `host_tests` validation cases. |

Expected trade-off on hangGlider_3 (not measured): expand mode needs about 1 GB for keys and values plus sort scratch, and it sorts 84M keys. Direct mode does 84M nearly uncontended atomic adds. I expect direct mode to win on this matrix. Expand mode is more likely to help on sparse outputs with a low compression ratio, where hash mode would otherwise probe. `make bench_modes` gives the real numbers.

## Rev 6: two-pass RT work estimation (2026-12-14)
Status: compiles and links with nvcc 12.6, CUB/Thrust 12.6 and the OptiX 8.0.0 headers. Not run on a GPU. The new GPU kernels (warp compaction, CUB segmented sort) have only been checked through a line-by-line CPU model. The rest of the mode is checked by a CPU replay on hangGlider_3 and on two synthetic matrices.

**Request:** instead of sizing C from an upper bound, add a cuSPARSE-style work estimation: count the result elements with the RT cores first, then compute and put each result in its exact location.

**Design.**
* **Pass 1, symbolic (`rtSpMSpM_workEstimation`).** Same rays and GAS as the other modes. Any-hit skips the multiply and records column j in a private column set for row i, counting it only on first insertion. Columns are deduplicated per row with a different structure depending on density:
  * Dense rows use a bitmap of ceil(N/32) words. A plain read skips the atomic when the bit is already set; otherwise `atomicOr`, and the returned old word says whether this hit was the first.
  * Sparse rows use an open-addressing set of bound + bound/2 + 1 words holding col + 1, where 0 means empty, inserted with `atomicCAS`.
  * Each row takes whichever is smaller (`rtSpMSpMSymbolicPlan`), so the bound is per row, not global, and threads only share memory when they work on the same row. A host prefix sum of the per-row counts gives C's exact row offsets and nnz(C).
* **Between the passes.** The caller allocates exactly nnz(C) columns and values, the same flow as cuSPARSE. `rtSpMSpM_compute` turns the sets into C's column array: one warp per row, using a popcount prefix scan for bitmap rows (output already in order) and ballot compaction for hash rows. `cub::DeviceSegmentedSort` then sorts each row. The pass-1 sets are freed before pass 2.
* **Pass 2, numeric.** Reuses the GAS from pass 1. Each hit binary-searches its column within row i's sorted columns and does an `atomicAdd` into that exact slot. Contention matches direct mode: one address per output coordinate.
* **Output** is a regular CSR matrix with sorted columns that cuSPARSE accepts directly, not a hash or COO table.

| # | Change | How it was checked |
|---|---|---|
| 1 | New API `rtSpMSpM_workEstimation` / `rtSpMSpM_compute`, with plan state in the handle (`rtSpMSpMPlan`: GAS, A row indices, per-row sets). Compute rejects A, B or matC that don't match the estimation call. `rtSpMSpMDestroy` frees any pending plan. | Compiles with `-Wall -Wextra`, with and without `PROFILING`. |
| 2 | Any-hit gains `RTSPMSPM_PHASE_SYMBOLIC` and `RTSPMSPM_PHASE_NUMERIC` branches. The symbolic branch returns before loading B's value. `LaunchParams` gains the phase and the per-row set and CSR pointers. | PTX builds. The CPU replay uses the same helpers (`rtSpMSpMColSlot`, `rtSpMSpMFindCol`) from `rtSpMSpM_common.h`. |
| 3 | `twoPassKernels.cu`: `rtSpMSpMCompactRows` and `rtSpMSpMBuildColumns` (CUB segmented sort). | `host_tests`: a lane-by-lane model of the warp kernel matches the expected columns on 200 random bitmap and hash rows. Bitmap output is already sorted, and nothing is written outside the row. |
| 4 | `rtSpMSpM_internal.h`: error macros, profiling timer and CSR-to-COO helper moved out of `rtSpMSpM.cpp` so both host sources share them. | Compiles. |
| 5 | Driver mode `twopass`, also run by `make bench_modes`. It times each pass, checks nnz(C) against cuSPARSE's structural nnz and checks that every row's columns strictly increase. | Exercised up to `rtSpMSpMCreate` without a GPU. |
| 6 | `cpu_emulate ... twopass` replays both passes, the column build and the binary-search placement. | hangGlider_3: exact nnz(C) = 83,182,632 (equal to the structural reference), no lost columns, no pass-2 misses, validation passes. 9,119 of 10,260 rows use bitmaps, and the pass-1 sets take **11.9 MB**. C itself needs about 666 MB, compared with 1.26 GB for direct mode's table. Also passes on a 50k x 50k random matrix (all hash rows) and a 20k x 20k matrix with 40 dense rows (154 bitmap rows). |

Expected trade-offs (not measured): two-pass traces every ray twice, plus a segmented sort and a binary search per product. In exchange it allocates C exactly, produces sorted CSR, and keeps pass-1 memory small: N bits per dense row, about 6 bytes per possible output in sparse rows. It should help most where the bound-based table is much larger than the real C, or when the next multiplication needs C as CSR. It also fits the iterative workload in the README: estimate once, then reuse the structure when only values change (not implemented yet).

## Rev 7: finding the two-pass compute bottleneck (2026-12-14)
Status: compiles and links with nvcc 12.6 (checked with `GPU_ARCH=sm_86`). Not run on a GPU. The rank lookup and its kernels are checked with the CPU replay and a lane-level model.

**Observation (Rev 6 on hangGlider_3):** correct result and exact nnz(C), but work estimation took 0.014 s and compute 0.657 s, against 0.020 s for cuSPARSE. Pass 1 traces the same rays over the same GAS as pass 2, so ray traversal can't explain a 47x difference between the passes. The cost is in what compute does differently.

**Hypotheses, most likely first:**
1. **JIT compilation of the CUB kernels.** The `.cu` files were built without `-arch`, which in CUDA 12.x means sm_52 SASS and compute_52 PTX only (confirmed with `nvcc --dryrun`). On an RT-core GPU (sm_75 or newer), the driver JIT-compiles each kernel from PTX on first use. `DeviceSegmentedSort` brings several large templated kernels. Pass 1 uses no CUB kernels, which fits it being fast. A rebuild with the right arch fixes this. Without rebuilding, running the same command twice is a quick test: the JIT cache in `~/.nv/ComputeCache` makes the second run much faster if this is the cause.
2. **Sorting all 83M columns** with `DeviceSegmentedSort`, even though 9,119 of 10,260 rows are bitmap rows and come out of compaction already sorted.
3. **Binary search in pass 2.** About 13 dependent loads per product into C's 333 MB column array, much larger than L2, for 83.9M products.
4. **Large allocations and frees inside compute:** a 333 MB scratch array, CUB temporary storage, and freeing the plan.

| # | Change | How it was checked |
|---|---|---|
| 1 | **`GPU_ARCH`** in both Makefiles (default `native`). It is passed as `-arch` to the `.cu` objects and the final link, so CUB/Thrust kernels are built as real SASS for the GPU. | `strings` on the object shows `.target sm_86` with `GPU_ARCH=sm_86`. |
| 2 | **Per-step profiling at run time.** `RTSPMSPM_PROFILE=1` makes `workEstimation` and `compute` print each step: plan, COO + GAS, symbolic launch and scan; then setup, compact, sort, place, zero, numeric launch and free. Each step syncs only when profiling is on. `-DPROFILING` still works too. | Compiles; output format is in `rtSpMSpM_internal.h` (`StepTimer`). |
| 3 | **Sort only hash rows.** The new `rtSpMSpMCompactRank` writes bitmap rows straight into C's columns, which are already in order. Hash rows go to a compact scratch array, the only thing sorted (`rtSpMSpMRankSortHashRows`), and `rtSpMSpMRankPlaceHashRows` copies them into C. Scratch is now hash-row columns only, not nnz(C). | CPU replay: 1,141 hash rows on hangGlider_3. A lane-level model of the warp kernel passes on 200 random rows. |
| 4 | **O(1) rank lookup in pass 2** (`RTSPMSPM_LOOKUP_RANK`, the default). Compaction records, for each bitmap word, the number of set bits before it in the row. Placement records each hash slot's position. Pass 2 then needs one word, one rank and a popcount for bitmap rows, or one hash probe for hash rows. It reads only the pass-1 sets and ranks (about 24 MB on hangGlider_3, which can mostly live in L2) instead of the 333 MB column array. `RTSPMSPM_LOOKUP=bsearch` or bench mode `twopass_bsearch` restores Rev 6's binary search for comparison. | The CPU replay computes both lookups for every one of the 83,899,119 products on hangGlider_3 and finds they agree everywhere. Validation passes in both modes, and the replay also passes on the sparse and mixed synthetic matrices. `host_tests` checks the per-word ranks against prefix popcounts. |

**What to run:**
```
make clean && make GPU_ARCH=<your sm, or native>
RTSPMSPM_PROFILE=1 ./rtSpMSpM_bench hangGlider_3.mtx hangGlider_3.mtx twopass
RTSPMSPM_PROFILE=1 ./rtSpMSpM_bench hangGlider_3.mtx hangGlider_3.mtx twopass_bsearch
```
If compute still dominates after the rebuild, the profile lines show which step it is. The next suspect is load imbalance in both RT launches: on hangGlider_3, about 9,119 rays (those reaching B's dense row) each make about 9,119 any-hit calls in sequence. Splitting those rays into chunks of the B row would fix that.

## Rev 8: cutting the RT launch cost (2026-12-14)
Status: compiles and links with nvcc 12.6 (`GPU_ARCH=sm_86`) and the OptiX 8.0.0 headers. Not run on a GPU. The ray layout and fused values are checked with the CPU replay and unit tests.

**Starting point (Rev 7 on the GPU, hangGlider_3):** two-pass total 26.7 ms against 28.2 ms for cuSPARSE. The symbolic launch took 11.8 ms and the numeric launch 11.5 ms, about 88% of the total; everything else was under 3 ms.

**Diagnosis.** On hangGlider_3, B's longest row has 9,119 non-zeros. The roughly 9,119 rays that reach it each make 9,119 any-hit calls in sequence, which is 99% of the 83.9M hits, spread over only about 285 warps. The GPU is underused and the launch takes as long as its longest rays.

| # | Change | How it was checked |
|---|---|---|
| 1 | **Row splitting** (`RTSPMSPM_SPLIT=S`, default 256, 0 = off, used by every mode). Each B row is cut into chunks of at most S non-zeros (`rtSpMSpMSplitRows`). Each chunk is a virtual row with its own grid cell in the GAS (the builder places triangles by virtual row, `rtSpMSpMVirtualRowOfNnz`). The host lists one ray per (A non-zero, chunk) (`rtSpMSpMSplitRays`), and the ray generator reads that ray's element and cell from `ray_elem` / `ray_vrow`. Primitive indices don't change, so expand mode's slot arithmetic still holds. Splitting is skipped when no row is longer than S, or when it would exceed 2^30 rays. | CPU replay on hangGlider_3: 92,703 rays become 411,868, and the longest ray drops from 9,119 to 256 hits. Every one of the 83,899,119 products is covered exactly once, each ray's triangles share its virtual row, and validation passes. `host_tests` checks the same properties on 50 random structures. |
| 2 | **Fused two-pass** (`RTSPMSPM_FUSED=auto|on|off`). The symbolic launch also adds A(i,k)·B(k,j) into value arrays laid out beside the column sets (`rtSpMSpMFusedValueLayout`). `rtSpMSpM_compute` then compacts the columns as before and runs `rtSpMSpMFusedGather` (one warp per row, scaled by alpha) instead of a second RT launch. `auto` uses it when the value storage is at most twice the nnz(C) bound. | hangGlider_3: 93.6M floats (374 MB) against a bound of 83.8M, so it is on. In the CPU replay the gathered values equal the numeric pass bit for bit, since the summation order is the same, and validation passes. Also checked on the sparse and mixed synthetic matrices, with splitting at S = 8 and S = 256. |
| 3 | **Profiler lines** now also report the split (rays with and without it, virtual rows) and whether fusing is on. The launch step is labelled `symbolic+values RT launch` when fused, and compute has a `gather fused values` step. | Compiles. |
| 4 | `make bench_modes` also runs twopass with no split, not fused, and neither, so each change can be measured on its own. | — |

Expected effect (not measured): fusing removes one of the two launches, about 11.5 ms on hangGlider_3, though its own launch is slightly heavier because of the extra `atomicAdd`. Splitting should shorten the remaining launch by spreading the long rays across many more warps. A good chunk size depends on the GPU; trying `RTSPMSPM_SPLIT=64`, `128`, `256`, `512` and `1024` is worthwhile. Caveat: fused values are computed in `rtSpMSpM_workEstimation`. If A or B values change before `rtSpMSpM_compute` (for example, reusing the structure across iterations), use `RTSPMSPM_FUSED=off`.


## Rev 9: two-pass, not fused, as the default (2026-12-15)
Status: compiles and links with nvcc 12.6 (`GPU_ARCH=sm_86`) and the OptiX 8.0.0 headers. Not run on a GPU. Only defaults and mode names changed; no kernel changed.

**Why.** Rev 8 `make bench_modes` on the GPU (user's run, hangGlider_3 x hangGlider_3):

| Variant | rtSpMSpM time (s) |
|---|---|
| hash | 0.0790 |
| direct | 0.0104 |
| expand | 0.0285 |
| twopass (split 256, fused auto, which was on) | 0.0165 |
| twopass_bsearch | 0.0164 |
| twopass, no row split | 0.0220 |
| **twopass, split 256, not fused** | **0.0138 (2.14x vs cuSPARSE)** |
| twopass, neither (Rev 7) | 0.0276 |

Not fused was faster than fused and avoids fused mode's extra value storage (374 MB on hangGlider_3). Direct was slightly faster but needs rows x cols slots, so it does not scale to sparse outputs.

| # | Change |
|---|---|
| 1 | `RTSPMSPM_FUSED` now defaults to `off` in the library (`rtSpMSpM_workEstimation`) and in `tests/cpu_emulate`. `auto` and `on` still work. |
| 2 | The bench's default mode is now `twopass` (exact CSR, split 256, not fused, O(1) rank lookup). The Makefile's `MODE` defaults to `twopass` too. |
| 3 | New bench mode `twopass_fused` (sets `RTSPMSPM_FUSED=on`). `auto` (single-pass hash/direct), `hash`, `direct`, `expand` and `twopass_bsearch` are unchanged and still selectable. |
| 4 | `make bench_modes` runs twopass first, then hash, direct, expand, twopass_bsearch, twopass with no split, twopass_fused, and twopass with `RTSPMSPM_FUSED=auto` (Rev 8's default). |
| 5 | README and usage text updated for the new defaults. |

Note: on TSOPF_RS_b300_c2, every mode was around 0.075 to 0.08 s against 0.0176 s for cuSPARSE, and work estimation alone took 0.071 s. The new default does not change that; it needs its own look.

## Rev 10: options from the RT core benchmarking report (2026-12-15)
Status: compiles and links with nvcc 12.6 (`GPU_ARCH=sm_86`) and the OptiX 8.0.0 headers. Not run on a GPU. Every option is off by default, so the default run is the same as Rev 9: twopass, split 256, not fused. Each option was checked with the CPU replay on hangGlider_3 and two synthetic matrices, and with new unit tests.

**Background.** The user's RT core benchmark report (RTX 3090/4090/5090) shows four relevant results:
- Ray coherence: rays ordered by scanline stay fast up to 2M triangles, but scattered rays slow down past about 10k triangles (Section 2).
- Pass-through cost: every pass through a transparent any-hit layer costs a lot (Section 7). Our rays make one such pass per product.
- Ray interval: a short tmax speeds up traversal (Section 8).
- Refit: refitting a GAS costs 2 to 4x less than rebuilding it (Section 11).

The report does not compare equilateral triangles with other shapes. Its needle test (Section 4) points to bounding-box size and overlap as what matters. Our triangles are already flat in y, about 0.4 x 0.4, and never overlap, so their shape is unchanged in this revision.

| # | Change | How it was checked |
|---|---|---|
| 1 | **Ray sort** (`RTSPMSPM_RAYSORT=on`). Rays are listed cell by cell (a stable counting sort; a cell is one B row chunk) instead of by A non-zero. The lanes of a warp then trace the same triangles and make the same number of hits. | hangGlider_3 replay: distinct cells per 32 consecutive rays drop from 31.8 to 1.8. Validation passes. Unit test: sorted and unsorted lists cover each (A non-zero, B entry) pair exactly once. |
| 2 | **Ray interval** (`RTSPMSPM_TMAX=on`). Each cell's y range of live triangles is uploaded. The ray generator starts at ylo - 0.5 with tmax = yhi - ylo + 1, instead of running from y = -1 to 1e16. | The replay checks that every triangle's t lies strictly inside the ray's interval: 0 errors, and validation passes. |
| 3 | **Grouped triangles** (`RTSPMSPM_GROUP=g`). One triangle covers up to g consecutive B entries of one cell, placed at the column of its first entry. The any-hit program loops over `prim_start[p] .. prim_start[p+1]`, running the old per-entry code (moved into `processEntry`) for each entry. Expand mode still works because its slot uses the B entry index. | hangGlider_3: g = 8 gives 10.5M any-hit calls instead of 83.9M (14,898 triangles). g = 32 with sort and tmax gives 2.7M calls and a longest ray of 8. Validation passes. The unit test checks that triangles partition B in order, stay within one chunk and hold at most g entries. |
| 4 | **GAS reuse/refit** (`RTSPMSPM_GAS=reuse`, `RTSPMSPM_REFIT_MIN`, `rtSpMSpMReleaseGeometry`). The GAS, its vertex buffer and the update scratch stay in the handle (built with `ALLOW_UPDATE`). On the next call, a B with the same structure reuses the GAS. A subset structure maps each kept entry to its old triangle (`rtSpMSpMSubsetPrefix`/`RemapPrims`), collapses triangles that lost all their entries to a point, and refits in place. Cells with no live triangle get no rays. Anything else rebuilds. `rtSpMSpM_compute` checks that the geometry has not changed since `workEstimation`. | Replay of refits after dropping 30%, 50%, 90% and 95% of B's entries (with and without split, grouping and tmax): 0 geometry errors, and validation passes against a reference built from the reduced B. The unit test checks the remap, and that a structure with an extra entry is rejected. |
| 5 | **Shared geometry module.** `rtSpMSpM_geometry.cpp` builds the cells, triangles, GAS and ray list for both the single-pass and two-pass paths. It replaces `prepareRaySplit` and the per-call GAS build. The pure layout logic is in `rtSpMSpM_layout.h`, which `cpu_emulate` and `host_tests` use as well. The profiler prints one geometry line per call. | Default replay is unchanged from Rev 9: 411,868 rays, 83.9M hits, validation passes. |
| 6 | **Bench.** `RTSPMSPM_BENCH_WARMUP=1` makes an untimed call with the full B first. `RTSPMSPM_BENCH_DROP=p` makes the timed call and cuSPARSE use B minus a fixed pseudo-random fraction p of its entries. `make bench_modes` adds: split sizes 32 to 1024 (hangGlider_3 has only 411,868 rays at S = 256, below the roughly 500k-ray launch floor in Fig. 6A), ray sort, tmax, groups of 4, 16 and 64, all three together, GAS reuse, and rebuild vs refit after a 30% drop. | Makefile dry run. |

**What to run:** `make clean && make GPU_ARCH=<sm>` then `make bench_modes A=hangGlider_3.mtx B=hangGlider_3.mtx`. Adding `RTSPMSPM_PROFILE=1` to a single run shows the per-step split. The winners can become the defaults in Rev 11, as was done for Rev 9.

## Rev 11: release version (2026-12-15)
Status: compiles and links with nvcc 12.6 (`GPU_ARCH=sm_86`) and the OptiX 8.0.0 headers. Not run on a GPU. Unit tests pass. The CPU replay validates the new defaults on hangGlider_3 and two synthetic matrices.

**Rev 10 GPU results (user's run, one call, ms, rtSpMSpM vs cuSPARSE):**

| Variant | hangGlider_3 | TSOPF_RS_b300_c2 |
|---|---|---|
| twopass (Rev 9/10 default) | 14.3 vs 27.7 | 106.1 vs 26.3 |
| direct / hash / expand | 12.5 / 79.5 / 29.3 | 93.3 / 95.0 / 105.3 |
| split 512 / 1024 | 13.6 / 13.5 | 106.2 / 106.7 |
| group 4 / 16 / 64 | 11.5 / **10.6** / 10.6 | 48.1 / **33.1** / 32.6 |
| ray sort, tmax (each alone) | 13.0, 14.2 | 107.5, 108.6 |
| sort + tmax + group 16 | 9.9 | 43.8 |
| second call, same B (GAS reused) | 11.5 | 37.4 |
| B drops 30%: rebuild / refit | 8.6 / 9.6 | 76.6 / 92.6 |

**Decisions (agreed with the user):**
- The default is two-pass, not fused, with split 256 and group 16.
- The GAS is reused automatically when B's structure is unchanged.
- Ray sort, tmax and refit stay optional: they did not help on TSOPF.
- Direct, hash, expand and fused stay opt-in.

| # | Change |
|---|---|
| 1 | **Defaults:** `RTSPMSPM_GROUP` defaults to 16. `RTSPMSPM_GAS` defaults to `reuse`: the GAS stays in the handle and is reused when the next B has the same structure. `refit` (subset refits, updatable GAS) and `rebuild` (Rev 10 behavior) are opt-in. A plain run needs no environment variables. |
| 2 | **One-call API:** `rtSpMSpMMultiply(handle, matA, matB, &C)` runs work estimation, allocates C, and computes it as a sorted CSR (`rtSpMSpMCsr`). `rtSpMSpMFreeCsr` frees it. The two-pass and single-pass calls are unchanged. |
| 3 | **Simple example:** `main.cpp` (about 130 lines) loads A (and optionally B), calls `rtSpMSpMMultiply` twice (first call, then a repeat that reuses B's GAS), runs cuSPARSE twice, checks every entry, and prints a short table. Usage: `./rtSpMSpM_bench A.mtx [B.mtx]`. The helpers live in `hostUtils.h` (`HostCsr`, `loadMatrix`, `validateCsrAgainstCsr`) and `cusparseReference.h`. |
| 4 | **Benchmark tool:** the full Rev 3–10 driver moved to `tools/rtSpMSpM_modes.cpp` (binary `rtSpMSpM_modes`), unchanged apart from its usage text. `make bench_modes` uses it and sweeps split, group, ray sort, tmax, and reuse/rebuild/refit. |
| 5 | **Makefile:** rewritten with comments. It builds the library, both programs and `shaders.ptx`, and adds `make check` (unit tests). The `test_*` targets run the example on `$(DATASET)` matrices (default `~/ESCAL/AMX/dataset`); `MODE` is gone. |
| 6 | **Docs:** `README.md` is rewritten for newcomers: what it is, how it works in one paragraph, build and run, library use, performance and when it helps, and repository layout. `docs/ADVANCED.md` holds the lower-level API, algorithms, every tuning option (with the measurements behind each default), the benchmark tool and CPU-only checking. |
| 7 | **Tests:** `cpu_emulate` defaults to twopass with group 16. `RTSPMSPM_GAS=refit` replays a refit. |

## Rev 12: cuSPARSE-identical SpGEMM interface (2026-12-15)
Status: compiles and links with nvcc 12.6 (`GPU_ARCH=sm_86`) and the OptiX 8.0.0 headers, with no warnings in project files under `-Wall -Wextra`. Unit tests pass. Not run on a GPU; the library's numeric code is unchanged from Rev 11, which the CPU replay validated.

**Why.** Rev 11 changed the interface too much. The user asked to keep the cuSPARSE interface and make rtSpMSpM's interface as close to cuSPARSE as possible.

| # | Change |
|---|---|
| 1 | **SpGEMM API mirrors `cusparseSpGEMM_*`.** `rtSpMSpM_createDescr` / `rtSpMSpM_destroyDescr` (type `rtSpMSpMSpGEMMDescr_t`), `rtSpMSpM_workEstimation`, `rtSpMSpM_compute` and `rtSpMSpM_copy` take cuSPARSE's arguments in cuSPARSE's order: `handle, opA, opB, alpha, matA, matB, beta, matC, computeType, alg, spgemmDescr[, bufferSize, externalBuffer]`. They return cuSPARSE status codes. A NULL external buffer is a size query, as in cuSPARSE. The reported size is 256 bytes and the buffer is otherwise unused, because rtSpMSpM manages its own memory. `alg` must be `CUSPARSE_SPGEMM_DEFAULT`. |
| 2 | **What each call does.** workEstimation runs pass 1 (exact row counts) and keeps C's row offsets in the descriptor. compute runs pass 2 into arrays held by the descriptor. copy copies them into the arrays the caller set on matC with `cusparseCsrSetPointers`. |
| 3 | **`rtSpMSpMSpMatGetSize(matC, &rows, &cols, &nnz)`** replaces `cusparseSpMatGetSize` for matC after compute. cuSPARSE has no public call that lets another library set a descriptor's nnz, so rtSpMSpM records it per matC. Any other descriptor is passed straight to `cusparseSpMatGetSize`. |
| 4 | **Removed** Rev 11's one-call `rtSpMSpMMultiply` / `rtSpMSpMCsr` / `rtSpMSpMFreeCsr`, and the Rev 6–11 two-pass signatures (`rtSpMSpM_workEstimation(handle, opA, opB, matA, matB, dC_row_offsets, &nnzC)` and the 9-argument compute), which the cuSPARSE-identical calls replace. The original single-pass `rtSpMSpM(...)` call, `rtSpMSpMCreate` and `rtSpMSpMDestroy` are unchanged. Two-pass state now lives in the SpGEMM descriptor instead of the handle. |
| 5 | **main.cpp** runs `rtSpMSpMSpGEMM` and `cusparseSpGEMM`, two functions that are line-for-line the same apart from the names. It validates every entry and prints the classic `SUCCESS: OptiX RT Cores matched cuSPARSE SpGEMM!` and `rtSpMSpM time, cuSPARSE time, speedup` lines. Both times cover workEstimation plus compute, with buffer allocations; the copy is not timed. `tools/rtSpMSpM_modes.cpp` uses the same sequence for its two-pass modes. `cusparseReference.h` is gone. |
| 6 | **Kept from Rev 11:** the defaults (two-pass, not fused, split 256, group 16, automatic GAS reuse when B's structure is unchanged), the Makefile, `make check`, `bench_modes`, the README layout and `docs/ADVANCED.md` (both updated for the interface). |
