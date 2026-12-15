// Two-pass (symbolic + numeric) SpGEMM on RT cores.
// See rtSpMSpM_workEstimation / rtSpMSpM_compute in rtSpMSpM.h.
#include <optix.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include <iostream>
#include <vector>
#include <map>
#include <mutex>
#include <iterator>
#include <algorithm>
#include "rtSpMSpM_struct.h"
#include "rtSpMSpM.h"
#include "buildSpM.h"
#include "rtSpMSpM_internal.h"
#include "rtSpMSpM_geometry.h"

// GPU helper in twoPassKernels.cu
extern "C" cudaError_t rtSpMSpMBuildColumns(long long M, long long nnzC, const long long* segOffset,
                                            const unsigned char* isBitmap, const unsigned int* words,
                                            const int* rowOffsets, int* scratch, int* outCols);
extern "C" cudaError_t rtSpMSpMRankCompact(long long M, const long long* segOffset, const unsigned char* isBitmap,
                                           const unsigned int* words, const int* rowOffsets, const int* rowToHash,
                                           const int* hashOffsets, int* outCols, unsigned int* aux, int* hashScratch);
extern "C" cudaError_t rtSpMSpMRankSortHashRows(long long H, long long hashNnz, const int* hashOffsets,
                                                const int* in, int* out);
extern "C" cudaError_t rtSpMSpMRankPlaceHashRows(long long H, const int* hashRows, const int* hashOffsets,
                                                 const int* sorted, const long long* segOffset,
                                                 const unsigned int* words, const int* rowOffsets, int* outCols,
                                                 unsigned int* aux);
extern "C" cudaError_t rtSpMSpMFusedGather(long long M, const int* rowOffsets, const int* cols,
                                           const long long* segOffset, const unsigned char* isBitmap,
                                           const unsigned int* words, const long long* valOffset,
                                           const float* symVals, float alpha, float* outVals);

struct rtSpMSpMPlan {
    rtSpMSpMHandle_t handle = nullptr;       // whose geometry (GAS) the plan uses
    // Inputs seen by workEstimation, checked again by compute
    int64_t A_rows = 0, A_cols = 0, A_nnz = 0, B_rows = 0, B_cols = 0, B_nnz = 0;
    const void* A_colsPtr = nullptr;
    const void* B_colsPtr = nullptr;
    // Geometry and ray inputs, reused by pass 2
    int* dA_row_indices = nullptr;
    unsigned long long geomGeneration = 0;   // the handle's geometry this plan was made with
    // Pass 1 column sets
    long long* d_segOffset = nullptr;
    unsigned char* d_isBitmap = nullptr;
    unsigned int* d_words = nullptr;
    long long totalWords = 0;
    // Result of pass 1 (host copies used to set up pass 2)
    long long nnzC = 0;
    std::vector<unsigned char> isBitmap;
    std::vector<int> counts;
    // Ray list (row splitting, sorting) and fused values (Rev 8)
    RtRays split;
    bool fused = false;
    long long* d_valOffset = nullptr;
    float* d_symVals = nullptr;
};

static void freePlan(rtSpMSpMPlan*& p) {
    if (p == nullptr) return;
    rtSpMSpMHandle_t handle = p->handle;
    cudaFree(p->dA_row_indices);
    cudaFree(p->d_segOffset);
    cudaFree(p->d_isBitmap);
    cudaFree(p->d_words);
    p->split.release();
    cudaFree(p->d_valOffset);
    cudaFree(p->d_symVals);
    delete p;
    p = nullptr;
    rtSpMSpMGeometryCallDone(handle);   // keeps it with RTSPMSPM_GAS=reuse
}

namespace {

struct Csr32 {
    int64_t rows = 0, cols = 0, nnz = 0;
    int* offsets = nullptr;
    int* colIdx = nullptr;
    float* vals = nullptr;
};

cusparseStatus_t getCsr32(cusparseSpMatDescr_t m, Csr32& out) {
    void *o, *c, *v;
    cusparseIndexType_t rt, ct;
    cusparseIndexBase_t base;
    cudaDataType vt;
    if (cusparseCsrGet(m, &out.rows, &out.cols, &out.nnz, &o, &c, &v, &rt, &ct, &base, &vt) != CUSPARSE_STATUS_SUCCESS)
        return CUSPARSE_STATUS_INVALID_VALUE;
    if (rt != CUSPARSE_INDEX_32I || ct != CUSPARSE_INDEX_32I || base != CUSPARSE_INDEX_BASE_ZERO || vt != CUDA_R_32F) {
        std::cerr << "rtSpMSpM: matrices must use 32-bit zero-based indices and CUDA_R_32F values\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    out.offsets = static_cast<int*>(o);
    out.colIdx = static_cast<int*>(c);
    out.vals = static_cast<float*>(v);
    return CUSPARSE_STATUS_SUCCESS;
}

void setHitGroupData(rtSpMSpMHandle_t handle, float* B_vals, int* B_cols) {
    HitGroupData hg;
    hg.B_vals = B_vals;
    hg.B_col_indices = B_cols;
    cudaMemcpy(reinterpret_cast<void*>(handle->sbt.hitgroupRecordBase + OPTIX_SBT_RECORD_HEADER_SIZE),
               &hg, sizeof(HitGroupData), cudaMemcpyHostToDevice);
}

cusparseStatus_t launch(rtSpMSpMHandle_t handle, const LaunchParams& params, int64_t width) {
    CUdeviceptr d_params = 0;
    RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_params), sizeof(LaunchParams)), CUSPARSE_STATUS_ALLOC_FAILED);
    cudaMemcpy(reinterpret_cast<void*>(d_params), &params, sizeof(LaunchParams), cudaMemcpyHostToDevice);
    OptixResult r = optixLaunch(handle->optixPipeline, 0, d_params, sizeof(LaunchParams), &handle->sbt,
                                static_cast<unsigned int>(width), 1, 1);
    cudaError_t e = cudaDeviceSynchronize();
    cudaFree(reinterpret_cast<void*>(d_params));
    if (r != OPTIX_SUCCESS) {
        std::cerr << "rtSpMSpM: optixLaunch failed: " << optixGetErrorName(r) << "\n";
        return CUSPARSE_STATUS_EXECUTION_FAILED;
    }
    if (e != cudaSuccess) {
        std::cerr << "rtSpMSpM: launch failed: " << cudaGetErrorString(e) << "\n";
        return CUSPARSE_STATUS_EXECUTION_FAILED;
    }
    return CUSPARSE_STATUS_SUCCESS;
}

}  // namespace

// ---------------------------------------------------
// Pass 1: symbolic
// ---------------------------------------------------
static cusparseStatus_t workEstimationImpl(rtSpMSpMHandle_t handle, const Csr32& A, const Csr32& B,
                                           rtSpMSpMPlan* plan, int* dC_row_offsets, int64_t* nnzC) {
    StepTimer timer("workEstimation");
    const int64_t M = A.rows, N = B.cols;

    // 1. Per-row bounds and the layout of the per-row column sets (host)
    std::vector<int> hA_off(M + 1), hA_cols(A.nnz), hB_off(B.rows + 1);
    cudaMemcpy(hA_off.data(), A.offsets, (M + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hA_cols.data(), A.colIdx, A.nnz * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hB_off.data(), B.offsets, (B.rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<long long> rowBound(M), segOffset(M + 1);
    std::vector<unsigned char> isBitmap(M);
    rtSpMSpMRowBounds(M, N, hA_off.data(), hA_cols.data(), hB_off.data(), rowBound.data());
    plan->totalWords = rtSpMSpMSymbolicPlan(M, N, rowBound.data(), segOffset.data(), isBitmap.data());

    RT_CUDA_CHECK(cudaMalloc(&plan->d_segOffset, (M + 1) * sizeof(long long)), CUSPARSE_STATUS_ALLOC_FAILED);
    RT_CUDA_CHECK(cudaMalloc(&plan->d_isBitmap, M > 0 ? M : 1), CUSPARSE_STATUS_ALLOC_FAILED);
    RT_CUDA_CHECK(cudaMalloc(&plan->d_words, (plan->totalWords > 0 ? plan->totalWords : 1) * sizeof(unsigned int)),
                  CUSPARSE_STATUS_ALLOC_FAILED);
    cudaMemcpy(plan->d_segOffset, segOffset.data(), (M + 1) * sizeof(long long), cudaMemcpyHostToDevice);
    if (M > 0) cudaMemcpy(plan->d_isBitmap, isBitmap.data(), M, cudaMemcpyHostToDevice);
    cudaMemset(plan->d_words, 0, plan->totalWords * sizeof(unsigned int));

    // Fused mode (RTSPMSPM_FUSED=auto|on|off, default auto): accumulate values in
    // the symbolic launch too, so compute needs no second RT launch. auto turns
    // it on when the value storage is at most twice the bound on nnz(C), i.e.
    // when most rows are dense bitmap rows.
    {
        std::vector<long long> valOffset(M + 1);
        const long long valFloats = rtSpMSpMFusedValueLayout(M, N, segOffset.data(), isBitmap.data(), valOffset.data());
        long long boundTotal = 0;
        for (long long b : rowBound) boundTotal += b;
        const char* env = std::getenv("RTSPMSPM_FUSED");
        const std::string f = env ? env : "off";   // Rev 9: not fused by default
        plan->fused = (f == "on") || (f == "auto" && valFloats <= 2 * boundTotal);
        if (plan->fused) {
            RT_CUDA_CHECK(cudaMalloc(&plan->d_valOffset, (M + 1) * sizeof(long long)), CUSPARSE_STATUS_ALLOC_FAILED);
            RT_CUDA_CHECK(cudaMalloc(&plan->d_symVals, std::max(valFloats, 1LL) * sizeof(float)),
                          CUSPARSE_STATUS_ALLOC_FAILED);
            cudaMemcpy(plan->d_valOffset, valOffset.data(), (M + 1) * sizeof(long long), cudaMemcpyHostToDevice);
            cudaMemset(plan->d_symVals, 0, valFloats * sizeof(float));
        }
        if (timer.on)
            std::printf("[rtSpMSpM profile] %-16s fused values %s (%lld floats, bound %lld)\n", "workEstimation",
                        plan->fused ? "ON" : "off", valFloats, boundTotal);
    }
    timer.step("plan sets (host+alloc)");

    // 2. Ray inputs: A's row indices, and the GAS for B (kept for pass 2)
    std::vector<int> counts(M, 0);
    if (A.nnz > 0 && B.nnz > 0) {
        std::vector<int> hA_rows = csrRowsToCoo(A.offsets, M, A.nnz);
        RT_CUDA_CHECK(cudaMalloc(&plan->dA_row_indices, A.nnz * sizeof(int)), CUSPARSE_STATUS_ALLOC_FAILED);
        cudaMemcpy(plan->dA_row_indices, hA_rows.data(), A.nnz * sizeof(int), cudaMemcpyHostToDevice);
        // B's GAS (built, reused or refit) and the ray list; both reused by pass 2
        RtGeometryReport rep;
        cusparseStatus_t gst = rtSpMSpMPrepareGeometry(handle, A.nnz, A.colIdx, B.rows, B.cols, B.nnz, B.offsets,
                                                       B.colIdx, plan->split, rep);
        if (gst != CUSPARSE_STATUS_SUCCESS) return gst;
        plan->geomGeneration = handle->geom->generation;
        rtSpMSpMPrintGeometry("workEstimation", rep);
        timer.step("COO expand + GAS (geometry)");

        // 3. Symbolic launch: count distinct columns per row
        int* d_counts = nullptr;
        RT_CUDA_CHECK(cudaMalloc(&d_counts, (M > 0 ? M : 1) * sizeof(int)), CUSPARSE_STATUS_ALLOC_FAILED);
        cudaMemset(d_counts, 0, M * sizeof(int));
        cudaMemset(handle->d_overflowCount, 0, sizeof(unsigned int));
        setHitGroupData(handle, B.vals, B.colIdx);

        LaunchParams params = {};
        params.traversable    = handle->geom->gas.handle;
        params.A_vals         = A.vals;
        params.A_row_indices  = plan->dA_row_indices;
        params.A_col_indices  = A.colIdx;
        params.overflow_count = handle->d_overflowCount;
        params.phase          = RTSPMSPM_PHASE_SYMBOLIC;
        params.sym_seg_offset = plan->d_segOffset;
        params.sym_row_bitmap = plan->d_isBitmap;
        params.sym_words      = plan->d_words;
        params.sym_row_counts = d_counts;
        params.ray_elem       = plan->split.d_elem;
        params.ray_vrow       = plan->split.d_cell;
        params.prim_start     = handle->geom->d_primStart;
        params.cell_ylo       = handle->geom->d_ylo;
        params.cell_yhi       = handle->geom->d_yhi;
        params.fused          = plan->fused ? 1 : 0;
        params.sym_val_offset = plan->d_valOffset;
        params.sym_vals       = plan->d_symVals;
        cusparseStatus_t st = launch(handle, params, plan->split.numRays);
        if (st == CUSPARSE_STATUS_SUCCESS) cudaMemcpy(counts.data(), d_counts, M * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_counts);
        if (st != CUSPARSE_STATUS_SUCCESS) return st;
        unsigned int dropped = 0;
        cudaMemcpy(&dropped, handle->d_overflowCount, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        if (dropped) {
            std::cerr << "rtSpMSpM: symbolic pass lost " << dropped << " columns (internal error)\n";
            return CUSPARSE_STATUS_INTERNAL_ERROR;
        }
        timer.step(plan->fused ? "symbolic+values RT launch" : "symbolic RT launch");
    }

    // 4. Exclusive scan of the counts gives C's exact row offsets
    std::vector<int> rowOffsets(M + 1);
    long long running = 0;
    for (int64_t i = 0; i < M; ++i) {
        rowOffsets[i] = static_cast<int>(running);
        running += counts[i];
        if (running > INT_MAX) {
            std::cerr << "rtSpMSpM: nnz(C) exceeds 2^31-1, which 32-bit CSR cannot index\n";
            return CUSPARSE_STATUS_NOT_SUPPORTED;
        }
    }
    rowOffsets[M] = static_cast<int>(running);
    cudaMemcpy(dC_row_offsets, rowOffsets.data(), (M + 1) * sizeof(int), cudaMemcpyHostToDevice);
    plan->nnzC = running;
    plan->isBitmap.swap(isBitmap);
    plan->counts.swap(counts);
    *nnzC = running;
    timer.step("scan counts -> row offsets");
    timer.total();
    return CUSPARSE_STATUS_SUCCESS;
}

// Pass 1 into `slot` (replacing any plan there): exact row offsets into dC_row_offsets
static cusparseStatus_t estimatePass(rtSpMSpMHandle_t handle, cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                     rtSpMSpMPlan*& slot, int* dC_row_offsets, int64_t* nnzC) {
    Csr32 A, B;
    cusparseStatus_t st = getCsr32(matA, A);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    st = getCsr32(matB, B);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    if (A.cols != B.rows) {
        std::cerr << "rtSpMSpM: dimension mismatch\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }

    freePlan(slot);
    rtSpMSpMPlan* plan = new rtSpMSpMPlan();
    plan->handle = handle;
    plan->A_rows = A.rows; plan->A_cols = A.cols; plan->A_nnz = A.nnz;
    plan->B_rows = B.rows; plan->B_cols = B.cols; plan->B_nnz = B.nnz;
    plan->A_colsPtr = A.colIdx; plan->B_colsPtr = B.colIdx;
    slot = plan;

    st = workEstimationImpl(handle, A, B, plan, dC_row_offsets, nnzC);
    if (st != CUSPARSE_STATUS_SUCCESS) freePlan(slot);
    return st;
}

// ---------------------------------------------------
// Pass 2: numeric
// ---------------------------------------------------
// Pass 2 with the plan in `slot`: C's columns and values into C (CSR arrays,
// row offsets from pass 1). Frees the plan.
static cusparseStatus_t computePass(rtSpMSpMHandle_t handle, rtSpMSpMPlan*& slot, const void* alpha,
                                    cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB, const Csr32& C) {
    rtSpMSpMPlan* plan = slot;
    if (plan == nullptr) {
        std::cerr << "rtSpMSpM_compute: call rtSpMSpM_workEstimation first\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    Csr32 A, B;
    cusparseStatus_t st;
    if ((st = getCsr32(matA, A)) != CUSPARSE_STATUS_SUCCESS) return st;
    if ((st = getCsr32(matB, B)) != CUSPARSE_STATUS_SUCCESS) return st;
    if (A.rows != plan->A_rows || A.cols != plan->A_cols || A.nnz != plan->A_nnz || A.colIdx != plan->A_colsPtr ||
        B.rows != plan->B_rows || B.cols != plan->B_cols || B.nnz != plan->B_nnz || B.colIdx != plan->B_colsPtr) {
        std::cerr << "rtSpMSpM_compute: A or B differs from the workEstimation call\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    if (C.rows != A.rows || C.cols != B.cols || C.nnz != plan->nnzC) {
        std::cerr << "rtSpMSpM_compute: matC must be " << A.rows << "x" << B.cols << " with nnz " << plan->nnzC
                  << " (from workEstimation)\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }

    if (plan->nnzC > 0 && !plan->fused &&
        (handle->geom == nullptr || handle->geom->generation != plan->geomGeneration)) {
        std::cerr << "rtSpMSpM_compute: B's geometry changed since workEstimation (another call in between?)\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }

    // Pass-2 lookup: rank (default) or bsearch (Rev 6), chosen with RTSPMSPM_LOOKUP
    const char* lookupEnv = std::getenv("RTSPMSPM_LOOKUP");
    const bool bsearch = lookupEnv != nullptr && std::strcmp(lookupEnv, "bsearch") == 0;
    const int64_t M = A.rows;

    const bool fusedPlan = plan->fused;
    StepTimer timer(fusedPlan ? "compute(fused)" : bsearch ? "compute(bsearch)" : "compute(rank)");
    st = CUSPARSE_STATUS_SUCCESS;
    int *scratch = nullptr, *scratch2 = nullptr, *dRowToHash = nullptr, *dHashOffsets = nullptr, *dHashRows = nullptr;
    unsigned int* dAux = nullptr;
    do {
        if (plan->nnzC == 0) break;   // C is empty
        cudaError_t e = cudaSuccess;

        if (bsearch && !fusedPlan) {
            // Rev 6 path: compact every row, sort every row, binary search in pass 2
            if (cudaMalloc(&scratch, plan->nnzC * sizeof(int)) != cudaSuccess) { st = CUSPARSE_STATUS_ALLOC_FAILED; break; }
            timer.step("alloc scratch");
            e = rtSpMSpMBuildColumns(M, plan->nnzC, plan->d_segOffset, plan->d_isBitmap, plan->d_words,
                                     C.offsets, scratch, C.colIdx);
            timer.step("compact + sort all rows");
        } else {
            // Rank path. Host: list the hash rows and give their columns a compact numbering.
            std::vector<int> rowToHash(M, -1), hashRows, hashOffsets(1, 0);
            for (int64_t i = 0; i < M; ++i) {
                if (plan->isBitmap[i] || plan->counts[i] == 0) continue;
                rowToHash[i] = static_cast<int>(hashRows.size());
                hashRows.push_back(static_cast<int>(i));
                hashOffsets.push_back(hashOffsets.back() + plan->counts[i]);
            }
            const long long H = static_cast<long long>(hashRows.size());
            const long long hashNnz = hashOffsets.back();
            if (cudaMalloc(&dAux, (plan->totalWords > 0 ? plan->totalWords : 1) * sizeof(unsigned int)) != cudaSuccess ||
                cudaMalloc(&dRowToHash, (M > 0 ? M : 1) * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&dHashOffsets, (H + 1) * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&dHashRows, (H > 0 ? H : 1) * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&scratch, (hashNnz > 0 ? hashNnz : 1) * sizeof(int)) != cudaSuccess ||
                cudaMalloc(&scratch2, (hashNnz > 0 ? hashNnz : 1) * sizeof(int)) != cudaSuccess) {
                st = CUSPARSE_STATUS_ALLOC_FAILED;
                break;
            }
            if (M > 0) cudaMemcpy(dRowToHash, rowToHash.data(), M * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(dHashOffsets, hashOffsets.data(), (H + 1) * sizeof(int), cudaMemcpyHostToDevice);
            if (H > 0) cudaMemcpy(dHashRows, hashRows.data(), H * sizeof(int), cudaMemcpyHostToDevice);
            timer.step("setup (host lists + allocs)");
            if (timer.on)
                std::printf("[rtSpMSpM profile] %-16s %lld bitmap rows, %lld hash rows holding %lld of %lld columns\n",
                            fusedPlan ? "compute(fused)" : "compute(rank)", static_cast<long long>(M - H), H, hashNnz, plan->nnzC);

            e = rtSpMSpMRankCompact(M, plan->d_segOffset, plan->d_isBitmap, plan->d_words, C.offsets, dRowToHash,
                                    dHashOffsets, C.colIdx, dAux, scratch);
            timer.step("compact (bitmap rows final)");
            if (e == cudaSuccess) e = rtSpMSpMRankSortHashRows(H, hashNnz, dHashOffsets, scratch, scratch2);
            timer.step("sort hash rows only");
            if (e == cudaSuccess)
                e = rtSpMSpMRankPlaceHashRows(H, dHashRows, dHashOffsets, scratch2, plan->d_segOffset, plan->d_words,
                                              C.offsets, C.colIdx, dAux);
            timer.step("place hash rows + positions");
        }
        if (e != cudaSuccess) {
            std::cerr << "rtSpMSpM: building C's columns failed: " << cudaGetErrorString(e) << "\n";
            st = CUSPARSE_STATUS_EXECUTION_FAILED;
            break;
        }

        if (fusedPlan) {
            // Values were accumulated by the symbolic launch: gather, no second RT launch
            e = rtSpMSpMFusedGather(M, C.offsets, C.colIdx, plan->d_segOffset, plan->d_isBitmap, plan->d_words,
                                    plan->d_valOffset, plan->d_symVals, *static_cast<const float*>(alpha), C.vals);
            timer.step("gather fused values");
            if (e != cudaSuccess) {
                std::cerr << "rtSpMSpM: gathering values failed: " << cudaGetErrorString(e) << "\n";
                st = CUSPARSE_STATUS_EXECUTION_FAILED;
            }
            break;
        }

        // Pass 2: every product goes to its exact CSR slot
        cudaMemset(C.vals, 0, plan->nnzC * sizeof(float));
        cudaMemset(handle->d_overflowCount, 0, sizeof(unsigned int));
        setHitGroupData(handle, B.vals, B.colIdx);
        LaunchParams params = {};
        params.traversable       = handle->geom->gas.handle;
        params.A_vals            = A.vals;
        params.A_row_indices     = plan->dA_row_indices;
        params.A_col_indices     = A.colIdx;
        params.alpha             = *static_cast<const float*>(alpha);
        params.overflow_count    = handle->d_overflowCount;
        params.phase             = RTSPMSPM_PHASE_NUMERIC;
        params.lookup            = bsearch ? RTSPMSPM_LOOKUP_BSEARCH : RTSPMSPM_LOOKUP_RANK;
        params.C_row_offsets     = C.offsets;
        params.C_col_indices     = C.colIdx;
        params.C_hash_table_vals = C.vals;
        params.sym_seg_offset    = plan->d_segOffset;
        params.sym_row_bitmap    = plan->d_isBitmap;
        params.sym_words         = plan->d_words;
        params.sym_aux           = dAux;
        params.ray_elem          = plan->split.d_elem;
        params.ray_vrow          = plan->split.d_cell;
        params.prim_start        = handle->geom->d_primStart;
        params.cell_ylo          = handle->geom->d_ylo;
        params.cell_yhi          = handle->geom->d_yhi;
        timer.step("zero values + params");
        st = launch(handle, params, plan->split.numRays);
        timer.step("numeric RT launch");
        if (st != CUSPARSE_STATUS_SUCCESS) break;
        unsigned int missed = 0;
        cudaMemcpy(&missed, handle->d_overflowCount, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        if (missed) {
            std::cerr << "rtSpMSpM: numeric pass found " << missed << " products outside C's structure "
                      << "(was row_offsets changed after workEstimation?)\n";
            st = CUSPARSE_STATUS_INTERNAL_ERROR;
        }
    } while (0);

    cudaFree(scratch); cudaFree(scratch2); cudaFree(dAux);
    cudaFree(dRowToHash); cudaFree(dHashOffsets); cudaFree(dHashRows);
    freePlan(slot);
    timer.step("free scratch + plan");
    timer.total();
    return st;
}

// ---------------------------------------------------
// cuSPARSE-style SpGEMM API (Rev 12): createDescr / workEstimation / compute /
// SpMatGetSize / copy / destroyDescr, same call sequence as cusparseSpGEMM_*
// ---------------------------------------------------
struct rtSpMSpMSpGEMMDescr {
    rtSpMSpMPlan* plan = nullptr;      // pass-1 state, from workEstimation to compute
    int64_t rows = 0, cols = 0;
    int64_t nnzC = -1;                 // known after workEstimation
    bool computed = false;             // C below is complete
    int* dOffsets = nullptr;           // C held by the descriptor until copy
    int* dCols = nullptr;
    float* dVals = nullptr;
};

namespace {
// Size reported for the external buffers. rtSpMSpM allocates its own working
// memory; a non-zero size keeps the cuSPARSE protocol (a NULL buffer means
// "query the size") working with callers that cudaMalloc whatever is returned.
constexpr size_t kExternalBufferBytes = 256;

// matC -> (descriptor, size) after compute, for rtSpMSpMSpMatGetSize. cuSPARSE
// has no public call to change a descriptor's nnz, so the size is kept here.
struct OutputSize { rtSpMSpMSpGEMMDescr_t descr; int64_t rows, cols, nnz; };
std::mutex gSizesMutex;
std::map<cusparseSpMatDescr_t, OutputSize> gSizes;

void forgetDescr(rtSpMSpMSpGEMMDescr_t d) {
    std::lock_guard<std::mutex> lock(gSizesMutex);
    for (auto it = gSizes.begin(); it != gSizes.end();)
        it = (it->second.descr == d) ? gSizes.erase(it) : std::next(it);
}

void releaseC(rtSpMSpMSpGEMMDescr_t d) {
    cudaFree(d->dOffsets); cudaFree(d->dCols); cudaFree(d->dVals);
    d->dOffsets = d->dCols = nullptr;
    d->dVals = nullptr;
    d->computed = false;
}

// The argument checks shared by workEstimation, compute and copy
cusparseStatus_t checkArgs(rtSpMSpMHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                           const void* alpha, const void* beta, cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                           rtSpMSpMSpGEMMDescr_t d) {
    if (handle == nullptr || d == nullptr || alpha == nullptr || beta == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB != CUSPARSE_OPERATION_NON_TRANSPOSE) {
        std::cerr << "rtSpMSpM: only non-transposed A and B are supported\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (computeType != CUDA_R_32F) {
        std::cerr << "rtSpMSpM: only CUDA_R_32F is supported\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (alg != CUSPARSE_SPGEMM_DEFAULT) {
        std::cerr << "rtSpMSpM: alg must be CUSPARSE_SPGEMM_DEFAULT\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (*static_cast<const float*>(beta) != 0.0f) {
        std::cerr << "rtSpMSpM: beta != 0 is not supported (C is overwritten)\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    return CUSPARSE_STATUS_SUCCESS;
}
}  // namespace

extern "C" cusparseStatus_t rtSpMSpM_createDescr(rtSpMSpMSpGEMMDescr_t* descr) {
    if (descr == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    *descr = new rtSpMSpMSpGEMMDescr();
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpM_destroyDescr(rtSpMSpMSpGEMMDescr_t descr) {
    if (descr == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    forgetDescr(descr);
    freePlan(descr->plan);
    releaseC(descr);
    delete descr;
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpM_workEstimation(rtSpMSpMHandle_t handle, cusparseOperation_t opA,
                                                    cusparseOperation_t opB, const void* alpha,
                                                    cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                                    const void* beta, cusparseSpMatDescr_t matC,
                                                    cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                                    rtSpMSpMSpGEMMDescr_t d, size_t* bufferSize1,
                                                    void* externalBuffer1) {
    if (bufferSize1 == nullptr || matC == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t st = checkArgs(handle, opA, opB, alpha, beta, computeType, alg, d);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    if (externalBuffer1 == nullptr) {   // size query
        *bufferSize1 = kExternalBufferBytes;
        return CUSPARSE_STATUS_SUCCESS;
    }
    int64_t aRows, aCols, aNnz, bRows, bCols, bNnz;
    cusparseSpMatGetSize(matA, &aRows, &aCols, &aNnz);
    cusparseSpMatGetSize(matB, &bRows, &bCols, &bNnz);
    forgetDescr(d);
    releaseC(d);
    d->rows = aRows;
    d->cols = bCols;
    d->nnzC = -1;
    RT_CUDA_CHECK(cudaMalloc(&d->dOffsets, (aRows + 1) * sizeof(int)), CUSPARSE_STATUS_ALLOC_FAILED);
    int64_t nnz = 0;
    st = estimatePass(handle, matA, matB, d->plan, d->dOffsets, &nnz);   // pass 1 on RT cores
    if (st != CUSPARSE_STATUS_SUCCESS) { releaseC(d); return st; }
    d->nnzC = nnz;
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpM_compute(rtSpMSpMHandle_t handle, cusparseOperation_t opA,
                                             cusparseOperation_t opB, const void* alpha,
                                             cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                             const void* beta, cusparseSpMatDescr_t matC,
                                             cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                             rtSpMSpMSpGEMMDescr_t d, size_t* bufferSize2, void* externalBuffer2) {
    if (bufferSize2 == nullptr || matC == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    cusparseStatus_t st = checkArgs(handle, opA, opB, alpha, beta, computeType, alg, d);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    if (externalBuffer2 == nullptr) {   // size query
        *bufferSize2 = kExternalBufferBytes;
        return CUSPARSE_STATUS_SUCCESS;
    }
    if (d->plan == nullptr || d->nnzC < 0) {
        std::cerr << "rtSpMSpM_compute: call rtSpMSpM_workEstimation first\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    const int64_t nnz = d->nnzC;
    if (cudaMalloc(&d->dCols, std::max<int64_t>(nnz, 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d->dVals, std::max<int64_t>(nnz, 1) * sizeof(float)) != cudaSuccess) {
        cudaFree(d->dCols); cudaFree(d->dVals);
        d->dCols = nullptr; d->dVals = nullptr;
        return CUSPARSE_STATUS_ALLOC_FAILED;
    }
    Csr32 C;
    C.rows = d->rows; C.cols = d->cols; C.nnz = nnz;
    C.offsets = d->dOffsets; C.colIdx = d->dCols; C.vals = d->dVals;
    st = computePass(handle, d->plan, alpha, matA, matB, C);   // pass 2 on RT cores (frees the plan)
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    d->computed = true;
    std::lock_guard<std::mutex> lock(gSizesMutex);
    gSizes[matC] = OutputSize{d, d->rows, d->cols, nnz};
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpMSpMatGetSize(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols,
                                                 int64_t* nnz) {
    if (spMatDescr == nullptr || rows == nullptr || cols == nullptr || nnz == nullptr)
        return CUSPARSE_STATUS_INVALID_VALUE;
    {
        std::lock_guard<std::mutex> lock(gSizesMutex);
        auto it = gSizes.find(spMatDescr);
        if (it != gSizes.end()) {
            *rows = it->second.rows; *cols = it->second.cols; *nnz = it->second.nnz;
            return CUSPARSE_STATUS_SUCCESS;
        }
    }
    return cusparseSpMatGetSize(spMatDescr, rows, cols, nnz);   // any other matrix: what cuSPARSE says
}

extern "C" cusparseStatus_t rtSpMSpM_copy(rtSpMSpMHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                          const void* alpha, cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                          const void* beta, cusparseSpMatDescr_t matC, cudaDataType computeType,
                                          cusparseSpGEMMAlg_t alg, rtSpMSpMSpGEMMDescr_t d) {
    (void)matA; (void)matB;
    cusparseStatus_t st = checkArgs(handle, opA, opB, alpha, beta, computeType, alg, d);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    if (!d->computed) {
        std::cerr << "rtSpMSpM_copy: call rtSpMSpM_compute first\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    Csr32 C;   // matC's arrays, set by the caller with cusparseCsrSetPointers
    if ((st = getCsr32(matC, C)) != CUSPARSE_STATUS_SUCCESS) return st;
    if (C.rows != d->rows || C.cols != d->cols || C.offsets == nullptr ||
        (d->nnzC > 0 && (C.colIdx == nullptr || C.vals == nullptr))) {
        std::cerr << "rtSpMSpM_copy: matC must be " << d->rows << "x" << d->cols
                  << " with its arrays set (cusparseCsrSetPointers)\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    cudaMemcpy(C.offsets, d->dOffsets, (d->rows + 1) * sizeof(int), cudaMemcpyDeviceToDevice);
    if (d->nnzC > 0) {
        cudaMemcpy(C.colIdx, d->dCols, d->nnzC * sizeof(int), cudaMemcpyDeviceToDevice);
        cudaMemcpy(C.vals, d->dVals, d->nnzC * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    const cudaError_t e = cudaDeviceSynchronize();
    return e == cudaSuccess ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_EXECUTION_FAILED;
}
