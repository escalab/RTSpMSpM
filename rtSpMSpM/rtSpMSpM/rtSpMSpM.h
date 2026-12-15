#ifndef RTSPMSPM_H
#define RTSPMSPM_H

#include <optix.h>
#include <optix_stubs.h>
#include <cuda.h>
#include <cusparse.h>
#include "rtSpMSpM_common.h"

struct rtSpMSpMGeometry;   // B's GAS and layout (kept across calls with RTSPMSPM_GAS=reuse)

struct rtSpMSpMContext {
    OptixDeviceContext      optixContext;
    OptixModule             optixModule;
    OptixProgramGroup       programGroups[3];   // raygen, miss, hitgroup
    OptixPipeline           optixPipeline;
    OptixShaderBindingTable sbt;
    // Device scratch reused across calls (grown on demand)
    unsigned long long*     d_hashKeys;         // 64-bit (row, col) keys of the C hash table
    size_t                  hashKeysCapacity;   // in elements
    unsigned int*           d_overflowCount;    // products dropped because the table was full
    struct rtSpMSpMGeometry* geom;              // B's geometry of the current call, or cached for reuse
};
typedef struct rtSpMSpMContext* rtSpMSpMHandle_t;

// Create the OptiX context and pipeline. The PTX file is looked up in this order:
//   1. the path in the RTSPMSPM_PTX environment variable
//   2. shaders.ptx next to the running executable
//   3. shaders.ptx in the current working directory
extern "C" cusparseStatus_t rtSpMSpMCreate(rtSpMSpMHandle_t* handlePtr);

// ---------------------------------------------------
// SpGEMM, same call sequence and arguments as cuSPARSE's cusparseSpGEMM_*
// ---------------------------------------------------
//   cuSPARSE                          rtSpMSpM
//   cusparseCreate                    rtSpMSpMCreate
//   cusparseSpGEMM_createDescr        rtSpMSpM_createDescr
//   cusparseSpGEMM_workEstimation     rtSpMSpM_workEstimation   (call twice: size query, then run)
//   cusparseSpGEMM_compute            rtSpMSpM_compute          (call twice: size query, then run)
//   cusparseSpMatGetSize(matC, ...)   rtSpMSpMSpMatGetSize(matC, ...)
//   cusparseCsrSetPointers            (the cuSPARSE call itself)
//   cusparseSpGEMM_copy               rtSpMSpM_copy
//   cusparseSpGEMM_destroyDescr       rtSpMSpM_destroyDescr
//   cusparseDestroy                   rtSpMSpMDestroy
// A, B, C are ordinary cuSPARSE CSR descriptors (32-bit zero-based indices,
// CUDA_R_32F); create matC with nnz 0 and null pointers, as for cuSPARSE.
//   * workEstimation (RT cores, pass 1) counts every row of C exactly.
//   * compute builds C's sorted columns and adds every product into its exact
//     place (RT cores, pass 2). nnz(C) is known afterwards.
//   * copy writes C's row offsets, columns and values into matC's arrays.
// alg must be CUSPARSE_SPGEMM_DEFAULT; opA/opB non-transposed; beta 0.
// rtSpMSpM manages its own working memory: the external buffers keep the
// cuSPARSE protocol (NULL buffer = size query) and are not used otherwise.
// Status codes are cuSPARSE's.
struct rtSpMSpMSpGEMMDescr;
typedef struct rtSpMSpMSpGEMMDescr* rtSpMSpMSpGEMMDescr_t;

extern "C" cusparseStatus_t rtSpMSpM_createDescr(rtSpMSpMSpGEMMDescr_t* descr);
extern "C" cusparseStatus_t rtSpMSpM_destroyDescr(rtSpMSpMSpGEMMDescr_t descr);

extern "C" cusparseStatus_t rtSpMSpM_workEstimation(rtSpMSpMHandle_t handle, cusparseOperation_t opA,
                                                    cusparseOperation_t opB, const void* alpha,
                                                    cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                                    const void* beta, cusparseSpMatDescr_t matC,
                                                    cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                                    rtSpMSpMSpGEMMDescr_t spgemmDescr, size_t* bufferSize1,
                                                    void* externalBuffer1);

extern "C" cusparseStatus_t rtSpMSpM_compute(rtSpMSpMHandle_t handle, cusparseOperation_t opA,
                                             cusparseOperation_t opB, const void* alpha,
                                             cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                             const void* beta, cusparseSpMatDescr_t matC,
                                             cudaDataType computeType, cusparseSpGEMMAlg_t alg,
                                             rtSpMSpMSpGEMMDescr_t spgemmDescr, size_t* bufferSize2,
                                             void* externalBuffer2);

// Like cusparseSpMatGetSize; after rtSpMSpM_compute it reports matC's new nnz.
extern "C" cusparseStatus_t rtSpMSpMSpMatGetSize(cusparseSpMatDescr_t spMatDescr, int64_t* rows, int64_t* cols,
                                                 int64_t* nnz);

extern "C" cusparseStatus_t rtSpMSpM_copy(rtSpMSpMHandle_t handle, cusparseOperation_t opA, cusparseOperation_t opB,
                                          const void* alpha, cusparseSpMatDescr_t matA, cusparseSpMatDescr_t matB,
                                          const void* beta, cusparseSpMatDescr_t matC, cudaDataType computeType,
                                          cusparseSpGEMMAlg_t alg, rtSpMSpMSpGEMMDescr_t spgemmDescr);

// ---------------------------------------------------
// Original single-pass call (unchanged since Rev 3)
// ---------------------------------------------------
// Single pass into an output table. C = alpha * A * B.
//   * A, B: CSR, 32-bit indices, zero base, CUDA_R_32F values, non-transposed.
//   * beta must be 0 (C is overwritten); computeType must be CUDA_R_32F.
//   * matC is not CSR: its three arrays are an output table of nnz(matC) slots.
//     On return, slot s holds C(rows[s], cols[s]) = vals[s], or rows[s] == -1
//     when the slot is empty. Each (row, col) appears at most once.
//     If nnz(matC) == rows * cols of C the table is indexed directly
//     (slot = row * cols + col); otherwise it is an open-addressing hash table
//     and nnz(matC) must be at least nnz(C). cusparseCreateCsr rejects
//     nnz > rows * cols, so use rtSpMSpMHashTableSize() to pick the size.
//   * Returns CUSPARSE_STATUS_INSUFFICIENT_RESOURCES if the table overflowed
//     (the result is then incomplete), CUSPARSE_STATUS_NOT_SUPPORTED for
//     unsupported operations or types.
//   * algorithm: RTSPMSPM_ALG_DEFAULT (atomic accumulation into the hash or
//     direct table above) or RTSPMSPM_ALG_EXPAND (expand-sort-reduce: no
//     atomics; C is written compacted and sorted into slots [0, nnz(C)), so
//     nnz(matC) only needs to be >= nnz(C)). See rtSpMSpM_common.h.
// One handle must not be used by two host threads at the same time.
extern "C" cusparseStatus_t rtSpMSpM(
    rtSpMSpMHandle_t handle,
    cusparseOperation_t opA,
    cusparseOperation_t opB,
    const void* alpha,
    cusparseSpMatDescr_t matA,
    cusparseSpMatDescr_t matB,
    const void* beta,
    cusparseSpMatDescr_t matC,
    cudaDataType computeType,
    int algorithm,
    void* externalBuffer
);

// Recommended table size for a rows x cols output with at most maxNnzC
// non-zeros: a hash table at load factor <= 2/3, or rows * cols (direct mode)
// when that needs no more memory. Never exceeds rows * cols.
// Returns 0 if it would need more than 2^32 - 1 slots.
extern "C" long long rtSpMSpMHashTableSize(long long maxNnzC, long long rows, long long cols);

// ---------------------------------------------------
// Tuning options, read from the environment on every call. The defaults
// are the release settings; see docs/ADVANCED.md for what each one does.
//   RTSPMSPM_SPLIT=256  RTSPMSPM_GROUP=16  RTSPMSPM_GAS=reuse|refit|rebuild
//   RTSPMSPM_FUSED=off  RTSPMSPM_RAYSORT=off  RTSPMSPM_TMAX=off  RTSPMSPM_PROFILE=0
// ---------------------------------------------------
// Free the B structure (GAS) the handle keeps for reuse (rtSpMSpMDestroy also frees it).
extern "C" cusparseStatus_t rtSpMSpMReleaseGeometry(rtSpMSpMHandle_t handle);

extern "C" cusparseStatus_t rtSpMSpMDestroy(rtSpMSpMHandle_t handlePtr);

#endif
