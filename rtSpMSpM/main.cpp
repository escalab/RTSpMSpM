// rtSpMSpM example: C = A * B on NVIDIA RT cores, checked against cuSPARSE.
//
//   ./rtSpMSpM_bench A.mtx [B.mtx]        (B defaults to A)
//
// rtSpMSpM follows cuSPARSE's SpGEMM call sequence argument for argument, so
// the two functions below, rtSpMSpMSpGEMM and cusparseSpGEMM, are the same
// program with "cusparse" replaced by "rtSpMSpM". Tuning options and the other
// algorithms are described in docs/ADVANCED.md.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <cusparse.h>
#include "rtSpMSpM.h"
#include "hostUtils.h"   // loadMatrix (Matrix Market -> CSR), validateCsrAgainstCsr

static double nowSeconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A CSR matrix in GPU memory with its cuSPARSE descriptor
struct DeviceCsr {
    int rows = 0, cols = 0;
    long long nnz = 0;
    int* rowOffsets = nullptr;
    int* colIndices = nullptr;
    float* values = nullptr;
    cusparseSpMatDescr_t descr = nullptr;

    void upload(const HostCsr& m) {
        rows = m.rows; cols = m.cols; nnz = m.nnz();
        cudaMalloc(&rowOffsets, (rows + 1) * sizeof(int));
        cudaMalloc(&colIndices, std::max(nnz, 1LL) * sizeof(int));
        cudaMalloc(&values, std::max(nnz, 1LL) * sizeof(float));
        cudaMemcpy(rowOffsets, m.rowOffsets.data(), (rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(colIndices, m.colIndices.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(values, m.values.data(), nnz * sizeof(float), cudaMemcpyHostToDevice);
        cusparseCreateCsr(&descr, rows, cols, nnz, rowOffsets, colIndices, values,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    }
    HostCsr download() const {
        HostCsr h;
        h.rows = rows; h.cols = cols;
        h.rowOffsets.resize(rows + 1); h.colIndices.resize(nnz); h.values.resize(nnz);
        cudaMemcpy(h.rowOffsets.data(), rowOffsets, (rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h.colIndices.data(), colIndices, nnz * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h.values.data(), values, nnz * sizeof(float), cudaMemcpyDeviceToHost);
        return h;
    }
    void release() {
        if (descr) cusparseDestroySpMat(descr);
        cudaFree(rowOffsets); cudaFree(colIndices); cudaFree(values);
    }
};

// C = A * B with rtSpMSpM. Returns the status; *seconds = workEstimation + compute.
static cusparseStatus_t rtSpMSpMSpGEMM(const DeviceCsr& A, const DeviceCsr& B, DeviceCsr& C, double* seconds) {
    const float alpha = 1.0f, beta = 0.0f;
    const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    rtSpMSpMHandle_t handle;
    cusparseStatus_t st = rtSpMSpMCreate(&handle);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    C.rows = A.rows; C.cols = B.cols;
    cudaMalloc(&C.rowOffsets, (C.rows + 1) * sizeof(int));
    cusparseCreateCsr(&C.descr, C.rows, C.cols, 0, C.rowOffsets, nullptr, nullptr,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    rtSpMSpMSpGEMMDescr_t spgemmDesc;
    rtSpMSpM_createDescr(&spgemmDesc);
    size_t bufferSize1 = 0, bufferSize2 = 0;
    void *dBuffer1 = nullptr, *dBuffer2 = nullptr;

    cudaDeviceSynchronize();
    const double t0 = nowSeconds();
    // Work estimation: ask for the buffer size, then run (pass 1 on RT cores)
    st = rtSpMSpM_workEstimation(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                 CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, nullptr);
    cudaMalloc(&dBuffer1, bufferSize1);
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = rtSpMSpM_workEstimation(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                     CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1);
    // Compute: ask for the buffer size, then run (pass 2 on RT cores)
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = rtSpMSpM_compute(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                              CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, nullptr);
    cudaMalloc(&dBuffer2, bufferSize2);
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = rtSpMSpM_compute(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                              CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2);
    cudaDeviceSynchronize();
    *seconds = nowSeconds() - t0;

    // Allocate C at its exact size and copy the result into it
    if (st == CUSPARSE_STATUS_SUCCESS) {
        int64_t rows, cols, nnz;
        rtSpMSpMSpMatGetSize(C.descr, &rows, &cols, &nnz);
        C.nnz = nnz;
        cudaMalloc(&C.colIndices, std::max<int64_t>(nnz, 1) * sizeof(int));
        cudaMalloc(&C.values, std::max<int64_t>(nnz, 1) * sizeof(float));
        cusparseCsrSetPointers(C.descr, C.rowOffsets, C.colIndices, C.values);
        st = rtSpMSpM_copy(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                           CUSPARSE_SPGEMM_DEFAULT, spgemmDesc);
    }
    rtSpMSpM_destroyDescr(spgemmDesc);
    cudaFree(dBuffer1);
    cudaFree(dBuffer2);
    rtSpMSpMDestroy(handle);
    return st;
}

// C = A * B with cuSPARSE: the same sequence as above
static cusparseStatus_t cusparseSpGEMM(const DeviceCsr& A, const DeviceCsr& B, DeviceCsr& C, double* seconds) {
    const float alpha = 1.0f, beta = 0.0f;
    const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseHandle_t handle;
    cusparseStatus_t st = cusparseCreate(&handle);
    if (st != CUSPARSE_STATUS_SUCCESS) return st;
    C.rows = A.rows; C.cols = B.cols;
    cudaMalloc(&C.rowOffsets, (C.rows + 1) * sizeof(int));
    cusparseCreateCsr(&C.descr, C.rows, C.cols, 0, C.rowOffsets, nullptr, nullptr,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseSpGEMMDescr_t spgemmDesc;
    cusparseSpGEMM_createDescr(&spgemmDesc);
    size_t bufferSize1 = 0, bufferSize2 = 0;
    void *dBuffer1 = nullptr, *dBuffer2 = nullptr;

    cudaDeviceSynchronize();
    const double t0 = nowSeconds();
    st = cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                       CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, nullptr);
    cudaMalloc(&dBuffer1, bufferSize1);
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = cusparseSpGEMM_workEstimation(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                           CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1);
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = cusparseSpGEMM_compute(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                    CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, nullptr);
    cudaMalloc(&dBuffer2, bufferSize2);
    if (st == CUSPARSE_STATUS_SUCCESS)
        st = cusparseSpGEMM_compute(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                    CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2);
    cudaDeviceSynchronize();
    *seconds = nowSeconds() - t0;

    if (st == CUSPARSE_STATUS_SUCCESS) {
        int64_t rows, cols, nnz;
        cusparseSpMatGetSize(C.descr, &rows, &cols, &nnz);
        C.nnz = nnz;
        cudaMalloc(&C.colIndices, std::max<int64_t>(nnz, 1) * sizeof(int));
        cudaMalloc(&C.values, std::max<int64_t>(nnz, 1) * sizeof(float));
        cusparseCsrSetPointers(C.descr, C.rowOffsets, C.colIndices, C.values);
        st = cusparseSpGEMM_copy(handle, op, op, &alpha, A.descr, B.descr, &beta, C.descr, CUDA_R_32F,
                                 CUSPARSE_SPGEMM_DEFAULT, spgemmDesc);
    }
    cusparseSpGEMM_destroyDescr(spgemmDesc);
    cudaFree(dBuffer1);
    cudaFree(dBuffer2);
    cusparseDestroy(handle);
    return st;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s A.mtx [B.mtx]\n  C = A * B on RT cores (B defaults to A), "
                             "checked against cuSPARSE.\n", argv[0]);
        return 2;
    }
    // 1. Load the matrices and copy them to the GPU
    const HostCsr hA = loadMatrix(argv[1]);
    const HostCsr hB = (argc > 2) ? loadMatrix(argv[2]) : hA;
    if (hA.cols != hB.rows) {
        std::fprintf(stderr, "Error: A is %dx%d but B is %dx%d\n", hA.rows, hA.cols, hB.rows, hB.cols);
        return 2;
    }
    DeviceCsr A, B, C, C_cu;
    A.upload(hA);
    B.upload(hB);

    // 2. Multiply with rtSpMSpM and with cuSPARSE
    double timeRT = 0, timeCu = 0;
    const cusparseStatus_t rtStatus = rtSpMSpMSpGEMM(A, B, C, &timeRT);
    if (rtStatus != CUSPARSE_STATUS_SUCCESS) {
        std::fprintf(stderr, "Error: rtSpMSpM failed: %s\n", cusparseGetErrorString(rtStatus));
        return 1;
    }
    const cusparseStatus_t cuStatus = cusparseSpGEMM(A, B, C_cu, &timeCu);
    if (cuStatus != CUSPARSE_STATUS_SUCCESS) {
        std::fprintf(stderr, "Error: cuSPARSE failed: %s\n", cusparseGetErrorString(cuStatus));
        return 1;
    }

    // 3. Compare every entry (relative tolerance 1e-4: fp32 sums in a different
    //    order differ slightly)
    const HostCsr result = C.download(), reference = C_cu.download();
    const ValidationResult check = validateCsrAgainstCsr(result, reference, 1e-4);
    const bool passed = check.passed() && result.nnz() == reference.nnz();
    std::printf("C = A * B: %d x %d, nnz %lld (cuSPARSE %lld)\n", result.rows, result.cols, result.nnz(),
                reference.nnz());
    std::printf("Compared %lld entries: %lld mismatched, %lld missing, %lld extra; max relative error %.3g\n",
                check.compared, check.mismatched, check.missing, check.extra, check.maxRelErr);
    std::printf(passed ? "\nSUCCESS: OptiX RT Cores matched cuSPARSE SpGEMM!\n"
                       : "\nFAILURE: rtSpMSpM and cuSPARSE differ.\n");
    std::printf("rtSpMSpM time, cuSPARSE time, speedup\n%g, %g, %g\n", timeRT, timeCu, timeCu / timeRT);

    A.release(); B.release(); C.release(); C_cu.release();
    return passed ? 0 : 1;
}
