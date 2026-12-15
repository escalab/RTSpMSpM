// Benchmark/experiment driver for every rtSpMSpM algorithm and option (the
// full driver of Rev 3-10). For normal use see main.cpp; this tool is what
// `make bench_modes` runs. Options are listed in docs/ADVANCED.md.
//   ./rtSpMSpM_modes A.mtx B.mtx [twopass|twopass_fused|twopass_bsearch|auto|hash|direct|expand]
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <climits>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <map>
#include <cmath>
#include <algorithm>
#include <chrono>
#include "rtSpMSpM.h"
#include "hostUtils.h"   // loadCSRFile (Matrix Market -> CSR), spgemmNnzUpperBound

static double wallSeconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <matrixA.mtx> <matrixB.mtx> [twopass|twopass_fused|twopass_bsearch|auto|hash|direct|expand]\n"
                  << "  twopass (default) RT symbolic pass counts exact nnz(C) per row, then a numeric pass\n"
                  << "          writes every product into its exact CSR slot (O(1) rank lookup, row split on, not fused)\n"
                  << "  twopass_fused    same, but pass 1 also accumulates values (RTSPMSPM_FUSED=on)\n"
                  << "  twopass_bsearch  same as twopass, with Rev 6's binary search in pass 2\n"
                  << "  auto   single pass: hash table, or direct-indexed when that needs no more memory\n"
                  << "  hash   force the atomic hash table\n"
                  << "  direct force the direct-indexed table (rows x cols slots)\n"
                  << "  expand expand-sort-reduce: no atomics, sort + reduce on the GPU\n"
                  << "Library options (defaults): RTSPMSPM_FUSED=off|auto|on, RTSPMSPM_SPLIT=256, RTSPMSPM_GROUP=16,\n"
                  << "  RTSPMSPM_RAYSORT=off, RTSPMSPM_TMAX=off, RTSPMSPM_GAS=reuse|refit|rebuild (RTSPMSPM_REFIT_MIN=0.5).\n"
                  << "Bench only: RTSPMSPM_BENCH_WARMUP=1, RTSPMSPM_BENCH_DROP=p. See docs/ADVANCED.md.\n"
                  << "Set RTSPMSPM_PROFILE=1 to print a per-step time breakdown from the library.\n";
        return -1;
    }
    const std::string mode = (argc > 3) ? argv[3] : "twopass";
    if (mode != "auto" && mode != "hash" && mode != "direct" && mode != "expand" && mode != "twopass" &&
        mode != "twopass_bsearch" && mode != "twopass_fused") {
        std::cerr << "Error: unknown mode '" << mode << "'\n";
        return -1;
    }

    // 1. Parse and load host data from files
    int A_rows, A_cols, A_nnz, longest_A_row;
    std::vector<int> hA_row_offsets, hA_col_indices;
    std::vector<float> hA_values;
    longest_A_row = loadCSRFile(argv[1], A_rows, A_cols, A_nnz, hA_row_offsets, hA_col_indices, hA_values);
    
    int B_rows, B_cols, B_nnz, longest_B_row;
    std::vector<int> hB_row_offsets, hB_col_indices;
    std::vector<float> hB_values;
    longest_B_row = loadCSRFile(argv[2], B_rows, B_cols, B_nnz, hB_row_offsets, hB_col_indices, hB_values);
    (void)longest_A_row; (void)longest_B_row;
    // Benchmark options for GAS reuse/refit (Rev 10):
    //   RTSPMSPM_BENCH_WARMUP=1  run one untimed call first (with the full B), so the
    //                            timed call can reuse or refit its GAS (RTSPMSPM_GAS=reuse)
    //   RTSPMSPM_BENCH_DROP=p    the timed call and cuSPARSE use B with a fixed
    //                            pseudo-random fraction p of its entries removed (a
    //                            subset of the warm-up B, as in iterations where C gets sparser)
    const char* warmEnv = std::getenv("RTSPMSPM_BENCH_WARMUP");
    const bool warmup = warmEnv != nullptr && warmEnv[0] != '\0' && warmEnv[0] != '0';
    const double dropFrac = std::getenv("RTSPMSPM_BENCH_DROP") ? std::atof(std::getenv("RTSPMSPM_BENCH_DROP")) : 0.0;
    std::vector<int> hBw_row_offsets = hB_row_offsets, hBw_col_indices = hB_col_indices;   // full B (warm-up)
    std::vector<float> hBw_values = hB_values;
    const int Bw_nnz = B_nnz;
    if (dropFrac > 0.0) {
        std::vector<int> off(B_rows + 1, 0), cols;
        std::vector<float> vals;
        for (int k = 0; k < B_rows; ++k) {
            for (int q = hB_row_offsets[k]; q < hB_row_offsets[k + 1]; ++q) {
                const double u = static_cast<double>(rtSpMSpMMix(static_cast<unsigned long long>(q) + 1) >> 11) / 9007199254740992.0;
                if (u < dropFrac) continue;
                cols.push_back(hB_col_indices[q]);
                vals.push_back(hB_values[q]);
            }
            off[k + 1] = static_cast<int>(cols.size());
        }
        std::cout << "Benchmark: timed call uses B with " << cols.size() << " of " << B_nnz
                  << " entries (RTSPMSPM_BENCH_DROP=" << dropFrac << ")\n";
        hB_row_offsets.swap(off); hB_col_indices.swap(cols); hB_values.swap(vals);
        B_nnz = static_cast<int>(hB_col_indices.size());
    }
    if (A_cols != B_rows) {
        std::cerr << "Error: A is " << A_rows << "x" << A_cols << " but B is " << B_rows << "x" << B_cols << "\n";
        return -1;
    }

    // 2. Allocate device memory and transfer CSR data to the GPU
    int *dA_row_offsets, *dA_col_indices, *dB_row_offsets, *dB_col_indices;
    float *dA_values, *dB_values;

    cudaMalloc(&dA_row_offsets, (A_rows + 1) * sizeof(int));
    cudaMalloc(&dA_col_indices, A_nnz * sizeof(int));
    cudaMalloc(&dA_values, A_nnz * sizeof(float));
    cudaMemcpy(dA_row_offsets, hA_row_offsets.data(), (A_rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dA_col_indices, hA_col_indices.data(), A_nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dA_values, hA_values.data(), A_nnz * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&dB_row_offsets, (B_rows + 1) * sizeof(int));
    cudaMalloc(&dB_col_indices, B_nnz * sizeof(int));
    cudaMalloc(&dB_values, B_nnz * sizeof(float));
    cudaMemcpy(dB_row_offsets, hB_row_offsets.data(), (B_rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB_col_indices, hB_col_indices.data(), B_nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dB_values, hB_values.data(), B_nnz * sizeof(float), cudaMemcpyHostToDevice);

    // Result matrix C hash table. Size it from a structural upper bound on
    // nnz(C) so the table cannot overflow, with headroom for linear probing.
    const bool twoPass = (mode == "twopass" || mode == "twopass_bsearch" || mode == "twopass_fused");
    if (mode == "twopass_bsearch") setenv("RTSPMSPM_LOOKUP", "bsearch", 1);
    if (mode == "twopass_fused") setenv("RTSPMSPM_FUSED", "on", 1);
    // (sized for the full B, so the warm-up call fits too; the same when nothing is dropped)
    long long C_nnz_bound = spgemmNnzUpperBound(A_rows, hA_row_offsets, hA_col_indices, hBw_row_offsets, B_cols);
    // Output table size for the chosen single-pass mode (never above rows x cols,
    // which cusparseCreateCsr rejects). Two-pass mode sizes C exactly instead.
    const long long C_full = (long long)A_rows * B_cols;
    long long C_table_size = 0;
    if (mode == "auto") {
        C_table_size = rtSpMSpMHashTableSize(C_nnz_bound, A_rows, B_cols);
    } else if (mode == "hash") {
        C_table_size = std::min(C_nnz_bound + C_nnz_bound / 2 + 1, C_full - 1);
        if (C_table_size <= C_nnz_bound) {
            std::cerr << "Error: hash mode needs more slots than the bound (" << C_nnz_bound
                      << ") but at most rows*cols-1 (" << C_full - 1 << ")\n";
            return -1;
        }
    } else if (mode == "direct") {
        C_table_size = C_full;
    } else if (mode == "expand") {   // the table only holds the compacted result
        C_table_size = std::max(1LL, C_nnz_bound);
    }
    if (!twoPass && (C_table_size <= 0 || C_table_size > (long long)UINT_MAX)) {
        std::cerr << "Error: output table of " << C_table_size << " slots is out of range [1, 2^32-1]\n";
        return -1;
    }
    const bool useExpand = (mode == "expand");
    const char* modeName = twoPass ? "two-pass (symbolic + numeric)"
                         : useExpand ? "expand (sort + reduce)"
                         : rtSpMSpMIsDirect(C_table_size, A_rows, B_cols) ? "direct-indexed" : "hash";
    if (twoPass)
        std::cout << "Mode " << modeName << "; nnz(C) will be counted exactly (upper bound " << C_nnz_bound << ").\n";
    else
        std::cout << "Expecting at most " << C_nnz_bound << " result elements; mode " << modeName
                  << ", output table size " << C_table_size << ".\n";

    // C's arrays. Single-pass modes: an output table of C_table_size slots.
    // Two-pass mode: CSR, row offsets now, columns and values once nnz(C) is known.
    int *dC_hash_rows = nullptr, *dC_hash_cols = nullptr;
    float *dC_hash_vals = nullptr;
    if (twoPass) {
        cudaMalloc(&dC_hash_rows, (A_rows + 1) * sizeof(int));
    } else {
        cudaMalloc(&dC_hash_rows, C_table_size * sizeof(int));
        cudaMalloc(&dC_hash_cols, C_table_size * sizeof(int));
        cudaMalloc(&dC_hash_vals, C_table_size * sizeof(float));
        // (rtSpMSpM initializes the table itself.)
    }

    // 3. Initialize the Custom RTSpMSpM Handle
    // This replaces standard cusparseCreate to set up the OptiX underlying hardware
    rtSpMSpMHandle_t handle = nullptr;
    if (rtSpMSpMCreate(&handle) != CUSPARSE_STATUS_SUCCESS) {
        std::cerr << "Error: rtSpMSpMCreate failed\n";
        return -1;
    }

    // 4. Create standard sparse matrix descriptors using cuSPARSE structures
    cusparseSpMatDescr_t matA, matB, matC = nullptr;
    cusparseStatus_t descStatus[3] = {CUSPARSE_STATUS_SUCCESS, CUSPARSE_STATUS_SUCCESS, CUSPARSE_STATUS_SUCCESS};
    descStatus[0] = cusparseCreateCsr(&matA, A_rows, A_cols, A_nnz, dA_row_offsets, dA_col_indices, dA_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    descStatus[1] = cusparseCreateCsr(&matB, B_rows, B_cols, B_nnz, dB_row_offsets, dB_col_indices, dB_values,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    if (!twoPass)   // Pass the output table arrays via the descriptor
        descStatus[2] = cusparseCreateCsr(&matC, A_rows, B_cols, C_table_size, dC_hash_rows, dC_hash_cols, dC_hash_vals,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    for (int m = 0; m < 3; ++m) {
        if (descStatus[m] != CUSPARSE_STATUS_SUCCESS) {
            std::cerr << "Error: cusparseCreateCsr for matrix " << "ABC"[m] << " failed: "
                      << cusparseGetErrorString(descStatus[m]) << "\n";
            return -1;
        }
    }

    // 5. Execute the Ray Tracing-assisted SpMSpM
    float alpha = 1.0f;
    float beta = 0.0f;
    if (warmup) {
        // Untimed call with the full B (its GAS stays in the handle with RTSPMSPM_GAS=reuse)
        int *dBw_off, *dBw_cols; float* dBw_vals;
        cudaMalloc(&dBw_off, (B_rows + 1) * sizeof(int));
        cudaMalloc(&dBw_cols, std::max(Bw_nnz, 1) * sizeof(int));
        cudaMalloc(&dBw_vals, std::max(Bw_nnz, 1) * sizeof(float));
        cudaMemcpy(dBw_off, hBw_row_offsets.data(), (B_rows + 1) * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dBw_cols, hBw_col_indices.data(), Bw_nnz * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(dBw_vals, hBw_values.data(), Bw_nnz * sizeof(float), cudaMemcpyHostToDevice);
        cusparseSpMatDescr_t matBw;
        cusparseCreateCsr(&matBw, B_rows, B_cols, Bw_nnz, dBw_off, dBw_cols, dBw_vals,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        cusparseStatus_t ws;
        double t0 = wallSeconds();
        if (twoPass) {   // work estimation only: it builds (and keeps) B's GAS
            cusparseSpMatDescr_t matCw;
            cusparseCreateCsr(&matCw, A_rows, B_cols, 0, nullptr, nullptr, nullptr, CUSPARSE_INDEX_32I,
                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
            rtSpMSpMSpGEMMDescr_t dw;
            rtSpMSpM_createDescr(&dw);
            size_t sz = 0;
            void* buf = nullptr;
            rtSpMSpM_workEstimation(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha,
                                    matA, matBw, &beta, matCw, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, dw, &sz, nullptr);
            cudaMalloc(&buf, sz);
            ws = rtSpMSpM_workEstimation(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         &alpha, matA, matBw, &beta, matCw, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, dw,
                                         &sz, buf);
            cudaDeviceSynchronize();
            rtSpMSpM_destroyDescr(dw);
            cusparseDestroySpMat(matCw);
            cudaFree(buf);
        } else {
            ws = rtSpMSpM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA,
                          matBw, &beta, matC, CUDA_R_32F, useExpand ? RTSPMSPM_ALG_EXPAND : RTSPMSPM_ALG_DEFAULT,
                          nullptr);
            cudaDeviceSynchronize();
        }
        std::cout << "Warm-up call (full B, untimed): " << cusparseGetErrorString(ws) << ", "
                  << wallSeconds() - t0 << " s\n";
        cusparseDestroySpMat(matBw);
        cudaFree(dBw_off); cudaFree(dBw_cols); cudaFree(dBw_vals);
    }
    // Wall-clock timing with the device idle before and after, so both
    // measurements include all GPU work they issue.
    cusparseStatus_t rtStatus = CUSPARSE_STATUS_SUCCESS;
    double timeRTSpMSpM = 0, timeEstimate = 0, timeCompute = 0;
    int64_t rtNnzC = -1;
    std::vector<int> final_C_rows;
    std::vector<int> final_C_cols;
    std::vector<float> final_C_vals;

    if (twoPass) {
        // Same sequence as cuSPARSE SpGEMM: workEstimation, compute (each with a
        // size query first), get the size, allocate C, copy
        const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
        cusparseCreateCsr(&matC, A_rows, B_cols, 0, dC_hash_rows, nullptr, nullptr, CUSPARSE_INDEX_32I,
                          CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
        rtSpMSpMSpGEMMDescr_t spgemmDesc;
        rtSpMSpM_createDescr(&spgemmDesc);
        size_t bufferSize1 = 0, bufferSize2 = 0;
        void *dBuffer1 = nullptr, *dBuffer2 = nullptr;
        // Pass 1: exact nnz(C) and row offsets from the RT symbolic pass
        cudaDeviceSynchronize();
        double t0 = wallSeconds();
        rtStatus = rtSpMSpM_workEstimation(handle, op, op, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                                           CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, nullptr);
        cudaMalloc(&dBuffer1, bufferSize1);
        if (rtStatus == CUSPARSE_STATUS_SUCCESS)
            rtStatus = rtSpMSpM_workEstimation(handle, op, op, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                                               CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1);
        cudaDeviceSynchronize();
        timeEstimate = wallSeconds() - t0;
        if (rtStatus == CUSPARSE_STATUS_SUCCESS) {
            // Pass 2: values into their exact CSR slots
            t0 = wallSeconds();
            rtStatus = rtSpMSpM_compute(handle, op, op, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                                        CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, nullptr);
            cudaMalloc(&dBuffer2, bufferSize2);
            if (rtStatus == CUSPARSE_STATUS_SUCCESS)
                rtStatus = rtSpMSpM_compute(handle, op, op, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                                            CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2);
            cudaDeviceSynchronize();
            timeCompute = wallSeconds() - t0;
        }
        if (rtStatus == CUSPARSE_STATUS_SUCCESS) {
            // Allocate C exactly and copy (not timed, like cuSPARSE's below)
            int64_t r_, c_;
            rtSpMSpMSpMatGetSize(matC, &r_, &c_, &rtNnzC);
            std::cout << "Work estimation: exact nnz(C) = " << rtNnzC << "\n";
            cudaMalloc(&dC_hash_cols, std::max<int64_t>(rtNnzC, 1) * sizeof(int));
            cudaMalloc(&dC_hash_vals, std::max<int64_t>(rtNnzC, 1) * sizeof(float));
            cusparseCsrSetPointers(matC, dC_hash_rows, dC_hash_cols, dC_hash_vals);
            rtStatus = rtSpMSpM_copy(handle, op, op, &alpha, matA, matB, &beta, matC, CUDA_R_32F,
                                     CUSPARSE_SPGEMM_DEFAULT, spgemmDesc);
        }
        rtSpMSpM_destroyDescr(spgemmDesc);
        cudaFree(dBuffer1);
        cudaFree(dBuffer2);
        timeRTSpMSpM = timeEstimate + timeCompute;
        if (rtStatus != CUSPARSE_STATUS_SUCCESS) {
            std::cerr << "Error: two-pass rtSpMSpM returned " << cusparseGetErrorString(rtStatus) << "\n";
        } else {
            // 6. Fetch C (real CSR) and list its non-zero entries
            std::vector<int> off(A_rows + 1), cols(rtNnzC);
            std::vector<float> vals(rtNnzC);
            cudaMemcpy(off.data(), dC_hash_rows, (A_rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(cols.data(), dC_hash_cols, rtNnzC * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(vals.data(), dC_hash_vals, rtNnzC * sizeof(float), cudaMemcpyDeviceToHost);
            bool sorted = true;
            for (int i = 0; i < A_rows; ++i)
                for (int j = off[i]; j < off[i + 1]; ++j) {
                    if (j > off[i] && cols[j] <= cols[j - 1]) sorted = false;
                    if (vals[j] != 0.0f) {
                        final_C_rows.push_back(i);
                        final_C_cols.push_back(cols[j]);
                        final_C_vals.push_back(vals[j]);
                    }
                }
            std::cout << "C is CSR with " << (sorted ? "strictly increasing" : "UNSORTED OR REPEATED")
                      << " columns in every row\n";
            if (!sorted) rtStatus = CUSPARSE_STATUS_INTERNAL_ERROR;
        }
    } else {
        cudaDeviceSynchronize();
        double startRTSpMSpM = wallSeconds();
        rtStatus = rtSpMSpM(
            handle,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC,
            CUDA_R_32F, useExpand ? RTSPMSPM_ALG_EXPAND : RTSPMSPM_ALG_DEFAULT, nullptr
        );
        cudaDeviceSynchronize();
        timeRTSpMSpM = wallSeconds() - startRTSpMSpM;
        if (rtStatus != CUSPARSE_STATUS_SUCCESS) {
            std::cerr << "Error: rtSpMSpM returned " << cusparseGetErrorString(rtStatus) << "\n";
        }
        // 6. Fetch the output table and keep its non-empty slots
        std::vector<int> hC_hash_rows(C_table_size);
        std::vector<int> hC_hash_cols(C_table_size);
        std::vector<float> hC_hash_vals(C_table_size);
        cudaMemcpy(hC_hash_rows.data(), dC_hash_rows, C_table_size * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hC_hash_cols.data(), dC_hash_cols, C_table_size * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(hC_hash_vals.data(), dC_hash_vals, C_table_size * sizeof(float), cudaMemcpyDeviceToHost);
        for (long long i = 0; i < C_table_size; ++i) {
            if (hC_hash_rows[i] != -1 && hC_hash_vals[i] != 0.0f) {
                final_C_rows.push_back(hC_hash_rows[i]);
                final_C_cols.push_back(hC_hash_cols[i]);
                final_C_vals.push_back(hC_hash_vals[i]);
            }
        }
    }

    std::cout << "\n--- SpMSpM Result Matrix C (Compacted COO) ---\n";
    std::cout << "Valid Non-Zero Count: " << final_C_vals.size() << "\n";
    std::cout << "Matrix Values: ";
//    for (int i = 0;i<final_C_vals.size();i++) {
//        std::cout << "\n" << final_C_rows[i] <<"," << final_C_cols[i] << ":" << final_C_vals[i];
//    }
    std::cout << "\n------------------------------\n";
// --- 8. cuSPARSE Ground Truth Comparison ---
    std::cout << "\n--- Running cuSPARSE SpGEMM for Validation ---\n";

    // Initialize standard cuSPARSE context
    cusparseHandle_t cuHandle;
    cusparseCreate(&cuHandle);

    // Create an empty descriptor for the cuSPARSE output matrix
    cusparseSpMatDescr_t matC_cu;
    cusparseCreateCsr(&matC_cu, A_rows, B_cols, 0,
                      nullptr, nullptr, nullptr,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);

    cusparseSpGEMMDescr_t spgemmDesc;
    cusparseSpGEMM_createDescr(&spgemmDesc);

    size_t bufferSize1 = 0, bufferSize2 = 0;
    void *dBuffer1 = nullptr, *dBuffer2 = nullptr;

    // Step 8a: Work Estimation Phase
    cudaDeviceSynchronize();
    double startCuSPARSE = wallSeconds();
    cusparseSpGEMM_workEstimation(
        cuHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC_cu,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, nullptr
    );
    cudaMalloc(&dBuffer1, bufferSize1);
    cusparseSpGEMM_workEstimation(
        cuHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC_cu,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize1, dBuffer1
    );

    // Step 8b: Compute Phase

    cusparseSpGEMM_compute(
        cuHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC_cu,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, nullptr
    );
    cudaMalloc(&dBuffer2, bufferSize2);

    cusparseSpGEMM_compute(
        cuHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC_cu,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc, &bufferSize2, dBuffer2
    );
    cudaDeviceSynchronize();
    double timeCuSPARSE = wallSeconds() - startCuSPARSE;
    // Step 8c: Extract True Dimensions and Allocate Output Buffers
    int64_t C_cu_rows, C_cu_cols, C_cu_nnz;
    cusparseSpMatGetSize(matC_cu, &C_cu_rows, &C_cu_cols, &C_cu_nnz);

    int *dC_cu_row_offsets, *dC_cu_col_indices;
    float *dC_cu_values;
    cudaMalloc(&dC_cu_row_offsets, (A_rows + 1) * sizeof(int));
    cudaMalloc(&dC_cu_col_indices, C_cu_nnz * sizeof(int));
    cudaMalloc(&dC_cu_values, C_cu_nnz * sizeof(float));

    cusparseCsrSetPointers(matC_cu, dC_cu_row_offsets, dC_cu_col_indices, dC_cu_values);

    // Step 8d: Copy Results to Pointers
    cusparseSpGEMM_copy(
        cuHandle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC_cu,
        CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, spgemmDesc
    );

    // --- 9. Coordinate-Based Validation Logic ---
    std::vector<int> hC_cu_row_offsets(A_rows + 1);
    std::vector<int> hC_cu_col_indices(C_cu_nnz);
    std::vector<float> hC_cu_values(C_cu_nnz);

    cudaMemcpy(hC_cu_row_offsets.data(), dC_cu_row_offsets, (A_rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hC_cu_col_indices.data(), dC_cu_col_indices, C_cu_nnz * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hC_cu_values.data(), dC_cu_values, C_cu_nnz * sizeof(float), cudaMemcpyDeviceToHost);

    // Compare the RT output (unordered slots) with cuSPARSE's sorted CSR.
    // Relative tolerance: fp32 sums in a different order differ by more than
    // a fixed 1e-3 when entries are large.
    const double REL_TOL = 1e-4;
    ValidationResult vr = validateCooAgainstCsr(final_C_rows, final_C_cols, final_C_vals, A_rows,
                                                hC_cu_row_offsets, hC_cu_col_indices, hC_cu_values, REL_TOL);
    long long correct_total_result_vals = 0;
    for (float v : hC_cu_values) if (v != 0) ++correct_total_result_vals;
    std::cout << "Compared " << vr.compared << " entries: " << vr.mismatched << " mismatched, "
              << vr.missing << " missing, " << vr.extra << " extra, " << vr.duplicates << " duplicate coordinates\n";
    bool passed = vr.passed();
    float max_error = static_cast<float>(vr.maxAbsErr);

    if (rtStatus != CUSPARSE_STATUS_SUCCESS) passed = false;
    if (twoPass && rtStatus == CUSPARSE_STATUS_SUCCESS) {
        // Both count structural non-zeros (entries with at least one product)
        std::cout << "Exact nnz(C): RT work estimation " << rtNnzC << ", cuSPARSE " << C_cu_nnz
                  << (rtNnzC == C_cu_nnz ? " (match)" : " (DIFFERENT)") << "\n";
        if (rtNnzC != C_cu_nnz) passed = false;
    }
    if (passed) {
        std::cout << "\nSUCCESS: OptiX RT Cores matched cuSPARSE SpGEMM!\n";
        std::cout << "Maximum floating-point deviation: " << max_error
                  << " (relative to max(1,|C|): " << vr.maxRelErr << ", tolerance " << REL_TOL << ")\n";
    } else {
        std::cout << "\nFAILED: Result matrices do not align. There should be " << correct_total_result_vals<< " values\n";
    }
    // Seconds, wall clock. RT: whole rtSpMSpM call (table init, COO expansion,
    // GAS build, launch). cuSPARSE: work estimation + compute, buffers included.
    if (twoPass)
        std::cout << "two-pass breakdown: work estimation " << timeEstimate << " s, compute " << timeCompute
                  << " s (C allocation in between not timed)\n";
    std::cout << "rtSpMSpM time, cuSPARSE time, speedup\n";
    std::cout << timeRTSpMSpM << ", " << timeCuSPARSE << ", " << timeCuSPARSE/timeRTSpMSpM <<"\n";
// 9. Cleanup Contexts and Memory
    cusparseDestroySpMat(matA);
    cusparseDestroySpMat(matB);
    if (matC) cusparseDestroySpMat(matC);
    rtSpMSpMDestroy(handle);

    cudaFree(dA_row_offsets); cudaFree(dA_col_indices); cudaFree(dA_values);
    cudaFree(dB_row_offsets); cudaFree(dB_col_indices); cudaFree(dB_values);
    cudaFree(dC_hash_rows); cudaFree(dC_hash_cols); cudaFree(dC_hash_vals);
// 10. cuSPARSE Verification Cleanup
    cusparseSpGEMM_destroyDescr(spgemmDesc); // Added the underscore
    cusparseDestroySpMat(matC_cu);
    cusparseDestroy(cuHandle);
    
    cudaFree(dBuffer1);
    cudaFree(dBuffer2);
    cudaFree(dC_cu_row_offsets);
    cudaFree(dC_cu_col_indices);
    cudaFree(dC_cu_values);
    if (passed) std::cout << "SpMSpM completed successfully using RT Cores.\n";
    return passed ? 0 : 1;
}