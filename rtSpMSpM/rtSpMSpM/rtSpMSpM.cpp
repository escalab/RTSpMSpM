#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <unistd.h>
#include "rtSpMSpM_struct.h"
#include "rtSpMSpM.h"
#include "buildSpM.h"
#include "rtSpMSpM_internal.h"
#include "rtSpMSpM_geometry.h"

typedef SbtRecord<int> RayGenSbtRecord;
typedef SbtRecord<int> MissSbtRecord;

// Sort + reduce stage of expand mode (expandReduce.cu)
extern "C" cudaError_t rtSpMSpMExpandReduce(unsigned long long* keys, float* vals, unsigned long long n,
                                            int* outRows, int* outCols, float* outVals,
                                            unsigned long long capacity, unsigned long long* outNnz);

// ---------------------------------------------------
// PTX lookup
// ---------------------------------------------------
static bool readFile(const std::string& path, std::string& out) {
    std::ifstream file(path);
    if (!file.is_open()) return false;
    std::stringstream ss;
    ss << file.rdbuf();
    out = ss.str();
    return true;
}

static bool loadPtx(std::string& ptx) {
    std::vector<std::string> candidates;
    if (const char* env = std::getenv("RTSPMSPM_PTX")) candidates.push_back(env);

    char exePath[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (len > 0) {
        exePath[len] = '\0';
        std::string dir(exePath);
        size_t slash = dir.find_last_of('/');
        if (slash != std::string::npos) candidates.push_back(dir.substr(0, slash) + "/shaders.ptx");
    }
    candidates.push_back("shaders.ptx");

    for (const auto& path : candidates) {
        if (readFile(path, ptx)) return true;
    }
    std::cerr << "rtSpMSpM: cannot open shaders.ptx. Tried:";
    for (const auto& path : candidates) std::cerr << " " << path;
    std::cerr << "\n(Set RTSPMSPM_PTX to the file's path.)\n";
    return false;
}

// ---------------------------------------------------
// Create & Destroy API
// ---------------------------------------------------

static cusparseStatus_t createImpl(rtSpMSpMContext* h) {
    // 1. Initialize CUDA and OptiX API
    RT_CUDA_CHECK(cudaFree(0), CUSPARSE_STATUS_INTERNAL_ERROR);
    RT_OPTIX_CHECK(optixInit(), CUSPARSE_STATUS_INTERNAL_ERROR);

    OptixDeviceContextOptions contextOptions = {};
    RT_OPTIX_CHECK(optixDeviceContextCreate(0, &contextOptions, &h->optixContext),
                   CUSPARSE_STATUS_INTERNAL_ERROR);
    OptixDeviceContext ctx = h->optixContext;

    // 2. Load the PTX compiled shaders
    std::string ptx;
    if (!loadPtx(ptx)) return CUSPARSE_STATUS_INTERNAL_ERROR;

    // 3. Compile the Module
    OptixModuleCompileOptions moduleCompileOptions = {};
    moduleCompileOptions.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    moduleCompileOptions.optLevel         = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleCompileOptions.debugLevel       = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipelineCompileOptions = {};
    pipelineCompileOptions.usesMotionBlur        = false;
    pipelineCompileOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipelineCompileOptions.numPayloadValues      = 4;   // row, value, expand-mode slot base (2 words)
    pipelineCompileOptions.numAttributeValues    = 2;
    pipelineCompileOptions.exceptionFlags        = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineCompileOptions.pipelineLaunchParamsVariableName = "params";

    char log[2048];
    size_t sizeof_log = sizeof(log);
    if (optixModuleCreate(ctx, &moduleCompileOptions, &pipelineCompileOptions, ptx.c_str(), ptx.size(),
                          log, &sizeof_log, &h->optixModule) != OPTIX_SUCCESS) {
        std::cerr << "rtSpMSpM: module creation failed: " << log << "\n";
        return CUSPARSE_STATUS_INTERNAL_ERROR;
    }

    // 4. Create Program Groups
    OptixProgramGroupOptions pgOptions = {};
    OptixProgramGroupDesc pgDesc[3] = {};
    pgDesc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pgDesc[0].raygen.module = h->optixModule;
    pgDesc[0].raygen.entryFunctionName = "__raygen__spmspm";

    pgDesc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pgDesc[1].miss.module = h->optixModule;
    pgDesc[1].miss.entryFunctionName = "__miss__spmspm";

    pgDesc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pgDesc[2].hitgroup.moduleAH = h->optixModule;
    pgDesc[2].hitgroup.entryFunctionNameAH = "__anyhit__spmspm";

    sizeof_log = sizeof(log);
    if (optixProgramGroupCreate(ctx, pgDesc, 3, &pgOptions, log, &sizeof_log, h->programGroups) != OPTIX_SUCCESS) {
        std::cerr << "rtSpMSpM: program group creation failed: " << log << "\n";
        return CUSPARSE_STATUS_INTERNAL_ERROR;
    }

    // 5. Link Pipeline
    OptixPipelineLinkOptions pipelineLinkOptions = {};
    pipelineLinkOptions.maxTraceDepth = 1;
    sizeof_log = sizeof(log);
    if (optixPipelineCreate(ctx, &pipelineCompileOptions, &pipelineLinkOptions, h->programGroups, 3,
                            log, &sizeof_log, &h->optixPipeline) != OPTIX_SUCCESS) {
        std::cerr << "rtSpMSpM: pipeline linking failed: " << log << "\n";
        return CUSPARSE_STATUS_INTERNAL_ERROR;
    }

    // Allocate 2KB of stack space per ray to prevent overflow during optixTrace
    RT_OPTIX_CHECK(optixPipelineSetStackSize(
        h->optixPipeline,
        2048, // directCallableStackSizeFromTraversal
        2048, // directCallableStackSizeFromState
        2048, // continuationStackSize
        1     // maxTraversableGraphDepth (single GAS)
    ), CUSPARSE_STATUS_INTERNAL_ERROR);

    // 6. Set up Shader Binding Table (SBT)
    RayGenSbtRecord rgRecord;
    RT_OPTIX_CHECK(optixSbtRecordPackHeader(h->programGroups[0], &rgRecord), CUSPARSE_STATUS_INTERNAL_ERROR);
    RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&h->sbt.raygenRecord), sizeof(RayGenSbtRecord)),
                  CUSPARSE_STATUS_ALLOC_FAILED);
    cudaMemcpy(reinterpret_cast<void*>(h->sbt.raygenRecord), &rgRecord, sizeof(RayGenSbtRecord), cudaMemcpyHostToDevice);

    MissSbtRecord msRecord;
    RT_OPTIX_CHECK(optixSbtRecordPackHeader(h->programGroups[1], &msRecord), CUSPARSE_STATUS_INTERNAL_ERROR);
    RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&h->sbt.missRecordBase), sizeof(MissSbtRecord)),
                  CUSPARSE_STATUS_ALLOC_FAILED);
    cudaMemcpy(reinterpret_cast<void*>(h->sbt.missRecordBase), &msRecord, sizeof(MissSbtRecord), cudaMemcpyHostToDevice);

    HitGroupSbtRecord hgRecord = {};
    RT_OPTIX_CHECK(optixSbtRecordPackHeader(h->programGroups[2], &hgRecord), CUSPARSE_STATUS_INTERNAL_ERROR);
    RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&h->sbt.hitgroupRecordBase), sizeof(HitGroupSbtRecord)),
                  CUSPARSE_STATUS_ALLOC_FAILED);
    cudaMemcpy(reinterpret_cast<void*>(h->sbt.hitgroupRecordBase), &hgRecord, sizeof(HitGroupSbtRecord), cudaMemcpyHostToDevice);

    h->sbt.missRecordStrideInBytes     = sizeof(MissSbtRecord);
    h->sbt.missRecordCount             = 1;
    h->sbt.hitgroupRecordStrideInBytes = sizeof(HitGroupSbtRecord);
    h->sbt.hitgroupRecordCount         = 1;

    RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&h->d_overflowCount), sizeof(unsigned int)),
                  CUSPARSE_STATUS_ALLOC_FAILED);
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpMCreate(rtSpMSpMHandle_t* handle) {
    if (handle == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    rtSpMSpMContext* h = new rtSpMSpMContext();   // value-initialized: all members zero
    cusparseStatus_t status = createImpl(h);
    if (status != CUSPARSE_STATUS_SUCCESS) {
        rtSpMSpMDestroy(h);
        *handle = nullptr;
        return status;
    }
    *handle = h;
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" long long rtSpMSpMHashTableSize(long long maxNnzC, long long rows, long long cols) {
    return rtSpMSpMChooseTableSize(maxNnzC, rows, cols);
}

// ---------------------------------------------------
// SpMSpM Execution Call
// ---------------------------------------------------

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
    void* /*externalBuffer*/
) {
    if (handle == nullptr || alpha == nullptr || beta == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;

    // 0. Check the arguments we do not implement instead of silently ignoring them
    if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB != CUSPARSE_OPERATION_NON_TRANSPOSE) {
        std::cerr << "rtSpMSpM: only non-transposed A and B are supported\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (computeType != CUDA_R_32F) {
        std::cerr << "rtSpMSpM: only CUDA_R_32F compute type is supported\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    if (algorithm != RTSPMSPM_ALG_DEFAULT && algorithm != RTSPMSPM_ALG_EXPAND) {
        std::cerr << "rtSpMSpM: unknown algorithm " << algorithm << "\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }
    const bool expand = (algorithm == RTSPMSPM_ALG_EXPAND);
    const float alphaVal = *static_cast<const float*>(alpha);   // host pointer, as cuSPARSE's default mode
    const float betaVal  = *static_cast<const float*>(beta);
    if (betaVal != 0.0f) {
        std::cerr << "rtSpMSpM: beta != 0 is not supported (C is overwritten)\n";
        return CUSPARSE_STATUS_NOT_SUPPORTED;
    }

    PROFILE_BEGIN();

    // 1. Unpack Descriptors
    int64_t A_rows, A_cols, A_nnz, B_rows, B_cols, B_nnz, C_rows, C_cols, C_nnz;
    void *dA_row_offsets_void, *dA_col_indices_void, *dA_values_void;
    void *dB_row_offsets_void, *dB_col_indices_void, *dB_values_void;
    void *dC_rows_void, *dC_cols_void, *dC_values_void;
    cusparseIndexType_t rowType[3], colType[3];
    cusparseIndexBase_t idxBase[3];
    cudaDataType valType[3];
    if (cusparseCsrGet(matA, &A_rows, &A_cols, &A_nnz, &dA_row_offsets_void, &dA_col_indices_void, &dA_values_void,
                       &rowType[0], &colType[0], &idxBase[0], &valType[0]) != CUSPARSE_STATUS_SUCCESS ||
        cusparseCsrGet(matB, &B_rows, &B_cols, &B_nnz, &dB_row_offsets_void, &dB_col_indices_void, &dB_values_void,
                       &rowType[1], &colType[1], &idxBase[1], &valType[1]) != CUSPARSE_STATUS_SUCCESS ||
        cusparseCsrGet(matC, &C_rows, &C_cols, &C_nnz, &dC_rows_void, &dC_cols_void, &dC_values_void,
                       &rowType[2], &colType[2], &idxBase[2], &valType[2]) != CUSPARSE_STATUS_SUCCESS) {
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    for (int m = 0; m < 3; ++m) {
        if (rowType[m] != CUSPARSE_INDEX_32I || colType[m] != CUSPARSE_INDEX_32I ||
            idxBase[m] != CUSPARSE_INDEX_BASE_ZERO || valType[m] != CUDA_R_32F) {
            std::cerr << "rtSpMSpM: matrices must use 32-bit zero-based indices and CUDA_R_32F values\n";
            return CUSPARSE_STATUS_NOT_SUPPORTED;
        }
    }
    if (A_cols != B_rows || C_rows != A_rows || C_cols != B_cols) {
        std::cerr << "rtSpMSpM: dimension mismatch\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    if (C_nnz <= 0 || C_nnz > static_cast<int64_t>(UINT_MAX)) {
        std::cerr << "rtSpMSpM: hash table size (nnz of matC) must be in [1, 2^32-1]\n";
        return CUSPARSE_STATUS_INVALID_VALUE;
    }
    const bool direct = !expand && rtSpMSpMIsDirect(C_nnz, C_rows, C_cols);
    const bool hashed = !expand && !direct;

    int *dA_col_indices = reinterpret_cast<int*>(dA_col_indices_void);
    float *dA_values    = reinterpret_cast<float*>(dA_values_void);
    int *dB_col_indices = reinterpret_cast<int*>(dB_col_indices_void);
    float *dB_values    = reinterpret_cast<float*>(dB_values_void);
    int *dC_rows        = reinterpret_cast<int*>(dC_rows_void);
    int *dC_cols        = reinterpret_cast<int*>(dC_cols_void);
    float *dC_values    = reinterpret_cast<float*>(dC_values_void);

    // 2. Initialize the output hash table here, so callers don't have to.
    //    (cudaMemset counts bytes: 0xFF bytes give -1 for ints and EMPTY for keys.)
    //    Only hash mode needs the key array.
    if (hashed && handle->hashKeysCapacity < static_cast<size_t>(C_nnz)) {
        cudaFree(handle->d_hashKeys);
        handle->d_hashKeys = nullptr;
        handle->hashKeysCapacity = 0;
        RT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&handle->d_hashKeys), C_nnz * sizeof(unsigned long long)),
                      CUSPARSE_STATUS_ALLOC_FAILED);
        handle->hashKeysCapacity = C_nnz;
    }
    if (hashed) cudaMemset(handle->d_hashKeys, 0xFF, C_nnz * sizeof(unsigned long long));
    cudaMemset(dC_rows, 0xFF, C_nnz * sizeof(int));
    cudaMemset(dC_cols, 0xFF, C_nnz * sizeof(int));
    cudaMemset(dC_values, 0, C_nnz * sizeof(float));
    cudaMemset(handle->d_overflowCount, 0, sizeof(unsigned int));

    if (A_nnz == 0 || B_nnz == 0) return CUSPARSE_STATUS_SUCCESS;   // C is empty
    PROFILE_LAP(", ");

    // 3. CSR-to-COO row expansion (host side) for A and B
    std::vector<int> hA_row_indices = csrRowsToCoo(reinterpret_cast<int*>(dA_row_offsets_void), A_rows, A_nnz);
    int *dA_row_indices = nullptr;
    if (cudaMalloc(&dA_row_indices, A_nnz * sizeof(int)) != cudaSuccess) return CUSPARSE_STATUS_ALLOC_FAILED;
    cudaMemcpy(dA_row_indices, hA_row_indices.data(), A_nnz * sizeof(int), cudaMemcpyHostToDevice);

    cusparseStatus_t status = CUSPARSE_STATUS_SUCCESS;
    RtRays split;
    CUdeviceptr d_params = 0;
    long long* d_expandBase = nullptr;
    unsigned long long* d_expandKeys = nullptr;
    float* d_expandVals = nullptr;
    unsigned long long numProducts = 0;

    do {
        // 3b. Expand mode: give every (A non-zero, B row entry) product its own slot
        if (expand) {
            std::vector<int> hA_cols(A_nnz), hB_offsets(B_rows + 1);
            cudaMemcpy(hA_cols.data(), dA_col_indices, A_nnz * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(hB_offsets.data(), dB_row_offsets_void, (B_rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
            std::vector<long long> hBase(A_nnz);
            numProducts = rtSpMSpMExpandBases(A_nnz, hA_cols.data(), hB_offsets.data(), hBase.data());
            if (numProducts == 0) break;   // C is empty
            if (cudaMalloc(&d_expandBase, A_nnz * sizeof(long long)) != cudaSuccess ||
                cudaMalloc(&d_expandKeys, numProducts * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMalloc(&d_expandVals, numProducts * sizeof(float)) != cudaSuccess) {
                std::cerr << "rtSpMSpM: expand mode could not allocate " << numProducts
                          << " products (12 bytes each)\n";
                status = CUSPARSE_STATUS_ALLOC_FAILED;
                break;
            }
            cudaMemcpy(d_expandBase, hBase.data(), A_nnz * sizeof(long long), cudaMemcpyHostToDevice);
        }
        PROFILE_LAP(", ");

        // 4. B's geometry (GAS): built, or reused/refit with RTSPMSPM_GAS=reuse,
        //    and the ray list (row splitting, ray sorting)
        RtGeometryReport rep;
        status = rtSpMSpMPrepareGeometry(handle, A_nnz, dA_col_indices, B_rows, B_cols, B_nnz,
                                         reinterpret_cast<int*>(dB_row_offsets_void), dB_col_indices, split, rep);
        if (status != CUSPARSE_STATUS_SUCCESS) break;
        const rtSpMSpMGeometry* geom = handle->geom;
        rtSpMSpMPrintGeometry("rtSpMSpM", rep);
        PROFILE_LAP(", ");

        // 5. Update the hit group SBT record's data (header was packed at create time)
        HitGroupData hg_data;
        hg_data.B_vals = dB_values;
        hg_data.B_col_indices = dB_col_indices;
        cudaMemcpy(reinterpret_cast<void*>(handle->sbt.hitgroupRecordBase + OPTIX_SBT_RECORD_HEADER_SIZE),
                   &hg_data, sizeof(HitGroupData), cudaMemcpyHostToDevice);

        // 6. Build global launch parameters
        LaunchParams params = {};
        params.traversable       = geom->gas.handle;
        params.A_vals            = dA_values;
        params.A_row_indices     = dA_row_indices;
        params.A_col_indices     = dA_col_indices;
        params.alpha             = alphaVal;
        params.C_hash_table_keys = direct ? nullptr : handle->d_hashKeys;
        params.C_hash_table_vals = dC_values;
        params.C_hash_table_rows = dC_rows;
        params.C_hash_table_cols = dC_cols;
        params.hash_table_size   = static_cast<unsigned int>(C_nnz);
        params.overflow_count    = handle->d_overflowCount;
        params.direct_cols       = direct ? static_cast<int>(C_cols) : 0;
        params.expand_base       = d_expandBase;
        params.expand_keys       = d_expandKeys;
        params.expand_vals       = d_expandVals;
        params.ray_elem          = split.d_elem;
        params.ray_vrow          = split.d_cell;
        params.prim_start        = geom->d_primStart;
        params.cell_ylo          = geom->d_ylo;
        params.cell_yhi          = geom->d_yhi;

        if (cudaMalloc(reinterpret_cast<void**>(&d_params), sizeof(LaunchParams)) != cudaSuccess) {
            status = CUSPARSE_STATUS_ALLOC_FAILED;
            break;
        }
        cudaMemcpy(reinterpret_cast<void*>(d_params), &params, sizeof(LaunchParams), cudaMemcpyHostToDevice);
        PROFILE_LAP(", ");

        // 7. Invoke the OptiX Pipeline: one ray per non-zero of A
        OptixResult r = optixLaunch(handle->optixPipeline, 0, d_params, sizeof(LaunchParams), &handle->sbt,
                        static_cast<unsigned int>(split.numRays), 1, 1);
        if (r != OPTIX_SUCCESS) {
            std::cerr << "rtSpMSpM: optixLaunch failed: " << optixGetErrorName(r) << "\n";
            status = CUSPARSE_STATUS_EXECUTION_FAILED;
            break;
        }
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::cerr << "rtSpMSpM: launch failed: " << cudaGetErrorString(e) << "\n";
            status = CUSPARSE_STATUS_EXECUTION_FAILED;
            break;
        }
        PROFILE_LAP(expand ? ", " : "\n");

        // 8a. Expand mode: sort by (row, col), sum equal coordinates, compact into matC
        if (expand) {
            unsigned long long nnzC = 0;
            e = rtSpMSpMExpandReduce(d_expandKeys, d_expandVals, numProducts, dC_rows, dC_cols, dC_values,
                                     static_cast<unsigned long long>(C_nnz), &nnzC);
            PROFILE_LAP("\n");
            if (e == cudaErrorInvalidValue) {
                std::cerr << "rtSpMSpM: C has " << nnzC << " non-zeros but matC has only " << C_nnz << " slots\n";
                status = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
            } else if (e != cudaSuccess) {
                std::cerr << "rtSpMSpM: sort/reduce failed: " << cudaGetErrorString(e) << "\n";
                status = (e == cudaErrorMemoryAllocation) ? CUSPARSE_STATUS_ALLOC_FAILED
                                                          : CUSPARSE_STATUS_EXECUTION_FAILED;
            }
            break;
        }

        // 8. Report a full hash table instead of returning a silently wrong C
        unsigned int dropped = 0;
        cudaMemcpy(&dropped, handle->d_overflowCount, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        if (dropped > 0) {
            std::cerr << "rtSpMSpM: hash table of size " << C_nnz << " overflowed; " << dropped
                      << " products were dropped. Use a larger nnz for matC (see rtSpMSpMHashTableSize).\n";
            status = CUSPARSE_STATUS_INSUFFICIENT_RESOURCES;
        }
    } while (0);

    // 9. Cleanup
    cudaFree(dA_row_indices);
    split.release();
    rtSpMSpMGeometryCallDone(handle);
    if (d_params) cudaFree(reinterpret_cast<void*>(d_params));
    cudaFree(d_expandBase);
    cudaFree(d_expandKeys);
    cudaFree(d_expandVals);
    return status;
}

extern "C" cusparseStatus_t rtSpMSpMReleaseGeometry(rtSpMSpMHandle_t handle) {
    if (handle == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    rtSpMSpMGeometryFree(handle);
    return CUSPARSE_STATUS_SUCCESS;
}

extern "C" cusparseStatus_t rtSpMSpMDestroy(rtSpMSpMHandle_t handle) {
    if (handle == nullptr) return CUSPARSE_STATUS_INVALID_VALUE;
    if (handle->sbt.raygenRecord)       cudaFree(reinterpret_cast<void*>(handle->sbt.raygenRecord));
    if (handle->sbt.missRecordBase)     cudaFree(reinterpret_cast<void*>(handle->sbt.missRecordBase));
    if (handle->sbt.hitgroupRecordBase) cudaFree(reinterpret_cast<void*>(handle->sbt.hitgroupRecordBase));
    if (handle->d_hashKeys)             cudaFree(handle->d_hashKeys);
    if (handle->d_overflowCount)        cudaFree(handle->d_overflowCount);
    rtSpMSpMGeometryFree(handle);
    if (handle->optixPipeline)          optixPipelineDestroy(handle->optixPipeline);
    for (OptixProgramGroup pg : handle->programGroups)
        if (pg) optixProgramGroupDestroy(pg);
    if (handle->optixModule)            optixModuleDestroy(handle->optixModule);
    if (handle->optixContext)           optixDeviceContextDestroy(handle->optixContext);
    delete handle;
    return CUSPARSE_STATUS_SUCCESS;
}
