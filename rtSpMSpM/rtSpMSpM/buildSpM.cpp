#include <optix.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include "buildSpM.h"

// Every B triangle lies flat in a plane y = const (see rtSpMSpM_geometry.cpp);
// one build input, one SBT record.
namespace {
// The build input must be identical for the build and every refit.
const unsigned int kTriangleFlags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;   // one any-hit per triangle

OptixBuildInput triangleInput(const CUdeviceptr* d_vertices, size_t numTris) {
    OptixBuildInput in = {};
    in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    OptixBuildInputTriangleArray& t = in.triangleArray;
    t.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
    t.vertexStrideInBytes = sizeof(float3);
    t.numVertices         = static_cast<unsigned int>(numTris * 3);
    t.vertexBuffers       = d_vertices;
    t.indexFormat         = OPTIX_INDICES_FORMAT_NONE;   // every 3 vertices form a triangle
    t.flags               = &kTriangleFlags;
    t.numSbtRecords       = 1;
    return in;
}

unsigned int buildFlags(bool updatable) {
    unsigned int f = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;   // as before Rev 10
    if (updatable) f |= OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    return f;
}
}  // namespace

OptixResult rtSpMSpMBuildGas(OptixDeviceContext context, const float3* hVertices, size_t numTris, bool updatable,
                             GasStructure* out) {
    *out = GasStructure();
    const size_t vbytes = numTris * 3 * sizeof(float3);
    CUdeviceptr d_vertices = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&d_vertices), vbytes) != cudaSuccess) return OPTIX_ERROR_CUDA_ERROR;
    cudaMemcpy(reinterpret_cast<void*>(d_vertices), hVertices, vbytes, cudaMemcpyHostToDevice);

    OptixBuildInput input = triangleInput(&d_vertices, numTris);
    OptixAccelBuildOptions opts = {};
    opts.buildFlags = buildFlags(updatable);
    opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes;
    OptixResult res = optixAccelComputeMemoryUsage(context, &opts, &input, 1, &sizes);
    if (res != OPTIX_SUCCESS) { cudaFree(reinterpret_cast<void*>(d_vertices)); return res; }

    CUdeviceptr d_temp = 0, d_output = 0, d_updateTemp = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&d_temp), sizes.tempSizeInBytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_output), sizes.outputSizeInBytes) != cudaSuccess ||
        (updatable && cudaMalloc(reinterpret_cast<void**>(&d_updateTemp),
                                 sizes.tempUpdateSizeInBytes > 0 ? sizes.tempUpdateSizeInBytes : 1) != cudaSuccess)) {
        cudaFree(reinterpret_cast<void*>(d_temp)); cudaFree(reinterpret_cast<void*>(d_output));
        cudaFree(reinterpret_cast<void*>(d_updateTemp)); cudaFree(reinterpret_cast<void*>(d_vertices));
        return OPTIX_ERROR_CUDA_ERROR;
    }
    OptixTraversableHandle handle = 0;
    res = optixAccelBuild(context, 0, &opts, &input, 1, d_temp, sizes.tempSizeInBytes, d_output,
                          sizes.outputSizeInBytes, &handle, nullptr, 0);
    cudaStreamSynchronize(0);   // the build is asynchronous: wait before freeing its inputs
    cudaFree(reinterpret_cast<void*>(d_temp));
    if (res != OPTIX_SUCCESS) {
        cudaFree(reinterpret_cast<void*>(d_output)); cudaFree(reinterpret_cast<void*>(d_updateTemp));
        cudaFree(reinterpret_cast<void*>(d_vertices));
        return res;
    }
    if (!updatable) { cudaFree(reinterpret_cast<void*>(d_vertices)); d_vertices = 0; }
    out->handle = handle;
    out->d_buffer = d_output;
    out->d_vertices = d_vertices;
    out->d_updateTemp = d_updateTemp;
    out->updateTempBytes = updatable ? sizes.tempUpdateSizeInBytes : 0;
    out->outputBytes = sizes.outputSizeInBytes;
    out->numTris = numTris;
    out->updatable = updatable;
    return OPTIX_SUCCESS;
}

OptixResult rtSpMSpMRefitGas(OptixDeviceContext context, const float3* hVertices, GasStructure* gas) {
    if (!gas->updatable || gas->d_vertices == 0) return OPTIX_ERROR_INVALID_VALUE;
    cudaMemcpy(reinterpret_cast<void*>(gas->d_vertices), hVertices, gas->numTris * 3 * sizeof(float3),
               cudaMemcpyHostToDevice);
    OptixBuildInput input = triangleInput(&gas->d_vertices, gas->numTris);
    OptixAccelBuildOptions opts = {};
    opts.buildFlags = buildFlags(true);
    opts.operation  = OPTIX_BUILD_OPERATION_UPDATE;
    OptixResult res = optixAccelBuild(context, 0, &opts, &input, 1, gas->d_updateTemp, gas->updateTempBytes,
                                      gas->d_buffer, gas->outputBytes, &gas->handle, nullptr, 0);
    cudaStreamSynchronize(0);
    return res;
}

void rtSpMSpMFreeGas(GasStructure* gas) {
    cudaFree(reinterpret_cast<void*>(gas->d_buffer));
    cudaFree(reinterpret_cast<void*>(gas->d_vertices));
    cudaFree(reinterpret_cast<void*>(gas->d_updateTemp));
    *gas = GasStructure();
}
