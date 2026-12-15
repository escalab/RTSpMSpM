#ifndef RTSPMSPM_BUILDSPM_H
#define RTSPMSPM_BUILDSPM_H

#include <optix.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>

// A geometry acceleration structure over B's triangles. When built updatable
// (GAS reuse, Rev 10) the vertex buffer and the refit scratch are kept, so the
// GAS can later be refit in place with OPTIX_BUILD_OPERATION_UPDATE.
struct GasStructure {
    OptixTraversableHandle handle = 0;
    CUdeviceptr d_buffer = 0;
    CUdeviceptr d_vertices = 0;       // kept only when updatable
    CUdeviceptr d_updateTemp = 0;     // kept only when updatable
    size_t updateTempBytes = 0;
    size_t outputBytes = 0;
    size_t numTris = 0;
    bool updatable = false;
};

// Build a GAS from numTris triangles (3 host vertices each). Returns
// OPTIX_SUCCESS or the first error; on error nothing stays allocated.
OptixResult rtSpMSpMBuildGas(OptixDeviceContext context, const float3* hVertices, size_t numTris, bool updatable,
                             GasStructure* out);

// Refit an updatable GAS in place to new vertex positions (same triangle count).
// A triangle whose three vertices are equal is degenerate and is never hit.
OptixResult rtSpMSpMRefitGas(OptixDeviceContext context, const float3* hVertices, GasStructure* gas);

void rtSpMSpMFreeGas(GasStructure* gas);

#endif
