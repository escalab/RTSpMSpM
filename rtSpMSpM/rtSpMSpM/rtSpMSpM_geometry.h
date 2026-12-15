// B's geometry (cells, grouped primitives, GAS) and the ray list, shared by the
// single-pass and two-pass paths (Rev 10). Internal, not part of the API.
#ifndef RTSPMSPM_GEOMETRY_H
#define RTSPMSPM_GEOMETRY_H

#include <cusparse.h>
#include <cstdint>
#include <vector>
#include "buildSpM.h"
#include "rtSpMSpM.h"
#include "rtSpMSpM_layout.h"

// Release defaults (Rev 11) chosen from GPU measurements; each can be
// overridden from the environment on every call (see docs/ADVANCED.md):
//   RTSPMSPM_SPLIT=S        chunk size for long B rows (default 256, 0 = off)
//   RTSPMSPM_GROUP=g        B entries per triangle (default 16)
//   RTSPMSPM_TMAX=on        clip each ray to its cell's y range (default off)
//   RTSPMSPM_RAYSORT=on     order rays by cell instead of by A non-zero (default off)
//   RTSPMSPM_GAS=reuse      (default) keep the GAS in the handle and reuse it when
//                           the next call's B has the same structure
//   RTSPMSPM_GAS=refit      also refit it in place when B's structure is a subset
//   RTSPMSPM_GAS=rebuild    build a new GAS on every call (Rev 10 default)
//   RTSPMSPM_REFIT_MIN=f    refit only while at least this fraction of the
//                           triangles is still live, otherwise rebuild (default 0.5)
struct RtGeometryOptions {
    int S = 256;
    int g = 16;
    bool tmax = false;
    bool sortRays = false;
    bool reuse = true;        // keep the GAS between calls
    bool refit = false;       // allow refits for subset structures (needs an updatable GAS)
    double refitMin = 0.5;
};
RtGeometryOptions rtSpMSpMGeometryOptions();

// The ray list for one launch. With explicit rays, launch index r traces A
// non-zero d_elem[r] in cell d_cell[r]; otherwise launch index = A non-zero and
// its cell is its B row (pointers stay null).
struct RtRays {
    long long numRays = 0;
    int* d_elem = nullptr;
    int* d_cell = nullptr;
    void release();
};

struct rtSpMSpMGeometry {
    RtGeometryOptions opts;              // options it was built with
    int64_t B_rows = 0, B_cols = 0;
    std::vector<int> baseOff, baseCols;  // B's structure at the last full build
    RtSpMSpMLayout L;                    // cells and primitives of that build
    std::vector<int> primStart;          // current B range of each primitive (after refits)
    std::vector<float> ylo, yhi;         // per cell, live primitives only
    std::vector<unsigned char> cellLive;
    long long livePrims = 0;
    GasStructure gas;
    int* d_primStart = nullptr;          // null: primitive p is B entry p
    float* d_ylo = nullptr;
    float* d_yhi = nullptr;
    unsigned long long generation = 0;   // changes whenever the geometry changes
    void release();
};

// What the last prepare call did, for the profiler
struct RtGeometryReport {
    const char* action = "";             // "built", "reused" or "refit"
    long long prims = 0, livePrims = 0, cells = 0, rays = 0, raysPlain = 0;
    int S = 0, g = 1;
};

// Make handle->geom match B (build, reuse or refit) and build the ray list for A.
cusparseStatus_t rtSpMSpMPrepareGeometry(rtSpMSpMHandle_t handle, int64_t A_nnz, const int* dA_cols,
                                         int64_t B_rows, int64_t B_cols, int64_t B_nnz, const int* dB_off,
                                         const int* dB_cols, RtRays& rays, RtGeometryReport& report);

// One profiler line describing the geometry and rays (RTSPMSPM_PROFILE=1)
void rtSpMSpMPrintGeometry(const char* scope, const RtGeometryReport& r);

// Free handle->geom unless it was built for reuse (end of a call).
void rtSpMSpMGeometryCallDone(rtSpMSpMHandle_t handle);

// Free handle->geom unconditionally.
void rtSpMSpMGeometryFree(rtSpMSpMHandle_t handle);

#endif
