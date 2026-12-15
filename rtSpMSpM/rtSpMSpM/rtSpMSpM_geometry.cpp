// B's geometry, GAS reuse/refit and the ray list (Rev 10). See rtSpMSpM_geometry.h.
#include <optix.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "rtSpMSpM_geometry.h"
#include "rtSpMSpM_struct.h"
#include "rtSpMSpM_internal.h"

namespace {

bool envOn(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0);
}

// Triangle of primitive p: centered on its cell's (x, z), flat in y = primY[p],
// about 0.4 x 0.4 (as before Rev 10). A dead primitive (no B entries left after
// a refit) collapses to a point, which OptiX never reports as a hit.
void makeVertices(const RtSpMSpMLayout& L, const std::vector<int>& primStart, std::vector<float3>& v) {
    const long long P = L.numPrims();
    v.resize(static_cast<size_t>(P) * 3);
    for (long long p = 0; p < P; ++p) {
        const float x = rtSpMSpMRowToX(L.primCell[p]);
        const float z = rtSpMSpMRowToZ(L.primCell[p]);
        const float y = L.primY[p];
        if (primStart[p + 1] == primStart[p]) {
            v[p * 3 + 0] = v[p * 3 + 1] = v[p * 3 + 2] = make_float3(x, y, z);
        } else {
            v[p * 3 + 0] = make_float3(x - 0.2f, y, z - 0.2f);
            v[p * 3 + 1] = make_float3(x + 0.2f, y, z - 0.2f);
            v[p * 3 + 2] = make_float3(x,        y, z + 0.2f);
        }
    }
}

bool sameDead(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return false;
    for (size_t p = 0; p + 1 < a.size(); ++p)
        if ((a[p + 1] == a[p]) != (b[p + 1] == b[p])) return false;
    return true;
}

bool isIdentity(const std::vector<int>& primStart) {
    for (size_t p = 0; p < primStart.size(); ++p)
        if (primStart[p] != static_cast<int>(p)) return false;
    return true;
}

template <typename T>
cusparseStatus_t upload(T*& d, const std::vector<T>& h) {
    cudaFree(d);
    d = nullptr;
    if (cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)) != cudaSuccess) return CUSPARSE_STATUS_ALLOC_FAILED;
    if (!h.empty()) cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return CUSPARSE_STATUS_SUCCESS;
}

}  // namespace

void rtSpMSpMPrintGeometry(const char* scope, const RtGeometryReport& r) {
    const char* env = std::getenv("RTSPMSPM_PROFILE");
    const bool on = env != nullptr && env[0] != '\0' && env[0] != '0';
#ifndef PROFILING
    if (!on) return;
#endif
    const RtGeometryOptions o = rtSpMSpMGeometryOptions();
    std::printf("[rtSpMSpM profile] %-16s GAS %s: %lld triangles (%lld live), %lld cells, split %s, group %d; "
                "%lld rays (%lld without split/skip), sort %s, tmax %s\n",
                scope, r.action, r.prims, r.livePrims, r.cells, r.S ? std::to_string(r.S).c_str() : "off", r.g,
                r.rays, r.raysPlain, o.sortRays ? "on" : "off", o.tmax ? "on" : "off");
}

RtGeometryOptions rtSpMSpMGeometryOptions() {
    RtGeometryOptions o;
    o.S = rtSpMSpMSplitSize();
    if (const char* g = std::getenv("RTSPMSPM_GROUP")) {
        const long v = std::strtol(g, nullptr, 10);
        o.g = v >= 1 && v <= (1L << 20) ? static_cast<int>(v) : 16;
    }
    o.tmax = envOn("RTSPMSPM_TMAX");
    o.sortRays = envOn("RTSPMSPM_RAYSORT");
    const char* gas = std::getenv("RTSPMSPM_GAS");
    if (gas != nullptr && std::strcmp(gas, "rebuild") == 0) o.reuse = false;
    if (gas != nullptr && std::strcmp(gas, "refit") == 0) o.refit = true;
    if (const char* f = std::getenv("RTSPMSPM_REFIT_MIN")) o.refitMin = std::atof(f);
    return o;
}

void RtRays::release() {
    cudaFree(d_elem);
    cudaFree(d_cell);
    d_elem = d_cell = nullptr;
}

void rtSpMSpMGeometry::release() {
    rtSpMSpMFreeGas(&gas);
    cudaFree(d_primStart);
    cudaFree(d_ylo);
    cudaFree(d_yhi);
    d_primStart = nullptr;
    d_ylo = d_yhi = nullptr;
}

void rtSpMSpMGeometryFree(rtSpMSpMHandle_t handle) {
    if (handle == nullptr || handle->geom == nullptr) return;
    handle->geom->release();
    delete handle->geom;
    handle->geom = nullptr;
}

void rtSpMSpMGeometryCallDone(rtSpMSpMHandle_t handle) {
    if (handle != nullptr && handle->geom != nullptr && !handle->geom->opts.reuse) rtSpMSpMGeometryFree(handle);
}

cusparseStatus_t rtSpMSpMPrepareGeometry(rtSpMSpMHandle_t handle, int64_t A_nnz, const int* dA_cols,
                                         int64_t B_rows, int64_t B_cols, int64_t B_nnz, const int* dB_off,
                                         const int* dB_cols, RtRays& rays, RtGeometryReport& report) {
    rays = RtRays();
    report = RtGeometryReport();
    RtGeometryOptions opts = rtSpMSpMGeometryOptions();

    // B's structure on the host (needed to build, and to compare for reuse)
    std::vector<int> hOff(B_rows + 1), hCols(B_nnz), hACols(A_nnz);
    cudaMemcpy(hOff.data(), dB_off, (B_rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    if (B_nnz > 0) cudaMemcpy(hCols.data(), dB_cols, B_nnz * sizeof(int), cudaMemcpyDeviceToHost);
    if (A_nnz > 0) cudaMemcpy(hACols.data(), dA_cols, A_nnz * sizeof(int), cudaMemcpyDeviceToHost);

    // Split only when some row is longer than S (as in Rev 8)
    int longest = 0;
    for (int64_t k = 0; k < B_rows; ++k) longest = std::max(longest, hOff[k + 1] - hOff[k]);
    int S = (opts.S > 0 && longest > opts.S) ? opts.S : 0;

    for (int attempt = 0; attempt < 2; ++attempt) {
        rtSpMSpMGeometry* G = handle->geom;
        // 1. Reuse or refit when the cached GAS was built for a superset of B
        //    with the same layout options
        std::vector<int> newStart;
        bool keep = false;
        if (G != nullptr && opts.reuse && G->opts.reuse && G->B_rows == B_rows && G->B_cols == B_cols &&
            G->L.S == S && G->L.g == opts.g && G->opts.refit == opts.refit) {
            if (G->baseOff == hOff && G->baseCols == hCols) {
                newStart = G->L.primStart;
                keep = true;
            } else if (opts.refit && G->gas.updatable && static_cast<int64_t>(G->baseCols.size()) >= B_nnz) {
                std::vector<int> prefix(G->baseCols.size() + 1);
                if (rtSpMSpMSubsetPrefix(B_rows, G->baseOff.data(), G->baseCols.data(), hOff.data(), hCols.data(),
                                         prefix.data())) {
                    rtSpMSpMRemapPrims(G->L.primStart, prefix.data(), newStart);
                    long long live = 0;
                    for (size_t p = 0; p + 1 < newStart.size(); ++p) live += newStart[p + 1] > newStart[p];
                    keep = live >= opts.refitMin * static_cast<double>(G->L.numPrims());
                }
            }
        }

        if (keep) {
            report.action = "reused";
            if (!sameDead(newStart, G->primStart)) {
                std::vector<float3> verts;
                makeVertices(G->L, newStart, verts);
                OptixResult r = rtSpMSpMRefitGas(handle->optixContext, verts.data(), &G->gas);
                if (r != OPTIX_SUCCESS) {
                    std::cerr << "rtSpMSpM: GAS refit failed: " << optixGetErrorName(r) << "\n";
                    return CUSPARSE_STATUS_INTERNAL_ERROR;
                }
                report.action = "refit";
            }
            if (newStart != G->primStart) {
                G->primStart.swap(newStart);
                if (upload(G->d_primStart, G->primStart) != CUSPARSE_STATUS_SUCCESS) return CUSPARSE_STATUS_ALLOC_FAILED;
                ++G->generation;
            }
        } else {
            // 2. Full build
            const unsigned long long gen = G ? G->generation + 1 : 1;
            rtSpMSpMGeometryFree(handle);
            G = handle->geom = new rtSpMSpMGeometry();
            G->generation = gen;
            G->opts = opts;
            G->B_rows = B_rows;
            G->B_cols = B_cols;
            rtSpMSpMBuildLayout(B_rows, hOff.data(), hCols.data(), S, opts.g, G->L);
            G->primStart = G->L.primStart;
            if (opts.reuse) { G->baseOff = hOff; G->baseCols = hCols; }
            if (G->L.numPrims() > 0) {
                std::vector<float3> verts;
                makeVertices(G->L, G->primStart, verts);
                OptixResult r = rtSpMSpMBuildGas(handle->optixContext, verts.data(), G->L.numPrims(), opts.refit,
                                                 &G->gas);
                if (r != OPTIX_SUCCESS) {
                    std::cerr << "rtSpMSpM: GAS build failed: " << optixGetErrorName(r) << "\n";
                    rtSpMSpMGeometryFree(handle);
                    return CUSPARSE_STATUS_INTERNAL_ERROR;
                }
            }
            // The any-hit needs the primitive -> B range table unless it is the identity
            if (opts.refit || !isIdentity(G->primStart)) {
                if (upload(G->d_primStart, G->primStart) != CUSPARSE_STATUS_SUCCESS) return CUSPARSE_STATUS_ALLOC_FAILED;
            }
            report.action = "built";
        }
        G->opts.tmax = opts.tmax;
        G->opts.sortRays = opts.sortRays;
        G->opts.refitMin = opts.refitMin;

        // 3. Per-cell ray intervals and live cells
        G->livePrims = rtSpMSpMCellBounds(G->L, G->primStart, G->ylo, G->yhi, G->cellLive);
        cudaFree(G->d_ylo); cudaFree(G->d_yhi);
        G->d_ylo = G->d_yhi = nullptr;
        if (opts.tmax) {
            if (upload(G->d_ylo, G->ylo) != CUSPARSE_STATUS_SUCCESS || upload(G->d_yhi, G->yhi) != CUSPARSE_STATUS_SUCCESS)
                return CUSPARSE_STATUS_ALLOC_FAILED;
        }

        // 4. Rays. The plain layout (launch index = A non-zero, cell = B row)
        //    works only with one cell per B row, every cell live and no sorting.
        bool anyDead = false;
        for (unsigned char c : G->cellLive) if (!c) { anyDead = true; break; }
        // (cells of empty B rows are "dead" but harmless in the plain layout)
        if (G->L.S == 0 && !opts.sortRays && !opts.refit) anyDead = false;
        const bool plain = G->L.S == 0 && !opts.sortRays && !anyDead;
        report.raysPlain = A_nnz;
        if (plain) {
            rays.numRays = A_nnz;
        } else {
            const unsigned char* live = G->cellLive.data();
            const long long R = rtSpMSpMBuildRays(A_nnz, hACols.data(), G->L.cellBase, G->L.numCells, live,
                                                  opts.sortRays, nullptr, nullptr);
            if (R > (1LL << 30)) {
                if (S > 0 && attempt == 0) {
                    std::cerr << "rtSpMSpM: row splitting would need " << R << " rays; running without it\n";
                    S = 0;
                    rtSpMSpMGeometryFree(handle);
                    continue;
                }
                std::cerr << "rtSpMSpM: " << R << " rays exceed OptiX's 2^30 launch size\n";
                return CUSPARSE_STATUS_NOT_SUPPORTED;
            }
            std::vector<int> elem(R), cell(R);
            rtSpMSpMBuildRays(A_nnz, hACols.data(), G->L.cellBase, G->L.numCells, live, opts.sortRays, elem.data(),
                              cell.data());
            if (upload(rays.d_elem, elem) != CUSPARSE_STATUS_SUCCESS || upload(rays.d_cell, cell) != CUSPARSE_STATUS_SUCCESS) {
                rays.release();
                return CUSPARSE_STATUS_ALLOC_FAILED;
            }
            rays.numRays = R;
        }
        report.prims = G->L.numPrims();
        report.livePrims = G->livePrims;
        report.cells = G->L.numCells;
        report.rays = rays.numRays;
        report.S = G->L.S;
        report.g = G->L.g;
        return CUSPARSE_STATUS_SUCCESS;
    }
    return CUSPARSE_STATUS_INTERNAL_ERROR;
}
