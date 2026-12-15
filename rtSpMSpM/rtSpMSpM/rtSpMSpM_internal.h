// Internal helpers shared by the library's host sources. Not part of the API.
#ifndef RTSPMSPM_INTERNAL_H
#define RTSPMSPM_INTERNAL_H

#include <optix.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "rtSpMSpM_common.h"
#include <cstdint>
#include <iostream>
#include <vector>
#include "rtSpMSpM.h"

// Print a message and return a cuSPARSE status when an OptiX call fails.
#define RT_OPTIX_CHECK(call, status)                                              \
    do {                                                                          \
        OptixResult _r = (call);                                                  \
        if (_r != OPTIX_SUCCESS) {                                                \
            std::cerr << "rtSpMSpM: " #call " failed: " << optixGetErrorName(_r)  \
                      << " (" << optixGetErrorString(_r) << ")\n";                \
            return (status);                                                      \
        }                                                                         \
    } while (0)

#define RT_CUDA_CHECK(call, status)                                               \
    do {                                                                          \
        cudaError_t _e = (call);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::cerr << "rtSpMSpM: " #call " failed: " << cudaGetErrorString(_e) \
                      << "\n";                                                    \
            return (status);                                                      \
        }                                                                         \
    } while (0)

// Wall-clock phase timer. Synchronizes the device so GPU work is attributed to
// the phase that launched it. Compiled in only with -DPROFILING.
#ifdef PROFILING
struct PhaseTimer {
    std::chrono::steady_clock::time_point start;
    PhaseTimer() { cudaDeviceSynchronize(); start = std::chrono::steady_clock::now(); }
    void lap(const char* sep) {
        cudaDeviceSynchronize();
        auto now = std::chrono::steady_clock::now();
        std::cout << std::chrono::duration<double>(now - start).count() << sep;
        start = now;
    }
};
#define PROFILE_BEGIN() PhaseTimer _phaseTimer
#define PROFILE_LAP(sep) _phaseTimer.lap(sep)
#else
#define PROFILE_BEGIN()
#define PROFILE_LAP(sep)
#endif

// Expand CSR row offsets to one row index per non-zero.
inline std::vector<int> csrRowsToCoo(const int* dRowOffsets, int64_t rows, int64_t nnz) {
    std::vector<int> offsets(rows + 1);
    cudaMemcpy(offsets.data(), dRowOffsets, (rows + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> rowIdx(nnz);
    for (int64_t i = 0; i < rows; ++i)
        for (int j = offsets[i]; j < offsets[i + 1]; ++j)
            rowIdx[j] = static_cast<int>(i);
    return rowIdx;
}

// Labeled per-step wall-clock timer. Enabled at run time with the environment
// variable RTSPMSPM_PROFILE=1 (or at build time with -DPROFILING). When enabled
// it synchronizes the device at every step so GPU work is charged to the step
// that issued it; when disabled it does nothing.
struct StepTimer {
    bool on;
    const char* scope;
    std::chrono::steady_clock::time_point start, last;
    explicit StepTimer(const char* s) : scope(s) {
#ifdef PROFILING
        on = true;
#else
        const char* env = std::getenv("RTSPMSPM_PROFILE");
        on = env != nullptr && env[0] != '\0' && env[0] != '0';
#endif
        if (on) { cudaDeviceSynchronize(); start = last = std::chrono::steady_clock::now(); }
    }
    void step(const char* name) {
        if (!on) return;
        cudaDeviceSynchronize();
        auto now = std::chrono::steady_clock::now();
        std::printf("[rtSpMSpM profile] %-16s %-28s %10.6f s\n", scope, name,
                    std::chrono::duration<double>(now - last).count());
        last = now;
    }
    void total() {
        if (!on) return;
        std::printf("[rtSpMSpM profile] %-16s %-28s %10.6f s\n", scope, "TOTAL",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
};

// Row-splitting chunk size from RTSPMSPM_SPLIT (default 256; 0 turns it off)
inline int rtSpMSpMSplitSize() {
    const char* env = std::getenv("RTSPMSPM_SPLIT");
    if (env == nullptr || env[0] == '\0') return 256;
    const long v = std::strtol(env, nullptr, 10);
    return v > 0 && v < (1L << 30) ? static_cast<int>(v) : 0;
}


#endif
