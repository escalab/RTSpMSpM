// GPU helpers for the two-pass mode: turn the pass-1 column sets into C's
// sorted CSR column indices.
#include <cuda_runtime.h>
#include <cub/device/device_segmented_sort.cuh>
#include "rtSpMSpM_common.h"

// One warp per row. Bitmap rows are emitted in column order; hash rows are
// emitted in slot order and sorted afterwards.
__global__ void rtSpMSpMCompactRows(long long M, const long long* segOffset, const unsigned char* isBitmap,
                                    const unsigned int* words, const int* rowOffsets, int* outCols) {
    const long long warpId = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / 32;
    const unsigned int lane = threadIdx.x & 31;
    if (warpId >= M) return;
    const long long row = warpId;
    const long long base = segOffset[row];
    const long long nWords = segOffset[row + 1] - base;
    long long out = rowOffsets[row];
    const unsigned int lanesBelow = (1u << lane) - 1u;

    for (long long w0 = 0; w0 < nWords; w0 += 32) {
        const long long w = w0 + lane;
        const unsigned int word = (w < nWords) ? words[base + w] : 0u;
        if (isBitmap[row]) {
            // Exclusive prefix of popcounts across the warp gives each lane its output position
            const int cnt = __popc(word);
            int incl = cnt;
            for (int d = 1; d < 32; d <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, incl, d);
                if (lane >= static_cast<unsigned int>(d)) incl += up;
            }
            long long pos = out + incl - cnt;
            unsigned int bits = word;
            while (bits) {
                const int b = __ffs(bits) - 1;
                outCols[pos++] = static_cast<int>(w * 32 + b);
                bits &= bits - 1;
            }
            out += __shfl_sync(0xFFFFFFFFu, incl, 31);
        } else {
            const unsigned int present = __ballot_sync(0xFFFFFFFFu, word != 0u);
            if (word != 0u) outCols[out + __popc(present & lanesBelow)] = static_cast<int>(word - 1u);
            out += __popc(present);
        }
    }
}

// Write C's column indices (sorted within each row) into outCols.
// scratch must hold nnzC ints. Returns the first CUDA error.
extern "C" cudaError_t rtSpMSpMBuildColumns(long long M, long long nnzC, const long long* segOffset,
                                            const unsigned char* isBitmap, const unsigned int* words,
                                            const int* rowOffsets, int* scratch, int* outCols) {
    if (nnzC == 0) return cudaSuccess;
    const int block = 256;
    const long long threads = M * 32;
    const long long grid = (threads + block - 1) / block;
    rtSpMSpMCompactRows<<<static_cast<unsigned int>(grid), block>>>(M, segOffset, isBitmap, words, rowOffsets, scratch);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    // Sort each row's columns (segments = CSR rows). Bitmap rows are already sorted.
    size_t tempBytes = 0;
    e = cub::DeviceSegmentedSort::SortKeys(nullptr, tempBytes, scratch, outCols, static_cast<int>(nnzC),
                                           static_cast<int>(M), rowOffsets, rowOffsets + 1);
    if (e != cudaSuccess) return e;
    void* temp = nullptr;
    e = cudaMalloc(&temp, tempBytes > 0 ? tempBytes : 1);
    if (e != cudaSuccess) return e;
    e = cub::DeviceSegmentedSort::SortKeys(temp, tempBytes, scratch, outCols, static_cast<int>(nnzC),
                                           static_cast<int>(M), rowOffsets, rowOffsets + 1);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    cudaFree(temp);
    return e;
}

// ---------------------------------------------------------------------------
// Rank-lookup path (Rev 7). Bitmap rows go straight to C's columns (already in
// order) and record, per word, how many columns come before it in the row.
// Hash rows go to a small scratch array that is the only thing that gets sorted.
// ---------------------------------------------------------------------------
__global__ void rtSpMSpMCompactRank(long long M, const long long* segOffset, const unsigned char* isBitmap,
                                    const unsigned int* words, const int* rowOffsets, const int* rowToHash,
                                    const int* hashOffsets, int* outCols, unsigned int* aux, int* hashScratch) {
    const long long warpId = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / 32;
    const unsigned int lane = threadIdx.x & 31;
    if (warpId >= M) return;
    const long long row = warpId;
    const long long base = segOffset[row];
    const long long nWords = segOffset[row + 1] - base;
    if (nWords == 0) return;
    const bool bitmap = isBitmap[row] != 0;
    int* dest = bitmap ? outCols + rowOffsets[row] : hashScratch + hashOffsets[rowToHash[row]];
    long long out = 0;   // position within the row
    const unsigned int lanesBelow = (1u << lane) - 1u;

    for (long long w0 = 0; w0 < nWords; w0 += 32) {
        const long long w = w0 + lane;
        const unsigned int word = (w < nWords) ? words[base + w] : 0u;
        if (bitmap) {
            const int cnt = __popc(word);
            int incl = cnt;
            for (int d = 1; d < 32; d <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, incl, d);
                if (lane >= static_cast<unsigned int>(d)) incl += up;
            }
            long long pos = out + incl - cnt;
            if (w < nWords) aux[base + w] = static_cast<unsigned int>(pos);
            unsigned int bits = word;
            while (bits) {
                const int b = __ffs(bits) - 1;
                dest[pos++] = static_cast<int>(w * 32 + b);
                bits &= bits - 1;
            }
            out += __shfl_sync(0xFFFFFFFFu, incl, 31);
        } else {
            const unsigned int present = __ballot_sync(0xFFFFFFFFu, word != 0u);
            if (word != 0u) dest[out + __popc(present & lanesBelow)] = static_cast<int>(word - 1u);
            out += __popc(present);
        }
    }
}

// One warp per hash row: copy the sorted columns into C and record each
// column's position in its hash slot, so pass 2 can find it with one probe.
__global__ void rtSpMSpMPlaceHashRows(long long H, const int* hashRows, const int* hashOffsets, const int* sorted,
                                      const long long* segOffset, const unsigned int* words, const int* rowOffsets,
                                      int* outCols, unsigned int* aux) {
    const long long h = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / 32;
    const unsigned int lane = threadIdx.x & 31;
    if (h >= H) return;
    const int row = hashRows[h];
    const long long base = segOffset[row];
    const unsigned long long size = static_cast<unsigned long long>(segOffset[row + 1] - base);
    const int begin = hashOffsets[h], count = hashOffsets[h + 1] - begin;
    for (int p = lane; p < count; p += 32) {
        const int col = sorted[begin + p];
        outCols[rowOffsets[row] + p] = col;
        const long long slot = rtSpMSpMHashFind(words + base, size, col);
        if (slot >= 0) aux[base + slot] = static_cast<unsigned int>(p);
    }
}

static unsigned int warpGrid(long long warps, int block) {
    return static_cast<unsigned int>((warps * 32 + block - 1) / block);
}

extern "C" cudaError_t rtSpMSpMRankCompact(long long M, const long long* segOffset, const unsigned char* isBitmap,
                                           const unsigned int* words, const int* rowOffsets, const int* rowToHash,
                                           const int* hashOffsets, int* outCols, unsigned int* aux, int* hashScratch) {
    if (M == 0) return cudaSuccess;
    rtSpMSpMCompactRank<<<warpGrid(M, 256), 256>>>(M, segOffset, isBitmap, words, rowOffsets, rowToHash,
                                                   hashOffsets, outCols, aux, hashScratch);
    return cudaGetLastError();
}

// Sort the hash rows' columns: segments are hashOffsets[0..H].
extern "C" cudaError_t rtSpMSpMRankSortHashRows(long long H, long long hashNnz, const int* hashOffsets,
                                                const int* in, int* out) {
    if (H == 0 || hashNnz == 0) return cudaSuccess;
    size_t tempBytes = 0;
    cudaError_t e = cub::DeviceSegmentedSort::SortKeys(nullptr, tempBytes, in, out, static_cast<int>(hashNnz),
                                                       static_cast<int>(H), hashOffsets, hashOffsets + 1);
    if (e != cudaSuccess) return e;
    void* temp = nullptr;
    e = cudaMalloc(&temp, tempBytes > 0 ? tempBytes : 1);
    if (e != cudaSuccess) return e;
    e = cub::DeviceSegmentedSort::SortKeys(temp, tempBytes, in, out, static_cast<int>(hashNnz),
                                           static_cast<int>(H), hashOffsets, hashOffsets + 1);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    cudaFree(temp);
    return e;
}

extern "C" cudaError_t rtSpMSpMRankPlaceHashRows(long long H, const int* hashRows, const int* hashOffsets,
                                                 const int* sorted, const long long* segOffset,
                                                 const unsigned int* words, const int* rowOffsets, int* outCols,
                                                 unsigned int* aux) {
    if (H == 0) return cudaSuccess;
    rtSpMSpMPlaceHashRows<<<warpGrid(H, 256), 256>>>(H, hashRows, hashOffsets, sorted, segOffset, words,
                                                     rowOffsets, outCols, aux);
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Fused two-pass (Rev 8): values were accumulated during the symbolic launch,
// next to the column sets. Copy them into C's CSR order (one warp per row).
// ---------------------------------------------------------------------------
__global__ void rtSpMSpMGatherFused(long long M, const int* rowOffsets, const int* cols, const long long* segOffset,
                                    const unsigned char* isBitmap, const unsigned int* words,
                                    const long long* valOffset, const float* symVals, float alpha, float* outVals) {
    const long long row = (blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x) / 32;
    const unsigned int lane = threadIdx.x & 31;
    if (row >= M) return;
    const int begin = rowOffsets[row], count = rowOffsets[row + 1] - begin;
    const float* v = symVals + valOffset[row];
    const bool bitmap = isBitmap[row] != 0;
    const long long seg = segOffset[row];
    const unsigned long long size = static_cast<unsigned long long>(segOffset[row + 1] - seg);
    for (int p = lane; p < count; p += 32) {
        const int col = cols[begin + p];
        float x;
        if (bitmap) {
            x = v[col];
        } else {
            const long long slot = rtSpMSpMHashFind(words + seg, size, col);
            x = slot >= 0 ? v[slot] : 0.0f;
        }
        outVals[begin + p] = alpha * x;
    }
}

extern "C" cudaError_t rtSpMSpMFusedGather(long long M, const int* rowOffsets, const int* cols,
                                           const long long* segOffset, const unsigned char* isBitmap,
                                           const unsigned int* words, const long long* valOffset,
                                           const float* symVals, float alpha, float* outVals) {
    if (M == 0) return cudaSuccess;
    rtSpMSpMGatherFused<<<warpGrid(M, 256), 256>>>(M, rowOffsets, cols, segOffset, isBitmap, words, valOffset,
                                                   symVals, alpha, outVals);
    return cudaGetLastError();
}
