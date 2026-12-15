// Host-only layout of B's geometry and of the rays (Rev 10). No CUDA or OptiX
// dependency, so the CPU tests use exactly the same code as the library.
//
// Terms:
//   cell      a grid position (x, z) that holds the triangles of one B row, or of
//             one chunk of a long B row when rows are split (RTSPMSPM_SPLIT).
//   primitive one triangle. It covers a run of at most g consecutive B
//             non-zeros of one cell (RTSPMSPM_GROUP = g, default 1): the any-hit
//             program loops over B entries [primStart[p], primStart[p + 1]).
//             It sits at y = the column of its first entry when built.
//   ray       one (A non-zero, cell of the matching B row) pair.
#ifndef RTSPMSPM_LAYOUT_H
#define RTSPMSPM_LAYOUT_H

#include <algorithm>
#include <vector>
#include "rtSpMSpM_common.h"

struct RtSpMSpMLayout {
    int S = 0;                       // chunk size of split rows (0: one cell per B row)
    int g = 1;                       // B entries per primitive at build time
    long long numCells = 0;
    std::vector<long long> cellBase; // B_rows + 1: first cell of each B row
    std::vector<long long> cellPrimBase;   // numCells + 1: first primitive of each cell
    std::vector<int> primStart;      // numPrims + 1: first B entry of each primitive
    std::vector<int> primCell;       // cell of each primitive
    std::vector<float> primY;        // y position of each primitive
    long long numPrims() const { return static_cast<long long>(primCell.size()); }
};

// Cells: S <= 0 gives one cell per B row (cell id = row id, as before Rev 8).
// Otherwise row k gets ceil(len / S) cells (no cell for an empty row).
inline long long rtSpMSpMCellLayout(long long B_rows, const int* B_off, int S, long long* cellBase) {
    if (S <= 0) {
        for (long long k = 0; k <= B_rows; ++k) cellBase[k] = k;
        return B_rows;
    }
    return rtSpMSpMSplitRows(B_rows, B_off, S, cellBase);
}

// Build cells and primitives for B (CSR, columns sorted within rows).
inline void rtSpMSpMBuildLayout(long long B_rows, const int* B_off, const int* B_cols, int S, int g,
                                RtSpMSpMLayout& L) {
    if (g < 1) g = 1;
    L.S = S > 0 ? S : 0;
    L.g = g;
    L.cellBase.assign(B_rows + 1, 0);
    L.numCells = rtSpMSpMCellLayout(B_rows, B_off, L.S, L.cellBase.data());
    const long long nnz = B_rows > 0 ? B_off[B_rows] : 0;
    L.primStart.clear(); L.primCell.clear(); L.primY.clear();
    L.primStart.reserve(nnz / g + B_rows + 1);
    for (long long k = 0; k < B_rows; ++k) {
        for (int q = B_off[k]; q < B_off[k + 1]; ++q) {
            const long long j = q - B_off[k];
            const long long chunk = L.S ? j / L.S : 0;
            const long long jj = L.S ? j % L.S : j;     // position within the cell
            if (jj % g == 0) {
                L.primStart.push_back(q);
                L.primCell.push_back(static_cast<int>(L.cellBase[k] + chunk));
                L.primY.push_back(static_cast<float>(B_cols[q]));
            }
        }
    }
    L.primStart.push_back(static_cast<int>(nnz));
    L.cellPrimBase.assign(L.numCells + 1, 0);
    for (int c : L.primCell) ++L.cellPrimBase[c + 1];
    for (long long c = 0; c < L.numCells; ++c) L.cellPrimBase[c + 1] += L.cellPrimBase[c];
}

// GAS refit (Rev 10). prefix[o] = number of entries of the base structure before
// position o that are also in the new structure (base nnz + 1 entries). Returns
// false unless the new structure is a subset of the base one (same shape,
// columns sorted within rows). The new CSR position of a kept base entry o is
// then prefix[o], because a subset keeps the order.
inline bool rtSpMSpMSubsetPrefix(long long rows, const int* baseOff, const int* baseCols,
                                 const int* newOff, const int* newCols, int* prefix) {
    long long n = 0;
    for (long long k = 0; k < rows; ++k) {
        int t = newOff[k];
        for (int o = baseOff[k]; o < baseOff[k + 1]; ++o) {
            prefix[o] = static_cast<int>(n);
            if (t < newOff[k + 1] && newCols[t] == baseCols[o]) { ++t; ++n; }
        }
        if (t != newOff[k + 1]) return false;   // a new entry is not in the base structure
    }
    prefix[rows > 0 ? baseOff[rows] : 0] = static_cast<int>(n);
    return true;
}

// New primitive ranges after a refit: primitive p keeps its triangle and now
// covers new entries [prefix[baseStart[p]], prefix[baseStart[p + 1]]). An empty
// range means the primitive is dead (its triangle is collapsed).
inline void rtSpMSpMRemapPrims(const std::vector<int>& baseStart, const int* prefix, std::vector<int>& newStart) {
    newStart.resize(baseStart.size());
    for (size_t p = 0; p < baseStart.size(); ++p) newStart[p] = prefix[baseStart[p]];
}

// Per-cell y range of the live primitives (for the ray interval) and whether
// the cell has any live primitive. Returns the number of live primitives.
inline long long rtSpMSpMCellBounds(const RtSpMSpMLayout& L, const std::vector<int>& primStart,
                                    std::vector<float>& ylo, std::vector<float>& yhi,
                                    std::vector<unsigned char>& cellLive) {
    ylo.assign(L.numCells, 0.0f);
    yhi.assign(L.numCells, 0.0f);
    cellLive.assign(L.numCells, 0);
    long long live = 0;
    for (long long c = 0; c < L.numCells; ++c) {
        for (long long p = L.cellPrimBase[c]; p < L.cellPrimBase[c + 1]; ++p) {
            if (primStart[p + 1] == primStart[p]) continue;
            ++live;
            const float y = L.primY[p];
            if (!cellLive[c]) { ylo[c] = yhi[c] = y; cellLive[c] = 1; }
            else { ylo[c] = std::min(ylo[c], y); yhi[c] = std::max(yhi[c], y); }
        }
    }
    return live;
}

// One ray per (A non-zero e, live cell of B row A_cols[e]). cellLive may be null
// (every cell is live). sortByCell lists the rays cell by cell (a counting sort,
// stable in e), so the lanes of a warp trace the same triangles; otherwise
// element by element as before. Returns the ray count; fills elem/cell when non-null.
inline long long rtSpMSpMBuildRays(long long A_nnz, const int* A_cols, const std::vector<long long>& cellBase,
                                   long long numCells, const unsigned char* cellLive, bool sortByCell,
                                   int* elem, int* cell) {
    auto live = [&](long long c) { return cellLive == nullptr || cellLive[c] != 0; };
    if (!sortByCell) {
        long long r = 0;
        for (long long e = 0; e < A_nnz; ++e) {
            const int k = A_cols[e];
            for (long long c = cellBase[k]; c < cellBase[k + 1]; ++c) {
                if (!live(c)) continue;
                if (elem) { elem[r] = static_cast<int>(e); cell[r] = static_cast<int>(c); }
                ++r;
            }
        }
        return r;
    }
    std::vector<long long> start(numCells + 1, 0);
    for (long long e = 0; e < A_nnz; ++e) {
        const int k = A_cols[e];
        for (long long c = cellBase[k]; c < cellBase[k + 1]; ++c)
            if (live(c)) ++start[c + 1];
    }
    for (long long c = 0; c < numCells; ++c) start[c + 1] += start[c];
    const long long R = start[numCells];
    if (elem == nullptr) return R;
    for (long long e = 0; e < A_nnz; ++e) {
        const int k = A_cols[e];
        for (long long c = cellBase[k]; c < cellBase[k + 1]; ++c) {
            if (!live(c)) continue;
            const long long r = start[c]++;
            elem[r] = static_cast<int>(e);
            cell[r] = static_cast<int>(c);
        }
    }
    return R;
}

#endif
