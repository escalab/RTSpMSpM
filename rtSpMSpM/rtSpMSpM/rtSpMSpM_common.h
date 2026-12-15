// Helpers shared by the host library, the device shaders and the CPU tests.
// No CUDA or OptiX dependency.
#ifndef RTSPMSPM_COMMON_H
#define RTSPMSPM_COMMON_H

#include <climits>

#if defined(__CUDACC__)
#define RTSPMSPM_HD __host__ __device__ __forceinline__
#else
#define RTSPMSPM_HD inline
#endif

// 64-bit finalizer (MurmurHash3 fmix64): spreads packed (row, col) keys evenly.
RTSPMSPM_HD unsigned long long rtSpMSpMMix(unsigned long long k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
}

RTSPMSPM_HD unsigned long long rtSpMSpMKey(int row, int col) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(row)) << 32) |
            static_cast<unsigned long long>(static_cast<unsigned int>(col));
}

// Bytes per output slot in each mode: hash mode keeps a 64-bit key on top of
// row, col and value; direct mode needs only row, col and value.
#define RTSPMSPM_HASH_SLOT_BYTES   20
#define RTSPMSPM_DIRECT_SLOT_BYTES 12

// Choose the size of C's output table for an output with at most maxNnzC
// non-zeros and shape rows x cols.
//   * Hash mode: maxNnzC * 1.5 + 1 slots (load factor <= 2/3).
//   * Direct mode: exactly rows * cols slots, slot = row * cols + col, with no
//     hashing or probing. Chosen whenever it needs no more memory than hash
//     mode, which also keeps the size within rows * cols as cusparseCreateCsr requires.
// Returns 0 if the table would need more than 2^32 - 1 slots.
inline long long rtSpMSpMChooseTableSize(long long maxNnzC, long long rows, long long cols) {
    if (rows <= 0 || cols <= 0) return 0;
    if (maxNnzC < 0) maxNnzC = 0;
    const long long full = (rows > LLONG_MAX / cols) ? LLONG_MAX : rows * cols;
    const long long hashed = maxNnzC + maxNnzC / 2 + 1;
    long long size = hashed;
    // Direct mode if it uses no more memory: full * 12 <= hashed * 20.
    if (static_cast<long double>(full) * RTSPMSPM_DIRECT_SLOT_BYTES <=
        static_cast<long double>(hashed) * RTSPMSPM_HASH_SLOT_BYTES) size = full;
    if (size > static_cast<long long>(UINT_MAX)) return 0;
    return size;
}

// Values for rtSpMSpM's `algorithm` argument.
//   RTSPMSPM_ALG_DEFAULT: accumulate with atomics into matC's table, as a hash
//     table or, when nnz(matC) == rows * cols, directly indexed.
//   RTSPMSPM_ALG_EXPAND: expand-sort-reduce (ESC). Every hit writes its
//     (row, col, product) to its own pre-assigned array slot with a plain store
//     (no atomics, no CAS, no probing); a GPU sort and reduce-by-key then
//     combines equal coordinates. matC receives the compacted result, sorted by
//     (row, col), in slots [0, nnz(C)). Needs about 12 bytes per product plus
//     sort scratch on the device.
#define RTSPMSPM_ALG_DEFAULT 0
#define RTSPMSPM_ALG_EXPAND  1

// ESC slot assignment. Non-zero e = A(i, k) owns the products
// [start_e, start_e + nnz(B row k)), where start_e is the running sum of B row
// lengths over A's non-zeros. The GAS stores B's triangles in CSR order, so the
// triangle hit for B(k, j) has primitive index q in [B_offsets[k], B_offsets[k+1])
// and its slot is start_e + (q - B_offsets[k]) = base[e] + q.
// Fills base[e] = start_e - B_offsets[k] and returns the total number of products.
inline unsigned long long rtSpMSpMExpandBases(long long A_nnz, const int* A_cols,
                                              const int* B_offsets, long long* base) {
    unsigned long long start = 0;
    for (long long e = 0; e < A_nnz; ++e) {
        const int k = A_cols[e];
        base[e] = static_cast<long long>(start) - B_offsets[k];
        start += static_cast<unsigned long long>(B_offsets[k + 1] - B_offsets[k]);
    }
    return start;
}

// ---------------------------------------------------
// Two-pass mode (rtSpMSpM_workEstimation + rtSpMSpM_compute)
// ---------------------------------------------------
// Launch phases (LaunchParams::phase)
#define RTSPMSPM_PHASE_ACCUMULATE 0   // single-pass modes: hash, direct, expand
#define RTSPMSPM_PHASE_SYMBOLIC   1   // pass 1: count distinct columns per row of C
#define RTSPMSPM_PHASE_NUMERIC    2   // pass 2: add products into exact CSR slots

// Per-row upper bound on nnz(C row i): min(sum_k nnz(B row k) over A(i,k), N).
// Returns the total.
inline long long rtSpMSpMRowBounds(long long M, long long N, const int* A_offsets, const int* A_cols,
                                   const int* B_offsets, long long* rowBound) {
    long long total = 0;
    for (long long i = 0; i < M; ++i) {
        long long products = 0;
        for (int j = A_offsets[i]; j < A_offsets[i + 1]; ++j) {
            const int k = A_cols[j];
            products += B_offsets[k + 1] - B_offsets[k];
        }
        rowBound[i] = products < N ? products : N;
        total += rowBound[i];
    }
    return total;
}

// Lay out the pass-1 column sets, one private segment of 32-bit words per row:
//   * bitmap row: ceil(N / 32) words, bit j set when column j occurs
//   * hash row:   bound + bound / 2 + 1 words, open addressing, a slot holds col + 1 (0 = empty)
// Each row uses whichever is smaller, so dense rows cost N bits and sparse
// rows cost about 6 bytes per possible output. All words start at 0.
// segOffset has M + 1 entries (in words); returns the total number of words.
inline long long rtSpMSpMSymbolicPlan(long long M, long long N, const long long* rowBound,
                                      long long* segOffset, unsigned char* isBitmap) {
    const long long bitmapWords = (N + 31) / 32;
    long long total = 0;
    for (long long i = 0; i < M; ++i) {
        segOffset[i] = total;
        const long long b = rowBound[i];
        if (b == 0) { isBitmap[i] = 0; continue; }
        const long long hashWords = b + b / 2 + 1;
        isBitmap[i] = bitmapWords <= hashWords ? 1 : 0;
        total += isBitmap[i] ? bitmapWords : hashWords;
    }
    segOffset[M] = total;
    return total;
}

// Hash for a column inside a row's segment
RTSPMSPM_HD unsigned int rtSpMSpMColSlot(int col, unsigned long long segWords) {
    return static_cast<unsigned int>(rtSpMSpMMix(static_cast<unsigned long long>(static_cast<unsigned int>(col))) % segWords);
}

// Slot holding col in a row's hash segment (values are col + 1, 0 = empty), or -1
RTSPMSPM_HD long long rtSpMSpMHashFind(const unsigned int* words, unsigned long long size, int col) {
    const unsigned int v = static_cast<unsigned int>(col) + 1u;
    unsigned int slot = rtSpMSpMColSlot(col, size);
    for (unsigned long long p = 0; p < size; ++p) {
        const unsigned int cur = words[slot];
        if (cur == v) return slot;
        if (cur == 0u) return -1;
        slot = (slot + 1 == size) ? 0u : slot + 1;
    }
    return -1;
}

// Pass-2 lookup methods (LaunchParams::lookup)
//   RANK:    O(1) for bitmap rows (per-word rank + popcount), one hash probe for
//            hash rows; reads only the pass-1 sets and their rank/position array.
//   BSEARCH: binary search in C's column indices (Rev 6 behavior).
#define RTSPMSPM_LOOKUP_RANK    0
#define RTSPMSPM_LOOKUP_BSEARCH 1

// Position of col in the sorted range cols[lo, hi), or -1
RTSPMSPM_HD long long rtSpMSpMFindCol(const int* cols, long long lo, long long hi, int col) {
    while (lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        const int c = cols[mid];
        if (c == col) return mid;
        if (c < col) lo = mid + 1; else hi = mid;
    }
    return -1;
}

// ---------------------------------------------------
// Row splitting (load balance, Rev 8)
// ---------------------------------------------------
// A ray for A(i, k) walks all of B's row k, so one long row of B makes every
// ray that reaches it do that many any-hit calls in sequence. With splitting,
// row k is cut into chunks of at most S non-zeros. Each chunk is its own
// "virtual row" with its own grid cell in the GAS, and A(i, k) launches one ray
// per chunk. Primitive indices (B's CSR order) do not change.
// vbase[k] = first virtual row of B row k (B_rows + 1 entries); returns the
// number of virtual rows.
inline long long rtSpMSpMSplitRows(long long B_rows, const int* B_off, int S, long long* vbase) {
    long long v = 0;
    for (long long k = 0; k < B_rows; ++k) {
        vbase[k] = v;
        const long long len = B_off[k + 1] - B_off[k];
        v += (len + S - 1) / S;
    }
    vbase[B_rows] = v;
    return v;
}

// Virtual row of every B non-zero (what the GAS builder places)
inline void rtSpMSpMVirtualRowOfNnz(long long B_rows, const int* B_off, int S, const long long* vbase, int* vrow) {
    for (long long k = 0; k < B_rows; ++k)
        for (int q = B_off[k]; q < B_off[k + 1]; ++q)
            vrow[q] = static_cast<int>(vbase[k] + (q - B_off[k]) / S);
}

// One ray per (A non-zero, chunk of its B row): returns the ray count and, if
// rayElem/rayVrow are non-null, fills them.
inline long long rtSpMSpMSplitRays(long long A_nnz, const int* A_cols, const long long* vbase,
                                   int* rayElem, int* rayVrow) {
    long long r = 0;
    for (long long e = 0; e < A_nnz; ++e) {
        const int k = A_cols[e];
        for (long long v = vbase[k]; v < vbase[k + 1]; ++v, ++r) {
            if (rayElem) { rayElem[r] = static_cast<int>(e); rayVrow[r] = static_cast<int>(v); }
        }
    }
    return r;
}

// Fused two-pass (Rev 8): the symbolic launch also accumulates values, so
// compute only gathers them and needs no second RT launch. Values live next
// to the pass-1 sets: N floats per bitmap row (indexed by column), one float
// per slot for hash rows. valOffset has M + 1 entries; returns total floats.
inline long long rtSpMSpMFusedValueLayout(long long M, long long N, const long long* segOffset,
                                          const unsigned char* isBitmap, long long* valOffset) {
    long long total = 0;
    for (long long i = 0; i < M; ++i) {
        valOffset[i] = total;
        total += isBitmap[i] ? N : (segOffset[i + 1] - segOffset[i]);
    }
    valOffset[M] = total;
    return total;
}

// Direct mode is in use exactly when the table has one slot per coordinate.
inline bool rtSpMSpMIsDirect(long long tableSize, long long rows, long long cols) {
    return rows > 0 && cols > 0 && rows <= LLONG_MAX / cols && tableSize == rows * cols;
}

#endif
