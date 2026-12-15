#include <cuda_runtime.h>
#include <optix_device.h>
#include "rtSpMSpM_struct.h"

extern "C" __constant__ LaunchParams params;

// ---------------------------------------------------
// 1. Ray Generation Program
// ---------------------------------------------------
// One ray per non-zero A(i, k). The ray is placed on B's row-k cell and travels
// along +y, so it crosses exactly the triangles of row k of B (one per B(k, j)).
extern "C" __global__ void __raygen__spmspm() {
    const uint3 idx = optixGetLaunchIndex();
    // With row splitting each ray covers one chunk (virtual row) of B's row
    const int element_idx = params.ray_elem ? params.ray_elem[idx.x] : static_cast<int>(idx.x);

    const int   row_A = params.A_row_indices[element_idx];
    const int   col_A = params.A_col_indices[element_idx];
    const float val_A = params.A_vals[element_idx];
    const int   cell  = params.ray_elem ? params.ray_vrow[idx.x] : col_A;

    // Shift X and Z slightly off the triangle centers / zero planes to avoid
    // edge and vertex hits. By default start at y = -1 so column 0 is hit at
    // t > 0 and run far past any column. With RTSPMSPM_TMAX the ray covers only
    // its cell's triangles, with a 0.5 margin at both ends (t = tmax exactly
    // would miss the last one).
    float y0 = -1.0f, tmax = 1e16f;
    if (params.cell_ylo != nullptr) {
        y0 = params.cell_ylo[cell] - 0.5f;
        tmax = params.cell_yhi[cell] - params.cell_ylo[cell] + 1.0f;
    }
    const float3 ray_origin = make_float3(rtSpMSpMRowToX(cell) + 0.01f,
                                          y0,
                                          rtSpMSpMRowToZ(cell) + 0.01f);
    const float3 ray_direction = make_float3(0.0f, 1.0f, 0.0f);

    unsigned int p0 = static_cast<unsigned int>(row_A);
    unsigned int p1 = __float_as_uint(val_A);
    // Expand mode: this ray's slot base, split over two payload registers
    unsigned long long base = params.expand_keys
        ? static_cast<unsigned long long>(params.expand_base[element_idx]) : 0ull;
    unsigned int p2 = static_cast<unsigned int>(base & 0xFFFFFFFFull);
    unsigned int p3 = static_cast<unsigned int>(base >> 32);

    optixTrace(
        params.traversable,
        ray_origin,
        ray_direction,
        0.0f,                     // tmin
        tmax,
        0.0f,                     // rayTime
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_NONE,      // Do NOT terminate on first hit
        0,                        // sbtOffset
        1,                        // sbtStride
        0,                        // missSbtIndex
        p0, p1, p2, p3
    );
}

// ---------------------------------------------------
// 2. Any-Hit Program (Multiplication & Hash Accumulation)
// ---------------------------------------------------
// One product A(row_A, k) * B(k, col_B), where primitive_idx is B's CSR
// position of the entry (the name is kept from when one triangle was one entry).
static __forceinline__ __device__ void processEntry(const int row_A, const float val_A,
                                                    const unsigned int primitive_idx,
                                                    const HitGroupData* sbt_data) {
    const int   col_B = sbt_data->B_col_indices[primitive_idx];

    // Two-pass mode, pass 1 (symbolic): record that column col_B occurs in row
    // row_A of C and count it the first time. Each row has its own segment, so
    // only threads working on the same row ever touch the same words.
    if (params.phase == RTSPMSPM_PHASE_SYMBOLIC) {
        const long long seg = params.sym_seg_offset[row_A];
        unsigned int* words = params.sym_words + seg;
        // Fused mode: also accumulate A * B (alpha is applied when compute gathers)
        float* vals = params.fused ? params.sym_vals + params.sym_val_offset[row_A] : nullptr;
        const float prod = params.fused ? val_A * sbt_data->B_vals[primitive_idx] : 0.0f;
        if (params.sym_row_bitmap[row_A]) {
            if (vals) atomicAdd(&vals[col_B], prod);
            unsigned int* word = words + (col_B >> 5);
            const unsigned int bit = 1u << (col_B & 31);
            // Plain read first: most hits in a dense row find the bit already set.
            if ((*reinterpret_cast<volatile unsigned int*>(word) & bit) == 0) {
                if ((atomicOr(word, bit) & bit) == 0) atomicAdd(&params.sym_row_counts[row_A], 1);
            }
        } else {
            const unsigned long long size = static_cast<unsigned long long>(params.sym_seg_offset[row_A + 1] - seg);
            const unsigned int v = static_cast<unsigned int>(col_B) + 1u;   // 0 marks an empty slot
            unsigned int slot = rtSpMSpMColSlot(col_B, size);
            bool done = false;
            for (unsigned long long p = 0; p < size; ++p) {
                unsigned int cur = *reinterpret_cast<volatile unsigned int*>(&words[slot]);
                if (cur == 0u) {
                    cur = atomicCAS(&words[slot], 0u, v);
                    if (cur == 0u) {
                        atomicAdd(&params.sym_row_counts[row_A], 1);
                        if (vals) atomicAdd(&vals[slot], prod);
                        done = true;
                        break;
                    }
                }
                if (cur == v) { if (vals) atomicAdd(&vals[slot], prod); done = true; break; }
                slot = (slot + 1 == size) ? 0u : slot + 1;
            }
            if (!done) atomicAdd(params.overflow_count, 1u);   // cannot happen: segment > row bound
        }
        return;
    }

    const float val_B = sbt_data->B_vals[primitive_idx];
    const float product = params.alpha * val_A * val_B;

    // Two-pass mode, pass 2 (numeric): C's CSR structure is final and its
    // columns are sorted, so the exact slot is a binary search in row_A.
    if (params.phase == RTSPMSPM_PHASE_NUMERIC) {
        long long pos;
        if (params.lookup == RTSPMSPM_LOOKUP_BSEARCH) {
            pos = rtSpMSpMFindCol(params.C_col_indices, params.C_row_offsets[row_A],
                                  params.C_row_offsets[row_A + 1], col_B);
        } else {
            // Rank lookup: only the small pass-1 structures are read, not C's columns.
            const long long seg = params.sym_seg_offset[row_A];
            const unsigned int* words = params.sym_words + seg;
            const unsigned int* aux = params.sym_aux + seg;
            if (params.sym_row_bitmap[row_A]) {
                const int w = col_B >> 5;
                const unsigned int below = words[w] & ((1u << (col_B & 31)) - 1u);
                pos = params.C_row_offsets[row_A] + aux[w] + __popc(below);
            } else {
                const unsigned long long size = static_cast<unsigned long long>(params.sym_seg_offset[row_A + 1] - seg);
                const long long slot = rtSpMSpMHashFind(words, size, col_B);
                pos = slot < 0 ? -1LL : static_cast<long long>(params.C_row_offsets[row_A]) + aux[slot];
            }
        }
        if (pos >= 0) atomicAdd(&params.C_hash_table_vals[pos], product);
        else          atomicAdd(params.overflow_count, 1u);   // cannot happen if pass 1 matched
        return;
    }

    // Expand mode: each (ray, triangle) pair owns exactly one array slot, so a
    // plain store suffices; equal coordinates are combined later by sort + reduce.
    if (params.expand_keys != nullptr) {
        const unsigned long long base =
            (static_cast<unsigned long long>(optixGetPayload_3()) << 32) | optixGetPayload_2();
        const unsigned long long slot = base + primitive_idx;   // two's-complement wrap gives base + q
        params.expand_keys[slot] = rtSpMSpMKey(row_A, col_B);
        params.expand_vals[slot] = product;
        return;
    }

    // Direct mode: the table has one slot per coordinate of C, so the slot is
    // known and there is nothing to claim. Every writer stores the same row/col.
    if (params.direct_cols > 0) {
        const unsigned long long slot =
            static_cast<unsigned long long>(row_A) * static_cast<unsigned long long>(params.direct_cols) +
            static_cast<unsigned long long>(col_B);
        params.C_hash_table_rows[slot] = row_A;
        params.C_hash_table_cols[slot] = col_B;
        atomicAdd(&params.C_hash_table_vals[slot], product);
        return;
    }

    // The (row, col) pair is one 64-bit key claimed with a single CAS, so two
    // threads can never see a half-claimed slot and insert duplicates.
    const unsigned long long key = rtSpMSpMKey(row_A, col_B);

    const unsigned int size = params.hash_table_size;
    unsigned int slot = static_cast<unsigned int>(rtSpMSpMMix(key) % size);

    unsigned long long* keys = params.C_hash_table_keys;
    bool done = false;

    for (unsigned int probes = 0; probes < size; ++probes) {
        // Plain (non-atomic) read first; only pay for the CAS on an empty slot.
        unsigned long long cur = *reinterpret_cast<volatile unsigned long long*>(&keys[slot]);
        if (cur == RTSPMSPM_EMPTY_KEY) {
            cur = atomicCAS(&keys[slot], RTSPMSPM_EMPTY_KEY, key);
            if (cur == RTSPMSPM_EMPTY_KEY) {
                // We own the slot: publish coordinates for the output arrays.
                params.C_hash_table_rows[slot] = row_A;
                params.C_hash_table_cols[slot] = col_B;
                cur = key;
            }
        }
        if (cur == key) {
            atomicAdd(&params.C_hash_table_vals[slot], product);
            done = true;
            break;
        }
        slot = (slot + 1 == size) ? 0 : slot + 1;
    }

    if (!done) {
        // Table full: record it so the host can report failure instead of
        // silently returning a wrong result.
        atomicAdd(params.overflow_count, 1u);
    }

}

extern "C" __global__ void __anyhit__spmspm() {
    const int   row_A = static_cast<int>(optixGetPayload_0());
    const float val_A = __uint_as_float(optixGetPayload_1());
    const unsigned int prim = optixGetPrimitiveIndex();
    const HitGroupData* sbt_data = reinterpret_cast<const HitGroupData*>(optixGetSbtDataPointer());
    if (params.prim_start == nullptr) {
        processEntry(row_A, val_A, prim, sbt_data);
    } else {
        // Grouped triangle (RTSPMSPM_GROUP) or remapped after a refit: all its B entries
        const int end = params.prim_start[prim + 1];
        for (int q = params.prim_start[prim]; q < end; ++q)
            processEntry(row_A, val_A, static_cast<unsigned int>(q), sbt_data);
    }
    // Keep traversing to the next triangle of this B row.
    optixIgnoreIntersection();
}

// ---------------------------------------------------
// 3. Empty Fallback Miss Program
// ---------------------------------------------------
extern "C" __global__ void __miss__spmspm() {
    // No operation needed for missing intersections
}
