#ifndef RTSPMSPM_STRUCT_H
#define RTSPMSPM_STRUCT_H

#include <cuda_runtime.h>
#include <optix_types.h>
#include "rtSpMSpM_common.h"

// ---------------------------------------------------
// Geometry layout shared by the GAS builder (host) and the ray generator (device)
// ---------------------------------------------------
// Row k of B is placed at grid cell (x, z) = (k % W, k / W) and each non-zero
// B(k, j) is a small triangle in the plane y = j. Keeping x and z below W keeps
// the +/-0.2 triangle extent and the 0.01 ray offsets well above float precision
// for every 32-bit row index (with W = 65536, x < 2^16 and z < 2^15, so the
// float ulp is at most 2^-8). Matrices with at most W rows get exactly the
// original single-row-of-cells layout (z = 0).
#define RTSPMSPM_ROW_GRID_WIDTH 65536

__host__ __device__ inline float rtSpMSpMRowToX(int row) {
    return static_cast<float>(row % RTSPMSPM_ROW_GRID_WIDTH);
}
__host__ __device__ inline float rtSpMSpMRowToZ(int row) {
    return static_cast<float>(row / RTSPMSPM_ROW_GRID_WIDTH);
}

// Value stored in an empty hash-key slot (all bits set). Real keys pack two
// non-negative 32-bit indices, so they can never equal this.
#define RTSPMSPM_EMPTY_KEY 0xFFFFFFFFFFFFFFFFull

// Custom data structure appended to the SBT Hit Group Record
struct HitGroupData {
    float* B_vals;
    int*   B_col_indices;
};

// Generic SBT Record Template
template <typename T>
struct SbtRecord {
    __align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

typedef SbtRecord<HitGroupData> HitGroupSbtRecord;

struct LaunchParams {
    OptixTraversableHandle traversable;
    float* A_vals;
    int*   A_row_indices;
    int*   A_col_indices;
    float  alpha;                      // C = alpha * A * B
    // Hash table holding C. A slot is owned by whoever wins the 64-bit CAS on
    // C_hash_table_keys; rows/cols are written once by that owner for output.
    unsigned long long* C_hash_table_keys;
    float* C_hash_table_vals;
    int*   C_hash_table_rows;
    int*   C_hash_table_cols;
    unsigned int  hash_table_size;
    int           direct_cols;         // > 0: direct mode, slot = row * direct_cols + col (no keys, no probing)
    // Expand mode (RTSPMSPM_ALG_EXPAND) when expand_keys != nullptr:
    // product slot = expand_base[element] + primitive index (see rtSpMSpMExpandBases)
    const long long*    expand_base;
    unsigned long long* expand_keys;
    float*              expand_vals;
    // Two-pass mode (see rtSpMSpM_common.h)
    int                 phase;            // RTSPMSPM_PHASE_*
    const long long*    sym_seg_offset;   // per row of C, M + 1 entries, in 32-bit words
    const unsigned char* sym_row_bitmap;  // 1: row segment is a bitmap, 0: a hash set
    unsigned int*       sym_words;        // pass 1 column sets
    int*                sym_row_counts;   // pass 1 output: distinct columns per row
    const int*          C_row_offsets;    // pass 2: CSR of C (values go to C_hash_table_vals)
    const int*          C_col_indices;
    int                 lookup;           // RTSPMSPM_LOOKUP_*
    // Explicit rays (row splitting, ray sorting, GAS reuse): when ray_elem != nullptr,
    // launch index r traces A non-zero ray_elem[r] in cell ray_vrow[r]
    // (see rtSpMSpM_layout.h); otherwise the cell is the A non-zero's column.
    const int*          ray_elem;
    const int*          ray_vrow;
    // Grouped / remapped primitives (Rev 10): primitive p covers B entries
    // [prim_start[p], prim_start[p + 1]); nullptr means primitive p is B entry p.
    const int*          prim_start;
    // Ray interval (RTSPMSPM_TMAX): per cell, the y range of its triangles
    const float*        cell_ylo;
    const float*        cell_yhi;
    // Fused two-pass: the symbolic launch also adds products into sym_vals
    int                 fused;
    const long long*    sym_val_offset;   // per row, M + 1 entries, in floats
    float*              sym_vals;
    const unsigned int* sym_aux;          // rank lookup: bitmap rows hold the number of set bits before each
                                          // word; hash rows hold each slot's position within the row
    unsigned int* overflow_count;      // products dropped because the table was full
};

#endif
