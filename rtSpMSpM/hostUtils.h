// Host-only helpers for the benchmark driver: Matrix Market loading and
// output-size estimation. No CUDA dependency, so it can be unit-tested with g++.
#ifndef RTSPMSPM_HOST_UTILS_H
#define RTSPMSPM_HOST_UTILS_H

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static inline std::string toLowerStr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Read a Matrix Market coordinate file into CSR (zero-based, columns sorted
// within each row, duplicate entries summed).
//   * field: real, integer or pattern (pattern entries get value 1)
//   * symmetry: general, symmetric, skew-symmetric (hermitian is treated as symmetric)
//   * array format and complex values are rejected.
// A file without the %%MatrixMarket banner is read as "coordinate real general".
// Returns the length of the longest row. Exits on malformed input.
inline int loadCSRFile(const char* filename, int& rows, int& cols, int& nnz,
                       std::vector<int>& row_offsets, std::vector<int>& col_indices,
                       std::vector<float>& values) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open dataset file " << filename << "\n";
        std::exit(EXIT_FAILURE);
    }

    std::string field = "real", symmetry = "general";
    std::string line;
    bool firstLine = true;
    // 1. Parse the banner, skip comments; the first other line has the sizes
    while (std::getline(file, line)) {
        if (firstLine && line.rfind("%%", 0) == 0) {
            std::stringstream banner(line);
            std::string tag, object, format;
            banner >> tag >> object >> format >> field >> symmetry;
            tag = toLowerStr(tag); object = toLowerStr(object); format = toLowerStr(format);
            field = toLowerStr(field); symmetry = toLowerStr(symmetry);
            if (tag != "%%matrixmarket" || object != "matrix" || format != "coordinate") {
                std::cerr << "Error: " << filename << ": only 'matrix coordinate' Matrix Market files are supported\n";
                std::exit(EXIT_FAILURE);
            }
            if (field != "real" && field != "integer" && field != "pattern" && field != "double") {
                std::cerr << "Error: " << filename << ": unsupported field '" << field << "'\n";
                std::exit(EXIT_FAILURE);
            }
            if (symmetry != "general" && symmetry != "symmetric" &&
                symmetry != "skew-symmetric" && symmetry != "hermitian") {
                std::cerr << "Error: " << filename << ": unsupported symmetry '" << symmetry << "'\n";
                std::exit(EXIT_FAILURE);
            }
        }
        firstLine = false;
        if (line.empty() || line[0] == '%') continue;
        break;
    }

    // 2. Read matrix dimensions: rows, columns, and number of stored entries
    long long fileEntries = -1;
    {
        std::stringstream ss(line);
        if (!(ss >> rows >> cols >> fileEntries) || rows < 0 || cols < 0 || fileEntries < 0) {
            std::cerr << "Error: " << filename << ": bad size line\n";
            std::exit(EXIT_FAILURE);
        }
    }
    const bool pattern = (field == "pattern");
    const bool mirror  = (symmetry != "general");
    const float mirrorSign = (symmetry == "skew-symmetric") ? -1.0f : 1.0f;

    // 3. Read the triplets (Matrix Market is 1-based)
    std::vector<int> coo_row, coo_col;
    std::vector<float> coo_val;
    coo_row.reserve(mirror ? 2 * fileEntries : fileEntries);
    coo_col.reserve(coo_row.capacity());
    coo_val.reserve(coo_row.capacity());
    for (long long i = 0; i < fileEntries; ++i) {
        long long r, c;
        double v = 1.0;
        if (!(file >> r >> c) || (!pattern && !(file >> v))) {
            std::cerr << "Error: " << filename << ": expected " << fileEntries << " entries, file ended after " << i << "\n";
            std::exit(EXIT_FAILURE);
        }
        if (r < 1 || r > rows || c < 1 || c > cols) {
            std::cerr << "Error: " << filename << ": entry (" << r << ", " << c << ") out of range\n";
            std::exit(EXIT_FAILURE);
        }
        coo_row.push_back(static_cast<int>(r - 1));
        coo_col.push_back(static_cast<int>(c - 1));
        coo_val.push_back(static_cast<float>(v));
        if (mirror && r != c) {   // symmetric files store only one triangle
            coo_row.push_back(static_cast<int>(c - 1));
            coo_col.push_back(static_cast<int>(r - 1));
            coo_val.push_back(mirrorSign * static_cast<float>(v));
        }
    }
    file.close();

    // 4. Convert COO to CSR: count per row, prefix sum, scatter
    const size_t n = coo_row.size();
    std::vector<int> offsets(rows + 1, 0);
    for (size_t i = 0; i < n; ++i) offsets[coo_row[i] + 1]++;
    for (int i = 0; i < rows; ++i) offsets[i + 1] += offsets[i];

    std::vector<int> cur(offsets.begin(), offsets.end() - 1);
    std::vector<int> tmp_cols(n);
    std::vector<float> tmp_vals(n);
    for (size_t i = 0; i < n; ++i) {
        int dest = cur[coo_row[i]]++;
        tmp_cols[dest] = coo_col[i];
        tmp_vals[dest] = coo_val[i];
    }

    // 5. Sort columns within each row and sum duplicates
    row_offsets.assign(rows + 1, 0);
    col_indices.clear();
    values.clear();
    col_indices.reserve(n);
    values.reserve(n);
    std::vector<int> perm;
    int longest = 0;
    for (int i = 0; i < rows; ++i) {
        int b = offsets[i], e = offsets[i + 1];
        perm.resize(e - b);
        std::iota(perm.begin(), perm.end(), b);
        std::sort(perm.begin(), perm.end(), [&](int x, int y) { return tmp_cols[x] < tmp_cols[y]; });
        for (int p : perm) {
            if (static_cast<int>(col_indices.size()) > row_offsets[i] && col_indices.back() == tmp_cols[p]) {
                values.back() += tmp_vals[p];
            } else {
                col_indices.push_back(tmp_cols[p]);
                values.push_back(tmp_vals[p]);
            }
        }
        row_offsets[i + 1] = static_cast<int>(col_indices.size());
        longest = std::max(longest, row_offsets[i + 1] - row_offsets[i]);
    }
    nnz = static_cast<int>(col_indices.size());

    std::cout << "Successfully loaded and converted " << filename
              << " (" << rows << "x" << cols << ", nnz=" << nnz << ", " << field << " " << symmetry
              << ", longest row=" << longest << ")\n";
    return longest;
}

// A CSR matrix in host memory (zero-based, columns sorted within rows)
struct HostCsr {
    int rows = 0, cols = 0;
    std::vector<int> rowOffsets, colIndices;
    std::vector<float> values;
    long long nnz() const { return static_cast<long long>(colIndices.size()); }
};

// Load a Matrix Market file as a HostCsr (exits on error, like loadCSRFile)
inline HostCsr loadMatrix(const char* filename) {
    HostCsr m;
    int nnz = 0;
    loadCSRFile(filename, m.rows, m.cols, nnz, m.rowOffsets, m.colIndices, m.values);
    return m;
}

// Upper bound on nnz(A*B) from the structure alone: for each row i of A, the
// number of products sum_k nnz(B row k), capped at the number of columns of B.
inline long long spgemmNnzUpperBound(int A_rows, const std::vector<int>& A_row_offsets,
                                     const std::vector<int>& A_col_indices,
                                     const std::vector<int>& B_row_offsets, int B_cols) {
    long long total = 0;
    for (int i = 0; i < A_rows; ++i) {
        long long products = 0;
        for (int j = A_row_offsets[i]; j < A_row_offsets[i + 1]; ++j) {
            int k = A_col_indices[j];
            products += B_row_offsets[k + 1] - B_row_offsets[k];
        }
        total += std::min<long long>(products, B_cols);
    }
    return total;
}

// Compare an unordered COO result (e.g. the non-empty slots of the RT output
// table) with a reference CSR matrix whose columns are sorted within rows.
// A value matches when |got - expected| <= relTol * max(1, |expected|): an
// absolute tolerance alone fails on matrices with large entries, where fp32
// sums in a different order differ by more than 1e-3.
// Entries missing on either side only count if their magnitude is above the
// tolerance (structural zeros are ignored). Coordinates that appear more than
// once in the COO input are counted as duplicates.
struct ValidationResult {
    long long compared = 0, mismatched = 0, missing = 0, extra = 0, duplicates = 0;
    double maxAbsErr = 0, maxRelErr = 0;
    bool passed() const { return mismatched == 0 && missing == 0 && extra == 0 && duplicates == 0; }
};

inline ValidationResult validateCooAgainstCsr(std::vector<int> rows, std::vector<int> cols, std::vector<float> vals,
                                              int nRows, const std::vector<int>& refOffsets,
                                              const std::vector<int>& refCols, const std::vector<float>& refVals,
                                              double relTol) {
    ValidationResult r;
    // Sort the COO by (row, col): pack each coordinate into one 64-bit key next
    // to its index so the sort works on contiguous data. Then reorder in place.
    {
        std::vector<std::pair<uint64_t, uint32_t>> packed(rows.size());
        for (size_t t = 0; t < rows.size(); ++t)
            packed[t] = {(static_cast<uint64_t>(static_cast<uint32_t>(rows[t])) << 32) | static_cast<uint32_t>(cols[t]),
                         static_cast<uint32_t>(t)};
        std::sort(packed.begin(), packed.end());
        std::vector<float> sortedVals(vals.size());
        for (size_t t = 0; t < packed.size(); ++t) {
            rows[t] = static_cast<int>(packed[t].first >> 32);
            cols[t] = static_cast<int>(packed[t].first & 0xFFFFFFFFu);
            sortedVals[t] = vals[packed[t].second];
        }
        vals.swap(sortedVals);
    }
    std::vector<size_t> order(rows.size());
    std::iota(order.begin(), order.end(), 0);   // identity: data is now sorted
    auto tol = [&](double ref) { return relTol * std::max(1.0, std::fabs(ref)); };
    size_t p = 0;
    for (int i = 0; i < nRows; ++i) {
        int q = refOffsets[i];
        const int qe = refOffsets[i + 1];
        while (p < order.size() && rows[order[p]] < i) ++p;   // rows outside the reference range
        while (true) {
            bool haveGot = p < order.size() && rows[order[p]] == i;
            bool haveRef = q < qe;
            if (!haveGot && !haveRef) break;
            int gc = haveGot ? cols[order[p]] : INT32_MAX;
            int rc = haveRef ? refCols[q] : INT32_MAX;
            if (haveGot && p > 0 && rows[order[p - 1]] == i && cols[order[p - 1]] == gc) {
                ++r.duplicates; ++p; continue;
            }
            if (gc == rc) {
                double e = std::fabs(static_cast<double>(vals[order[p]]) - refVals[q]);
                r.maxAbsErr = std::max(r.maxAbsErr, e);
                r.maxRelErr = std::max(r.maxRelErr, e / std::max(1.0, std::fabs(static_cast<double>(refVals[q]))));
                if (e > tol(refVals[q])) ++r.mismatched;
                ++r.compared; ++p; ++q;
            } else if (gc < rc) {
                if (std::fabs(vals[order[p]]) > tol(0)) ++r.extra;
                ++p;
            } else {
                if (std::fabs(refVals[q]) > tol(refVals[q])) ++r.missing;
                ++q;
            }
        }
    }
    for (; p < order.size(); ++p) if (std::fabs(vals[order[p]]) > tol(0)) ++r.extra;
    return r;
}

// Compare two CSR matrices (see validateCooAgainstCsr for the tolerance rules)
inline ValidationResult validateCsrAgainstCsr(const HostCsr& got, const HostCsr& ref, double relTol) {
    std::vector<int> rows(got.colIndices.size());
    for (int i = 0; i < got.rows; ++i)
        for (int j = got.rowOffsets[i]; j < got.rowOffsets[i + 1]; ++j) rows[j] = i;
    return validateCooAgainstCsr(rows, got.colIndices, got.values, ref.rows, ref.rowOffsets, ref.colIndices,
                                 ref.values, relTol);
}

#endif
