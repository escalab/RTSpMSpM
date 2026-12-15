// CPU-only tests for pieces of rtSpMSpM that don't need a GPU:
//   1. Matrix Market loader (banner handling, symmetry, pattern, sorting, duplicates)
//   2. nnz(C) upper bound used to size the hash table
//   3. Ray/triangle placement in float precision (old vs new row layout)
//   4. Concurrent hash insertion: old two-CAS scheme vs new 64-bit-key scheme
//   5. Rev 10 layout: grouped primitives, subset remap for refits, ray lists
// Build: g++ -O2 -std=c++17 -pthread -I.. host_tests.cpp -o host_tests
#include "hostUtils.h"
#include "rtSpMSpM/rtSpMSpM_common.h"
#include "rtSpMSpM/rtSpMSpM_layout.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <algorithm>
#include <random>
#include <thread>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static std::string writeTmp(const char* name, const char* text) {
    std::string p = std::string("/tmp/") + name;
    std::ofstream(p) << text;
    return p;
}

static void testLoader() {
    int r, c, n;
    std::vector<int> ro, ci; std::vector<float> v;

    // Symmetric: lower triangle stored, off-diagonals mirrored
    auto p = writeTmp("sym.mtx", "%%MatrixMarket matrix coordinate real symmetric\n% c\n3 3 3\n1 1 2.0\n3 1 5.0\n2 2 1.5\n");
    int longest = loadCSRFile(p.c_str(), r, c, n, ro, ci, v);
    CHECK(n == 4); CHECK(longest == 2);
    CHECK((ro == std::vector<int>{0, 2, 3, 4}));
    CHECK((ci == std::vector<int>{0, 2, 1, 0}));
    CHECK((v == std::vector<float>{2.0f, 5.0f, 1.5f, 5.0f}));

    // Skew-symmetric: mirrored entry is negated
    p = writeTmp("skew.mtx", "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 3.0\n");
    loadCSRFile(p.c_str(), r, c, n, ro, ci, v);
    CHECK(n == 2); CHECK((ci == std::vector<int>{1, 0})); CHECK((v == std::vector<float>{-3.0f, 3.0f}));

    // Pattern: no value column, values are 1; unsorted columns get sorted
    p = writeTmp("pat.mtx", "%%MatrixMarket matrix coordinate pattern general\n2 4 3\n1 4\n1 2\n2 3\n");
    longest = loadCSRFile(p.c_str(), r, c, n, ro, ci, v);
    CHECK(n == 3); CHECK(longest == 2);
    CHECK((ci == std::vector<int>{1, 3, 2})); CHECK((v == std::vector<float>{1, 1, 1}));

    // Duplicates are summed; last row is the longest (old loader missed it)
    p = writeTmp("dup.mtx", "%%MatrixMarket matrix coordinate integer general\n2 3 5\n1 1 1\n2 3 2\n2 1 4\n2 3 3\n2 2 1\n");
    longest = loadCSRFile(p.c_str(), r, c, n, ro, ci, v);
    CHECK(n == 4); CHECK(longest == 3);
    CHECK((ci == std::vector<int>{0, 0, 1, 2})); CHECK((v == std::vector<float>{1, 4, 1, 5}));

    // No banner: read as real general (old behavior)
    p = writeTmp("nob.mtx", "2 2 2\n1 2 0.5\n2 1 0.25\n");
    loadCSRFile(p.c_str(), r, c, n, ro, ci, v);
    CHECK(n == 2); CHECK((v == std::vector<float>{0.5f, 0.25f}));
}

static void testUpperBound() {
    std::mt19937 rng(1);
    for (int trial = 0; trial < 50; ++trial) {
        int M = 1 + rng() % 40, K = 1 + rng() % 40, N = 1 + rng() % 40;
        auto rnd = [&](int rows, int cols, double d, std::vector<int>& ro, std::vector<int>& ci) {
            ro.assign(rows + 1, 0); ci.clear();
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < cols; ++j) if (std::uniform_real_distribution<>(0, 1)(rng) < d) ci.push_back(j);
                ro[i + 1] = ci.size();
            }
        };
        std::vector<int> aro, aci, bro, bci;
        double d = std::uniform_real_distribution<>(0.01, 0.5)(rng);
        rnd(M, K, d, aro, aci); rnd(K, N, d, bro, bci);
        long long exact = 0;
        for (int i = 0; i < M; ++i) {
            std::vector<char> seen(N, 0);
            for (int j = aro[i]; j < aro[i + 1]; ++j)
                for (int q = bro[aci[j]]; q < bro[aci[j] + 1]; ++q) seen[bci[q]] = 1;
            for (char s : seen) exact += s;
        }
        long long bound = spgemmNnzUpperBound(M, aro, aci, bro, N);
        CHECK(bound >= exact);
        CHECK(bound <= (long long)M * N);
    }
}

static void testExpandBases() {
    // Every (A non-zero e, B position q in row k) must map to a distinct slot in [0, total).
    std::mt19937 rng(11);
    for (int trial = 0; trial < 30; ++trial) {
        int K = 1 + rng() % 50, An = rng() % 200;
        std::vector<int> bOff(K + 1, 0);
        for (int k = 0; k < K; ++k) bOff[k + 1] = bOff[k] + rng() % 6;
        std::vector<int> aCols(An);
        for (int& c : aCols) c = rng() % K;
        std::vector<long long> base(An);
        unsigned long long total = rtSpMSpMExpandBases(An, aCols.data(), bOff.data(), base.data());
        std::vector<int> hits(total, 0);
        bool inRange = true;
        for (int e = 0; e < An; ++e)
            for (int q = bOff[aCols[e]]; q < bOff[aCols[e] + 1]; ++q) {
                unsigned long long slot = (unsigned long long)base[e] + (unsigned long long)q;
                if (slot >= total) inRange = false; else ++hits[slot];
            }
        CHECK(inRange);
        CHECK(std::all_of(hits.begin(), hits.end(), [](int h) { return h == 1; }));
    }
}

// Line-by-line CPU model of rtSpMSpMCompactRows (twoPassKernels.cu) for one
// warp: the 32 lanes run in lockstep, so shuffles and ballots become loops.
static void compactRowModel(long long base, long long nWords, bool bitmap, const std::vector<unsigned>& words,
                            long long out, std::vector<int>& outCols, std::vector<unsigned>* aux = nullptr) {
    const long long rowStart = out;
    for (long long w0 = 0; w0 < nWords; w0 += 32) {
        unsigned word[32]; int cnt[32], incl[32];
        for (int lane = 0; lane < 32; ++lane) {
            long long w = w0 + lane;
            word[lane] = (w < nWords) ? words[base + w] : 0u;
        }
        if (bitmap) {
            for (int lane = 0; lane < 32; ++lane) incl[lane] = cnt[lane] = __builtin_popcount(word[lane]);
            for (int d = 1; d < 32; d <<= 1) {           // __shfl_up_sync scan, all lanes read before writing
                int prev[32];
                for (int lane = 0; lane < 32; ++lane) prev[lane] = incl[lane];
                for (int lane = 0; lane < 32; ++lane) if (lane >= d) incl[lane] += prev[lane - d];
            }
            for (int lane = 0; lane < 32; ++lane) {
                long long pos = out + incl[lane] - cnt[lane];
                if (aux && w0 + lane < nWords) (*aux)[base + w0 + lane] = (unsigned)(pos - rowStart);   // rank kernel
                for (unsigned bits = word[lane]; bits; bits &= bits - 1)
                    outCols[pos++] = (int)((w0 + lane) * 32 + __builtin_ctz(bits));
            }
            out += incl[31];
        } else {
            unsigned present = 0;
            for (int lane = 0; lane < 32; ++lane) if (word[lane]) present |= 1u << lane;
            for (int lane = 0; lane < 32; ++lane)
                if (word[lane]) outCols[out + __builtin_popcount(present & ((1u << lane) - 1u))] = (int)(word[lane] - 1u);
            out += __builtin_popcount(present);
        }
    }
}

static void testCompaction() {
    std::mt19937 rng(21);
    for (int trial = 0; trial < 200; ++trial) {
        int N = 1 + rng() % 3000;
        bool bitmap = rng() % 2;
        long long nWords = bitmap ? (N + 31) / 32 : 1 + rng() % 200;
        std::vector<unsigned> words(nWords, 0u);
        std::vector<int> expect;
        for (int c = 0; c < N; ++c) {
            if (rng() % 5) continue;
            if (bitmap) { words[c >> 5] |= 1u << (c & 31); expect.push_back(c); }
            else {
                long long slot = rng() % nWords;
                if (words[slot] == 0) { words[slot] = c + 1; expect.push_back(c); }
            }
        }
        std::vector<int> got(expect.size() + 7, -5);
        std::vector<unsigned> aux(nWords, 0xDEADu);
        compactRowModel(0, nWords, bitmap, words, 7, got, &aux);   // row starts at offset 7
        if (bitmap) {   // rank of each word = set bits in all earlier words of the row
            unsigned r = 0; bool ok = true;
            for (long long x = 0; x < nWords; ++x) { if (aux[x] != r) ok = false; r += __builtin_popcount(words[x]); }
            CHECK(ok);
        }
        std::vector<int> g(got.begin() + 7, got.end());
        if (bitmap) CHECK(g == expect);                       // already sorted
        else { std::sort(g.begin(), g.end()); std::sort(expect.begin(), expect.end()); CHECK(g == expect); }
        CHECK(std::all_of(got.begin(), got.begin() + 7, [](int x) { return x == -5; }));   // nothing before the row
    }
}

static void testRowSplit() {
    // Every (A non-zero, B position) pair is covered by exactly one ray, each ray
    // covers at most S positions, and all of a ray's positions share its virtual row.
    std::mt19937 rng(31);
    for (int trial = 0; trial < 50; ++trial) {
        int K = 1 + rng() % 40, An = rng() % 150, S = 1 + rng() % 12;
        std::vector<int> bOff(K + 1, 0);
        for (int k = 0; k < K; ++k) bOff[k + 1] = bOff[k] + (rng() % 4 == 0 ? rng() % 60 : rng() % 5);
        std::vector<int> aCols(An);
        for (int& c : aCols) c = rng() % K;
        std::vector<long long> vbase(K + 1);
        rtSpMSpMSplitRows(K, bOff.data(), S, vbase.data());
        std::vector<int> vrow(bOff[K]);
        rtSpMSpMVirtualRowOfNnz(K, bOff.data(), S, vbase.data(), vrow.data());
        long long R = rtSpMSpMSplitRays(An, aCols.data(), vbase.data(), nullptr, nullptr);
        std::vector<int> re(R), rv(R);
        rtSpMSpMSplitRays(An, aCols.data(), vbase.data(), re.data(), rv.data());
        std::map<std::pair<int,int>, int> covered;
        bool ok = true;
        for (long long r = 0; r < R; ++r) {
            int hits = 0, k = aCols[re[r]];
            for (int q = bOff[k]; q < bOff[k + 1]; ++q)
                if (vrow[q] == rv[r]) { ++covered[{re[r], q}]; ++hits; }
            if (hits < 1 || hits > S) ok = false;
        }
        long long expected = 0;
        for (int e = 0; e < An; ++e) expected += bOff[aCols[e] + 1] - bOff[aCols[e]];
        for (auto& c : covered) if (c.second != 1) ok = false;
        CHECK(ok);
        CHECK((long long)covered.size() == expected);
    }
}

// Random CSR structure (sorted, distinct columns)
static void randomCsr(std::mt19937& rng, int K, int N, std::vector<int>& off, std::vector<int>& cols) {
    off.assign(K + 1, 0); cols.clear();
    for (int k = 0; k < K; ++k) {
        const int len = std::min<int>(N, rng() % 4 == 0 ? rng() % 60 : rng() % 5);
        std::vector<int> c(N);
        std::iota(c.begin(), c.end(), 0);
        std::shuffle(c.begin(), c.end(), rng);
        c.resize(len);
        std::sort(c.begin(), c.end());
        cols.insert(cols.end(), c.begin(), c.end());
        off[k + 1] = (int)cols.size();
    }
}

static void testLayout() {
    // Rev 10: primitives partition B's entries in order, stay inside one cell
    // (one row chunk), hold at most g entries and sit at their first column; a
    // subset remap keeps exactly the surviving entries; rays cover every
    // (A non-zero, entry) pair once, sorted or not.
    std::mt19937 rng(77);
    for (int trial = 0; trial < 60; ++trial) {
        const int K = 1 + rng() % 40, N = 1 + rng() % 80, An = rng() % 150;
        const int S = (trial % 3 == 0) ? 0 : 1 + rng() % 12, g = 1 + rng() % 6;
        std::vector<int> off, cols;
        randomCsr(rng, K, N, off, cols);
        RtSpMSpMLayout L;
        rtSpMSpMBuildLayout(K, off.data(), cols.data(), S, g, L);
        bool ok = L.primStart.front() == 0 && L.primStart.back() == off[K];
        std::vector<int> rowOf(off[K]);
        for (int k = 0; k < K; ++k) for (int q = off[k]; q < off[k + 1]; ++q) rowOf[q] = k;
        for (long long p = 0; p < L.numPrims(); ++p) {
            const int a = L.primStart[p], b = L.primStart[p + 1];
            if (!(a < b && b - a <= g)) { ok = false; continue; }
            const int k = rowOf[a];
            if (rowOf[b - 1] != k) ok = false;
            const long long cell = L.primCell[p];
            if (cell < L.cellBase[k] || cell >= L.cellBase[k + 1]) ok = false;
            if (S > 0 && (a - off[k]) / S != (b - 1 - off[k]) / S) ok = false;   // one chunk
            if (L.primY[p] != (float)cols[a]) ok = false;
            if (p < L.cellPrimBase[cell] || p >= L.cellPrimBase[cell + 1]) ok = false;
        }
        CHECK(ok);

        // Random subset of B and its remap
        std::vector<int> soff(K + 1, 0), scols, keptIdx;
        for (int k = 0; k < K; ++k) {
            for (int q = off[k]; q < off[k + 1]; ++q) if (rng() % 3) { scols.push_back(cols[q]); keptIdx.push_back(q); }
            soff[k + 1] = (int)scols.size();
        }
        std::vector<int> prefix(off[K] + 1), ns;
        CHECK(rtSpMSpMSubsetPrefix(K, off.data(), cols.data(), soff.data(), scols.data(), prefix.data()));
        rtSpMSpMRemapPrims(L.primStart, prefix.data(), ns);
        // new entry t is base entry keptIdx[t]; it must sit in the primitive that held keptIdx[t]
        bool remapOk = ns.back() == (int)scols.size();
        for (long long p = 0; p < L.numPrims(); ++p)
            for (int t = ns[p]; t < ns[p + 1]; ++t)
                if (keptIdx[t] < L.primStart[p] || keptIdx[t] >= L.primStart[p + 1]) remapOk = false;
        CHECK(remapOk);
        // A structure with an entry the base does not have is not a subset
        if (off[K] < K * N) {
            std::vector<int> xoff = off, xcols = cols;
            for (int k = 0; k < K; ++k) {
                std::vector<int> row(cols.begin() + off[k], cols.begin() + off[k + 1]);
                if ((int)row.size() == N) continue;
                int c = 0;
                while (std::binary_search(row.begin(), row.end(), c)) ++c;
                xcols.insert(xcols.begin() + off[k + 1], c);
                std::sort(xcols.begin() + off[k], xcols.begin() + off[k + 1] + 1);
                for (int j = k + 1; j <= K; ++j) ++xoff[j];
                break;
            }
            std::vector<int> xp(off[K] + 1);
            CHECK(!rtSpMSpMSubsetPrefix(K, off.data(), cols.data(), xoff.data(), xcols.data(), xp.data()));
        }

        // Rays against the remapped geometry: each (A non-zero, surviving entry) once
        std::vector<float> ylo, yhi; std::vector<unsigned char> live;
        rtSpMSpMCellBounds(L, ns, ylo, yhi, live);
        std::vector<int> aCols(An);
        for (int& c : aCols) c = rng() % K;
        for (int sorted = 0; sorted < 2; ++sorted) {
            const long long R = rtSpMSpMBuildRays(An, aCols.data(), L.cellBase, L.numCells, live.data(), sorted, nullptr, nullptr);
            std::vector<int> re(R), rc(R);
            rtSpMSpMBuildRays(An, aCols.data(), L.cellBase, L.numCells, live.data(), sorted, re.data(), rc.data());
            std::map<std::pair<int,int>, int> covered;
            bool rok = true;
            for (long long r = 0; r < R; ++r) {
                if (sorted && r > 0 && rc[r] < rc[r - 1]) rok = false;
                if (!live[rc[r]]) rok = false;
                for (long long p = L.cellPrimBase[rc[r]]; p < L.cellPrimBase[rc[r] + 1]; ++p) {
                    if (ns[p] == ns[p + 1]) continue;
                    if (L.primY[p] < ylo[rc[r]] || L.primY[p] > yhi[rc[r]]) rok = false;
                    for (int t = ns[p]; t < ns[p + 1]; ++t) ++covered[{re[r], t}];
                }
            }
            long long expected = 0;
            for (int e = 0; e < An; ++e) expected += soff[aCols[e] + 1] - soff[aCols[e]];
            for (auto& c : covered) if (c.second != 1) rok = false;
            CHECK(rok);
            CHECK((long long)covered.size() == expected);
        }
    }
}

static void testTableSize() {
    // hangGlider_3 x hangGlider_3 (Rev 3 failure): bound 83,822,429 in a 10260 x 10260 output.
    long long sz = rtSpMSpMChooseTableSize(83822429LL, 10260, 10260);
    CHECK(sz == 10260LL * 10260);                       // direct mode, not 125,733,644
    CHECK(rtSpMSpMIsDirect(sz, 10260, 10260));
    // Sparse output: hash mode with 2/3 load factor
    sz = rtSpMSpMChooseTableSize(1000, 100000, 100000);
    CHECK(sz == 1501); CHECK(!rtSpMSpMIsDirect(sz, 100000, 100000));
    // Never above rows * cols, for any bound (cusparseCreateCsr rejects that)
    std::mt19937 rng(3);
    for (int t = 0; t < 10000; ++t) {
        long long r = 1 + rng() % 5000, c = 1 + rng() % 5000;
        long long b = rng() % (r * c + 1);
        long long s2 = rtSpMSpMChooseTableSize(b, r, c);
        CHECK(s2 >= 1); CHECK(s2 <= r * c); CHECK(s2 > b || s2 == r * c);
    }
    CHECK(rtSpMSpMChooseTableSize(5000000000LL, 1LL << 20, 1LL << 20) == 0);   // > 2^32 slots
}

static void testValidation() {
    // Reference: 2 x 3, rows {0: (0,1.0) (2,1000.0)}, {1: (1,2.0)}
    std::vector<int> off{0, 2, 3}, rc{0, 2, 1}; std::vector<float> rv{1.0f, 1000.0f, 2.0f};
    auto v = validateCooAgainstCsr({1, 0, 0}, {1, 2, 0}, {2.0f, 1000.05f, 1.0f}, 2, off, rc, rv, 1e-4);
    CHECK(v.passed()); CHECK(v.compared == 3);                 // 0.05 on 1000 is within 1e-4 relative
    v = validateCooAgainstCsr({0, 0, 1}, {0, 2, 1}, {1.0f, 1001.0f, 2.0f}, 2, off, rc, rv, 1e-4);
    CHECK(v.mismatched == 1);
    v = validateCooAgainstCsr({0, 1}, {0, 1}, {1.0f, 2.0f}, 2, off, rc, rv, 1e-4);
    CHECK(v.missing == 1);
    v = validateCooAgainstCsr({0, 0, 1, 1}, {0, 2, 1, 0}, {1.0f, 1000.0f, 2.0f, 5.0f}, 2, off, rc, rv, 1e-4);
    CHECK(v.extra == 1);
    v = validateCooAgainstCsr({0, 0, 1, 0}, {0, 2, 1, 2}, {1.0f, 500.0f, 2.0f, 500.0f}, 2, off, rc, rv, 1e-4);
    CHECK(v.duplicates == 1);
}

// Same placement as rtSpMSpM_struct.h (old layout: W = infinity, z = 0).
static bool rayHitsRow(long long rayRow, long long triRow, bool newLayout) {
    const long long W = 65536;
    float tx = newLayout ? (float)(triRow % W) : (float)triRow;
    float tz = newLayout ? (float)(triRow / W) : 0.0f;
    float ox = (newLayout ? (float)(rayRow % W) : (float)rayRow) + 0.01f;
    float oz = (newLayout ? (float)(rayRow / W) : 0.0f) + 0.01f;
    // Triangle vertices exactly as buildSpM.cpp computes them, in float
    float ax = tx - 0.2f, az = tz - 0.2f, bx = tx + 0.2f, bz = tz - 0.2f, cx = tx, cz = tz + 0.2f;
    auto edge = [](float px, float pz, float qx, float qz, float x, float z) {
        return (double)(qx - px) * (z - pz) - (double)(qz - pz) * (x - px);
    };
    double e0 = edge(ax, az, bx, bz, ox, oz), e1 = edge(bx, bz, cx, cz, ox, oz), e2 = edge(cx, cz, ax, az, ox, oz);
    double area = edge(ax, az, bx, bz, cx, cz);
    if (area == 0.0) return false;               // degenerate triangle: never hit
    return (e0 > 0 && e1 > 0 && e2 > 0) || (e0 < 0 && e1 < 0 && e2 < 0);
}

static void testGeometry() {
    const long long probes[] = {0, 1, 1000, 65535, 65536, 65537, 1 << 20, (1 << 21) + 3,
                                (1 << 22) + 1, (1 << 24) + 1, 100000007, 2147483646};
    int oldBad = 0;
    long long oldFirstBad = -1;
    for (long long k : probes) {
        CHECK(rayHitsRow(k, k, true));                     // hits its own row
        for (long long d : {-1LL, 1LL, 65536LL, -65536LL})  // and no neighbor
            if (k + d >= 0 && k + d < 2147483647LL) CHECK(!rayHitsRow(k, k + d, true));
        bool oldOk = rayHitsRow(k, k, false) && !rayHitsRow(k, k + 1, false) && (k == 0 || !rayHitsRow(k, k - 1, false));
        if (!oldOk) { ++oldBad; if (oldFirstBad < 0) oldFirstBad = k; }
    }
    std::printf("  geometry: old layout wrong for %d of %zu probe rows (first: %lld); new layout correct for all\n",
                oldBad, sizeof(probes) / sizeof(probes[0]), oldFirstBad);
}

// ---- Concurrent hash insertion -------------------------------------------
// Each "hit" is a (row, col, value) product; many threads insert at once.
struct Hit { int row, col; float val; };

static size_t runOld(const std::vector<Hit>& hits, unsigned size, int nthreads) {
    std::vector<std::atomic<int>> rows(size), cols(size);
    for (unsigned i = 0; i < size; ++i) { rows[i] = -1; cols[i] = -1; }
    auto work = [&](int t) {
        for (size_t h = t; h < hits.size(); h += nthreads) {
            int r = hits[h].row, c = hits[h].col;
            unsigned idx = (unsigned)(((r * 73856093) ^ (c * 19349663))) % size;
            for (unsigned it = 0; it < size; ++it) {
                int cur = rows[idx].load(std::memory_order_relaxed);
                if (cur == -1) {
                    int oldA = -1; rows[idx].compare_exchange_strong(oldA, r);
                    if (oldA == -1 || oldA == r) {
                        std::this_thread::yield();   // widen the window between the two CASes
                        int oldB = -1; cols[idx].compare_exchange_strong(oldB, c);
                        if (oldB == -1 || oldB == c) break;
                    }
                } else if (cur == r && cols[idx].load() == c) break;
                idx = (idx + 1) % size;
            }
        }
    };
    std::vector<std::thread> th; for (int t = 0; t < nthreads; ++t) th.emplace_back(work, t);
    for (auto& x : th) x.join();
    std::map<std::pair<int, int>, int> seen; size_t dup = 0;
    for (unsigned i = 0; i < size; ++i) if (rows[i] != -1 && cols[i] != -1 && ++seen[{rows[i], cols[i]}] > 1) ++dup;
    return dup;
}

static unsigned long long mix(unsigned long long k) { return rtSpMSpMMix(k); }

static size_t runNew(const std::vector<Hit>& hits, unsigned size, int nthreads, std::map<std::pair<int,int>, double>& out) {
    const unsigned long long EMPTY = ~0ull;
    std::vector<std::atomic<unsigned long long>> keys(size);
    std::vector<std::atomic<float>> vals(size);
    for (unsigned i = 0; i < size; ++i) { keys[i] = EMPTY; vals[i] = 0; }
    auto work = [&](int t) {
        for (size_t h = t; h < hits.size(); h += nthreads) {
            unsigned long long key = ((unsigned long long)(unsigned)hits[h].row << 32) | (unsigned)hits[h].col;
            unsigned slot = (unsigned)(mix(key) % size);
            for (unsigned p = 0; p < size; ++p) {
                unsigned long long cur = keys[slot].load(std::memory_order_relaxed);
                if (cur == EMPTY) {
                    std::this_thread::yield();
                    unsigned long long expected = EMPTY;
                    keys[slot].compare_exchange_strong(expected, key);
                    cur = (expected == EMPTY) ? key : expected;
                }
                if (cur == key) {
                    float o = vals[slot].load();
                    while (!vals[slot].compare_exchange_weak(o, o + hits[h].val)) {}
                    break;
                }
                slot = (slot + 1 == size) ? 0 : slot + 1;
            }
        }
    };
    std::vector<std::thread> th; for (int t = 0; t < nthreads; ++t) th.emplace_back(work, t);
    for (auto& x : th) x.join();
    size_t dup = 0;
    for (unsigned i = 0; i < size; ++i) {
        unsigned long long k = keys[i];
        if (k == EMPTY) continue;
        auto key = std::make_pair((int)(k >> 32), (int)(k & 0xffffffffu));
        if (out.count(key)) ++dup;
        out[key] += vals[i];
    }
    return dup;
}

static void testHashRace() {
    // Few distinct (row, col) pairs with many products each -> heavy contention.
    std::mt19937 rng(7);
    std::vector<Hit> hits;
    std::map<std::pair<int,int>, double> expect;
    for (int i = 0; i < 200000; ++i) {
        Hit h{(int)(rng() % 8), (int)(rng() % 64), 1.0f};
        hits.push_back(h);
        expect[{h.row, h.col}] += h.val;
    }
    const unsigned size = 1024;
    size_t oldDup = 0, newDup = 0;
    bool newSumsOk = true;
    for (int rep = 0; rep < 5; ++rep) {
        oldDup += runOld(hits, size, 8);
        std::map<std::pair<int,int>, double> got;
        newDup += runNew(hits, size, 8, got);
        if (got != expect) newSumsOk = false;
    }
    std::printf("  hash race: old two-CAS scheme produced %zu duplicate slots over 5 runs; new 64-bit-key scheme %zu\n",
                oldDup, newDup);
    CHECK(newDup == 0);
    CHECK(newSumsOk);
}

int main() {
    std::printf("loader...\n");       testLoader();
    std::printf("upper bound...\n");  testUpperBound();
    std::printf("validation...\n");   testValidation();
    std::printf("expand slots...\n");  testExpandBases();
    std::printf("compaction...\n");   testCompaction();
    std::printf("row split...\n");    testRowSplit();
    std::printf("layout (Rev 10)...\n"); testLayout();
    std::printf("table size...\n");   testTableSize();
    std::printf("geometry...\n");     testGeometry();
    std::printf("hash race...\n");    testHashRace();
    std::printf(failures ? "%d FAILED\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
