// CPU emulation of one rtSpMSpM call, for checking a real input without a GPU.
// It follows the driver and library logic: load both .mtx files, compute the
// nnz(C) bound and table size, then replay every any-hit (one per A(i,k) x
// B(k,j) pair, which is what the rays hit) into the output table exactly as
// shaders.cu does (single-threaded), and compare with a reference SpGEMM.
// Usage: cpu_emulate A.mtx B.mtx [twopass|twopass_bsearch|hash|direct|expand]   (default: twopass)
#include "hostUtils.h"
#include "rtSpMSpM/rtSpMSpM_common.h"
#include "rtSpMSpM/rtSpMSpM_layout.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s A.mtx B.mtx [twopass|twopass_bsearch|hash|direct|expand]\n", argv[0]); return 2; }
    int Ar, Ac, An, Br, Bc, Bn;
    std::vector<int> aro, aci, bro, bci; std::vector<float> av, bv;
    loadCSRFile(argv[1], Ar, Ac, An, aro, aci, av);
    loadCSRFile(argv[2], Br, Bc, Bn, bro, bci, bv);
    if (Ac != Br) { std::fprintf(stderr, "dimension mismatch\n"); return 2; }
    // RTSPMSPM_BENCH_DROP=p: B loses the same entries as in the driver (the full B
    // is kept as the structure the GAS was built for, to replay a refit)
    std::vector<int> bwro = bro, bwci = bci;
    if (const char* d = std::getenv("RTSPMSPM_BENCH_DROP")) {
        const double p = std::atof(d);
        std::vector<int> off(Br + 1, 0), c; std::vector<float> v;
        for (int k = 0; k < Br; ++k) {
            for (int q = bro[k]; q < bro[k + 1]; ++q) {
                const double u = (double)(rtSpMSpMMix((unsigned long long)q + 1) >> 11) / 9007199254740992.0;
                if (u < p) continue;
                c.push_back(bci[q]); v.push_back(bv[q]);
            }
            off[k + 1] = (int)c.size();
        }
        std::printf("B keeps %zu of %d entries (RTSPMSPM_BENCH_DROP=%g)\n", c.size(), Bn, p);
        bro.swap(off); bci.swap(c); bv.swap(v); Bn = (int)bci.size();
    }

    long long bound = spgemmNnzUpperBound(Ar, aro, aci, bro, Bc);
    long long size = rtSpMSpMChooseTableSize(bound, Ar, Bc);
    if (size == 0) { std::fprintf(stderr, "table over 2^32 slots\n"); return 2; }
    bool direct = rtSpMSpMIsDirect(size, Ar, Bc);
    bool expand = false, twopass = false, tpBsearch = false;
    {
        std::string m = argc > 3 ? argv[3] : "twopass";   // the library's default path
        if (m == "twopass" || m == "twopass_bsearch") { twopass = true; direct = false; }
        if (m == "twopass_bsearch") tpBsearch = true;
        if (m == "expand") { size = std::max(1LL, bound); direct = false; expand = true; }
        if (m == "direct") { size = (long long)Ar * Bc; direct = true; }
        if (m == "hash")   { size = std::min(bound + bound / 2 + 1, (long long)Ar * Bc - 1); direct = false; }   // as the driver
    }
    long long overflowTwoPass = 0;
    long long flops = 0;
    for (int i = 0; i < Ar; ++i)
        for (int j = aro[i]; j < aro[i + 1]; ++j) flops += bro[aci[j] + 1] - bro[aci[j]];

    // ---- Two-pass mode: replay pass 1, the column build and pass 2 ----------
    std::vector<int> tpOff, tpCols; std::vector<float> tpVals;
    if (twopass) {
        auto s0 = std::chrono::steady_clock::now();
        std::vector<long long> rowBound(Ar), seg(Ar + 1);
        std::vector<unsigned char> isBitmap(Ar);
        rtSpMSpMRowBounds(Ar, Bc, aro.data(), aci.data(), bro.data(), rowBound.data());
        long long words = rtSpMSpMSymbolicPlan(Ar, Bc, rowBound.data(), seg.data(), isBitmap.data());
        long long bitmapRows = 0;
        for (unsigned char b : isBitmap) bitmapRows += b;
        std::vector<unsigned int> w(words, 0u);
        std::vector<int> counts(Ar, 0);
        long long lost = 0;
        // Fused value layout (Rev 8), next to the sets
        std::vector<long long> valOff(Ar + 1);
        long long valFloats = rtSpMSpMFusedValueLayout(Ar, Bc, seg.data(), isBitmap.data(), valOff.data());
        long long boundTotal = 0;
        for (long long b : rowBound) boundTotal += b;
        const char* fenv = std::getenv("RTSPMSPM_FUSED");
        std::string fmode = fenv ? fenv : "off";
        bool fused = (fmode == "on") || (fmode == "auto" && valFloats <= 2 * boundTotal);
        std::vector<float> symVals(fused ? valFloats : 0, 0.0f);

        // Geometry and rays as rtSpMSpMPrepareGeometry builds them (Rev 10)
        auto envOn = [](const char* n) { const char* v = std::getenv(n); return v && (!std::strcmp(v, "on") || !std::strcmp(v, "1")); };
        const char* senv = std::getenv("RTSPMSPM_SPLIT");
        int S = senv ? std::atoi(senv) : 256;
        const char* genv = std::getenv("RTSPMSPM_GROUP");
        const int g = genv ? std::max(1, std::atoi(genv)) : 16;   // release default (Rev 11)
        const bool sortRays = envOn("RTSPMSPM_RAYSORT"), tmax = envOn("RTSPMSPM_TMAX");
        // RTSPMSPM_GAS=refit: replay a refit from the full B (the warm-up call) to the reduced B
        const bool reuse = std::getenv("RTSPMSPM_GAS") && !std::strcmp(std::getenv("RTSPMSPM_GAS"), "refit");
        std::vector<int> arow(An);
        for (int i = 0; i < Ar; ++i) for (int j = aro[i]; j < aro[i + 1]; ++j) arow[j] = i;
        // The GAS is built for the full B when reusing (warm-up), else for B itself
        const std::vector<int>& gro = reuse ? bwro : bro;
        const std::vector<int>& gci = reuse ? bwci : bci;
        long long longestB = 0;
        for (int k = 0; k < Br; ++k) longestB = std::max<long long>(longestB, gro[k + 1] - gro[k]);
        if (S <= 0 || longestB <= S) S = 0;
        RtSpMSpMLayout L;
        rtSpMSpMBuildLayout(Br, gro.data(), gci.data(), S, g, L);
        std::vector<int> primStart = L.primStart;
        const char* action = "built";
        if (reuse && (gro != bro || gci != bci)) {
            std::vector<int> prefix(gci.size() + 1);
            if (!rtSpMSpMSubsetPrefix(Br, gro.data(), gci.data(), bro.data(), bci.data(), prefix.data())) {
                std::printf("B IS NOT A SUBSET OF THE WARM-UP B\n"); return 1;
            }
            rtSpMSpMRemapPrims(L.primStart, prefix.data(), primStart);
            action = "refit";
        }
        std::vector<float> ylo, yhi; std::vector<unsigned char> cellLive;
        const long long livePrims = rtSpMSpMCellBounds(L, primStart, ylo, yhi, cellLive);
        bool anyDead = false;
        for (unsigned char c : cellLive) if (!c) anyDead = true;
        if (S == 0 && !sortRays && !reuse) anyDead = false;
        const bool plain = S == 0 && !sortRays && !anyDead;
        std::vector<int> rayElem, rayCell;
        long long R = An;
        if (!plain) {
            R = rtSpMSpMBuildRays(An, aci.data(), L.cellBase, L.numCells, cellLive.data(), sortRays, nullptr, nullptr);
            rayElem.resize(R); rayCell.resize(R);
            rtSpMSpMBuildRays(An, aci.data(), L.cellBase, L.numCells, cellLive.data(), sortRays, rayElem.data(), rayCell.data());
        }
        // Pass 1 (symbolic): same per-hit logic as the any-hit shader, one ray at a time.
        // A ray hits the live triangles of its cell inside its ray interval; each
        // triangle stands for B entries [primStart[p], primStart[p + 1]).
        long long maxHits = 0, hitsTotal = 0, anyhitCalls = 0, maxAnyhit = 0, geomErr = 0;
        long long warpCellsSum = 0, warps = 0;   // distinct cells per 32 consecutive rays (coherence)
        std::vector<long long> perElemHits(An, 0);
        for (long long r = 0; r < R; ++r) {
            const int e = plain ? (int)r : rayElem[r];
            const int c = plain ? aci[e] : rayCell[r];
            const int i = arow[e], k = aci[e];
            if (c < L.cellBase[k] || c >= L.cellBase[k + 1]) { ++geomErr; continue; }
            if (r % 32 == 0) {
                std::vector<int> cs;
                for (long long t = r; t < std::min(R, r + 32); ++t) cs.push_back(plain ? aci[t] : rayCell[t]);
                std::sort(cs.begin(), cs.end());
                warpCellsSum += std::unique(cs.begin(), cs.end()) - cs.begin(); ++warps;
            }
            const float y0 = tmax ? ylo[c] - 0.5f : -1.0f;
            const float tm = tmax ? yhi[c] - ylo[c] + 1.0f : 1e16f;
            long long hitsRay = 0, callsRay = 0;
            for (long long p = L.cellPrimBase[c]; p < L.cellPrimBase[c + 1]; ++p) {
                if (primStart[p + 1] == primStart[p]) continue;          // degenerate: never hit
                const float t = L.primY[p] - y0;
                if (!(t > 0.0f && t < tm)) { ++geomErr; continue; }       // outside the ray interval: missed
                ++callsRay;
                for (int q = primStart[p]; q < primStart[p + 1]; ++q) {
                    if (q < bro[k] || q >= bro[k + 1]) { ++geomErr; continue; }
                    ++hitsRay;
                    int col = bci[q];
                    float prod = av[e] * bv[q];
                    unsigned int* ws = w.data() + seg[i];
                    if (isBitmap[i]) {
                        if (fused) symVals[valOff[i] + col] += prod;
                        unsigned int bit = 1u << (col & 31);
                        if (!(ws[col >> 5] & bit)) { ws[col >> 5] |= bit; ++counts[i]; }
                    } else {
                        unsigned long long sz = seg[i + 1] - seg[i];
                        unsigned int v = (unsigned)col + 1u, slot = rtSpMSpMColSlot(col, sz);
                        bool done = false;
                        for (unsigned long long pp = 0; pp < sz; ++pp) {
                            if (ws[slot] == 0u) { ws[slot] = v; ++counts[i]; if (fused) symVals[valOff[i] + slot] += prod; done = true; break; }
                            if (ws[slot] == v) { if (fused) symVals[valOff[i] + slot] += prod; done = true; break; }
                            slot = (slot + 1 == sz) ? 0u : slot + 1;
                        }
                        if (!done) ++lost;
                    }
                }
            }
            maxHits = std::max(maxHits, hitsRay); hitsTotal += hitsRay;
            maxAnyhit = std::max(maxAnyhit, callsRay); anyhitCalls += callsRay;
            perElemHits[e] += hitsRay;
        }
        std::printf("geometry: GAS %s, %lld triangles (%lld live), %lld cells, split %s, group %d, sort %s, tmax %s; "
                    "%lld any-hit calls (longest ray %lld), %.2f distinct cells per warp on average, geometry errors %lld\n",
                    action, L.numPrims(), livePrims, L.numCells, S ? std::to_string(S).c_str() : "off", g,
                    sortRays ? "on" : "off", tmax ? "on" : "off", anyhitCalls, maxAnyhit,
                    warps ? (double)warpCellsSum / warps : 0.0, geomErr);
        lost += geomErr;
        long long coverageErr = 0;
        for (int e = 0; e < An; ++e) if (perElemHits[e] != bro[aci[e] + 1] - bro[aci[e]]) ++coverageErr;
        long long maxHitsNoSplit = 0;
        for (int e = 0; e < An; ++e) maxHitsNoSplit = std::max<long long>(maxHitsNoSplit, bro[aci[e] + 1] - bro[aci[e]]);
        std::printf("twopass: split %s: %lld rays (%d without), longest ray %lld hits (%lld without), "
                    "hits %lld, elements with wrong coverage %lld; fused values %s (%lld floats, bound %lld)\n",
                    S ? std::to_string(S).c_str() : "off", R, An, maxHits, maxHitsNoSplit, hitsTotal, coverageErr,
                    fused ? "ON" : "off", valFloats, boundTotal);
        lost += coverageErr;
        tpOff.assign(Ar + 1, 0);
        for (int i = 0; i < Ar; ++i) tpOff[i + 1] = tpOff[i] + counts[i];
        long long nnzC = tpOff[Ar];
        double sym = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        // Column build: compact each row's set (bitmap rows come out sorted), then sort within rows
        tpCols.assign(nnzC, 0);
        long long bitmapRowsUnsorted = 0;
        for (int i = 0; i < Ar; ++i) {
            long long out = tpOff[i];
            if (isBitmap[i]) {
                for (long long x = 0; x < seg[i + 1] - seg[i]; ++x)
                    for (unsigned int bits = w[seg[i] + x]; bits; bits &= bits - 1)
                        tpCols[out++] = (int)(x * 32 + __builtin_ctz(bits));
                if (!std::is_sorted(tpCols.begin() + tpOff[i], tpCols.begin() + tpOff[i + 1])) ++bitmapRowsUnsorted;
            } else {
                for (long long x = seg[i]; x < seg[i + 1]; ++x) if (w[x]) tpCols[out++] = (int)(w[x] - 1u);
            }
            if (out != tpOff[i + 1]) { std::printf("COMPACTION COUNT MISMATCH in row %d\n", i); return 1; }
            std::sort(tpCols.begin() + tpOff[i], tpCols.begin() + tpOff[i + 1]);
        }
        // Rank structure (what rtSpMSpMCompactRank / rtSpMSpMPlaceHashRows build):
        // bitmap rows: set bits before each word; hash rows: each slot's position in the row
        std::vector<unsigned int> aux(words, 0u);
        for (int i = 0; i < Ar; ++i) {
            if (isBitmap[i]) {
                unsigned int r = 0;
                for (long long x = seg[i]; x < seg[i + 1]; ++x) { aux[x] = r; r += __builtin_popcount(w[x]); }
            } else {
                for (int p = 0; p < counts[i]; ++p) {
                    long long slot = rtSpMSpMHashFind(w.data() + seg[i], seg[i + 1] - seg[i], tpCols[tpOff[i] + p]);
                    if (slot < 0) { std::printf("HASH PLACE MISS row %d\n", i); return 1; }
                    aux[seg[i] + slot] = p;
                }
            }
        }
        // Pass 2 (numeric): rank lookup (default) or binary search; the two must agree
        tpVals.assign(nnzC, 0.0f);
        long long notFound = 0, disagree = 0;
        for (int i = 0; i < Ar; ++i)
            for (int j = aro[i]; j < aro[i + 1]; ++j)
                for (int q = bro[aci[j]]; q < bro[aci[j] + 1]; ++q) {
                    const int col = bci[q];
                    long long pb = rtSpMSpMFindCol(tpCols.data(), tpOff[i], tpOff[i + 1], col);
                    long long pr;
                    const unsigned int* ws = w.data() + seg[i];
                    if (isBitmap[i]) {
                        pr = tpOff[i] + aux[seg[i] + (col >> 5)] + __builtin_popcount(ws[col >> 5] & ((1u << (col & 31)) - 1u));
                    } else {
                        long long slot = rtSpMSpMHashFind(ws, seg[i + 1] - seg[i], col);
                        pr = slot < 0 ? -1 : tpOff[i] + aux[seg[i] + slot];
                    }
                    if (pb != pr) ++disagree;
                    long long pos = tpBsearch ? pb : pr;
                    if (pos < 0) ++notFound; else tpVals[pos] += 1.0f * av[j] * bv[q];
                }
        if (disagree) { std::printf("RANK AND BSEARCH LOOKUPS DISAGREE on %lld products\n", disagree); notFound += disagree; }
        if (fused) {   // gather, as rtSpMSpMFusedGather does, and compare with the numeric pass
            long long diff = 0;
            for (int i = 0; i < Ar; ++i)
                for (int p = tpOff[i]; p < tpOff[i + 1]; ++p) {
                    const int col = tpCols[p];
                    float x;
                    if (isBitmap[i]) x = symVals[valOff[i] + col];
                    else {
                        long long slot = rtSpMSpMHashFind(w.data() + seg[i], seg[i + 1] - seg[i], col);
                        x = slot >= 0 ? symVals[valOff[i] + slot] : 0.0f;
                    }
                    if (x != tpVals[p]) ++diff;
                    tpVals[p] = x;   // use the fused values from here on
                }
            std::printf("twopass: fused gather differs from numeric pass on %lld entries (same summation order: expect 0)\n", diff);
        }
        std::printf("twopass: pass-2 lookup %s; rank and binary search agree on every product: %s\n",
                    tpBsearch ? "bsearch" : "rank", disagree ? "NO" : "yes");
        double all = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        std::printf("twopass: exact nnz(C) %lld; pass-1 sets %lld words (%.1f MB), %lld of %d rows as bitmaps; "
                    "lost %lld, unsorted bitmap rows %lld, pass-2 misses %lld; CPU %.1f s symbolic, %.1f s total\n",
                    nnzC, words, words * 4.0 / 1e6, bitmapRows, Ar, lost, bitmapRowsUnsorted, notFound, sym, all);
        size = std::max(1LL, nnzC);
        overflowTwoPass = lost + notFound + bitmapRowsUnsorted;
    }

    std::printf("bound %lld, rows*cols %lld, table %lld (%s), products %lld\n",
                bound, (long long)Ar * Bc, size, twopass ? "twopass" : expand ? "expand" : direct ? "direct" : "hash", flops);
    std::printf("cusparseCreateCsr size check (nnz <= rows*cols): %s\n",
                size <= (long long)Ar * Bc ? "ok" : "WOULD FAIL");

    // Output table, initialized as rtSpMSpM does
    const unsigned long long EMPTY = ~0ull;
    std::vector<int> rows(size, -1), cols(size, -1);
    std::vector<float> vals(size, 0.0f);
    std::vector<unsigned long long> keys((direct || expand || twopass) ? 0 : size, EMPTY);
    // Expand mode: per-product arrays, slot = base[e] + q (q = B's CSR position = GAS primitive index)
    std::vector<long long> base(expand ? An : 0);
    std::vector<unsigned long long> exKeys; std::vector<float> exVals; std::vector<char> written;
    if (expand) {
        unsigned long long total = rtSpMSpMExpandBases(An, aci.data(), bro.data(), base.data());
        if ((long long)total != flops) { std::printf("EXPAND BASES WRONG: %llu vs %lld\n", total, flops); return 1; }
        exKeys.assign(total, EMPTY); exVals.assign(total, 0.0f); written.assign(total, 0);
    }
    long long slotCollisions = 0;
    unsigned long long overflow = overflowTwoPass, maxProbe = 0, totalProbe = 0;
    if (twopass) {   // expose C (CSR) through the same row/col/value arrays
        for (int i = 0; i < Ar; ++i)
            for (int j = tpOff[i]; j < tpOff[i + 1]; ++j) { rows[j] = i; cols[j] = tpCols[j]; vals[j] = tpVals[j]; }
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < (twopass ? 0 : Ar); ++i) {
        for (int j = aro[i]; j < aro[i + 1]; ++j) {
            int k = aci[j]; float a = av[j];
            for (int q = bro[k]; q < bro[k + 1]; ++q) {          // the triangles this ray hits
                int col = bci[q]; float product = 1.0f * a * bv[q];
                if (expand) {
                    unsigned long long s = (unsigned long long)base[j] + (unsigned long long)q;
                    if (s >= exKeys.size() || written[s]) { ++slotCollisions; continue; }
                    written[s] = 1; exKeys[s] = rtSpMSpMKey(i, col); exVals[s] = product;
                    continue;
                }
                if (direct) {
                    unsigned long long s = (unsigned long long)i * Bc + col;
                    rows[s] = i; cols[s] = col; vals[s] += product;
                    continue;
                }
                unsigned long long key = rtSpMSpMKey(i, col);
                unsigned slot = (unsigned)(rtSpMSpMMix(key) % (unsigned long long)size);
                bool done = false;
                unsigned p = 0;
                for (; p < (unsigned)size; ++p) {
                    if (keys[slot] == EMPTY) { keys[slot] = key; rows[slot] = i; cols[slot] = col; }
                    if (keys[slot] == key) { vals[slot] += product; done = true; break; }
                    slot = (slot + 1 == size) ? 0 : slot + 1;
                }
                totalProbe += p; if (p > maxProbe) maxProbe = p;
                if (!done) ++overflow;
            }
        }
    }
    if (expand) {   // stable sort by key, reduce equal keys, write compacted output
        long long unwritten = 0;
        for (char w : written) if (!w) ++unwritten;
        std::printf("expand: %lld slot collisions, %lld slots never written\n", slotCollisions, unwritten);
        if (slotCollisions || unwritten) overflow += slotCollisions + unwritten;
        std::vector<size_t> ord(exKeys.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return exKeys[x] < exKeys[y]; });
        long long outN = 0;
        for (size_t t = 0; t < ord.size(); ++t) {
            unsigned long long k = exKeys[ord[t]];
            if (t == 0 || k != exKeys[ord[t - 1]]) {
                if (outN >= size) { ++overflow; break; }
                rows[outN] = (int)(k >> 32); cols[outN] = (int)(k & 0xffffffffu); vals[outN] = 0; ++outN;
            }
            vals[outN - 1] += exVals[ord[t]];
        }
        std::vector<unsigned long long>().swap(exKeys); std::vector<float>().swap(exVals);
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Reference: row-by-row dense accumulator (Gustavson), double precision
    std::vector<double> acc(Bc, 0.0); std::vector<char> used(Bc, 0); std::vector<int> touched;
    long long refNnz = 0, found = 0, missing = 0, wrong = 0; double maxErr = 0, maxRel = 0;
    // Index of table entries per row for lookup
    std::vector<std::vector<std::pair<int, long long>>> byRow(Ar);
    long long tableNnz = 0;
    for (long long s = 0; s < size; ++s) if (rows[s] != -1) { byRow[rows[s]].push_back({cols[s], s}); ++tableNnz; }
    long long dupCoords = 0;
    for (int i = 0; i < Ar; ++i) {
        touched.clear();
        for (int j = aro[i]; j < aro[i + 1]; ++j)
            for (int q = bro[aci[j]]; q < bro[aci[j] + 1]; ++q) {
                int c = bci[q];
                if (!used[c]) { used[c] = 1; touched.push_back(c); }
                acc[c] += (double)av[j] * bv[q];
            }
        refNnz += touched.size();
        std::vector<long long> slotOf(0);
        std::vector<char> seenCol;
        for (auto& e : byRow[i]) {
            if (!used[e.first]) { ++wrong; continue; }        // coordinate not in the reference
            if (used[e.first] == 2) { ++dupCoords; continue; } // appears twice
            used[e.first] = 2; ++found;
            double err = std::fabs(acc[e.first] - vals[e.second]);
            maxErr = std::max(maxErr, err);
            maxRel = std::max(maxRel, err / std::max(1.0, std::fabs(acc[e.first])));
        }
        for (int c : touched) { if (used[c] == 1) ++missing; used[c] = 0; acc[c] = 0; }
    }
    std::printf("emulated %lld products in %.1f s; overflowed %llu; avg probe %.3f, max probe %llu\n",
                flops, secs, overflow, flops ? (double)totalProbe / flops : 0.0, maxProbe);
    std::printf("reference nnz(C) %lld (structural); table entries %lld; matched %lld, missing %lld, extra %lld, duplicate %lld\n",
                refNnz, tableNnz, found, missing, wrong, dupCoords);
    std::printf("max abs error %.3g, max error relative to max(1,|C|) %.3g\n", maxErr, maxRel);
    // Also run the driver's validation routine against a float reference CSR
    std::vector<int> refOff(Ar + 1, 0), refCol; std::vector<float> refVal;
    for (int i = 0; i < Ar; ++i) {
        touched.clear();
        for (int j = aro[i]; j < aro[i + 1]; ++j)
            for (int q = bro[aci[j]]; q < bro[aci[j] + 1]; ++q) {
                int c = bci[q];
                if (!used[c]) { used[c] = 1; touched.push_back(c); }
                acc[c] += (double)av[j] * bv[q];
            }
        std::sort(touched.begin(), touched.end());
        for (int c : touched) { refCol.push_back(c); refVal.push_back((float)acc[c]); used[c] = 0; acc[c] = 0; }
        refOff[i + 1] = refCol.size();
    }
    std::vector<int> fr, fc; std::vector<float> fv;
    for (long long s = 0; s < size; ++s) if (rows[s] != -1 && vals[s] != 0.0f) { fr.push_back(rows[s]); fc.push_back(cols[s]); fv.push_back(vals[s]); }
    auto vt0 = std::chrono::steady_clock::now();
    ValidationResult vr = validateCooAgainstCsr(fr, fc, fv, Ar, refOff, refCol, refVal, 1e-4);
    double vsecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - vt0).count();
    std::printf("driver validation (rel tol 1e-4): compared %lld, mismatched %lld, missing %lld, extra %lld, dup %lld, max rel %.3g, %.1f s -> %s\n",
                vr.compared, vr.mismatched, vr.missing, vr.extra, vr.duplicates, vr.maxRelErr, vsecs, vr.passed() ? "pass" : "FAIL");
    long long absFail = 0;
    {   // How many entries the old absolute 1e-3 tolerance would have rejected
        std::vector<std::pair<long long,float>> m; m.reserve(fr.size());
        for (size_t t = 0; t < fr.size(); ++t) m.push_back({(long long)fr[t] * Bc + fc[t], fv[t]});
        std::sort(m.begin(), m.end());
        size_t p = 0;
        for (int i = 0; i < Ar; ++i) for (int q = refOff[i]; q < refOff[i + 1]; ++q) {
            long long key = (long long)i * Bc + refCol[q];
            while (p < m.size() && m[p].first < key) ++p;
            if (p < m.size() && m[p].first == key && std::fabs(m[p].second - refVal[q]) > 1e-3f) ++absFail;
        }
    }
    std::printf("entries the old absolute 1e-3 check would reject: %lld\n", absFail);
    bool ok = vr.passed() && overflow == 0 && missing == 0 && wrong == 0 && dupCoords == 0 && size <= (long long)Ar * Bc;
    std::printf(ok ? "EMULATION PASSED\n" : "EMULATION FAILED\n");
    return ok ? 0 : 1;
}
