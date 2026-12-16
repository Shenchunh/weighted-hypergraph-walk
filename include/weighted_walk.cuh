#pragma once
// Weighted hypergraph random walk on the GPU.
//   P(u|v) = sum_{e in E(v), u in e} s(e)/S(v) * gamma_e(u)/(Gamma_e - gamma_e(v)),
//   s(e) = w(e) * (|e|-1)^alpha.
// alpha=0, w=gamma=1: EE; alpha=1: WE; per-pin gamma: EDVW.
// Step 1: alias table over E(v). Step 2: uniform pick with self-exclusion swap,
// or alias draw with rejection of v (WEE_MAX_REJECT tries) and an exact scan fallback.
// Tables are packed as one 8-byte {prob, alias} word; --unpacked uses split arrays.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ee_walk.cuh"
#include "hypergraph.hpp"

static constexpr int WEE_MAX_REJECT = 16;

// Host-side weight model.
struct WeightModel {
    std::vector<double> edge_w;  // w(e), size num_edges (retained nets)
    double alpha = 0.0;          // size exponent on (|e|-1)
    std::vector<double> gamma;   // gamma_e(u) per pin, aligned with he_vert; empty = uniform

    bool edvw() const { return !gamma.empty(); }

    // Edge-selection weight s(e).
    double select_weight(const Hypergraph& hg, int e) const {
        int card = hg.he_ptr[e + 1] - hg.he_ptr[e];
        double w = edge_w.empty() ? 1.0 : edge_w[e];
        return alpha == 0.0 ? w : w * std::pow((double)(card - 1), alpha);
    }
    double pin_gamma(int pin) const { return gamma.empty() ? 1.0 : gamma[pin]; }
};

// Vose alias table over w[0..k); returns the total weight.
inline double build_alias(const double* w, int k, float* prob, int* alias,
                          std::vector<double>& scratch,
                          std::vector<int>& small, std::vector<int>& large) {
    double total = 0;
    for (int i = 0; i < k; i++) total += w[i];
    if (k == 0) return 0;
    if (total <= 0) {                     // no mass: mark as uniform, caller skips it
        for (int i = 0; i < k; i++) { prob[i] = 1.0f; alias[i] = i; }
        return 0;
    }
    scratch.resize(k);
    small.clear(); large.clear();
    for (int i = 0; i < k; i++) {
        scratch[i] = w[i] * k / total;
        (scratch[i] < 1.0 ? small : large).push_back(i);
    }
    while (!small.empty() && !large.empty()) {
        int s = small.back(); small.pop_back();
        int l = large.back();
        prob[s] = (float)scratch[s];
        alias[s] = l;
        scratch[l] = (scratch[l] + scratch[s]) - 1.0;
        if (scratch[l] < 1.0) { large.pop_back(); small.push_back(l); }
    }
    for (int i : large) { prob[i] = 1.0f; alias[i] = i; }
    for (int i : small) { prob[i] = 1.0f; alias[i] = i; }   // rounding leftovers
    return total;
}

// Device-resident weight tables.
struct GpuWeights {
    bool edvw = false;
    float *d_inc_prob = nullptr;  int *d_inc_alias = nullptr;   // aligned with inc_edge
    float *d_vmass = nullptr;                                    // S(v), size n
    float *d_pin_prob = nullptr;  int *d_pin_alias = nullptr;   // aligned with he_vert
    float *d_pin_gamma = nullptr;                                // gamma per pin
    float *d_edge_gamma = nullptr;                               // Gamma_e, size m
    int2  *d_inc_pack = nullptr;                                 // packed {prob, alias}
    int2  *d_pin_pack = nullptr;

    double build_ms = 0;  // host alias construction time

    GpuWeights(const Hypergraph& hg, const WeightModel& wm) {
        auto t0 = std::chrono::steady_clock::now();
        edvw = wm.edvw();
        const int n = hg.num_vertices, m = hg.num_edges;
        const size_t nnz = hg.inc_edge.size();

        std::vector<double> sel(m);
        for (int e = 0; e < m; e++) sel[e] = wm.select_weight(hg, e);

        std::vector<float> inc_prob(nnz), vmass(n);
        std::vector<int> inc_alias(nnz);
        std::vector<double> buf, scratch;
        std::vector<int> sm, lg;
        for (int v = 0; v < n; v++) {
            int s = hg.inc_ptr[v], k = hg.inc_ptr[v + 1] - s;
            buf.resize(k);
            for (int i = 0; i < k; i++) buf[i] = sel[hg.inc_edge[s + i]];
            vmass[v] = (float)build_alias(buf.data(), k, &inc_prob[s], &inc_alias[s],
                                          scratch, sm, lg);
        }
        upload(inc_prob, &d_inc_prob);
        upload(inc_alias, &d_inc_alias);
        upload(vmass, &d_vmass);
        upload(pack(inc_prob, inc_alias), &d_inc_pack);

        if (edvw) {
            const size_t pins = hg.he_vert.size();
            std::vector<float> pin_prob(pins), pin_gamma(pins), egam(m);
            std::vector<int> pin_alias(pins);
            for (size_t i = 0; i < pins; i++) pin_gamma[i] = (float)wm.gamma[i];
            for (int e = 0; e < m; e++) {
                int s = hg.he_ptr[e], k = hg.he_ptr[e + 1] - s;
                egam[e] = (float)build_alias(&wm.gamma[s], k, &pin_prob[s],
                                             &pin_alias[s], scratch, sm, lg);
            }
            upload(pin_prob, &d_pin_prob);
            upload(pin_alias, &d_pin_alias);
            upload(pin_gamma, &d_pin_gamma);
            upload(egam, &d_edge_gamma);
            upload(pack(pin_prob, pin_alias), &d_pin_pack);
        }
        build_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
    }
    ~GpuWeights() {
        cudaFree(d_inc_prob); cudaFree(d_inc_alias); cudaFree(d_vmass);
        cudaFree(d_pin_prob); cudaFree(d_pin_alias);
        cudaFree(d_pin_gamma); cudaFree(d_edge_gamma);
        cudaFree(d_inc_pack); cudaFree(d_pin_pack);
    }
    GpuWeights(const GpuWeights&) = delete;
    GpuWeights& operator=(const GpuWeights&) = delete;

private:
    static std::vector<int2> pack(const std::vector<float>& p, const std::vector<int>& a) {
        std::vector<int2> out(p.size());
        for (size_t i = 0; i < p.size(); i++) {
            int bits; std::memcpy(&bits, &p[i], sizeof(int));
            out[i] = make_int2(bits, a[i]);
        }
        return out;
    }
    template <class T>
    static void upload(const std::vector<T>& v, T** d) {
        EE_CUDA_CHECK(cudaMalloc(d, std::max<size_t>(1, v.size()) * sizeof(T)));
        if (!v.empty())
            EE_CUDA_CHECK(cudaMemcpy(*d, v.data(), v.size() * sizeof(T),
                                     cudaMemcpyHostToDevice));
    }
};

__device__ __forceinline__ uint64_t wee_mix(uint64_t z) {   // splitmix64 finaliser
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// O(1) alias draw over local columns [0,k).
__device__ __forceinline__ int wee_alias(const float* __restrict__ prob,
                                         const int* __restrict__ alias,
                                         int base, int k, uint64_t& st) {
    int c = min((int)(ee_rand(st) * k), k - 1);
    return (ee_rand(st) < prob[base + c]) ? c : alias[base + c];
}

// Same draw from a packed table: one 64-bit load.
__device__ __forceinline__ int wee_alias_packed(const int2* __restrict__ tab,
                                                int base, int k, uint64_t& st) {
    int c = min((int)(ee_rand(st) * k), k - 1);
    int2 t = __ldg(&tab[base + c]);
    return (ee_rand(st) < __int_as_float(t.x)) ? c : t.y;
}

template <bool EDVW, bool PACKED>
__global__ void kernelWalkWeighted(
    int n,
    const int* __restrict__ he_ptr, const int* __restrict__ he_vert,
    const int* __restrict__ inc_ptr, const int* __restrict__ inc_edge,
    const int* __restrict__ nbr_ptr, const int* __restrict__ nbr_list,
    const float* __restrict__ inc_prob, const int* __restrict__ inc_alias,
    const float* __restrict__ vmass,
    const float* __restrict__ pin_prob, const int* __restrict__ pin_alias,
    const float* __restrict__ pin_gamma, const float* __restrict__ edge_gamma,
    const int2* __restrict__ inc_pack, const int2* __restrict__ pin_pack, int small_scan,
    int steps, float restart, uint64_t seed,
    float* __restrict__ aff, unsigned long long* __restrict__ fallbacks,
    int use_shared, int accumulate) {

    int src = blockIdx.x;
    if (src >= n) return;

    int rs = nbr_ptr[src], re = nbr_ptr[src + 1], deg = re - rs;
    extern __shared__ float sh[];
    if (use_shared) {
        for (int k = threadIdx.x; k < deg; k += blockDim.x)
            sh[k] = accumulate ? aff[rs + k] : 0.0f;
        __syncthreads();
    }

    // Decorrelated per-thread seed.
    uint64_t st = wee_mix(wee_mix(wee_mix(seed) ^ (uint64_t)src) ^ (uint64_t)threadIdx.x);
    if (st == 0) st = 0x9E3779B97F4A7C15ULL;

    int cur = src;
    unsigned long long my_fallbacks = 0;

    for (int step = 0; step < steps; step++) {
        if (restart > 0.0f && ee_rand(st) < restart) { cur = src; continue; }

        // Step 1: weighted choice of an incident net.
        int ib = inc_ptr[cur], ideg = inc_ptr[cur + 1] - ib;
        if (ideg <= 0 || vmass[cur] <= 0.0f) { cur = src; continue; }
        int eid = inc_edge[ib + (PACKED ? wee_alias_packed(inc_pack, ib, ideg, st)
                                        : wee_alias(inc_prob, inc_alias, ib, ideg, st))];

        int es = he_ptr[eid], card = he_ptr[eid + 1] - es;
        if (card <= 1) continue;

        // Step 2: choose u in e \ {cur}.
        int nxt;
        if (!EDVW) {
            int pick = min((int)(ee_rand(st) * (card - 1)), card - 2);
            nxt = he_vert[es + pick];
            if (nxt == cur) nxt = he_vert[es + card - 1];
        } else {
            nxt = -1;
            bool direct = card <= small_scan;
            if (!direct) {
                for (int t = 0; t < WEE_MAX_REJECT; t++) {
                    int c = he_vert[es + (PACKED ? wee_alias_packed(pin_pack, es, card, st)
                                                 : wee_alias(pin_prob, pin_alias, es, card, st))];
                    if (c != cur) { nxt = c; break; }
                }
            }
            if (nxt < 0) {               // exact scan over e \ {cur}
                if (!direct) my_fallbacks++;
                int pos = ee_find(he_vert, es, es + card, cur);   // pins sorted per net
                float rem = edge_gamma[eid] - (pos >= 0 ? pin_gamma[pos] : 0.0f);
                if (rem <= 0.0f) continue;
                float x = ee_rand(st) * rem, acc = 0.0f;
                for (int i = es; i < es + card; i++) {
                    if (i == pos) continue;
                    nxt = he_vert[i];
                    acc += pin_gamma[i];
                    if (x < acc) break;
                }
            }
        }
        cur = nxt;

        if (cur != src && deg > 0) {
            int pos = ee_find(nbr_list, rs, re, cur);
            if (pos >= 0) {
                if (use_shared) atomicAdd(&sh[pos - rs], 1.0f);
                else            atomicAdd(&aff[pos], 1.0f);
            }
        }
    }

    if (EDVW && my_fallbacks) atomicAdd(fallbacks, my_fallbacks);

    if (use_shared) {
        __syncthreads();
        for (int k = threadIdx.x; k < deg; k += blockDim.x) aff[rs + k] = sh[k];
    }
}

// Returns the number of exact-scan fallbacks taken in this launch.
inline unsigned long long run_weighted_walk(
    const Hypergraph& hg, GpuHypergraph& g, GpuWeights& w,
    int steps, int walkers, float restart, uint64_t seed, bool accumulate = false,
    int small_scan = 0, bool packed = true) {

    if (g.n == 0) return 0;
    if (walkers < 1 || walkers > 1024) throw std::runtime_error("walkers must be in [1,1024]");
    if (steps < 1) throw std::runtime_error("steps must be >= 1");

    if (!accumulate)
        EE_CUDA_CHECK(cudaMemset(g.d_aff, 0, std::max(1, g.nnz_nbr) * sizeof(float)));

    static unsigned long long* d_fb = nullptr;
    if (!d_fb) EE_CUDA_CHECK(cudaMalloc(&d_fb, sizeof(unsigned long long)));
    EE_CUDA_CHECK(cudaMemset(d_fb, 0, sizeof(unsigned long long)));

    int max_deg = 0;
    for (int v = 0; v < hg.num_vertices; v++)
        max_deg = std::max(max_deg, hg.nbr_ptr[v + 1] - hg.nbr_ptr[v]);
    bool shared = (max_deg <= EE_MAX_SHARED_DEG);
    int smem = shared ? max_deg * (int)sizeof(float) : 0;

#define WEE_LAUNCH(E, P)                                                       \
    kernelWalkWeighted<E, P><<<g.n, walkers, smem>>>(                          \
        g.n, g.d_he_ptr, g.d_he_vert, g.d_inc_ptr, g.d_inc_edge,               \
        g.d_nbr_ptr, g.d_nbr_list, w.d_inc_prob, w.d_inc_alias, w.d_vmass,     \
        w.d_pin_prob, w.d_pin_alias, w.d_pin_gamma, w.d_edge_gamma,            \
        w.d_inc_pack, w.d_pin_pack, small_scan,                                \
        steps, restart, seed, g.d_aff, d_fb, shared ? 1 : 0, accumulate ? 1 : 0)
    if (w.edvw) { if (packed) WEE_LAUNCH(true, true);  else WEE_LAUNCH(true, false); }
    else        { if (packed) WEE_LAUNCH(false, true); else WEE_LAUNCH(false, false); }
#undef WEE_LAUNCH
    EE_CUDA_CHECK(cudaGetLastError());

    int tpb = 256;
    kernelRowSum<<<(g.n + tpb - 1) / tpb, tpb>>>(g.n, g.d_nbr_ptr, g.d_aff, g.d_rowsum);
    EE_CUDA_CHECK(cudaGetLastError());
    EE_CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long fb = 0;
    EE_CUDA_CHECK(cudaMemcpy(&fb, d_fb, sizeof(fb), cudaMemcpyDeviceToHost));
    return fb;
}
