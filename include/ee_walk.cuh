
#pragma once
// Equal-Edges (EE) hypergraph random walk on the GPU.
// Step from v: e uniform in E(v), then u uniform in e \ {v}. Visits accumulate in aff[].

#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "hypergraph.hpp"

#define EE_CUDA_CHECK(call)                                                    \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess)                                                \
            throw std::runtime_error(std::string("CUDA error ") + __FILE__ +   \
                                     ":" + std::to_string(__LINE__) + " " +    \
                                     cudaGetErrorString(err));                 \
    } while (0)

// Maximum 1-hop degree for shared-memory histogram.
static constexpr int EE_MAX_SHARED_DEG = 6144;

// Device-resident hypergraph and affinity output.
struct GpuHypergraph {
    int n = 0, nnz_nbr = 0;

    int *d_he_ptr = nullptr, *d_he_vert = nullptr;
    int *d_inc_ptr = nullptr, *d_inc_edge = nullptr;
    int *d_nbr_ptr = nullptr, *d_nbr_list = nullptr;

    float* d_aff = nullptr;
    float* d_rowsum = nullptr;

    explicit GpuHypergraph(const Hypergraph& hg) {
        n = hg.num_vertices;
        nnz_nbr = (int)hg.nbr_list.size();

        auto up = [](const std::vector<int>& v, int** d) {
            EE_CUDA_CHECK(cudaMalloc(
                d, std::max<size_t>(1, v.size()) * sizeof(int)));

            if (!v.empty())
                EE_CUDA_CHECK(cudaMemcpy(
                    *d, v.data(), v.size() * sizeof(int),
                    cudaMemcpyHostToDevice));
        };

        up(hg.he_ptr, &d_he_ptr);
        up(hg.he_vert, &d_he_vert);

        up(hg.inc_ptr, &d_inc_ptr);
        up(hg.inc_edge, &d_inc_edge);

        up(hg.nbr_ptr, &d_nbr_ptr);
        up(hg.nbr_list, &d_nbr_list);

        EE_CUDA_CHECK(cudaMalloc(
            &d_aff, std::max(1, nnz_nbr) * sizeof(float)));

        EE_CUDA_CHECK(cudaMalloc(
            &d_rowsum, std::max(1, n) * sizeof(float)));
    }

    ~GpuHypergraph() {
        cudaFree(d_he_ptr);
        cudaFree(d_he_vert);

        cudaFree(d_inc_ptr);
        cudaFree(d_inc_edge);

        cudaFree(d_nbr_ptr);
        cudaFree(d_nbr_list);

        cudaFree(d_aff);
        cudaFree(d_rowsum);
    }

    GpuHypergraph(const GpuHypergraph&) = delete;
    GpuHypergraph& operator=(const GpuHypergraph&) = delete;
};

// xorshift64* random number generator.
__device__ __forceinline__ float ee_rand(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;

    s *= 0x2545F4914F6CDD1DULL;

    return (float)((s >> 40) * 0x1.0p-24f);
}

// Binary search in a sorted neighbor list.
__device__ __forceinline__ int ee_find(
    const int* list, int lo, int hi, int key) {

    hi -= 1;

    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = list[mid];

        if (c == key)
            return mid;

        if (c < key)
            lo = mid + 1;
        else
            hi = mid - 1;
    }

    return -1;
}

// Equal-Edges random walk CUDA kernel.
__global__ void kernelWalkEE(
    int n,
    const int* __restrict__ he_ptr,
    const int* __restrict__ he_vert,
    const int* __restrict__ inc_ptr,
    const int* __restrict__ inc_edge,
    const int* __restrict__ nbr_ptr,
    const int* __restrict__ nbr_list,
    int steps,
    float restart,
    uint64_t seed,
    float* __restrict__ aff,
    int use_shared,
    int accumulate) {

    int src = blockIdx.x;

    if (src >= n)
        return;

    int rs = nbr_ptr[src];
    int re = nbr_ptr[src + 1];
    int deg = re - rs;

    extern __shared__ float sh[];

    // Keep counts across launches when accumulating.
    if (use_shared) {
        for (int k = threadIdx.x; k < deg; k += blockDim.x) {
            sh[k] = accumulate ? aff[rs + k] : 0.0f;
        }

        __syncthreads();
    }

    // Initialize random state for each walker.
    uint64_t st =
        seed ^
        ((uint64_t)(src + 1) * 0x9E3779B97F4A7C15ULL) ^
        ((uint64_t)(threadIdx.x + 1) * 0xD1B54A32D192ED03ULL);

    if (st == 0)
        st = 0x9E3779B97F4A7C15ULL;

    int cur = src;

    for (int step = 0; step < steps; step++) {

        // Restart to the source vertex.
        if (restart > 0.0f && ee_rand(st) < restart) {
            cur = src;
            continue;
        }

        // Step 1: Select an incident hyperedge uniformly.
        int ideg = inc_ptr[cur + 1] - inc_ptr[cur];

        if (ideg <= 0) {
            cur = src;
            continue;
        }

        int eid = inc_edge[
            inc_ptr[cur] +
            min((int)(ee_rand(st) * ideg), ideg - 1)
        ];

        // Step 2: Select a different vertex in the hyperedge.
        int es = he_ptr[eid];
        int ee = he_ptr[eid + 1];
        int card = ee - es;

        if (card <= 1)
            continue;

        int pick = min(
            (int)(ee_rand(st) * (card - 1)),
            card - 2
        );

        int nxt = he_vert[es + pick];

        if (nxt == cur)
            nxt = he_vert[es + card - 1];

        cur = nxt;

        // Record visits to the source's 1-hop neighbors.
        if (cur != src && deg > 0) {

            int pos = ee_find(nbr_list, rs, re, cur);

            if (pos >= 0) {
                if (use_shared)
                    atomicAdd(&sh[pos - rs], 1.0f);
                else
                    atomicAdd(&aff[pos], 1.0f);
            }
        }
    }

    // Write the accumulated histogram back to global memory.
    if (use_shared) {

        __syncthreads();

        for (int k = threadIdx.x; k < deg; k += blockDim.x) {
            aff[rs + k] = sh[k];
        }
    }
}

// Calculate the total recorded visits for each source vertex.
__global__ void kernelRowSum(
    int n,
    const int* __restrict__ nbr_ptr,
    const float* __restrict__ aff,
    float* __restrict__ rowsum) {

    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v >= n)
        return;

    float s = 0.0f;

    for (int i = nbr_ptr[v]; i < nbr_ptr[v + 1]; i++) {
        s += aff[i];
    }

    rowsum[v] = s;
}

// Walks from every vertex; accumulate=true keeps previous counts.
inline void run_walk(
    const Hypergraph& hg,
    GpuHypergraph& g,
    int steps,
    int walkers,
    float restart,
    uint64_t seed,
    bool accumulate = false) {

    if (g.n == 0)
        return;

    if (walkers < 1 || walkers > 1024)
        throw std::runtime_error(
            "walkers must be in [1,1024]");

    if (steps < 1)
        throw std::runtime_error("steps must be >= 1");

    // Reset the global histogram only for the first run.
    if (!accumulate) {
        EE_CUDA_CHECK(cudaMemset(
            g.d_aff,
            0,
            std::max(1, g.nnz_nbr) * sizeof(float)
        ));
    }

    // Determine whether shared memory can hold the histogram.
    int max_deg = 0;

    for (int v = 0; v < hg.num_vertices; v++) {
        max_deg = std::max(
            max_deg,
            hg.nbr_ptr[v + 1] - hg.nbr_ptr[v]
        );
    }

    bool shared = (max_deg <= EE_MAX_SHARED_DEG);

    int smem = shared
        ? max_deg * (int)sizeof(float)
        : 0;

    kernelWalkEE<<<g.n, walkers, smem>>>(
        g.n,
        g.d_he_ptr,
        g.d_he_vert,
        g.d_inc_ptr,
        g.d_inc_edge,
        g.d_nbr_ptr,
        g.d_nbr_list,
        steps,
        restart,
        seed,
        g.d_aff,
        shared ? 1 : 0,
        accumulate ? 1 : 0
    );

    EE_CUDA_CHECK(cudaGetLastError());

    // Recalculate row sums from accumulated visit counts.
    int tpb = 256;

    kernelRowSum<<<(g.n + tpb - 1) / tpb, tpb>>>(
        g.n,
        g.d_nbr_ptr,
        g.d_aff,
        g.d_rowsum
    );

    EE_CUDA_CHECK(cudaGetLastError());
    EE_CUDA_CHECK(cudaDeviceSynchronize());
}
