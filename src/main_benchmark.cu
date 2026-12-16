// ee_walk: EE walk with restart from every vertex of an .hgr hypergraph.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>

#include "ee_walk.cuh"
#include "hypergraph.hpp"

static void usage(const char* p) {
    std::printf(
"ee_walk -- Equal-Edges (EE) hypergraph random walk on the GPU\n"
"\n"
"Usage: %s <input.hgr> [options]\n"
"\n"
"  Walk parameters\n"
"    --steps    <int>    walk steps per walker            (default 30)\n"
"    --walkers  <int>    walkers per vertex = CUDA block  (default 64, max 1024)\n"
"    --restart  <float>  restart-to-source probability    (default 0.15)\n"
"    --repeats  <int>    independent launches, summed     (default 1)\n"
"    --warmup   <int>    untimed warm-up launches         (default 1)\n"
"    --seed     <uint>   RNG seed                         (default 42)\n"
"\n"
"  Graph handling\n"
"    --maxcard  <int>    nets larger than this are excluded from the 1-hop\n"
"                        neighbour lists (they still steer the walk) (default 256)\n"
"    --header            force-skip the first line\n"
"    --no-header         never skip the first line\n"
"\n"
"  Output\n"
"    -o <file>           write CSV: src,dst,visits,prob   (default: none)\n"
"    --top <int>         keep only the top-K neighbours per source (0 = all)\n"
"    --all-pairs         also emit pairs with zero visits\n"
"    --metrics-csv <file> append benchmark metrics as CSV\n"
"\n"
"  Validation\n"
"    --verify            check the one-step distribution against the analytic\n"
"                        EE kernel P(u|v) = 1/|E(v)| * sum_e [u in e]/(|e|-1)\n"
"    --verify-nodes <int>  vertices to sample for --verify (default 2000, 0 = all)\n"
"\n"
"    -h, --help          this message\n", p);
}

// One-step check against the analytic EE law (steps=1, restart=0).
static int verify(const Hypergraph& hg, GpuHypergraph& g, int reps,
                  uint64_t seed, int sample_nodes) {
    const int walkers = 128;
    std::vector<double> acc(std::max<size_t>(1, hg.nbr_list.size()), 0.0);
    std::vector<float> host(std::max<size_t>(1, hg.nbr_list.size()));
    std::printf("Verifying one-step EE law: %d reps x %d walkers = %d samples/vertex\n",
                reps, walkers, reps * walkers);
    for (int r = 0; r < reps; r++) {
        run_walk(hg, g, /*steps=*/1, walkers, /*restart=*/0.0f, seed + 7919ULL * r);
        EE_CUDA_CHECK(cudaMemcpy(host.data(), g.d_aff,
                                 hg.nbr_list.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hg.nbr_list.size(); i++) acc[i] += host[i];
    }
    const double N = (double)walkers * reps;

    int n = hg.num_vertices;
    int stride = 1;
    if (sample_nodes > 0 && n > sample_nodes) stride = n / sample_nodes;

    double maxerr = 0, sumerr = 0, max_outside = 0;
    long long cnt = 0; int checked = 0, worst_u = -1, worst_v = -1;
    std::vector<double> p;
    for (int u = 0; u < n; u += stride) {
        int ideg = hg.incident_degree(u);
        if (ideg == 0) continue;
        int rs = hg.nbr_ptr[u], re = hg.nbr_ptr[u + 1];
        p.assign(re - rs, 0.0);
        double inside = 0;
        for (int i = hg.inc_ptr[u]; i < hg.inc_ptr[u + 1]; i++) {
            int e = hg.inc_edge[i];
            int card = hg.he_ptr[e + 1] - hg.he_ptr[e];
            if (card < 2) continue;
            double w = 1.0 / ideg / (card - 1);
            for (int j = hg.he_ptr[e]; j < hg.he_ptr[e + 1]; j++) {
                int v = hg.he_vert[j];
                if (v == u) continue;
                auto it = std::lower_bound(hg.nbr_list.begin() + rs,
                                           hg.nbr_list.begin() + re, v);
                if (it != hg.nbr_list.begin() + re && *it == v) {
                    p[it - (hg.nbr_list.begin() + rs)] += w;
                    inside += w;
                }
            }
        }
        for (int i = rs; i < re; i++) {
            double emp = acc[i] / N, err = std::fabs(emp - p[i - rs]);
            if (err > maxerr) { maxerr = err; worst_u = u; worst_v = hg.nbr_list[i]; }
            sumerr += err; cnt++;
        }
        max_outside = std::max(max_outside, 1.0 - inside);
        checked++;
    }
    double floor3 = 3.0 * std::sqrt(0.25 / N);
    std::printf("  vertices checked            : %d (stride %d)\n", checked, stride);
    std::printf("  pairs compared              : %lld\n", cnt);
    std::printf("  max  |empirical - analytic| : %.6f  (u=%d v=%d)\n",
                maxerr, worst_u, worst_v);
    std::printf("  mean |empirical - analytic| : %.8f\n", cnt ? sumerr / cnt : 0.0);
    std::printf("  3-sigma sampling noise floor: %.6f\n", floor3);
    std::printf("  max probability mass falling outside the 1-hop row: %.6f\n",
                max_outside);
    std::printf("      (this is >0 only because nets larger than --maxcard are\n"
                "       excluded from the neighbour lists; raise --maxcard to 0-out)\n");
    bool ok = maxerr <= 2.0 * floor3;
    std::printf("\n  RESULT: %s\n", ok
        ? "PASS -- the walk reproduces the analytic EE law within sampling noise"
        : "FAIL -- deviation exceeds twice the sampling noise floor");
    return ok ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    std::string input = argv[1], outfile, metrics_csv;
    int steps = 30, walkers = 64, repeats = 1, warmup = 1, maxcard = 256, top = 0;
    int force_header = 0, verify_nodes = 2000;
    float restart = 0.15f;
    uint64_t seed = 42;
    bool do_verify = false, all_pairs = false;

    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* nm) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", nm); exit(1); }
            return argv[++i];
        };
        if      (a == "--steps")    steps    = std::stoi(next("--steps"));
        else if (a == "--walkers")  walkers  = std::stoi(next("--walkers"));
        else if (a == "--restart")  restart  = std::stof(next("--restart"));
        else if (a == "--repeats")  repeats  = std::stoi(next("--repeats"));
        else if (a == "--warmup")   warmup   = std::stoi(next("--warmup"));
        else if (a == "--seed")     seed     = std::stoull(next("--seed"));
        else if (a == "--maxcard")  maxcard  = std::stoi(next("--maxcard"));
        else if (a == "--top")      top      = std::stoi(next("--top"));
        else if (a == "-o")         outfile  = next("-o");
        else if (a == "--metrics-csv") metrics_csv = next("--metrics-csv");
        else if (a == "--all-pairs")  all_pairs = true;
        else if (a == "--verify")     do_verify = true;
        else if (a == "--verify-nodes") verify_nodes = std::stoi(next("--verify-nodes"));
        else if (a == "--header")     force_header = 1;
        else if (a == "--no-header")  force_header = -1;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }
    if (walkers < 1 || walkers > 1024) {
        std::fprintf(stderr, "--walkers must be in [1,1024] (it is the CUDA block size)\n");
        return 1;
    }
    if (repeats < 1 || warmup < 0 || steps < 1) {
        std::fprintf(stderr, "--repeats and --steps must be >= 1; --warmup must be >= 0\n");
        return 1;
    }
    if (restart < 0.0f || restart >= 1.0f) {
        std::fprintf(stderr, "--restart must be in [0,1)\n");
        return 1;
    }

    try {
        std::printf("Loading %s ...\n", input.c_str());
        Hypergraph hg = Hypergraph::load_hgr(input, maxcard, force_header);
        std::printf("  %d vertices, %d hyperedges, %d pins, max |e| = %d\n",
                    hg.num_vertices, hg.num_edges, (int)hg.he_vert.size(),
                    hg.max_card_seen);
        if (hg.hmetis_fmt)
            std::printf("  NOTE: hMETIS fmt=%d -- this file carries weights. EE is an\n"
                        "        UNWEIGHTED walk, so those weights are parsed out and ignored.\n",
                        hg.hmetis_fmt);
        if (hg.deduped_nets)
            std::printf("  %d net(s) had repeated pins -> deduplicated\n", hg.deduped_nets);
        if (hg.dropped_small)
            std::printf("  %d net(s) with |e| < 2 dropped\n", hg.dropped_small);
        if (hg.skipped_large)
            std::printf("  %d net(s) with |e| > %d excluded from 1-hop neighbour lists\n"
                        "        (they still steer the walk)\n", hg.skipped_large, maxcard);
        std::printf("  1-hop neighbour pairs: %lld\n", (long long)hg.nbr_list.size());

        GpuHypergraph g(hg);

        if (do_verify) return verify(hg, g, std::max(1, repeats * 8), seed, verify_nodes);

        std::printf("\nEE walk: steps=%d walkers=%d restart=%.3f repeats=%d seed=%llu\n",
                    steps, walkers, restart, repeats,
                    (unsigned long long)seed);
        // Warm-up.
        for (int r = 0; r < warmup; r++) {
            run_walk(hg, g, steps, walkers, restart,
                     seed + 104729ULL * (r + 1), /*accumulate=*/false);
        }
        EE_CUDA_CHECK(cudaDeviceSynchronize());

        double wall_ms = 0.0;
        float event_ms = 0.0f;
        // CUDA-event time of the run_walk calls.
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        EE_CUDA_CHECK(cudaEventCreate(&ev_start));
        try {
            EE_CUDA_CHECK(cudaEventCreate(&ev_stop));
            auto t0 = std::chrono::steady_clock::now();
            EE_CUDA_CHECK(cudaEventRecord(ev_start));
            for (int r = 0; r < repeats; r++) {
                run_walk(hg, g, steps, walkers, restart,
                         seed + 7919ULL * r, /*accumulate=*/r > 0);
            }
            EE_CUDA_CHECK(cudaEventRecord(ev_stop));
            EE_CUDA_CHECK(cudaEventSynchronize(ev_stop));
            EE_CUDA_CHECK(cudaEventElapsedTime(&event_ms, ev_start, ev_stop));
            wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            EE_CUDA_CHECK(cudaEventDestroy(ev_stop));
            EE_CUDA_CHECK(cudaEventDestroy(ev_start));
            ev_stop = nullptr;
            ev_start = nullptr;

            std::printf("  CPU wall time (warm)     : %.3f ms\n", wall_ms);
            std::printf("  CUDA event time (warm)   : %.3f ms\n", event_ms);
            std::printf("  Logical throughput (event): %.3f GSteps/s\n",
                        event_ms > 0 ?
                        ((double)hg.num_vertices * walkers * steps * repeats) /
                        (event_ms * 1.0e6) : 0.0);
        } catch (...) {
            if (ev_stop) cudaEventDestroy(ev_stop);
            if (ev_start) cudaEventDestroy(ev_start);
            throw;
        }

        std::vector<float> aff(std::max<size_t>(1, hg.nbr_list.size()));
        std::vector<float> rowsum(std::max(1, hg.num_vertices));
        EE_CUDA_CHECK(cudaMemcpy(aff.data(), g.d_aff,
                                 hg.nbr_list.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        EE_CUDA_CHECK(cudaMemcpy(rowsum.data(), g.d_rowsum,
                                 hg.num_vertices * sizeof(float),
                                 cudaMemcpyDeviceToHost));

        double total = 0; long long nz = 0; int zero_rows = 0;
        for (int v = 0; v < hg.num_vertices; v++) {
            total += rowsum[v];
            if (rowsum[v] <= 0.0f) zero_rows++;
        }
        for (size_t i = 0; i < hg.nbr_list.size(); i++) if (aff[i] > 0) nz++;
        double budget = (double)hg.num_vertices * walkers * steps * repeats;

        std::printf("  Logical throughput (wall) : %.3f GSteps/s\n",
                    wall_ms > 0 ? budget / (wall_ms * 1.0e6) : 0.0);
        std::printf("  Recorded throughput (wall): %.3f GRecords/s\n",
                    wall_ms > 0 ? total / (wall_ms * 1.0e6) : 0.0);
        if (!metrics_csv.empty()) {
            bool write_header = false;
            { std::ifstream existing(metrics_csv.c_str());
              write_header = !existing.good() || existing.peek() == std::ifstream::traits_type::eof(); }
            std::ofstream metrics(metrics_csv.c_str(), std::ios::app);
            if (!metrics) {
                std::fprintf(stderr, "Cannot append metrics CSV: %s\n", metrics_csv.c_str());
                return 1;
            }
            if (write_header)
                metrics << "dataset,vertices,hyperedges,walkers,steps,restart,repeats,warmup,seed,"
                           "wall_ms,event_ms,logical_budget,recorded_1hop,coverage_pct,"
                           "logical_gsteps_s_wall,logical_gsteps_s_event,recorded_grecords_s_wall\n";
            metrics << std::setprecision(12)
                    << input << ',' << hg.num_vertices << ',' << hg.num_edges << ','
                    << walkers << ',' << steps << ',' << restart << ',' << repeats << ','
                    << warmup << ',' << seed << ',' << wall_ms << ',' << event_ms << ','
                    << budget << ',' << total << ','
                    << (hg.nbr_list.empty() ? 0.0 : 100.0 * nz / hg.nbr_list.size()) << ','
                    << (wall_ms > 0 ? budget / (wall_ms * 1.0e6) : 0.0) << ','
                    << (event_ms > 0 ? budget / (event_ms * 1.0e6) : 0.0) << ','
                    << (wall_ms > 0 ? total / (wall_ms * 1.0e6) : 0.0) << '\n';
        }
        std::printf("  walk budget              : %.3e steps\n", budget);
        std::printf("  recorded on a 1-hop nbr  : %.3e (%.2f%%)\n",
                    total, budget > 0 ? 100.0 * total / budget : 0.0);
        std::printf("      the rest either restarted, or landed further than one hop\n");
        std::printf("  neighbour pairs sampled  : %lld / %lld (%.2f%%)\n",
                    nz, (long long)hg.nbr_list.size(),
                    hg.nbr_list.empty() ? 0.0 : 100.0 * nz / hg.nbr_list.size());
        if (zero_rows)
            std::printf("  vertices with no recorded visit: %d (%.3f%%)\n",
                        zero_rows, 100.0 * zero_rows / hg.num_vertices);

        if (!outfile.empty()) {
            FILE* f = std::fopen(outfile.c_str(), "w");
            if (!f) { std::fprintf(stderr, "Cannot write %s\n", outfile.c_str()); return 1; }
            std::fprintf(f, "# EE random walk on %s\n", input.c_str());
            std::fprintf(f, "# steps=%d walkers=%d restart=%g repeats=%d seed=%llu maxcard=%d\n",
                         steps, walkers, restart, repeats,
                         (unsigned long long)seed, maxcard);
            std::fprintf(f, "# src,dst are 1-based; prob = visits / (all visits from src)\n");
            std::fprintf(f, "src,dst,visits,prob\n");
            long long written = 0;
            std::vector<int> idx;
            for (int v = 0; v < hg.num_vertices; v++) {
                int rs = hg.nbr_ptr[v], re = hg.nbr_ptr[v + 1];
                if (re == rs) continue;
                double rsum = rowsum[v];
                idx.resize(re - rs);
                std::iota(idx.begin(), idx.end(), rs);
                if (top > 0 && (int)idx.size() > top) {
                    std::partial_sort(idx.begin(), idx.begin() + top, idx.end(),
                        [&](int a, int b) { return aff[a] > aff[b]; });
                    idx.resize(top);
                }
                std::sort(idx.begin(), idx.end());
                for (int i : idx) {
                    if (!all_pairs && aff[i] <= 0.0f) continue;
                    std::fprintf(f, "%d,%d,%.0f,%.8g\n", v + 1, hg.nbr_list[i] + 1,
                                 aff[i], rsum > 0 ? aff[i] / rsum : 0.0);
                    written++;
                }
            }
            std::fclose(f);
            std::printf("  wrote %lld rows to %s\n", written, outfile.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
