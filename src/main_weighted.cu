// wee_walk: weighted hypergraph random walk (see weighted_walk.cuh).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "weighted_walk.cuh"

static void usage(const char* p) {
    std::printf(
"wee_walk -- unified weighted hypergraph random walk on the GPU\n"
"\n"
"  P(u|v) = sum_e s(e)/S(v) * gamma_e(u)/(Gamma_e - gamma_e(v)),  s(e) = w(e)*(|e|-1)^alpha\n"
"\n"
"Usage: %s <input.hgr> [options]\n"
"\n"
"  Weights (all default to 1; defaults = EE)\n"
"    --alpha <float>        size exponent: 0 = EE, 1 = WE (ORCHID)     (default 0)\n"
"    --hmetis-weights       w(e) = net weight from the .hgr (fmt 1 / 11)\n"
"    --edge-weights <file>  w(e) = one number per net line of the .hgr, in file order\n"
"    --edvw <file>          gamma_e(u): lines '<net_line> <vertex> <gamma>' (1-based);\n"
"                           unlisted (net,vertex) pairs keep gamma = 1\n"
"    --gamma-degree <b>     gamma_e(u) = |E(u)|^b (synthetic EDVW; b>0 favours hubs)\n"
"\n"
"  Kernel: --small-scan <T>  EDVW: exact scan for nets with |e| <= T (default 0)\n"
"          --unpacked         split float/int alias tables instead of packed int2\n"
"  Walk:   --steps 30  --walkers 64  --restart 0.15  --repeats 1  --seed 42\n"
"  Graph:  --maxcard 256  --header  --no-header\n"
"  Output: -o <file.csv>  --top <K>  --all-pairs\n"
"  Check:  --verify  [--verify-nodes 2000]   one-step law vs. the analytic kernel\n", p);
}

static std::vector<double> read_numbers(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::vector<double> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '%' || line[0] == '#') continue;
        std::stringstream ss(line);
        double x;
        if (ss >> x) out.push_back(x);
    }
    return out;
}

// Weight model from command-line options.
static WeightModel make_model(const Hypergraph& hg, double alpha, bool hmetis_w,
                              const std::string& ew_file, const std::string& edvw_file,
                              bool have_gdeg, double gdeg) {
    WeightModel wm;
    wm.alpha = alpha;
    const int m = hg.num_edges;

    if (hmetis_w) {
        if (hg.hmetis_fmt % 10 < 1)
            std::printf("  NOTE: --hmetis-weights given but the file has no net weights; w(e)=1\n");
        else wm.edge_w = hg.net_weight;
    }
    if (!ew_file.empty()) {
        auto w = read_numbers(ew_file);
        if ((int)w.size() != hg.num_edge_lines)
            throw std::runtime_error("--edge-weights: expected " +
                std::to_string(hg.num_edge_lines) + " values (one per net line), got " +
                std::to_string(w.size()));
        wm.edge_w.assign(m, 1.0);
        for (int e = 0; e < m; e++) wm.edge_w[e] = w[hg.orig_edge[e]];
    }
    for (double x : wm.edge_w)
        if (!(x >= 0) || !std::isfinite(x))
            throw std::runtime_error("edge weights must be finite and >= 0");

    if (have_gdeg || !edvw_file.empty()) {
        wm.gamma.assign(hg.he_vert.size(), 1.0);
        if (have_gdeg)
            for (size_t i = 0; i < hg.he_vert.size(); i++)
                wm.gamma[i] = std::pow((double)hg.incident_degree(hg.he_vert[i]), gdeg);
    }
    if (!edvw_file.empty()) {
        std::vector<int> line_to_e(hg.num_edge_lines, -1);
        for (int e = 0; e < m; e++) line_to_e[hg.orig_edge[e]] = e;
        std::ifstream f(edvw_file);
        if (!f) throw std::runtime_error("Cannot open " + edvw_file);
        std::string line;
        long set = 0, skipped = 0;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '%' || line[0] == '#') continue;
            std::stringstream ss(line);
            long el, v; double gm;
            if (!(ss >> el >> v >> gm)) continue;
            if (!(gm > 0) || !std::isfinite(gm))
                throw std::runtime_error("--edvw: gamma must be finite and > 0");
            int e = (el >= 1 && el <= hg.num_edge_lines) ? line_to_e[el - 1] : -1;
            if (e < 0) { skipped++; continue; }
            auto b = hg.he_vert.begin() + hg.he_ptr[e], t = hg.he_vert.begin() + hg.he_ptr[e + 1];
            auto it = std::lower_bound(b, t, (int)(v - 1));
            if (it == t || *it != v - 1) { skipped++; continue; }
            wm.gamma[it - hg.he_vert.begin()] = gm;
            set++;
        }
        std::printf("  EDVW: %ld (net,vertex) weights set, %ld lines skipped\n", set, skipped);
    }
    return wm;
}

static int  g_small_scan = 0;     // EDVW: exact scan directly when |e| <= this
static bool g_packed = true;      // packed {prob, alias} tables

// One-step check (steps=1, restart=0).
static int verify(const Hypergraph& hg, GpuHypergraph& g, GpuWeights& gw,
                  const WeightModel& wm, int reps, uint64_t seed, int sample_nodes) {
    const int walkers = 128;
    const size_t P = hg.nbr_list.size();
    std::vector<double> acc(std::max<size_t>(1, P), 0.0);
    std::vector<float> host(std::max<size_t>(1, P));
    unsigned long long fb = 0;
    std::printf("Verifying one-step weighted law: %d reps x %d walkers = %d samples/vertex\n",
                reps, walkers, reps * walkers);
    for (int r = 0; r < reps; r++) {
        fb += run_weighted_walk(hg, g, gw, 1, walkers, 0.0f, seed + 7919ULL * r, false,
                                g_small_scan, g_packed);
        EE_CUDA_CHECK(cudaMemcpy(host.data(), g.d_aff, P * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < P; i++) acc[i] += host[i];
    }
    const double N = (double)walkers * reps;
    int n = hg.num_vertices, stride = 1;
    if (sample_nodes > 0 && n > sample_nodes) stride = n / sample_nodes;

    std::vector<double> gsum(hg.num_edges, 0.0);
    for (int e = 0; e < hg.num_edges; e++)
        for (int j = hg.he_ptr[e]; j < hg.he_ptr[e + 1]; j++) gsum[e] += wm.pin_gamma(j);

    double maxerr = 0, sumerr = 0, max_outside = 0, maxz = 0, zq = 0, zemp = 0, sumz2 = 0;
    long long nz2 = 0, over3 = 0;
    long long cnt = 0; int checked = 0, wu = -1, wv = -1;
    std::vector<double> p;
    for (int u = 0; u < n; u += stride) {
        int rs = hg.nbr_ptr[u], re = hg.nbr_ptr[u + 1];
        double S = 0;
        for (int i = hg.inc_ptr[u]; i < hg.inc_ptr[u + 1]; i++)
            S += wm.select_weight(hg, hg.inc_edge[i]);
        if (S <= 0) continue;
        p.assign(re - rs, 0.0);
        double inside = 0;
        for (int i = hg.inc_ptr[u]; i < hg.inc_ptr[u + 1]; i++) {
            int e = hg.inc_edge[i];
            double pe = wm.select_weight(hg, e) / S;
            if (pe == 0) continue;
            int b = hg.he_ptr[e], t = hg.he_ptr[e + 1];
            double gu = 0;
            for (int j = b; j < t; j++) if (hg.he_vert[j] == u) gu = wm.pin_gamma(j);
            double rem = gsum[e] - gu;
            for (int j = b; j < t; j++) {
                int v = hg.he_vert[j];
                if (v == u) continue;
                double w = pe * wm.pin_gamma(j) / rem;
                auto it = std::lower_bound(hg.nbr_list.begin() + rs, hg.nbr_list.begin() + re, v);
                if (it != hg.nbr_list.begin() + re && *it == v) {
                    p[it - (hg.nbr_list.begin() + rs)] += w;
                    inside += w;
                }
            }
        }
        for (int i = rs; i < re; i++) {
            double q = p[i - rs], emp = acc[i] / N, err = std::fabs(emp - q);
            double sd = std::sqrt(std::max(q * (1 - q), 1e-12) / N);
            if (err / sd > maxz) { maxz = err / sd; zq = q; zemp = emp; }
            if (q > 0) { double z = err / sd; sumz2 += z * z; nz2++; if (z > 3) over3++; }
            if (err > maxerr) { maxerr = err; wu = u; wv = hg.nbr_list[i]; }
            sumerr += err; cnt++;
        }
        max_outside = std::max(max_outside, 1.0 - inside);
        checked++;
    }
    double floor3 = 3.0 * std::sqrt(0.25 / N);
    std::printf("  vertices checked            : %d (stride %d)\n", checked, stride);
    std::printf("  pairs compared              : %lld\n", cnt);
    std::printf("  max  |empirical - analytic| : %.6f  (u=%d v=%d, 1-based)\n",
                maxerr, wu + 1, wv + 1);
    std::printf("  mean |empirical - analytic| : %.8f\n", cnt ? sumerr / cnt : 0.0);
    std::printf("  max per-pair z-score        : %.2f  (analytic %.3g, empirical %.3g)\n",
                maxz, zq, zemp);
    std::printf("  mean z^2 (exact sampler ~1) : %.4f   |z|>3: %.3f%% (Gaussian 0.270%%)\n",
                nz2 ? sumz2 / nz2 : 0.0, nz2 ? 100.0 * over3 / nz2 : 0.0);
    std::printf("  3-sigma sampling noise floor: %.6f\n", floor3);
    std::printf("  max mass outside 1-hop row  : %.6f  (>0 only if nets > --maxcard)\n",
                max_outside);
    if (wm.edvw()) std::printf("  exact-scan fallbacks        : %llu\n", fb);
    bool ok = maxerr <= 2.0 * floor3;
    std::printf("\n  RESULT: %s\n", ok
        ? "PASS -- the walk reproduces the analytic weighted law within sampling noise"
        : "FAIL -- deviation exceeds twice the sampling noise floor");
    return ok ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    std::string input = argv[1], outfile, ew_file, edvw_file;
    int steps = 30, walkers = 64, repeats = 1, maxcard = 256, top = 0;
    int force_header = 0, verify_nodes = 2000;
    float restart = 0.15f;
    double alpha = 0.0, gdeg = 0.0;
    uint64_t seed = 42;
    bool do_verify = false, all_pairs = false, hmetis_w = false, have_gdeg = false;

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
        else if (a == "--seed")     seed     = std::stoull(next("--seed"));
        else if (a == "--maxcard")  maxcard  = std::stoi(next("--maxcard"));
        else if (a == "--top")      top      = std::stoi(next("--top"));
        else if (a == "-o")         outfile  = next("-o");
        else if (a == "--alpha")    alpha    = std::stod(next("--alpha"));
        else if (a == "--hmetis-weights") hmetis_w = true;
        else if (a == "--edge-weights")   ew_file = next("--edge-weights");
        else if (a == "--edvw")           edvw_file = next("--edvw");
        else if (a == "--gamma-degree") { gdeg = std::stod(next("--gamma-degree")); have_gdeg = true; }
        else if (a == "--all-pairs")  all_pairs = true;
        else if (a == "--small-scan") g_small_scan = std::stoi(next("--small-scan"));
        else if (a == "--unpacked")   g_packed = false;
        else if (a == "--verify")     do_verify = true;
        else if (a == "--verify-nodes") verify_nodes = std::stoi(next("--verify-nodes"));
        else if (a == "--header")     force_header = 1;
        else if (a == "--no-header")  force_header = -1;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }
    if (walkers < 1 || walkers > 1024) { std::fprintf(stderr, "--walkers must be in [1,1024]\n"); return 1; }
    if (restart < 0.0f || restart >= 1.0f) { std::fprintf(stderr, "--restart must be in [0,1)\n"); return 1; }
    if (hmetis_w && !ew_file.empty()) { std::fprintf(stderr, "use --hmetis-weights or --edge-weights, not both\n"); return 1; }

    try {
        std::printf("Loading %s ...\n", input.c_str());
        Hypergraph hg = Hypergraph::load_hgr(input, maxcard, force_header);
        std::printf("  %d vertices, %d hyperedges, %d pins, max |e| = %d, 1-hop pairs %lld\n",
                    hg.num_vertices, hg.num_edges, (int)hg.he_vert.size(),
                    hg.max_card_seen, (long long)hg.nbr_list.size());
        if (hg.dropped_small) std::printf("  %d net(s) with |e| < 2 dropped\n", hg.dropped_small);
        if (hg.skipped_large)
            std::printf("  %d net(s) with |e| > %d excluded from 1-hop lists\n", hg.skipped_large, maxcard);

        WeightModel wm = make_model(hg, alpha, hmetis_w, ew_file, edvw_file, have_gdeg, gdeg);
        std::printf("  kernel: %s alias tables, small-scan %d\n",
                    g_packed ? "packed" : "split", g_small_scan);
        std::printf("  model: alpha=%g  w(e)=%s  gamma=%s\n", alpha,
                    wm.edge_w.empty() ? "1" : (hmetis_w ? "hmetis" : ew_file.c_str()),
                    !wm.edvw() ? "1 (uniform)" :
                    (!edvw_file.empty() ? edvw_file.c_str() : "|E(u)|^b"));

        GpuHypergraph g(hg);
        GpuWeights gw(hg, wm);
        std::printf("  alias tables built in %.2f ms (host)\n", gw.build_ms);

        if (do_verify)
            return verify(hg, g, gw, wm, std::max(1, repeats * 8), seed, verify_nodes);

        std::printf("\nWeighted walk: steps=%d walkers=%d restart=%.3f repeats=%d seed=%llu\n",
                    steps, walkers, restart, repeats, (unsigned long long)seed);
        EE_CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        EE_CUDA_CHECK(cudaEventCreate(&e0));
        EE_CUDA_CHECK(cudaEventCreate(&e1));
        auto t0 = std::chrono::steady_clock::now();
        EE_CUDA_CHECK(cudaEventRecord(e0));
        unsigned long long fb = 0;
        for (int r = 0; r < repeats; r++)
            fb += run_weighted_walk(hg, g, gw, steps, walkers, restart,
                                    seed + 7919ULL * r, r > 0, g_small_scan, g_packed);
        EE_CUDA_CHECK(cudaEventRecord(e1));
        EE_CUDA_CHECK(cudaEventSynchronize(e1));
        float evt = 0;
        EE_CUDA_CHECK(cudaEventElapsedTime(&evt, e0, e1));
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();

        std::vector<float> aff(std::max<size_t>(1, hg.nbr_list.size()));
        std::vector<float> rowsum(std::max(1, hg.num_vertices));
        EE_CUDA_CHECK(cudaMemcpy(aff.data(), g.d_aff, hg.nbr_list.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        EE_CUDA_CHECK(cudaMemcpy(rowsum.data(), g.d_rowsum, hg.num_vertices * sizeof(float),
                                 cudaMemcpyDeviceToHost));
        double total = 0; long long nz = 0;
        for (int v = 0; v < hg.num_vertices; v++) total += rowsum[v];
        for (size_t i = 0; i < hg.nbr_list.size(); i++) if (aff[i] > 0) nz++;
        double budget = (double)hg.num_vertices * walkers * steps * repeats;

        std::printf("  wall time (timed workflow): %.3f ms\n", ms);
        std::printf("  CUDA event elapsed       : %.3f ms\n", evt);
        std::printf("  logical throughput (evt) : %.3f GSteps/s\n",
                    evt > 0 ? budget / (evt * 1.0e6) : 0.0);
        std::printf("  recorded on a 1-hop nbr  : %.3e (%.2f%%)\n",
                    total, budget > 0 ? 100.0 * total / budget : 0.0);
        std::printf("  neighbour pairs sampled  : %lld / %lld\n", nz, (long long)hg.nbr_list.size());
        if (wm.edvw())
            std::printf("  exact-scan fallbacks     : %llu (%.2e of steps)\n", fb,
                        budget > 0 ? fb / budget : 0.0);

        if (!outfile.empty()) {
            FILE* f = std::fopen(outfile.c_str(), "w");
            if (!f) { std::fprintf(stderr, "Cannot write %s\n", outfile.c_str()); return 1; }
            std::fprintf(f, "# weighted walk on %s\n", input.c_str());
            std::fprintf(f, "# steps=%d walkers=%d restart=%g repeats=%d seed=%llu maxcard=%d alpha=%g\n",
                         steps, walkers, restart, repeats, (unsigned long long)seed, maxcard, alpha);
            std::fprintf(f, "src,dst,visits,prob\n");
            long long written = 0;
            std::vector<int> idx;
            for (int v = 0; v < hg.num_vertices; v++) {
                int rs = hg.nbr_ptr[v], re = hg.nbr_ptr[v + 1];
                if (re == rs) continue;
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
                    std::fprintf(f, "%d,%d,%.0f,%.8g\n", v + 1, hg.nbr_list[i] + 1, aff[i],
                                 rowsum[v] > 0 ? aff[i] / rowsum[v] : 0.0);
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
