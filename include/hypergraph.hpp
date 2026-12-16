#pragma once
// hMETIS (.hgr) reader. CSR views: net->pins (he_*), vertex->nets (inc_*),
// vertex->1-hop neighbors (nbr_*, histogram index). Ids are 0-based.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Hypergraph {
    int num_vertices = 0;
    int num_edges = 0;

    std::vector<int> he_ptr;   // size num_edges + 1
    std::vector<int> he_vert;  // pins, size = total pins

    std::vector<int> inc_ptr;  // size num_vertices + 1
    std::vector<int> inc_edge; // incident hyperedge ids

    std::vector<int> nbr_ptr;  // size num_vertices + 1
    std::vector<int> nbr_list; // distinct neighbours, ASCENDING per row

    // Per retained net; used by the weighted walk only.
    std::vector<int>    orig_edge;   // 0-based index of the net line in the file
    std::vector<double> net_weight;  // hMETIS net weight (1 if the file has none)
    int num_edge_lines = 0;          // net lines in the file, before dropping

    // Load diagnostics.
    int hmetis_fmt        = 0;  // 0, 1, 10 or 11 as declared in the header
    int dropped_small     = 0;  // nets with |e| < 2 after dedup
    int deduped_nets      = 0;  // nets that contained a repeated pin
    int skipped_large     = 0;  // nets with |e| > max_card (excluded from nbr lists)
    int max_card_used     = 0;
    int max_card_seen     = 0;

    // force_header: 0 = auto-detect, 1 = always skip line 1, -1 = never skip
    static Hypergraph load_hgr(const std::string& path,
                               int max_card_for_neighbors = 256,
                               int force_header = 0) {
        std::ifstream file(path);
        if (!file.is_open()) throw std::runtime_error("Cannot open " + path);

        std::vector<std::string> lines;
        std::string line;
        while (std::getline(file, line)) {
            // strip \r from CRLF files
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
                line.pop_back();
            if (line.empty() || line[0] == '%' || line[0] == '#') continue;
            lines.push_back(line);
        }
        if (lines.empty()) throw std::runtime_error("No data lines in " + path);

        Hypergraph g;

        // Header "<nedges> <nvertices> [fmt]":
        // fmt%10 >= 1: net weight first on each line; fmt/10 >= 1: vertex weights follow.
        size_t start = 0, n_edge_lines = lines.size();
        long declared_nv = 0;
        bool have_header = false;
        {
            std::stringstream ss(lines[0]);
            std::vector<long> tok; long t;
            while (ss >> t) tok.push_back(t);
            if (force_header == 1 ||
                (force_header == 0 && (tok.size() == 2 || tok.size() == 3))) {
                long nedges = tok.size() > 0 ? tok[0] : 0;
                long nverts = tok.size() > 1 ? tok[1] : 0;
                long fmt    = tok.size() > 2 ? tok[2] : 0;
                // fmt outside {0,1,10,11}: not a header.
                bool fmt_ok = (fmt == 0 || fmt == 1 || fmt == 10 || fmt == 11);
                long expect = nedges + ((fmt / 10) >= 1 ? nverts : 0);
                if (force_header == 1 ||
                    (fmt_ok && nedges > 0 && nverts > 0 &&
                     (long)(lines.size() - 1) == expect)) {
                    have_header  = true;
                    g.hmetis_fmt = (int)fmt;
                    declared_nv  = nverts;
                    start        = 1;
                    n_edge_lines = (size_t)nedges;
                }
            }
        }
        if (!have_header) n_edge_lines = lines.size();
        if (start + n_edge_lines > lines.size()) n_edge_lines = lines.size() - start;

        const bool edge_weighted = (g.hmetis_fmt % 10) >= 1;

        // Net lines.
        std::vector<std::vector<int>> edges;
        edges.reserve(n_edge_lines);
        g.num_edge_lines = (int)n_edge_lines;
        int max_v = -1;
        for (size_t li = start; li < start + n_edge_lines; li++) {
            std::stringstream ss(lines[li]);
            std::vector<int> verts;
            int v;
            bool first = true;
            double w = 1.0;
            while (ss >> v) {
                if (first && edge_weighted) { first = false; w = v; continue; }  // net weight
                first = false;
                v--;                       // 1-based -> 0-based
                if (v < 0) continue;
                verts.push_back(v);
            }
            size_t before = verts.size();
            std::sort(verts.begin(), verts.end());
            verts.erase(std::unique(verts.begin(), verts.end()), verts.end());
            if (verts.size() != before) g.deduped_nets++;
            if (verts.size() < 2) { g.dropped_small++; continue; }
            for (int u : verts) max_v = std::max(max_v, u);
            g.max_card_seen = std::max(g.max_card_seen, (int)verts.size());
            edges.push_back(std::move(verts));
            g.orig_edge.push_back((int)(li - start));
            g.net_weight.push_back(w);
        }
        if (edges.empty()) throw std::runtime_error("No hyperedge with |e| >= 2 in " + path);

        g.num_vertices = std::max<long>(max_v + 1, declared_nv);
        g.num_edges    = (int)edges.size();
        g.he_ptr.assign(g.num_edges + 1, 0);
        for (int e = 0; e < g.num_edges; e++) {
            for (int v : edges[e]) g.he_vert.push_back(v);
            g.he_ptr[e + 1] = (int)g.he_vert.size();
        }

        g.build_incidence();
        g.build_neighbors(max_card_for_neighbors);
        return g;
    }

    void build_incidence() {
        inc_ptr.assign(num_vertices + 1, 0);
        for (size_t i = 0; i < he_vert.size(); i++) inc_ptr[he_vert[i] + 1]++;
        for (int v = 0; v < num_vertices; v++) inc_ptr[v + 1] += inc_ptr[v];
        inc_edge.assign(he_vert.size(), 0);
        std::vector<int> cur(inc_ptr.begin(), inc_ptr.end() - 1);
        for (int e = 0; e < num_edges; e++)
            for (int i = he_ptr[e]; i < he_ptr[e + 1]; i++)
                inc_edge[cur[he_vert[i]]++] = e;
    }

    // 1-hop neighbors by clique expansion; nets with |e| > max_card are skipped
    // here but still used by the walk.
    void build_neighbors(int max_card = 256) {
        max_card_used = max_card;
        skipped_large = 0;
        std::vector<std::vector<int>> adj(num_vertices);
        for (int e = 0; e < num_edges; e++) {
            int s = he_ptr[e], t = he_ptr[e + 1];
            if (t - s > max_card) { skipped_large++; continue; }
            for (int i = s; i < t; i++)
                for (int j = s; j < t; j++)
                    if (i != j) adj[he_vert[i]].push_back(he_vert[j]);
        }
        nbr_ptr.assign(num_vertices + 1, 0);
        nbr_list.clear();
        for (int v = 0; v < num_vertices; v++) {
            auto& nb = adj[v];
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            for (int u : nb) nbr_list.push_back(u);
            nbr_ptr[v + 1] = (int)nbr_list.size();
            std::vector<int>().swap(nb);
        }
    }

    int neighbor_degree(int v) const { return nbr_ptr[v + 1] - nbr_ptr[v]; }
    int incident_degree(int v) const { return inc_ptr[v + 1] - inc_ptr[v]; }
};
