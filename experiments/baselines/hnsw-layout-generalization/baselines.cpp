#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <random>
#include <numeric>
#include <string>
#include <vector>
#include "flatnav/flatnav/reordering.h"
#include "fast_weighted_gorder.h"


std::vector<uint32_t> block_shuffle(const std::vector<std::vector<uint32_t>>& graph, int capacity, bool refine) {
    const uint32_t n = graph.size();
    const uint32_t page_count = (n + capacity - 1) / capacity;
    std::vector<uint32_t> permutation(n, UINT32_MAX);
    uint32_t cursor = 0;
    // BNP. Continue packing the seed's unassigned neighbors when a page fills.
    for (uint32_t u = 0; u < n; ++u) {
        if (permutation[u] != UINT32_MAX) continue;
        permutation[u] = cursor++;
        for (auto v : graph[u]) {
            if (cursor % capacity == 0) break;
            if (permutation[v] == UINT32_MAX) permutation[v] = cursor++;
        }
    }
    auto overlap = [&](const std::vector<uint32_t>& ranks) {
        double score = 0.;
        for (uint32_t u = 0; u < n; ++u) {
            uint32_t page = ranks[u] / capacity;
            uint32_t size = std::min(uint32_t(capacity), n - page * capacity);
            if (size <= 1) continue;
            for (auto v : graph[u]) if (ranks[v] / capacity == page) score += 1. / (size - 1);
        }
        return score / n;
    };
    double old_score = overlap(permutation);
    for (int iteration = 0; refine && iteration < 8; ++iteration) {
        std::vector<uint32_t> ranks(n);
        std::vector<uint32_t> used(page_count, 0);
        uint32_t available = 0;
        for (uint32_t u = 0; u < n; ++u) {
            std::vector<uint32_t> pages;
            for (auto v : graph[u]) pages.push_back(permutation[v] / capacity);
            std::sort(pages.begin(), pages.end());
            std::vector<std::pair<int,uint32_t>> frequencies;
            for (size_t j = 0; j < pages.size();) {
                size_t end = j + 1;
                while (end < pages.size() && pages[end] == pages[j]) ++end;
                frequencies.push_back({-int(end-j), pages[j]});
                j = end;
            }
            std::sort(frequencies.begin(), frequencies.end());
            uint32_t destination = UINT32_MAX;
            for (auto [negative_count,page] : frequencies) {
                uint32_t limit = std::min(uint32_t(capacity), n - page * capacity);
                if (used[page] < limit) { destination = page; break; }
            }
            if (destination == UINT32_MAX) {
                while (used[available] == std::min(uint32_t(capacity), n - available * capacity)) ++available;
                destination = available;
            }
            ranks[u] = destination * capacity + used[destination]++;
        }
        double score = overlap(ranks);
        permutation.swap(ranks);
        std::clog << "BNF iteration " << iteration+1 << " overlap " << score << std::endl;
        if (score - old_score < .01) break;
        old_score = score;
    }
    return permutation;
}


std::vector<uint32_t> starling_ldg(const std::vector<std::vector<uint32_t>>& graph, int capacity) {
    const uint32_t n = graph.size();
    const uint32_t page_count = (n + capacity - 1) / capacity;
    auto ranks = block_shuffle(graph, capacity, false);
    std::vector<uint32_t> pages(n);
    std::vector<std::vector<uint32_t>> reverse(n);
    for (uint32_t u=0; u<n; ++u) {
        pages[u] = ranks[u] / capacity;
        for (auto v: graph[u]) reverse[v].push_back(u);
    }
    for (int iteration=0; iteration<8; ++iteration) {
        std::vector<uint32_t> stream(n);
        std::iota(stream.begin(), stream.end(), 0);
        std::default_random_engine rng;
        std::shuffle(stream.begin(), stream.end(), rng);
        std::vector<uint32_t> used(page_count, 0);
        std::queue<uint32_t> available;
        for (uint32_t p=0; p<page_count; ++p) available.push(p);
        for (auto u: stream) {
            std::vector<uint32_t> neighbor_pages;
            for (auto v: graph[u]) neighbor_pages.push_back(pages[v]);
            for (auto v: reverse[u]) neighbor_pages.push_back(pages[v]);
            std::sort(neighbor_pages.begin(),neighbor_pages.end());
            double best_score=0.;
            uint32_t destination=UINT32_MAX;
            for (size_t i=0; i<neighbor_pages.size();) {
                size_t end=i+1;
                while(end<neighbor_pages.size() && neighbor_pages[end]==neighbor_pages[i]) ++end;
                uint32_t p=neighbor_pages[i];
                const uint32_t limit=std::min(uint32_t(capacity),n-p*capacity);
                double score=(end-i)*(1.-double(used[p])/capacity);
                if(used[p]<limit && score>best_score) {destination=p;best_score=score;}
                i=end;
            }
            if(destination==UINT32_MAX) {
                do {destination=available.front();available.pop();}
                while(used[destination]==std::min(uint32_t(capacity),n-destination*capacity));
            }
            ranks[u]=destination*capacity+used[destination]++;
            pages[u]=destination;
            if(used[destination]<std::min(uint32_t(capacity),n-destination*capacity)) available.push(destination);
        }
        std::clog << "Starling LDG pass " << iteration+1 << std::endl;
    }
    return ranks;
}

// Input header uint64 N, uint64 width, then N*width int32 neighbor IDs (-1 padded).
// Optional weights use the same dense float32 shape. Output is old-ID -> new-ID uint32.
int main(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("usage: baselines graph.bin mode output.bin [weights.bin] [window]");
    std::ifstream input(argv[1], std::ios::binary);
    uint64_t n, width;
    input.read(reinterpret_cast<char*>(&n), sizeof(n));
    input.read(reinterpret_cast<char*>(&width), sizeof(width));
    if (!input || n == 0 || n > INT32_MAX || width > 1024) throw std::runtime_error("invalid graph header");
    std::vector<std::vector<uint32_t>> graph(n);
    std::vector<std::vector<float>> weights(n);
    std::ifstream weight_file;
    if (argc > 4 && std::string(argv[4]) != "-") weight_file.open(argv[4], std::ios::binary);
    std::vector<int32_t> row(width);
    std::vector<float> weight_row(width, 1.0f);
    for (uint64_t u = 0; u < n; ++u) {
        input.read(reinterpret_cast<char*>(row.data()), width * sizeof(int32_t));
        if (!input) throw std::runtime_error("truncated graph");
        if (weight_file.is_open()) {
            weight_file.read(reinterpret_cast<char*>(weight_row.data()), width * sizeof(float));
            if (!weight_file) throw std::runtime_error("truncated weights");
        }
        for (uint64_t j = 0; j < width; ++j) {
            if (row[j] < 0) continue;
            if (uint64_t(row[j]) >= n) throw std::runtime_error("invalid edge");
            if (uint64_t(row[j]) == u) continue;
            graph[u].push_back(row[j]);
            weights[u].push_back(weight_row[j]);
        }
    }
    const std::string mode(argv[2]);
    const int window = argc > 5 ? std::stoi(argv[5]) : 5;
    std::vector<uint32_t> permutation;
    if (mode == "gorder") permutation = g_order<uint32_t>(graph, window);
    else if (mode == "porder") permutation = weighted_g_order<uint32_t>(graph, weights, window);
    else if (mode == "porder_fast") permutation = fast_weighted_g_order<uint32_t>(graph, weights, window);
    else if (mode == "rcm") permutation = rcm_order<uint32_t>(graph);
    else if (mode == "starling_ldg") permutation = starling_ldg(graph, window);
    else if (mode == "bnp" || mode == "bnf") permutation = block_shuffle(graph, window, mode == "bnf");
    else throw std::runtime_error("unknown mode");
    auto check = permutation;
    std::sort(check.begin(), check.end());
    for (uint64_t i = 0; i < n; ++i) if (check[i] != i) throw std::runtime_error("invalid permutation");
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<char*>(permutation.data()), n * sizeof(uint32_t));
    if (!output) throw std::runtime_error("failed output");
}
