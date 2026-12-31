#pragma once

#include "strict_decimal.hpp"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Same-domain exposure scenario, with independent physical-block erase epochs.
// Pass bias can disturb cells on unselected wordlines of a selected string.
// "Read disturb mechanisms and solutions in 3D NAND Flash", IEEE, 2025:
// https://ieeexplore.ieee.org/abstract/document/11157541
// Device-specific interactions can also reach unselected strings or favor
// one side of a wordline: EP 4055607 B1, paragraphs 0012-0015.
// https://data.epo.org/publication-server/rest/v1.2/publication-dates/2025-04-16/patents/EP4055607NWB1/document.pdf
// This helper models the same-domain component with symmetric adjacency.
// Mapping, weights and trigger are supplied scenarios until characterized on
// the target part. Exposure is an integer policy score, not a bit-error rate.
class HbfWordlineDisturb {
    using U = std::uint64_t;
    static constexpr U limit = std::numeric_limits<U>::max();

public:
    struct Victim {
        U domain, wordline;
        auto operator<=>(const Victim&) const = default;
    };

    struct Update {
        U peak;
        bool crossed;
        std::optional<Victim> victim;
    };

private:
    // Positive range additions in coordinate order. A node stores a uniform
    // addition over its interval plus the best aggregate of its two children.
    // Untouched subtrees are implicit zeroes; parent additions stay in place.
    struct Node {
        U added = 0, peak = 0;
        std::unique_ptr<Node> left, right;
    };

    struct Block {
        U prefix;
        Node root;
    };

    U threshold_, self_, adjacent_, other_;
    std::vector<Victim> map_;
    std::map<U, std::vector<Victim>> prefix_victims_;
    std::map<U, Block> blocks_;

    HbfWordlineDisturb(U threshold, U self, U adjacent, U other, std::vector<Victim> mapping)
        : threshold_(threshold), self_(self), adjacent_(adjacent), other_(other), map_(std::move(mapping)) {}

    static U add(U x, U y) { return y > limit-x ? limit : x+y; }
    static U peak(const Node* node) { return node ? node->peak : 0; }

    static void increment(Node& node, std::size_t lo, std::size_t hi,
                          std::size_t first, std::size_t last, U amount) {
        if (!amount || first >= last || lo >= last || hi <= first) return;
        if (first <= lo && hi <= last) {
            node.added = add(node.added, amount);
            node.peak = add(node.peak, amount);
            return;
        }
        const auto mid = lo + (hi-lo)/2;
        if (first < mid) {
            if (!node.left) node.left = std::make_unique<Node>();
            increment(*node.left, lo, mid, first, last, amount);
        }
        if (last > mid) {
            if (!node.right) node.right = std::make_unique<Node>();
            increment(*node.right, mid, hi, first, last, amount);
        }
        node.peak = add(node.added, std::max(peak(node.left.get()), peak(node.right.get())));
    }

    // Recover the lexicographically first maximizing victim, including ties
    // caused by saturation at UINT64_MAX. Missing subtrees are uniform.
    static std::size_t maximum_index(const Node* node, std::size_t lo, std::size_t hi, U ancestor) {
        while (node && hi-lo > 1) {
            ancestor = add(ancestor, node->added);
            const auto mid = lo + (hi-lo)/2;
            if (add(ancestor, peak(node->left.get())) >= add(ancestor, peak(node->right.get()))) {
                node = node->left.get();
                hi = mid;
            } else {
                node = node->right.get();
                lo = mid;
            }
        }
        return lo;
    }

    const std::vector<Victim>& victims(U prefix) {
        auto [it, inserted] = prefix_victims_.try_emplace(prefix);
        if (inserted) {
            auto& active = it->second;
            active.assign(map_.begin(), map_.begin()+prefix);
            std::sort(active.begin(), active.end());
            active.erase(std::unique(active.begin(), active.end()), active.end());
        }
        return it->second;
    }

public:
    static HbfWordlineDisturb parse(std::istream& in, U pages_per_block) {
        if (!pages_per_block || pages_per_block > std::vector<Victim>().max_size())
            throw std::invalid_argument("invalid wordline profile geometry");
        auto token = [&]() {
            std::string word;
            if (!(in >> word)) throw std::invalid_argument("incomplete wordline profile");
            return word;
        };
        auto expect = [&](const char* key) {
            if (token() != key) throw std::invalid_argument(std::string("expected wordline field ") + key);
        };
        auto field = [&](const char* key) { expect(key); return strict_decimal(token(), limit); };
        const U threshold = field("threshold");
        const U self = field("self");
        const U adjacent = field("adjacent");
        const U other = field("other");
        if (!threshold) throw std::invalid_argument("zero wordline exposure threshold");
        expect("map");
        std::vector<Victim> mapping(pages_per_block);
        std::vector<bool> present(pages_per_block);
        for (U row = 0; row < pages_per_block; ++row) {
            const auto offset = strict_decimal(token(), pages_per_block-1);
            if (present[offset]) throw std::invalid_argument("duplicate wordline page offset");
            present[offset] = true;
            mapping[offset] = {strict_decimal(token(), limit), strict_decimal(token(), limit)};
        }
        std::string extra;
        if ((in >> extra) || !in.eof()) throw std::invalid_argument("extra wordline profile input");
        return HbfWordlineDisturb(threshold, self, adjacent, other, std::move(mapping));
    }

    static HbfWordlineDisturb read(const char* path, U pages_per_block) {
        std::ifstream in(path);
        if (!in) throw std::invalid_argument("cannot open wordline profile");
        return parse(in, pages_per_block);
    }

    U threshold() const { return threshold_; }

    Update observe(U physical_block, U sensed_offset, U programmed_prefix) {
        if (sensed_offset >= map_.size() || programmed_prefix > map_.size())
            throw std::invalid_argument("invalid wordline sense geometry");
        auto [it, inserted] = blocks_.try_emplace(physical_block, Block{programmed_prefix, {}});
        if (!inserted && it->second.prefix != programmed_prefix)
            throw std::invalid_argument("wordline programmed prefix changed before erase");
        auto& root = it->second.root;
        const auto& active = victims(programmed_prefix);
        if (active.empty()) return {0, false, {}};

        const auto [domain, wl] = map_[sensed_offset];
        auto lower = [&](U wordline) {
            return static_cast<std::size_t>(std::lower_bound(active.begin(), active.end(), Victim{domain, wordline}) -
                                            active.begin());
        };
        auto upper = [&](U wordline) {
            return static_cast<std::size_t>(std::upper_bound(active.begin(), active.end(), Victim{domain, wordline}) -
                                            active.begin());
        };
        // Integer distance defines adjacency even when some intervening
        // physical wordlines have no programmed logical page in this prefix.
        const auto begin = lower(0), end = upper(limit);
        const auto near_first = lower(wl ? wl-1 : 0);
        const auto own_first = lower(wl), own_last = upper(wl);
        const auto near_last = upper(wl < limit ? wl+1 : limit);
        const U before = root.peak;
        increment(root, 0, active.size(), begin, near_first, other_);
        increment(root, 0, active.size(), near_first, own_first, adjacent_);
        increment(root, 0, active.size(), own_first, own_last, self_);
        increment(root, 0, active.size(), own_last, near_last, adjacent_);
        increment(root, 0, active.size(), near_last, end, other_);
        return {root.peak, before < threshold_ && root.peak >= threshold_,
                active[maximum_index(&root, 0, active.size(), 0)]};
    }

    void erase(U physical_block) { blocks_.erase(physical_block); }

    U exposure(U physical_block, Victim victim) const {
        const auto block = blocks_.find(physical_block);
        if (block == blocks_.end()) return 0;
        const auto& active = prefix_victims_.at(block->second.prefix);
        const auto match = std::lower_bound(active.begin(), active.end(), victim);
        if (match == active.end() || *match != victim) return 0;
        const auto index = static_cast<std::size_t>(match - active.begin());
        std::size_t lo = 0, hi = active.size();
        U score = 0;
        const Node* node = &block->second.root;
        while (node) {
            score = add(score, node->added);
            if (hi-lo == 1) break;
            const auto mid = lo + (hi-lo)/2;
            if (index < mid) {
                hi = mid;
                node = node->left.get();
            } else {
                lo = mid;
                node = node->right.get();
            }
        }
        return score;
    }
};
