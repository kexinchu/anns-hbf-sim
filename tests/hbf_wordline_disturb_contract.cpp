#include "hbf_wordline_disturb.hpp"

#include <array>
#include <iostream>
#include <random>
#include <sstream>

namespace {
using U = std::uint64_t;
using Victim = HbfWordlineDisturb::Victim;
constexpr U max_u = std::numeric_limits<U>::max();

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void reject(F operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid input to be rejected");
}

HbfWordlineDisturb make_model(const std::vector<Victim>& mapping, U threshold, std::array<U, 3> weights) {
    std::ostringstream profile;
    profile << "threshold " << threshold << "\nself " << weights[0] << "\nadjacent " << weights[1]
            << "\nother " << weights[2] << "\nmap\n";
    // The declared order of entries is independent of the NAND page order.
    for (std::size_t i = mapping.size(); i-- > 0;)
        profile << i << ' ' << mapping[i].domain << ' ' << mapping[i].wordline << '\n';
    std::istringstream in(profile.str());
    return HbfWordlineDisturb::parse(in, mapping.size());
}

// Independent page enumeration deduplicates (domain,WL) victims. Every new
// sense explicitly visits every active victim in this erase epoch.
void reference_case(const std::vector<Victim>& mapping, U prefix, std::array<U, 3> weights) {
    constexpr U key = 71, threshold = 29;
    auto model = make_model(mapping, threshold, weights);
    std::mt19937 rand(4137);
    for (int epoch = 0; epoch < 2; ++epoch) {
        std::map<Victim, U> expected;
        for (U i = 0; i < prefix; ++i) expected[mapping[i]] = 0;
        U old_peak = 0;
        for (int i = 0; i < 96; ++i) {
            const auto offset = rand() % mapping.size();
            const auto aggressor = mapping[offset];
            std::optional<Victim> winner;
            U peak = 0;
            for (auto& [victim, exposure] : expected) {
                if (victim.domain == aggressor.domain) {
                    const U d = std::max(victim.wordline, aggressor.wordline) - std::min(victim.wordline, aggressor.wordline);
                    const U increment = weights[d == 0 ? 0 : d == 1 ? 1 : 2];
                    exposure += std::min(increment, max_u - exposure);
                }
                if (!winner || exposure > peak) {
                    winner = victim;
                    peak = exposure;
                }
            }
            const auto observed = model.observe(key, offset, prefix);
            check(observed.peak == peak && winner == observed.victim, "peak or victim disagrees with enumeration");
            check(observed.crossed == (old_peak < threshold && peak >= threshold), "threshold crossing disagrees");
            old_peak = peak;
            for (const auto& victim : mapping) {
                const auto entry = expected.find(victim);
                const auto value = entry == expected.end() ? 0 : entry->second;
                check(model.exposure(key, victim) == value, "wordline ledger disagrees with enumeration");
                check(model.exposure(key+1, victim) == 0, "physical-block isolation failed");
            }
        }
        model.erase(key);
        for (const auto& victim : mapping) check(model.exposure(key,victim) == 0, "erase retained dose");
    }
}

void first_crossing_and_mapping() {
    const std::vector<Victim> original = {{0,0},{0,1},{0,0},{9,1},{0,3},{0,2}};
    auto permuted = original;
    std::swap(permuted[1], permuted[3]);
    auto first = make_model(original, 6, {0,3,1});
    auto second = make_model(permuted, 6, {0,3,1});
    for (U sequence = 1; sequence <= 3; ++sequence) {
        auto a = first.observe(20, 0, 3);
        auto b = second.observe(20, 0, 3);
        check(a.peak == 3*sequence && a.victim == Victim{0,1}, "adjacent live page missing");
        check(a.crossed == (sequence == 2) && !b.crossed, "crossing must be reported once per erase");
        check(b.peak == 0 && b.victim == Victim{0,0}, "unprogrammed or cross-string victim was counted");
    }
    (void)first.observe(99, 0, 3);
    first.erase(20);
    check(first.exposure(99, {0,1}) == 3, "one erase also erased a different physical block");
    const auto b = first.observe(20, 0, 6);
    check(b.peak == 3 && !b.crossed, "erase did not permit fresh, longer programmed prefix");
    reject([&]{ (void)first.observe(20,0,5); });
    check(first.exposure(20,{0,1}) == 3, "invalid prefix changed exposure");
    reject([&]{ (void)first.observe(20,6,6); });
    reject([&]{ (void)first.observe(111,0,7); });
}

void inputs() {
    for (const char* fixture : {
        "threshold 0 self 0 adjacent 2 other 1 map 0 0 0 1 0 1",
        "threshold 1 self -1 adjacent 1 other 1 map 0 0 0 1 0 1",
        "threshold 1 self 0 adjacent 2 other 1 map 0 0 0",
        "threshold 1 self 0 adjacent 2 other 1 map 0 0 0 0 0 1",
        "threshold 1 self 0 adjacent 2 other 1 map 0 0 0 2 0 1",
        "threshold 1 self 0 adjacent 2 other 1 map 0 0 0 1 0 1 7",
        "threshold 1 self 0 adjacent 2 other 1 map 0 0 0 1 0 18446744073709551616"}) {
        std::istringstream in(fixture);
        reject([&]{ (void)HbfWordlineDisturb::parse(in,2); });
    }
}
}

int main() {
    first_crossing_and_mapping();
    inputs();
    std::vector<Victim> mapping;
    for (U i = 0; i < 64; ++i)
        mapping.push_back({i % 3, (i/3)%13});
    mapping[2] = {max_u, max_u};
    mapping[5] = {max_u, max_u-1};
    mapping[8] = {max_u, 0};
    std::mt19937 random(2561);
    for (int perm = 0; perm < 2; ++perm) {
        for (U prefix : {0,1,3,17,32,63,64})
            for (const auto weights : {std::array<U,3>{0,3,1}, {7,0,4}, {2,2,2},
                                       {0,0,0}, {1,max_u-1,max_u/2}})
                reference_case(mapping, prefix, weights);
        std::shuffle(mapping.begin(), mapping.end(), random);
    }
    std::cout << "Two layouts, seven prefixes, five dose tables, two erase epochs: "
                 "13,440 senses and every victim match independent enumeration.\n";
}
