#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace mqsim_nand {
// Candidates are eligible reads on a single die, in arrival order.
struct Candidate { unsigned plane; unsigned page; };
std::vector<unsigned> select(std::span<const Candidate> candidates);
std::uint64_t sense_ps(std::uint64_t configured_ps, unsigned page, bool multiplane=false);
}
