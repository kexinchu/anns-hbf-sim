#pragma once
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>

// Fixture inputs are unsigned decimal tokens, not C integer literals. Consume
// the entire token and check the bound before narrowing or starting simulation.
inline std::uint64_t strict_decimal(std::string_view token, std::uint64_t limit) {
    if (token.empty() || token.find_first_not_of("0123456789") != std::string_view::npos)
        throw std::invalid_argument("invalid unsigned decimal token");
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size() || value > limit)
        throw std::invalid_argument("unsigned decimal token out of range");
    return value;
}
