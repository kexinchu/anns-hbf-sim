#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

// Host patrol eligibility model. Age is elapsed time equivalent to the
// declared reference temperature, rather than an error probability.
class HbfRetentionCalendar {
    using U = std::uint64_t;
    struct Die {
        U updated = 0;
        long double age = 0, rate = 1;
        std::set<std::pair<long double, U>> deadlines;
        std::map<U, long double> by_block;

        long double at(U time) const {
            if (time < updated) throw std::logic_error("retention time reversal");
            return age + (time - updated) * rate;
        }
    };
    std::vector<Die> dies_;
    U reference_lifetime_, reference_mc_, activation_mev_, lead_ps_;

public:
    HbfRetentionCalendar(U dies, U lifetime_ps, U reference_mc, U activation_mev, U lead_ps = 0)
        : dies_(dies), reference_lifetime_(lifetime_ps), reference_mc_(reference_mc),
          activation_mev_(activation_mev), lead_ps_(lead_ps) {
        if (lead_ps >= lifetime_ps) throw std::invalid_argument("retention lead must be shorter than lifetime");
    }

    long double age(U die, U time) const { return dies_.at(die).at(time); }

    void temperature(U die, U time, long double mc) {
        if (!std::isfinite(mc) || mc <= -273150) throw std::invalid_argument("invalid retention temperature");
        auto& clock = dies_.at(die);
        clock.age = clock.at(time);
        clock.updated = time;
        const long double reference = 273.15L + reference_mc_ / 1000.L;
        const long double kelvin = 273.15L + mc / 1000.L;
        constexpr long double boltzmann_ev_per_k = 8.617333262145e-5L;
        clock.rate = std::exp((activation_mev_ / 1000.L) / boltzmann_ev_per_k *
                              (1 / reference - 1 / kelvin));
    }

    void arm(U die, U block, long double program_age) {
        auto& clock = dies_.at(die);
        const auto deadline = program_age + (reference_lifetime_ - lead_ps_);
        if (!clock.by_block.emplace(block, deadline).second)
            throw std::logic_error("retention block already armed");
        clock.deadlines.emplace(deadline, block);
    }

    void cancel(U die, U block) {
        auto& clock = dies_.at(die);
        auto old = clock.by_block.extract(block);
        if (!old.empty()) clock.deadlines.erase({old.mapped(), block});
    }

    std::optional<U> next(U now) const {
        std::optional<U> earliest;
        for (const auto& clock : dies_) {
            if (clock.deadlines.empty()) continue;
            const auto remaining = clock.deadlines.begin()->first - clock.at(now);
            const auto delay = remaining <= 0 ? 0.L : std::ceil(remaining / clock.rate);
            if (delay >= static_cast<long double>(std::numeric_limits<U>::max() - now)) continue;
            const auto candidate = now + static_cast<U>(delay);
            if (!earliest || candidate < *earliest) earliest = candidate;
        }
        return earliest;
    }

    template<class Notify>
    void expire(U now, Notify notify) {
        for (U die = 0; die < dies_.size(); ++die) {
            auto& clock = dies_[die];
            if (clock.deadlines.empty()) continue;
            const auto age_now = clock.at(now);
            while (!clock.deadlines.empty() && clock.deadlines.begin()->first <= age_now) {
                const auto block = clock.deadlines.begin()->second;
                clock.deadlines.erase(clock.deadlines.begin());
                clock.by_block.erase(block);
                notify(die, block);
            }
        }
    }

    bool due_at(long double program_age, U die, U now) const {
        return program_age + reference_lifetime_ <= age(die, now);
    }

    long double overrun_ps(long double program_age, U die, U now) const {
        return std::ceil(std::fmax(0.L, age(die, now) - (program_age + reference_lifetime_)));
    }
};
