#pragma once

#include "hbf_retention_calendar.hpp"
#include "hbf_stack_thermal.hpp"
#include "strict_decimal.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// One thermal node per physical height. Each independent logical lane names its
// height explicitly. Lanes mapped to the same height share its mean temperature.
struct HbfThermalProfile {
    using U = std::uint64_t;
    U layers, ambient_mc, capacity_nj_k, vertical_uw_k, sink_uw_k, step_ps;
    std::array<U, 3> energy_pj;
    std::vector<U> lane_layers, power_uw;

    static HbfThermalProfile read(const char* path, U lanes) {
        std::ifstream in(path);
        if (!in) throw std::invalid_argument("cannot open thermal profile");
        auto expect = [&](const char* name) {
            std::string key;
            if (!(in >> key) || key != name) throw std::invalid_argument(std::string("expected thermal field ") + name);
        };
        auto number = [&](U limit) {
            std::string token;
            if (!(in >> token)) throw std::invalid_argument("missing thermal value");
            return strict_decimal(token, limit);
        };
        auto field = [&](const char* name, U limit) { expect(name); return number(limit); };
        HbfThermalProfile p{};
        p.layers = field("layers", 16);
        p.ambient_mc = field("ambient_mC", 105000);
        p.capacity_nj_k = field("capacity_nJ_per_K", 1000000000000);
        p.vertical_uw_k = field("vertical_uW_per_K", 1000000000000);
        p.sink_uw_k = field("sink_uW_per_K", 1000000000000);
        p.step_ps = field("sample_ps", 1000000000000000000);
        if (!p.layers || !p.capacity_nj_k || !p.vertical_uw_k || !p.sink_uw_k || !p.step_ps)
            throw std::invalid_argument("positive thermal geometry, conductance, capacity and sample interval required");
        p.energy_pj = {field("sense_pJ", 1000000000000), field("program_pJ", 1000000000000),
                       field("erase_pJ", 1000000000000)};
        expect("lane_layers");
        for (U lane = 0; lane < lanes; ++lane) p.lane_layers.push_back(number(p.layers - 1));
        expect("layer_power_uW");
        for (U l = 0; l < p.layers; ++l) p.power_uw.push_back(number(1000000000));
        std::string extra;
        if ((in >> extra) || !in.eof()) throw std::invalid_argument("extra thermal profile input");
        return p;
    }
};

class HbfThermalFeedback {
    using U = std::uint64_t;
    HbfThermalProfile p_;
    HbfStackThermal model_;
    std::vector<std::array<U, 3>> counts_;
    std::vector<double> sampled_mc_;
    U sampled_at_ = 0;

public:
    explicit HbfThermalFeedback(HbfThermalProfile p)
        : p_(std::move(p)), model_(p_.layers, p_.ambient_mc / 1000., p_.capacity_nj_k * 1e-9,
                                  p_.vertical_uw_k * 1e-6, p_.sink_uw_k * 1e-6),
          counts_(p_.layers), sampled_mc_(p_.layers, p_.ambient_mc) {
        for (U l = 0; l < p_.layers; ++l) model_.set_power(l, p_.power_uw[l] * 1e-6);
    }

    bool nand(std::string_view action, U lane, U relative_ps) {
        U op;
        if (action == "sense-issue") op = 0;
        else if (action == "program-issue") op = 1;
        else if (action == "erase-issue") op = 2;
        else return false;
        const U layer = p_.lane_layers.at(lane);
        ++counts_[layer][op];
        if (p_.energy_pj[op]) {
            model_.advance(relative_ps);
            model_.deposit(layer, p_.energy_pj[op] * 1e-12);
            return true;
        }
        return false;
    }

    std::optional<U> next_sample() const {
        if (sampled_at_ > std::numeric_limits<U>::max() - p_.step_ps) return {};
        return sampled_at_ + p_.step_ps;
    }

    void sample(U relative_ps) {
        model_.advance(relative_ps);
        sampled_at_ = relative_ps;
        for (U l = 0; l < p_.layers; ++l) sampled_mc_[l] = model_.temperature_c(l) * 1000;
    }

    void apply_temperature(HbfRetentionCalendar& calendar, U absolute_ps, bool bounded) const {
        if (bounded) {
            const auto cap = model_.upper_temperature_c_until(next_sample().value_or(std::numeric_limits<U>::max()));
            for (U lane = 0; lane < p_.lane_layers.size(); ++lane)
                calendar.temperature(lane, absolute_ps, cap[p_.lane_layers[lane]] * 1000);
        } else {
            for (U lane = 0; lane < p_.lane_layers.size(); ++lane)
                calendar.temperature(lane, absolute_ps, sampled_mc_[p_.lane_layers[lane]]);
        }
    }

    U sampled_at() const { return sampled_at_; }
    U layers() const { return p_.layers; }
    const auto& counts(U layer) const { return counts_.at(layer); }
    double sampled_mc(U layer) const { return sampled_mc_.at(layer); }
};
