#include "hbf_thermal_admission.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Mode = HbfThermalAdmission::Mode;

HbfThermalAdmission governor() { return {80000, 85000, 95000, 105000}; }

void expect(HbfThermalAdmission& policy, double mc, Mode expected, bool latched) {
    if (policy.observe(mc) != expected || policy.mode() != expected || policy.trip_latched() != latched)
        throw std::runtime_error("incorrect thermal mode or severe-event latch");
}

template<class F> void reject(F action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid thermal input accepted");
}
} // namespace

int main() {
    auto policy = governor();
    expect(policy, 84999.999, Mode::Normal, false);
    expect(policy, 85000, Mode::Light, false);
    expect(policy, 85000, Mode::Light, false);
    expect(policy, 80000.001, Mode::Light, false);
    expect(policy, 80000, Mode::Normal, false);
    expect(policy, 94999.999, Mode::Light, false);
    expect(policy, 95000, Mode::Severe, true);
    expect(policy, 95000, Mode::Severe, true);
    expect(policy, 85000.001, Mode::Severe, true);
    expect(policy, 85000, Mode::Light, true);
    expect(policy, 85000, Mode::Light, true);
    expect(policy, 80000, Mode::Normal, true);
    expect(policy, 97000, Mode::Severe, true);
    expect(policy, 79000, Mode::Normal, true);
    expect(policy, 104999.999, Mode::Severe, true);
    expect(policy, 105000, Mode::Shutdown, true);
    expect(policy, 70000, Mode::Shutdown, true);

    auto initial_light = governor(), initial_severe = governor(), initial_shutdown = governor();
    expect(initial_light, 85000, Mode::Light, false);
    expect(initial_severe, 95000, Mode::Severe, true);
    expect(initial_shutdown, 110000, Mode::Shutdown, true);
    expect(initial_shutdown, 79000, Mode::Shutdown, true);

    const double inf = std::numeric_limits<double>::infinity();
    reject([&] { initial_light.observe(std::numeric_limits<double>::quiet_NaN()); });
    reject([&] { initial_light.observe(inf); });
    if (initial_light.mode() != Mode::Light || initial_light.trip_latched())
        throw std::runtime_error("invalid sensor sample changed state");
    reject([] { HbfThermalAdmission p{59000, 85000, 95000, 105000}; });
    reject([] { HbfThermalAdmission p{80001, 85000, 95000, 105000}; });
    reject([] { HbfThermalAdmission p{80000, 80000, 95000, 105000}; });
    reject([] { HbfThermalAdmission p{80000, 85000, 124000, 130000}; });
    reject([] { HbfThermalAdmission p{80000, 85000, 95000, 95000}; });
    reject([&] { HbfThermalAdmission p{80000, 85000, 95000, inf}; });
    HbfThermalAdmission full_register_range{60000, 80000, 123500, 124000};
    expect(full_register_range, 123500, Mode::Severe, true);
    std::cout << "PASS sampled thermal mode thresholds, recovery and shutdown latch\n";
}
