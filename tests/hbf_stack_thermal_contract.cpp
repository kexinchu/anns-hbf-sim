#include "hbf_stack_thermal.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr std::uint64_t second = 1'000'000'000'000;

void near(double actual, double expected, double tolerance, const char* check) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(check) + ": expected " + std::to_string(expected) +
                                 ", got " + std::to_string(actual));
}

template<class F> void must_reject(F run) {
    try { run(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid input accepted");
}

// One node, C=2 J/K and R_sink=1/4 K/W. At power 8 W the steady rise
// is 2 K and the time constant is 0.5 s. Test both an impulse and a step.
void single_node() {
    HbfStackThermal stack(1, 30, 2, 1, 4);
    stack.deposit(0, 6);
    near(stack.temperature_c(0), 33, 1e-12, "impulse");
    stack.set_power(0, 8);
    stack.advance(second / 2);
    const double at_switch = 32 + std::exp(-1.0);
    near(stack.temperature_c(0), at_switch, 1e-12, "step");
    stack.set_power(0, 0);
    stack.advance(second);
    near(stack.temperature_c(0), 30 + (at_switch - 30) * std::exp(-1.0), 1e-12, "switch-off");
    stack.advance(86'400 * second);
    near(stack.temperature_c(0), 30, 1e-12, "one-day cooling");
}

// With C=G=G_sink=1 the two-node eigenvalues are (3 +/- sqrt(5))/2.
// Deposit one joule on the insulated end; x0(0)=0 and x0'(0)=1.
void two_nodes() {
    HbfStackThermal stack(2, 0, 1, 1, 1);
    stack.deposit(1, 1);
    const double gap = std::sqrt(5.0);
    const double slow = (3 - gap) / 2, fast = (3 + gap) / 2;
    for (auto ticks : {std::uint64_t{1}, second / 4, second, 8 * second}) {
        stack.advance(ticks);
        const double t = static_cast<double>(ticks) / second;
        const double a = std::exp(-slow * t), b = std::exp(-fast * t);
        near(stack.temperature_c(0), (a-b)/gap, 1e-14, "two-die conducted rise");
        near(stack.temperature_c(1), ((2-slow)*a - (2-fast)*b)/gap, 1e-14, "two-die hot end");
    }
}

// Every cut in this chain carries exactly the heat generated farther from
// the sink. This gives a steady-state oracle without eigen-decomposition.
void steady_profile(std::size_t n) {
    constexpr double ambient = 25.0, sink = 3.5, inter = 0.7;
    HbfStackThermal stack(n, ambient, 1.5, inter, sink);
    double flow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double p = (i+1) * 0.125;
        stack.set_power(i, p);
        flow += p;
    }
    stack.advance(86'400 * second);
    double expected = ambient + flow / sink;
    for (std::size_t i = 0; i < n; ++i) {
        near(stack.temperature_c(i), expected, 1e-10, "steady thermal resistance");
        flow -= (i+1) * 0.125;
        expected += flow / inter;
    }
}

// Both endpoints of the integer profile's conductance range (uW/K). Heat
// injected at the far end traverses the same series resistances at each cut.
void conductance_range(double inter, double sink) {
    constexpr std::size_t n = 16;
    constexpr double watts = 1e-6;
    HbfStackThermal stack(n, 0, 1e-6, inter, sink);
    stack.set_power(n - 1, watts);
    stack.advance(86'400 * second);
    for (std::size_t i = 0; i < n; ++i) {
        const double rise = watts * (1 / sink + i / inter);
        near(stack.temperature_c(i), rise, 1e-10 * rise, "conductance range");
    }
}

// Independent explicit heat-balance integration with piecewise load applied
// to inner layers. Track the boundary heat loss to check total energy as well.
void transient() {
    constexpr std::size_t n = 8;
    constexpr double ambient = 20, cap = 0.5, g = 2.5, sink = 6;
    constexpr std::uint64_t dt_ps = 10'000'000;
    constexpr double dt = static_cast<double>(dt_ps) / second;
    HbfStackThermal stack(n, ambient, cap, g, sink);
    stack.deposit(6, 2.0);
    std::array<double, n> temp{};
    temp[6] = 2.0 / cap;
    double energy = 2;
    for (int phase = 0; phase < 4; ++phase) {
        const double watts = phase % 2 ? 0.4 : 5.0;
        stack.set_power(4, watts);
        for (int j = 0; j < 10'000; ++j) {
            std::array<double, n> gain{};
            gain[0] = -sink * temp[0];
            gain[4] += watts;
            energy += dt * (watts - sink * temp[0]);
            for (std::size_t i = 1; i < n; ++i) {
                const double flux = g * (temp[i-1] - temp[i]);
                gain[i] += flux;
                gain[i-1] -= flux;
            }
            for (std::size_t i = 0; i < n; ++i) temp[i] += dt * gain[i] / cap;
        }
        stack.advance((phase+1) * 10'000 * dt_ps);
        double stored = 0;
        for (std::size_t i = 0; i < n; ++i) {
            near(stack.temperature_c(i), ambient + temp[i], 1.2e-4, "eight-die transient");
            stored += cap * (stack.temperature_c(i) - ambient);
        }
        near(stored, energy, 1.2e-4, "source/sink heat balance");
    }
}
} // namespace

int main() {
    single_node();
    two_nodes();
    steady_profile(8);
    steady_profile(16);
    conductance_range(1e-6, 1e6);
    conductance_range(1e6, 1e-6);
    transient();
    must_reject([] { HbfStackThermal invalid(0, 25, 1, 1, 1); });
    must_reject([] { HbfStackThermal invalid(16, 25, 0, 1, 1); });
    must_reject([] { HbfStackThermal unresolved(2, 25, 1, 1e-100, 1); });
    HbfStackThermal stack(8, 30, 1, 1, 1);
    must_reject([&] { stack.deposit(8, 1); });
    must_reject([&] { stack.set_power(0, -1); });
    must_reject([&] { stack.deposit(0, -1); });
    stack.advance(2);
    must_reject([&] { stack.advance(1); });
    std::cout << "Analytical transients, steady profiles, conductance endpoints, independent thermal balance passed\n";
}
