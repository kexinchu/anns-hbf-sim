#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// One isothermal node per physical NAND die, homogeneous heat capacities and
// adjacent-die conductances. Layer zero contacts a fixed-temperature sink, the
// opposite boundary is insulated. All material and energy inputs are supplied
// by the caller. A NAND wordline layer is not a package die in this model.
class HbfStackThermal {
    using Real = long double;
    using Matrix = std::vector<std::vector<Real>>;
    std::size_t layers_;
    Real ambient_, capacity_;
    std::uint64_t now_ = 0;
    Matrix axes_;
    std::vector<Real> rate_, state_, drive_, power_;

    // Diagonalize the real symmetric conductance matrix once with Jacobi
    // rotations. The order is <=16. Columns of axes_ are orthonormal modes.
    void diagonalize(Matrix& a) {
        for (std::size_t round = 0; round < 64; ++round) {
            bool converged = true;
            for (std::size_t i = 0; i < layers_; ++i) {
                for (std::size_t j = i + 1; j < layers_; ++j) {
                    const Real off = a[i][j];
                    // Compare this pair's coupling with its own diagonal
                    // scales. A strong sink must not hide inter-die modes.
                    const Real scale = std::sqrt(std::abs(a[i][i])) * std::sqrt(std::abs(a[j][j]));
                    if (std::abs(off) <= std::numeric_limits<Real>::epsilon() * scale) continue;
                    converged = false;
                    const Real half_diff = (a[j][j] - a[i][i]) / 2;
                    const Real tangent = off / (half_diff + std::copysign(std::hypot(half_diff, off), half_diff));
                    const Real c = 1 / std::hypot(1.L, tangent), s = c * tangent;
                    a[i][i] -= tangent * off;
                    a[j][j] += tangent * off;
                    a[i][j] = a[j][i] = 0;
                    for (std::size_t k = 0; k < layers_; ++k) {
                        if (k != i && k != j) {
                            const Real x = a[k][i], y = a[k][j];
                            a[i][k] = a[k][i] = c * x - s * y;
                            a[j][k] = a[k][j] = s * x + c * y;
                        }
                        const Real x = axes_[k][i], y = axes_[k][j];
                        axes_[k][i] = c * x - s * y;
                        axes_[k][j] = s * x + c * y;
                    }
                }
            }
            if (converged) return;
        }
        throw std::runtime_error("thermal eigensolver did not converge");
    }

public:
    HbfStackThermal(std::size_t layers, double ambient_c, double capacity_j_per_k,
                    double interlayer_w_per_k, double sink_w_per_k)
        : layers_(layers), ambient_(ambient_c), capacity_(capacity_j_per_k) {
        if (layers == 0 || layers > 16 || !std::isfinite(ambient_c) || ambient_c <= -273.15 ||
            !std::isfinite(capacity_j_per_k) || capacity_j_per_k <= 0 ||
            !std::isfinite(interlayer_w_per_k) || interlayer_w_per_k <= 0 ||
            !std::isfinite(sink_w_per_k) || sink_w_per_k <= 0)
            throw std::invalid_argument("invalid stack thermal configuration");
        Matrix a(layers, std::vector<Real>(layers));
        axes_ = a;
        state_.resize(layers);
        power_.resize(layers);
        drive_.resize(layers);
        rate_.resize(layers);
        a[0][0] = sink_w_per_k;
        for (std::size_t i = 1; i < layers; ++i) {
            a[i - 1][i - 1] += interlayer_w_per_k;
            a[i][i] += interlayer_w_per_k;
            a[i - 1][i] = a[i][i - 1] = -interlayer_w_per_k;
        }
        for (std::size_t i = 0; i < layers; ++i) axes_[i][i] = 1;
        diagonalize(a);
        Real sink_resistance = 0, far_resistance = 0, cross_resistance = 0;
        for (std::size_t i = 0; i < layers; ++i) {
            // Rayleigh quotient in the physical edge basis. The weak
            // almost-isothermal mode otherwise subtracts two large
            // conductances to recover a much smaller sink conductance.
            Real conductance = sink_w_per_k * axes_[0][i] * axes_[0][i];
            for (std::size_t layer = 1; layer < layers; ++layer) {
                const Real difference = axes_[layer][i] - axes_[layer - 1][i];
                conductance += interlayer_w_per_k * difference * difference;
            }
            rate_[i] = conductance / capacity_;
            if (!(rate_[i] > 0) || !std::isfinite(rate_[i]))
                throw std::invalid_argument("ill-conditioned thermal conductances");
            sink_resistance += axes_[0][i] * axes_[0][i] / conductance;
            far_resistance += axes_.back()[i] * axes_.back()[i] / conductance;
            cross_resistance += axes_[0][i] * axes_.back()[i] / conductance;
        }
        // With a single DC heater, every series link between the heater and
        // the sink has the same heat flow. Reject inputs for which floating-
        // point reduction loses the weak path to that sink.
        const Real r0 = 1.L / sink_w_per_k;
        const Real rfar = r0 + static_cast<Real>(layers - 1) / interlayer_w_per_k;
        if (std::abs(sink_resistance / r0 - 1) > 1e-8L || std::abs(far_resistance / rfar - 1) > 1e-8L ||
            std::abs(cross_resistance / r0 - 1) > 1e-8L)
            throw std::invalid_argument("ill-conditioned stack thermal resistance");
    }

    void advance(std::uint64_t absolute_ps) {
        if (absolute_ps < now_) throw std::invalid_argument("stack thermal time reversal");
        const Real seconds = (absolute_ps - now_) * 1e-12L;
        if (seconds == 0) return;
        // Constant-power linear RC solution. expm1 preserves the initial slope
        // on picosecond steps. There is no time-step loop across long idles.
        for (std::size_t m = 0; m < layers_; ++m) {
            const Real decay = -rate_[m] * seconds;
            state_[m] = std::exp(decay) * state_[m] - std::expm1(decay) * drive_[m] / rate_[m];
        }
        now_ = absolute_ps;
    }

    void deposit(std::size_t layer, double joules) {
        const auto& basis = axes_.at(layer);
        if (!std::isfinite(joules) || joules < 0) throw std::invalid_argument("invalid thermal impulse energy");
        for (std::size_t m = 0; m < layers_; ++m)
            state_[m] += basis[m] * (joules / capacity_);
    }

    void set_power(std::size_t layer, double watts) {
        const auto& basis = axes_.at(layer);
        if (!std::isfinite(watts) || watts < 0) throw std::invalid_argument("invalid stack power");
        const Real delta = watts - power_[layer];
        for (std::size_t m = 0; m < layers_; ++m)
            drive_[m] += basis[m] * (delta / capacity_);
        power_[layer] = watts;
    }

    double temperature_c(std::size_t layer) const {
        const auto& basis = axes_.at(layer);
        Real celsius = ambient_;
        for (std::size_t m = 0; m < layers_; ++m) celsius += basis[m] * state_[m];
        return static_cast<double>(celsius);
    }

    // Between energy inputs, each independent mode changes monotonically.
    // At any instant in this interval, a positive projected modal increment
    // can be at most its endpoint value; a negative one can be at most zero.
    // This bounds each layer even if its *sum* of modes has an interior peak.
    std::vector<Real> upper_temperature_c_until(std::uint64_t until_ps) const {
        if (until_ps < now_) throw std::invalid_argument("thermal bound time reversal");
        const Real seconds = (until_ps - now_) * 1e-12L;
        std::vector<Real> upper(layers_, ambient_), magnitude(layers_, 0);
        for (std::size_t m = 0; m < layers_; ++m) {
            const Real gain = -std::expm1(-rate_[m] * seconds);
            const Real driven = gain * (drive_[m] / rate_[m]);
            const Real decayed = gain * state_[m];
            for (std::size_t l = 0; l < layers_; ++l) {
                const Real axis = axes_[l][m];
                upper[l] += axis * state_[m] + std::max(0.L, axis * (driven - decayed));
                magnitude[l] += std::abs(axis) *
                    (std::abs(state_[m]) + std::abs(driven) + std::abs(decayed));
            }
        }
        for (std::size_t l = 0; l < layers_; ++l)
            if (magnitude[l] > 0)
                upper[l] += 64 * std::numeric_limits<Real>::epsilon() * (std::abs(ambient_) + magnitude[l]);
        return upper;
    }
};
