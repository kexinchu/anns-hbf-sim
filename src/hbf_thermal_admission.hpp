#pragma once

#include <cmath>
#include <stdexcept>

// Sampled stack sensor, OCP HBF v0.7.0 Table 34 and Figure 36. Call observe
// with the initial temperature before admitting I/O. The shutdown temperature
// is an explicit profile choice; the standard exposes only RTT, LTT and STT.
class HbfThermalAdmission {
public:
    enum class Mode { Normal, Light, Severe, Shutdown };

    HbfThermalAdmission(double release_mc, double light_mc, double severe_mc, double shutdown_mc)
        : release_mc_(release_mc), light_mc_(light_mc), severe_mc_(severe_mc), shutdown_mc_(shutdown_mc) {
        // TTTEMP register thresholds are 60 C + n * 0.5 C, for 7-bit n.
        auto encodable = [](double mc) {
            return mc >= 60000 && mc <= 123500 && std::fmod(mc - 60000, 500) == 0;
        };
        if (!encodable(release_mc) || !encodable(light_mc) || !encodable(severe_mc) ||
            !std::isfinite(shutdown_mc) ||
            !(release_mc < light_mc && light_mc < severe_mc && severe_mc < shutdown_mc))
            throw std::invalid_argument("invalid thermal admission thresholds in mC");
    }

    Mode observe(double temperature_mc) {
        if (!std::isfinite(temperature_mc))
            throw std::invalid_argument("non-finite stack sensor temperature");
        if (mode_ == Mode::Shutdown) return mode_;

        // Use the crossing instant drawn in Figure 36 on heating and cooling.
        // Equal samples hold their mode after a crossing. A single sample can
        // cross several boundaries in either direction.
        if (temperature_mc >= shutdown_mc_) {
            mode_ = Mode::Shutdown;
            trip_latched_ = true;
        } else if (temperature_mc >= severe_mc_) {
            mode_ = Mode::Severe;
            trip_latched_ = true;
        } else if (temperature_mc <= release_mc_) {
            mode_ = Mode::Normal;
        } else if ((mode_ == Mode::Severe && temperature_mc <= light_mc_) ||
                   (mode_ == Mode::Normal && temperature_mc >= light_mc_)) {
            mode_ = Mode::Light;
        }
        return mode_;
    }

    Mode mode() const { return mode_; }
    // Sticky severe-event history, distinct from the live CATTRIP signal.
    bool trip_latched() const { return trip_latched_; }

private:
    double release_mc_, light_mc_, severe_mc_, shutdown_mc_;
    Mode mode_ = Mode::Normal;
    bool trip_latched_ = false;
};
