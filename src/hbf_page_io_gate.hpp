#pragma once

#include "hbf_thermal_admission.hpp"
#include "hbf_eventlab/host/workload.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <optional>
#include <stdexcept>
#include <utility>

// Admission of ordinary global reads/writes before EventLab fragments them.
// The gap is a configured light-mode service model. The severe timeout belongs
// to the synchronous caller; reaching it never creates a successful completion.
class HbfPageIoGate {
    using U = std::uint64_t;
    using Mode = HbfThermalAdmission::Mode;
    struct Pending {
        hbf_eventlab::GlobalRequest work;
        std::optional<U> foreground_address;
        U queued_at;
    };
    std::deque<Pending> waiting_;
    std::optional<U> last_admit_, severe_since_;
    U gap_, timeout_;

public:
    HbfThermalAdmission sensor;
    U foreground = 0, copies = 0, delayed = 0, wait_sum = 0, max_wait = 0;
    HbfPageIoGate(double release, double light, double severe, double shutdown, U gap, U timeout)
        : gap_(gap), timeout_(timeout), sensor(release, light, severe, shutdown) {
        if (!gap || !timeout) throw std::invalid_argument("positive thermal issue gap and host timeout required");
    }
    static const char* name(Mode mode) {
        switch (mode) {
        case Mode::Normal: return "Normal";
        case Mode::Light: return "Light";
        case Mode::Severe: return "Severe";
        case Mode::Shutdown: return "Shutdown";
        }
        throw std::logic_error("invalid thermal mode");
    }
    auto pending() const { return waiting_.size(); }
    void push(hbf_eventlab::GlobalRequest work, std::optional<U> foreground_address, U now) {
        waiting_.push_back({std::move(work), foreground_address, now});
    }
    U timeout_ps() const { return timeout_; }
    std::optional<U> next_event() const {
        if (waiting_.empty()) return {};
        if (severe_since_) return hbf_eventlab::checked_add(*severe_since_, timeout_);
        if (sensor.mode() == Mode::Light && last_admit_) return hbf_eventlab::checked_add(*last_admit_, gap_);
        return {};
    }
    template<class Submit>
    void service(U now, Submit&& submit) {
        if (waiting_.empty() || sensor.mode() != Mode::Severe) severe_since_.reset();
        while (!waiting_.empty()) {
            if (sensor.mode() == Mode::Shutdown) throw std::runtime_error("thermal shutdown: HBF link lost");
            if (sensor.mode() == Mode::Severe) {
                if (!severe_since_) severe_since_ = now;
                if (now - *severe_since_ >= timeout_)
                    throw std::runtime_error("thermal admission timeout: severe mode still holds ordinary I/O");
                return;
            }
            if (sensor.mode() == Mode::Light && last_admit_ && now - *last_admit_ < gap_) return;
            auto item = std::move(waiting_.front());
            waiting_.pop_front();
            const U wait = now - item.queued_at;
            if (item.foreground_address) ++foreground;
            else ++copies;
            delayed += wait != 0;
            wait_sum = hbf_eventlab::checked_add(wait_sum, wait);
            max_wait = std::max(max_wait, wait);
            last_admit_ = now;
            submit(item.work, item.foreground_address, wait);
        }
    }
};
