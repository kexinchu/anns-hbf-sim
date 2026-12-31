#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

// Host-owned blocks in channel-local device address space. Geometry, NAND
// erases and program completion belong to the backing device.
class HbfRefreshPool {
    using U = std::uint64_t;
    struct Lane {
        std::set<std::pair<U, U>> free; // (completed erases, block base page)
        std::optional<U> destination;
    };
    std::vector<Lane> lanes_;
    std::map<U, U> owner_; // live physical block -> logical block
    std::size_t provisioned_ = 0;
    std::size_t retired_ = 0;

public:
    explicit HbfRefreshPool(std::size_t lanes) : lanes_(lanes) {}

    void add_live(U block) {
        if (!owner_.emplace(block, block).second) throw std::logic_error("duplicate live pool block");
    }

    void add_spare(U lane, U block) {
        if (owner_.contains(block) || !lanes_.at(lane).free.emplace(0, block).second)
            throw std::logic_error("aliased pool spare");
        ++provisioned_;
    }

    U owner(U block) const { return owner_.at(block); }

    bool has_spare(U lane) const { return !lanes_.at(lane).free.empty(); }

    // In-place OCP refresh can retire an active exported address. Spare
    // provisioning is unchanged because this slot never came from the free pool.
    void retire_live(U slot) {
        if (owner_.erase(slot) != 1) throw std::logic_error("retirement outside live pool");
    }

    void retire_destination(U lane, U slot) {
        auto& destination = lanes_.at(lane).destination;
        if (destination != slot) throw std::logic_error("retirement outside reserved destination");
        destination.reset();
        ++retired_;
    }

    U reserve(U lane) {
        auto& bank = lanes_.at(lane);
        if (bank.destination || bank.free.empty()) throw std::logic_error("no available die-local spare");
        const U block = bank.free.begin()->second;
        bank.free.erase(bank.free.begin());
        bank.destination = block;
        return block;
    }

    void publish(U lane, U logical, U old, U next, U old_erases) {
        auto& bank = lanes_.at(lane);
        if (bank.destination != next || owner(old) != logical || owner_.contains(next))
            throw std::logic_error("invalid pool relocation commit");
        owner_.emplace(next, logical);
        owner_.erase(old);
        // The old contents are invalid. The next page-0 write erases the block.
        if (!bank.free.emplace(old_erases, old).second)
            throw std::logic_error("duplicate reclaimed pool block");
        bank.destination.reset();
    }

    // A partially programmed destination is never made live. The next
    // relocation starts at page zero and runs the ordinary device erase.
    void abandon(U lane, U next, U completed_erases) {
        auto& bank = lanes_.at(lane);
        if (bank.destination != next || owner_.contains(next) ||
            !bank.free.emplace(completed_erases, next).second)
            throw std::logic_error("invalid pool relocation abort");
        bank.destination.reset();
    }

    struct Inventory { U live, free, in_flight, provisioned; };
    Inventory inventory() const {
        Inventory result{owner_.size(), 0, 0, provisioned_};
        for (const auto& lane : lanes_) {
            result.free += lane.free.size();
            result.in_flight += lane.destination.has_value();
        }
        if (result.free + result.in_flight + retired_ != result.provisioned)
            throw std::logic_error("pool blocks not conserved");
        return result;
    }
};
