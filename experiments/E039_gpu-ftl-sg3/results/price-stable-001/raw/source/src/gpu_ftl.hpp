#pragma once
// The command is device-visible. NAND die, arbitration and physical planes
// are deliberately absent. Queue positions are zero-based FIFO ordinals.
#if defined(__CUDACC__)
#define FTL_HD __host__ __device__
#else
#define FTL_HD
#endif
namespace gpu_ftl {
using u32 = unsigned int;
static_assert(sizeof(u32) == 4);
constexpr u32 slot_pages = 524288, credit_limit = 20000, bell_pages = 256;
constexpr u32 stack_pages = 1u << 27;
struct PageCommand {
    u32 local64, destination, channel_width, epoch;

    FTL_HD constexpr u32 page() const { return (local64 / 64) * 16 + (channel_width & 15); }
    FTL_HD constexpr bool valid(u32 expected, u32 pages = slot_pages) const {
        if (!expected || expected != epoch || pages > slot_pages || local64 % 64 ||
            local64 >= (stack_pages / 16) * 64 || (channel_width >> 4) != 4) return false;
        const u32 start = ((expected - 1) & 1) * slot_pages;
        return destination >= start && destination - start < pages;
    }
};
static_assert(sizeof(PageCommand) == 16);
FTL_HD constexpr PageCommand encode(u32 page, u32 dest, u32 epoch) {
    if (page >= stack_pages) return {0, dest, 0, 0};
    return {(page / 16) * 64, dest, 64 | (page & 15), epoch};
}
struct Completion {
    u32 ordinal, destination, epoch, status;
    FTL_HD constexpr bool matches(const PageCommand& cmd, u32 ticket, u32 n) const {
        return status == 0 && ordinal == ticket && destination == cmd.destination &&
               cmd.valid(epoch, n);
    }
};
static_assert(sizeof(Completion) == 16);

// Written by one coordinator per queue. The worker lanes validate unique
// completions before that coordinator commits a batch. Numeric wrap is
// rejected; modulo applies only to the array index, never the wire epoch.
struct Slot {
    u32 epoch, pages, published, acked;
    enum Phase : u32 { Free, Filling, Reading, Ready, Scoring } phase;
    FTL_HD bool open(u32 id, u32 n) {
        if (phase != Free || !id || id <= epoch || !n || n > slot_pages) return false;
        *this = {id, n, 0, 0, Filling};
        return true;
    }
    FTL_HD bool publish(u32 n) {
        if (phase != Filling || !n || n > pages-published) return false;
        published += n;
        if (pages == published) phase = Reading;
        return true;
    }
    FTL_HD bool acknowledge(u32 id, u32 n) {
        if (id != epoch || (phase != Reading && phase != Filling) ||
            !n || n > published-acked) return false;
        acked += n;
        if (pages == acked) phase = Ready;
        return true;
    }
    FTL_HD bool score(u32 id) {
        if (phase != Ready || id != epoch) return false;
        phase = Scoring;
        return true;
    }
    FTL_HD bool release(u32 score_done_epoch) {
        if (phase != Scoring || score_done_epoch != epoch) return false;
        phase = Free;
        return true;
    }
};
struct Window {
    u32 issued, returned;
    FTL_HD bool issue(u32 n, u32 limit = credit_limit) {
        if (!n || n > limit || issued - returned > limit-n || issued+n < issued) return false;
        issued += n;
        return true;
    }
    FTL_HD bool retire(u32 n) {
        if (!n || n > issued-returned) return false;
        returned += n;
        return true;
    }
    FTL_HD static constexpr bool eligible(u32 ticket, u32 previous_acks, u32 limit = credit_limit) {
        return limit && (ticket < previous_acks || ticket-previous_acks < limit);
    }
};
} // namespace gpu_ftl
#undef FTL_HD
