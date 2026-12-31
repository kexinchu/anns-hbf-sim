// E028. One externally managed QD credit per contiguous 64 B range,
// released on receive ACK. Adapted from E020/code/variable.hpp.
// 3e9 ticks/ms. Submit in nondecreasing time order, stepping all earlier
// events first. Ties among events resolve sense, channel, then ACK. A lookup
// at a tie sees only events already stepped by the caller.
// FIFO replacement at sense completion. On a hit, the requested bytes are
// staged immediately in the channel queue, even if the bank is sensing.
// Misses are not coalesced or looked up again at bank service start.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>

struct Controller {
private:
    using Time = std::int64_t;
    using Id = std::uint16_t;
    static constexpr Time never = std::numeric_limits<Time>::max();
    static constexpr Time sense = 60000000;
    static constexpr Time beat_tx = 1000, beat_write = 64;
    static constexpr unsigned banks = 20000, channels = 16, capacity = 20000;

    // id 0 is the null pointer for the intrusive queues, not a page tag.
    struct Node { std::uint32_t tag, page; Id next, beats; };
    struct Queue { Id first, last; };
    struct Event { Time at; Id id; };
    template<unsigned Size>
    struct Events {
        static_assert((Size & (Size - 1)) == 0, "power-of-two event ring");
        Event ring[Size];
        unsigned head = 0, tail = 0;
        Time time() const noexcept { return head == tail ? never : ring[head].at; }
        void push(Time at, Id id) noexcept {
            ring[tail] = {at, id};
            tail = (tail+1) & (Size-1);
            assert(tail != head);
        }
        Event pop() noexcept {
            Event result = ring[head];
            head = (head+1) & (Size-1);
            return result;
        }
    };
    struct Transmissions {
        // At most 16 active links. Each length has a FIFO. Scan only active
        // lengths, preferring longer (earlier started) transfers on ties.
        Events<32> q[64];
        std::uint64_t active = 0;
        unsigned first = 0;
        Time next = never;
        Time time() const noexcept { return next; }
        void start(Time at, Id channel, Id beats) noexcept {
            const unsigned i = beats-1;
            const Time end = at + beats*beat_tx;
            q[i].push(end, channel);
            active |= std::uint64_t(1) << i;
            if (end < next || (end == next && i > first)) {
                next = end;
                first = i;
            }
        }
        Id pop() noexcept {
            const Id channel = q[first].pop().id;
            if (q[first].time() == next) return channel;
            if (q[first].time() == never) active &= ~(std::uint64_t(1) << first);
            next = never;
            for (auto lengths = active; lengths; lengths &= lengths-1) {
                const unsigned i = __builtin_ctzll(lengths);
                const Time at = q[i].time();
                if (at <= next) {
                    next = at;
                    first = i;
                }
            }
            return channel;
        }
    };
    struct Cache {
        std::uint32_t pages[2]{};
        int valid = 0;
        bool contains(std::uint32_t page) const noexcept {
            return (valid && pages[0] == page) || (valid == 2 && pages[1] == page);
        }
        void install(std::uint32_t page, int slots) noexcept {
            // Concurrent misses can complete for a page already present.
            // They pay separate senses but occupy one slot, without promotion.
            if (contains(page)) return;
            if (slots == 2) pages[1] = pages[0];
            pages[0] = page;
            if (valid < slots) ++valid;
        }
    };
    // Allocated once. Untouched event slots and page nodes need no clearing.
    struct State {
        Queue units[banks]{}, links[channels]{};
        Cache cache[banks];
        Node nodes[capacity+1];
        Id free_head = 0, allocated = 0;
        Events<32768> reads, acks;
        Transmissions transmissions;
        Time sink = 0, scheduled = 0;

        Id acquire(std::uint32_t tag, std::uint32_t page, Id beats) noexcept {
            Id id = free_head;
            if (id) free_head = nodes[id].next;
            else {
                assert(allocated < capacity);
                id = ++allocated;
            }
            nodes[id] = {tag, page, 0, beats};
            return id;
        }
        // Return true if this node starts service immediately.
        bool append(Queue& q, Id id) noexcept {
            const bool idle = q.first == 0;
            if (idle) q.first = id;
            else nodes[q.last].next = id;
            q.last = id;
            return idle;
        }
        Id take(Queue& q) noexcept {
            Id id = q.first;
            q.first = nodes[id].next;
            nodes[id].next = 0;
            return id;
        }
    };
    std::unique_ptr<State> s{new State};
    const int slots;
    void transmit(Time at, Id bank, Id id) noexcept {
        // 20,000 is divisible by 16, so bank % 16 == page % 16.
        const Id ch = bank % channels;
        if (s->append(s->links[ch], id))
            s->transmissions.start(at, ch, s->nodes[id].beats);
    }

public:
    explicit Controller(int slots=2) : slots(slots) { assert(0 <= slots && slots <= 2); }
    bool submit(Time at, std::uint32_t page, std::uint32_t tag,
                int offset64, int count64, bool force_hit=false) noexcept {
        // Offset selects bytes only. Alignment is by construction, and
        // transfer duration at this granularity depends only on length.
        assert(0 <= offset64 && offset64 < 64 && 1 <= count64 && count64 <= 64-offset64);
        (void)offset64;
        assert(at >= 0 && at <= next_time());
        const Id bank = static_cast<Id>(page % banks);
        const Id id = s->acquire(tag, page, static_cast<Id>(count64));
        // Ideal replay only. Skip lookup and sense without changing residency.
        if (force_hit || (slots && s->cache[bank].contains(page))) {
            transmit(at, bank, id);
            return true;
        }
        if (s->append(s->units[bank], id)) s->reads.push(at + sense, bank);
        return false;
    }

    Time next_time() const noexcept {
        return std::min(s->reads.time(), std::min(s->transmissions.time(), s->acks.time()));
    }

    // Pop exactly one event. -1 denotes either internal work or an empty queue.
    Time step() noexcept {
        State& a = *s;
        const Time r = a.reads.time(), x = a.transmissions.time(), w = a.acks.time();
        if (r <= x && r <= w) {
            if (r == never) return -1;
            const Id bank = a.reads.pop().id;
            Queue& unit = a.units[bank];
            const Id id = a.take(unit);
            if (unit.first) a.reads.push(r + sense, bank);
            if (slots) a.cache[bank].install(a.nodes[id].page, slots);
            transmit(r, bank, id);
            return -1;
        }
        if (x <= w) {
            const Id ch = a.transmissions.pop();
            Queue& link = a.links[ch];
            const Id id = a.take(link);
            if (link.first) a.transmissions.start(x, ch, a.nodes[link.first].beats);
            const Time duration = a.nodes[id].beats * beat_write;
            a.sink = std::max(a.sink, x) + duration;
            a.scheduled += duration;
            a.acks.push(a.sink, id);
            return -1;
        }
        const Id id = a.acks.pop().id;
        a.nodes[id].next = a.free_head;
        a.free_head = id;
        return static_cast<Time>(a.nodes[id].tag);
    }

    // Call once all events <= now have been stepped. Every reserved future
    // write has already cleared the link, so the remaining tail has no holes.
    Time busy(Time now) const noexcept {
        assert(now >= 0 && now < next_time());
        return s->scheduled - std::max<Time>(0, s->sink - now);
    }
};
