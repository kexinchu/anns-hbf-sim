// E019 HBF: exact three-stage clock, one externally managed credit per page.
// All times are ticks (3e9 per ms). Submit at nondecreasing current times,
// after processing events strictly before that time. Caller limits live pages
// to 20,000, releasing the credit only on a nonnegative step() result.
// Ties: sense, then channel, then receive ACK. Within a stage, FIFO by start.
// Only the head of a bank or channel is in service. All operations in a stage
// have the same duration, so their completions are FIFO as well. No time heap.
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
    static constexpr Time sense = 60000000, transfer = 64000, write = 4096;
    static constexpr unsigned banks = 20000, channels = 16, capacity = 20000;

    // id 0 is the null pointer for the intrusive queues, not a page tag.
    struct Node { std::uint32_t tag; Id next; };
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
    // Allocated once. Untouched event slots and page nodes need no clearing.
    struct State {
        Queue units[banks]{}, links[channels]{};
        Node nodes[capacity+1];
        Id free_head = 0, allocated = 0;
        Events<32768> reads, acks;
        Events<32> transmissions;
        Time sink = 0, scheduled = 0;

        Id acquire(std::uint32_t tag) noexcept {
            Id id = free_head;
            if (id) free_head = nodes[id].next;
            else {
                assert(allocated < capacity);
                id = ++allocated;
            }
            nodes[id] = {tag, 0};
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

public:
    void submit(Time at, std::uint32_t page, std::uint32_t tag) noexcept {
        assert(at >= 0 && at <= next_time());
        const Id bank = static_cast<Id>(page % banks);
        if (s->append(s->units[bank], s->acquire(tag)))
            s->reads.push(at + sense, bank);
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
            // 20,000 is divisible by 16: bank % 16 == page % 16.
            const Id ch = bank % channels;
            if (a.append(a.links[ch], id)) a.transmissions.push(r + transfer, ch);
            return -1;
        }
        if (x <= w) {
            const Id ch = a.transmissions.pop().id;
            Queue& link = a.links[ch];
            const Id id = a.take(link);
            if (link.first) a.transmissions.push(x + transfer, ch);
            a.sink = std::max(a.sink, x) + write;
            a.scheduled += write;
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
