// E020 HBF: one 4 KiB sense and one externally managed credit per page.
// The active 1..4 lanes share a single command. A lane is 1024 bytes.
// All times are ticks (3e9 per ms). Submit at nondecreasing current times,
// after processing events strictly before that time. Caller limits live pages
// to 20,000, releasing the credit only on a nonnegative step() result.
// Ties: sense, then channel, then receive ACK. Within a stage, FIFO by start.
// Fixed length reads, four monotonic transmission queues and a single serial
// sink. A shorter transmission on a different channel can overtake an older
// one. Never reorder the requests waiting at the same bank or channel.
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
    Time sense = 60000000;
    static constexpr Time lane_tx = 16000, lane_write = 1024;
    static constexpr unsigned banks = 20000, channels = 16, capacity = 20000;

    // id 0 is the null pointer for the intrusive queues, not a page tag.
    struct Node { std::uint32_t tag; Id next, lanes; };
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
        // At most 16 active links overall. A queue only contains completions
        // of transfers with the same length, hence FIFO by start and finish.
        Events<32> q[4];
        Time next = never;
        Time time() const noexcept { return next; }
        void start(Time at, Id channel, Id lanes) noexcept {
            const Time end = at + lanes*lane_tx;
            q[lanes-1].push(end, channel);
            next = std::min(next, end);
        }
        Id pop() noexcept {
            // Equal finish times: the longer transmission necessarily started
            // first. Identical lengths are already FIFO. No tag-based priority.
            const unsigned i = q[3].time()==next ? 3 : q[2].time()==next ? 2 :
                               q[1].time()==next ? 1 : 0;
            const Id channel = q[i].pop().id;
            next = std::min(std::min(q[0].time(), q[1].time()),
                            std::min(q[2].time(), q[3].time()));
            return channel;
        }
    };
    // Allocated once. Untouched event slots and page nodes need no clearing.
    struct State {
        Queue units[banks]{}, links[channels]{};
        Node nodes[capacity+1];
        Id free_head = 0, allocated = 0;
        Events<32768> reads, acks;
        Transmissions transmissions;
        Time sink = 0, scheduled = 0;

        Id acquire(std::uint32_t tag, Id lanes) noexcept {
            Id id = free_head;
            if (id) free_head = nodes[id].next;
            else {
                assert(allocated < capacity);
                id = ++allocated;
            }
            nodes[id] = {tag, 0, lanes};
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
    explicit Controller(int readout_us=0) : sense(60000000+Time(readout_us)*3000000) { assert(readout_us>=0); }
    void submit(Time at, std::uint32_t page, std::uint32_t tag, int lanes) noexcept {
        assert(1 <= lanes && lanes <= 4);
        assert(at >= 0 && at <= next_time());
        const Id bank = static_cast<Id>(page % banks);
        if (s->append(s->units[bank], s->acquire(tag, static_cast<Id>(lanes))))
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
            if (a.append(a.links[ch], id)) a.transmissions.start(r, ch, a.nodes[id].lanes);
            return -1;
        }
        if (x <= w) {
            const Id ch = a.transmissions.pop();
            Queue& link = a.links[ch];
            const Id id = a.take(link);
            if (link.first) a.transmissions.start(x, ch, a.nodes[link.first].lanes);
            const Time duration = a.nodes[id].lanes * lane_write;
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
