// E020 HBF: one 4 KiB sense and one externally managed credit per page.
// The active 1..4 lanes share a single command. A lane is 1024 bytes.
// All times are ticks (3e9 per ms). Submit at nondecreasing current times,
// after processing events strictly before that time. Caller limits live pages
// to 20,000, releasing the credit only on a nonnegative step() result.
// Ties: sense, then channel, then receive ACK. Within a stage, FIFO by start.
// Fixed length reads, four monotonic transmission queues and a single serial
// sink. A shorter transmission on a different channel can overtake an older
// one. Never reorder the requests waiting at the same bank or channel.
// E033 extension. A physical page has a permanent abstract bank-local block.
// No changes to transfer or ACK rate. Die release events have their own heap.
#pragma once
#include <vector>
#include <queue>
#include <utility>
#include <functional>
#include <cmath>
#include <deque>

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
    static constexpr Time lane_tx = 16000, lane_write = 1024;
    static constexpr unsigned banks = 20000, channels = 16, capacity = 20000;

    // id 0 is the null pointer for the intrusive queues, not a page tag.
    struct Node { std::uint32_t tag; Id next, lanes; std::uint32_t page; };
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

        Id acquire(std::uint32_t tag, Id lanes, std::uint32_t page) noexcept {
            Id id = free_head;
            if (id) free_head = nodes[id].next;
            else {
                assert(allocated < capacity);
                id = ++allocated;
            }
            nodes[id] = {tag, 0, lanes, page};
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

    struct Die {
        int active=0, due=0;
        Time until=0;
        std::vector<Id> blocked;
        std::vector<int> due_events;
    };
    std::vector<Die> die;
    using Release=std::pair<Time,Id>;
    std::priority_queue<Release,std::vector<Release>,std::greater<Release>> release;
    std::uint32_t* counts;
    const unsigned threshold;
    const Time cost;
    Time *history,*carry;
    int nevents=0;
    Time completed=0,held=0,delayed=0;
    Time next_release() const {return release.empty()?never:release.top().first;}
    void schedule(Id bank, Time t) {
        Die& d=die[bank%die.size()];
        if(d.due || d.until){
            d.blocked.push_back(bank);
            ++held;
        }else{
            ++d.active;
            s->reads.push(t+sense,bank);
        }
    }
    void close_read(Id bank, Id id, Time t) {
        const Id did=bank%die.size();
        Die& d=die[did];
        assert(d.active>0 && d.until==0);
        --d.active;
        ++completed;
        const Node& node=s->nodes[id];
        const unsigned block=bank+banks*(node.page/(banks*256));
        assert(block<40000);
        if (++counts[block]==threshold && threshold>0) {
            // Unit is a single FIFO. No other outstanding sense of this block.
            counts[block]=0;
            assert(nevents<16384);
            auto r=history+nevents*8;
            r[0]=t;r[1]=did;r[2]=block;r[3]=node.page;r[4]=node.tag;
            r[5]=d.active;
            d.due_events.push_back(nevents++);
            ++d.due;
        }
        if(d.due && !d.active){
            // Nothing new on this die started since the first crossing.
            // Serialise additional crossings during the drain.
            Time cursor=t;
            for(int ev:d.due_events){
                history[8*ev+6]=cursor;
                history[8*ev+7]=(cursor+=cost);
            }
            d.due_events.clear();
            d.until=cursor;
            d.due=0;
            release.emplace(d.until,did);
        }
    }
    void resume(Time at) {
        auto& d=die[release.top().second];
        release.pop();
        assert(!d.active && d.until==at && !d.due);
        d.until=0;
        for (auto bank:d.blocked){
            assert(s->units[bank].first);
            schedule(bank,at);
            delayed++;
        }
        d.blocked.clear();
    }
public:
    Controller(std::uint32_t* c, unsigned limit, Time time, int nd, Time* events, Time* remaining)
        : die(nd),counts(c),threshold(limit),cost(time),history(events),carry(remaining) {
        assert(nd>0 && nd<=20000 && (!limit || time>0));
        for(int i=0;i<nd;i++)if(carry[i]){
            die[i].until=carry[i];release.emplace(carry[i],i);
        }
    }
    void finish(Time now, Time* stats) {
        assert(s->reads.time()==never && s->acks.time()==never && s->transmissions.time()==never);
        assert(held==delayed);
        for(unsigned i=0;i<die.size();i++){
            assert(!die[i].active && !die[i].due && die[i].blocked.empty());
            carry[i]=std::max(Time(0),die[i].until-now);
        }
        stats[0]=nevents;stats[1]=completed;stats[2]=held;stats[3]=now;
    }
    void submit(Time at, std::uint32_t page, std::uint32_t tag, int lanes) noexcept {
        assert(1 <= lanes && lanes <= 4);
        assert(at >= 0 && at <= next_time());
        const Id bank = static_cast<Id>(page % banks);
        if (s->append(s->units[bank], s->acquire(tag, static_cast<Id>(lanes), page)))
            schedule(bank,at);
    }

    Time next_time() const noexcept {
        return std::min(next_release(), std::min(s->reads.time(), std::min(s->transmissions.time(), s->acks.time())));
    }

    // Pop exactly one event. -1 denotes either internal work or an empty queue.
    Time step() noexcept {
        State& a = *s;
        const Time r = a.reads.time(), x = a.transmissions.time(), w = a.acks.time();
        auto z=next_release();
        if(z<r && z<=x && z<=w){resume(z);return -1;}
        if (r <= x && r <= w) {
            if (r == never) return -1;
            const Id bank = a.reads.pop().id;
            Queue& unit = a.units[bank];
            const Id id = a.take(unit);
            close_read(bank,id,r);
            if (unit.first) schedule(bank,r);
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
