#include "gpu_ftl.hpp"
#include <array>
#include <stdexcept>
#include <algorithm>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("GPU FTL invariant failed");
}

// A two-slot mock transport. Neither queue has room for a whole group.
// Non-divisor windows straddle the slot boundary. All windows
// reverse completion order and reuse both CQ positions and landing offsets.
template<unsigned Capacity>
static void cyclic() {
    using namespace gpu_ftl;
    constexpr u32 count=9;
    std::array<Slot,2> slots{};
    std::array<PageCommand,2*count> sq{};
    std::array<Completion,Capacity> ring{};
    std::array<u32,2*count> arrived{};
    Window w{};
    u32 head=0, tail=0;
    auto push=[&](Completion c){
        if (tail-head==Capacity) return false;
        ring[tail++%Capacity]=c;
        return true;
    };
    auto ack=[&](Completion c,u32 first) {
        if (c.ordinal<first || c.ordinal>=w.issued || c.ordinal-first>=2*count) return false;
        u32 i=c.ordinal-first;
        auto cmd=sq[i];
        if (!c.matches(cmd,first+i,count) || arrived[i]==cmd.epoch ||
            !Window::eligible(c.ordinal,w.returned,Capacity)) return false;
        if (!slots[i/count].acknowledge(c.epoch,1)) return false;
        arrived[i]=c.epoch;
        return w.retire(1);
    };
    Completion previous{};
    for (u32 round=0;round<4;round++) {
        u32 first=w.issued;
        for (u32 j=0;j<2;j++) {
            u32 epoch=2*round+j+1;
            check(slots[j].open(epoch,count) && slots[j].publish(count));
            for (u32 offset=0;offset<count;offset++) {
                u32 i=j*count+offset;
                sq[i]=encode(first+i,j*slot_pages+offset,epoch);
            }
        }
        check(!ack(previous,first));
        while (w.issued<first+2*count) {
            u32 n=std::min(Capacity,first+2*count-w.issued);
            check(w.issue(n,Capacity));
            if (n==Capacity) check(!w.issue(1,Capacity));
            for (u32 step=0;step<n;step++) {
                u32 ordinal=w.issued-1-step;
                auto cmd=sq[ordinal-first];
                check(push({ordinal,cmd.destination,cmd.epoch,0}));
            }
            if (n==Capacity) check(!push(previous));
            while (head<tail) {
                auto c=ring[head++%Capacity];
                auto bad=c;
                ++bad.epoch;
                check(!ack(bad,first));
                check(ack(c,first) && !ack(c,first));
                previous=c;
            }
        }
        check(head==tail && w.issued==w.returned);
        for (auto &slot : slots) {
            check(slot.score(slot.epoch) && !slot.open(slot.epoch+2,count));
            check(slot.release(slot.epoch));
        }
    }
}

int main() {
    cyclic<1>(); cyclic<2>(); cyclic<3>(); cyclic<5>();
    using namespace gpu_ftl;
    for (auto page : {0u, 15u, 16u, stack_pages-1}) {
        const auto cmd = encode(page, slot_pages+7, 2);
        check(cmd.page()==page && cmd.valid(2,8));
        check(!cmd.valid(1) && !cmd.valid(2,7) && !cmd.valid(0));
        auto bad = cmd;
        ++bad.local64;
        check(!bad.valid(2));
        bad = cmd;
        bad.channel_width = 128;
        check(!bad.valid(2));
        check(!encode(stack_pages, 0, 1).valid(1));
        check(!encode(1u<<30, 0, 1).valid(1) && !encode(~0u, 0, 1).valid(1));
        Completion ack{3, slot_pages+7, 2, 0};
        check(ack.matches(cmd, 3, 8) && !ack.matches(cmd, 4, 8));
        ++ack.destination;
        check(!ack.matches(cmd, 3, 8));
        --ack.destination;
        ack.status = 1;
        check(!ack.matches(cmd, 3, 8));
    }
    Slot a{}, b{};
    check(!a.open(0,1) && !a.open(1,0) && !a.open(1,slot_pages+1));
    check(a.open(1,4) && b.open(2,2));
    check(!a.open(3,4) && !a.acknowledge(1,1) && !a.publish(5));
    check(a.publish(2) && b.publish(2));
    Window w{};
    check(w.issue(2,2) && !w.issue(1,2) && !w.retire(3));
    check(a.acknowledge(1,1) && w.retire(1) && w.issue(1,2));
    check(b.acknowledge(2,1) && w.retire(1) && w.issue(1,2));
    check(!b.acknowledge(1,1) && b.acknowledge(2,1) && w.retire(1));
    check(!b.acknowledge(2,1) && !b.release(2) && b.score(2));
    check(!b.open(4,1) && !b.release(1) && b.release(2) && !b.open(2,1));
    check(b.open(4,1) && b.publish(1) && !b.acknowledge(2,1));
    check(a.publish(2) && !a.score(1) && a.acknowledge(1,1) && w.retire(1));
    check(w.issue(2,2) && a.acknowledge(1,2) && w.retire(2) && a.score(1));
    check(!a.release(3) && a.release(1));
    check(w.issued == w.returned && w.issued == 6);
    check(Window::eligible(1,0,2) && !Window::eligible(2,0,2));
    check(Window::eligible(0,120,2) && Window::eligible(121,120,2));
    check(!Window::eligible(122,120,2));
}
