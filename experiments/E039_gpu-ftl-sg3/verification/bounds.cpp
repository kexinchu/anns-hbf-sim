#include "gpu_ftl.hpp"
#include <array>
#include <iostream>
#include <limits>
// An invalid global page must not alias any legal wire address, even after
// narrowing into a channel-local address. Check every high-bit boundary.
int main() {
    using namespace gpu_ftl;
    unsigned count=0, aliases=0;
    for (unsigned high: {0u, stack_pages, 2u*stack_pages, 1u<<30, 1u<<31, 3u<<30}) {
        for (unsigned d: {0u,1u,15u,16u,stack_pages-1}) {
            const auto page=high+d;
            auto cmd = encode(page,slot_pages+4,2);
            ++count;
            if(cmd.valid(2,5)!=(page<stack_pages) || (page<stack_pages && cmd.page()!=page)) {
                std::cout<<"wrong validity "<<page<<" -> local64="<<cmd.local64<<" page="<<cmd.page()<<"\n";
                ++aliases;
            }
        }
    }
    for (unsigned m: {0u, 16u, 63u, 64u, 65u, 80u, 128u, 0xffff'ffffu}) {
        auto cmd=encode(0,slot_pages+4,2);
        cmd.channel_width=m;
        if(cmd.valid(2,5)!=(m>=64 && m<80)) ++aliases;
        ++count;
    }
    Window w{0xffff'fffeu,0xffff'fffeu};
    if(!w.issue(1) || w.issue(1) || !w.retire(1) || w.retire(1)) ++aliases;
    std::cout<<"cases="<<count+4<<" failures="<<aliases<<"\n";
    return aliases ? 1:0;
}
