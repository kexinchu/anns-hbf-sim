// Independent host exercise of the exact CUDA-compatible directory.
#include "gpu_maintenance.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <memory>
using namespace gpu_maintenance;
int main() {
    auto ptr=std::make_unique<Directory>();
    auto& d=*ptr;
    for(u32 i=0;i<media_groups;++i)d.reset(i);
    u32 events=0,reads=0;
    for(u32 page=0;page<image_pages;++page) {
        Pin pin{};u32 loc=0;
        assert(d.snapshot(page,pin,loc)&&loc==page);
        assert(d.matches(page,pin));
        assert(pin.group==page/524288*256+page%256);
        assert(pin.token==1);
        ++reads;
    }
    Pin invalid{};u32 p=0;
    for(auto page:{9375000u,134217728u,UINT32_MAX})assert(!d.snapshot(page,invalid,p));
    const u32 stripe=7,g=7;
    Pin initial{};assert(d.snapshot(stripe,initial,p));
    for(u32 round=1;round<=512;++round) {
        Pin before{}; assert(d.snapshot(stripe,before,p));
        ++d.blocks[before.group].refs;
        Op op{},dup{};
        assert(d.request(stripe,round,op)==Started);
        assert(d.request(stripe+7*256,round+1,dup)==Coalesced);
        assert(d.blocks[before.group].state==Live);
        assert(d.complete(op,2048,true)==Invalid);
        for(u32 i=0;i<2048;++i)assert(d.record_page(op,(i*113)%2048));
        assert(!d.record_page(op,1));
        assert(d.complete(op,2048,true)==Swapped);
        assert(!d.reclaim(g,before,true));
        assert(d.matches(stripe,before));
        assert(!d.record_page(op,0));
        assert(d.complete(op,2048,true)==Invalid);
        assert(d.request(stripe,round+1,dup)==Coalesced);
        Pin after{};assert(d.snapshot(stripe,after,p));
        assert(after.group!=before.group&&after.token!=before.token&&after.token==round+1);
        assert(p==((op.target>>8)*65536+stripe));
        assert(!--d.blocks[before.group].refs);
        d.drain(g);
        assert(!d.reclaim(g,after,true));
        assert(d.reclaim(g,before,true));
        assert(!d.reclaim(g,before,true));
        assert(!d.matches(stripe,before)&&!d.matches(stripe,initial));
        ++events;
    }
    // Saturate a stripe via failed programs. No partial write can become live.
    const u32 bad=49;
    for(u32 i=0;i<238;++i) {
        Op o{};
        assert(d.request(bad,i+1,o)==Started);
        assert(d.record_page(o,0));
        assert(d.complete(o,1,false)==Failed);
        assert(!d.record_page(o,1));
        assert(d.blocks[group(o.target)].state==Retired);
        Pin r{}; assert(d.snapshot(bad,r,p)&&r.group==bad&&p==bad);
    }
    Op o{};assert(d.request(bad,239,o)==Exhausted);
    std::cout<<"Identity pages "<<reads<<", ABA reuse cycles "<<events<<", program failures 238; exhaustion rejected.\n";
}
