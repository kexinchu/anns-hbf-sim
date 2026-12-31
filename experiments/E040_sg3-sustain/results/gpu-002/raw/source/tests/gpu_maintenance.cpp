#include "gpu_maintenance.hpp"
#include <cassert>
#include <memory>
using namespace gpu_maintenance;
int main(){
    auto d=std::make_unique<Directory>();
    for(u32 i=0;i<media_groups;++i)d->reset(i);
    u32 p=0;Pin pin{};Op o{},q{};
    assert(!d->snapshot(image_pages,pin,p));
    assert(d->request(logical_keys,1,o)==Invalid);
    assert(d->snapshot(123,pin,p)&&p==123);
    ++d->blocks[pin.group].refs;
    assert(d->request(123,1,o)==Started&&o.target==2040*256+123);
    assert(d->request(123+256,1,q)==Coalesced);
    assert(d->request(123+2048,1,q)==Started&&q.target==2032*256+123);
    for(u32 i=0;i<2047;++i)assert(d->record_page(o,i));
    assert(!d->record_page(o,2046)&&!d->record_page(o,2048));
    assert(d->complete(o,2048,true)==Invalid);
    assert(d->record_page(o,2047));
    assert(d->complete(o,2047,true)==Invalid);
    assert(d->complete(o,2048,true)==Swapped);
    assert(d->complete(o,2048,true)==Invalid);
    assert(!d->reclaim(123,pin,true));
    assert(d->request(123,2,q)==Coalesced);
    assert(d->matches(123,pin));
    for(u32 r=0;r<2048;++r){
        Pin v{};
        assert(d->snapshot(256*r+123,v,p));
        assert(p==2040u*65536+256*r+123);
        assert(v.token==2 && v.group==group(o.target));
    }
    auto& b=d->blocks[pin.group];
    b.refs=0;b.state=Erasable;
    assert(d->reclaim(123,pin,true)&&!d->reclaim(123,pin,true));
    assert(!d->matches(123,pin));
    assert(d->complete(q,0,false)==Failed);
    assert(d->request(q.key,2,q)==Started && q.target==2024*256+123);
    for(u32 i=18;i<256;++i)d->blocks[i*256+233].state=Retired;
    assert(d->request(233,1,q)==Exhausted);
}
