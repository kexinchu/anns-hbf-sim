#pragma once
// SG3 public block and physical erase-group ownership. A writer on the
// management stream serializes swaps against pin/unpin kernels. External
// media can complete after later groups have acquired the previous version.
#if defined(__CUDACC__)
#define GM_HD __device__ __host__
#else
#define GM_HD
#endif
namespace gpu_maintenance {
using u32 = unsigned;
constexpr u32 stripe_count=256, rows=256, group_blocks=8;
constexpr u32 media_groups=256*stripe_count, logical_groups=18*stripe_count;
constexpr u32 logical_keys=logical_groups*group_blocks, image_pages=9375000;
constexpr u32 missing=~0u, pages_per_group=group_blocks*rows, threshold=1000000;
GM_HD constexpr u32 key(u32 page) { return (page>>16)*stripe_count+(page&255); }
GM_HD constexpr u32 group(u32 key) { return (key>>11)*stripe_count+(key&255); }
GM_HD constexpr u32 first_key(u32 group) { return (group>>8)*2048+(group&255); }
GM_HD constexpr u32 relocate(u32 page,u32 target) {
    return ((target>>8)<<19)|(page&0x7ffffu);
}
GM_HD constexpr u32 phase(u32 key) { return (2654435761ull*key+3301ull)%threshold; }
enum State : u32 { Free, Live, Writing, Draining, Erasable, Retired };
enum Result : u32 { Started, Coalesced, Exhausted, Invalid, Failed, Swapped };
struct Physical { u32 state,owner,token,refs; };
struct Entry { u32 live,pending,old,seq,issued,source; };
struct Pin { u32 group,token; };
struct Op { u32 epoch,key,target,token; };

struct Directory {
    Physical blocks[media_groups];
    u32 received[logical_groups][64],done[logical_groups];
    Entry owners[logical_groups];
    GM_HD void reset(u32 i) {
        if(i>=media_groups)return;
        if(i<logical_groups) {
            blocks[i]={Live,i,1,0};
            owners[i]={i,missing,missing,1,0,missing};
        } else blocks[i]={Free,missing,0,0};
    }
    GM_HD bool snapshot(u32 page,Pin& pin,u32& physical) const {
        if(page>=image_pages)return false;
        u32 g=group(key(page)),id=owners[g].live;
        if(id>=media_groups || (id&255)!=(g&255))return false;
        const auto& b=blocks[id];
        if(b.state!=Live || b.owner!=g || !b.token)return false;
        pin={id,b.token}; physical=relocate(page,id);
        return true;
    }
    GM_HD bool matches(u32 page,Pin pin) const {
        if(page>=image_pages || pin.group>=media_groups)return false;
        const auto& b=blocks[pin.group];
        return (b.state==Live || b.state==Draining) && b.owner==group(key(page)) &&
            b.token==pin.token && (page&255)==(pin.group&255);
    }
    // Only the management writer allocates. Stripe-local groups are searched
    // from the pre-erased high end. A retired failed target is never reused.
    GM_HD Result request(u32 key,u32 epoch,Op& op) {
        if(key>=logical_keys || !epoch)return Invalid;
        const u32 g=group(key);
        auto& m=owners[g];
        if(m.pending!=missing || m.old!=missing)return Coalesced;
        if(m.seq==missing)return Exhausted;
        for(u32 i=256;i>0;--i) {
            u32 id=(i-1)*256+(key&255);
            if(blocks[id].state!=Free)continue;
            m.pending=id;m.issued=epoch;m.source=key;
            done[g]=0;
            for(u32& word:received[g])word=0;
            blocks[id]={Writing,g,++m.seq,0};
            op={epoch,key,first_key(id),m.seq};
            return Started;
        }
        return Exhausted;
    }
    GM_HD bool valid_op(Op op) const {
        if(op.key>=logical_keys || !op.epoch || op.target>=media_groups*8 ||
           (op.target&0x700) || (op.target&255)!=(op.key&255))return false;
        const u32 g=group(op.key),id=group(op.target);
        const auto& m=owners[g]; const auto& dst=blocks[id];
        return op.epoch==m.issued && op.key==m.source && id==m.pending &&
            dst.state==Writing && dst.token==op.token && dst.owner==g;
    }
    GM_HD bool record_page(Op op,u32 row) {
        if(row>=pages_per_group || !valid_op(op))return false;
        const u32 g=group(op.key),mask=1u<<(row%32);
        auto& word=received[g][row/32];
#if defined(__CUDA_ARCH__)
        if(atomicOr(&word,mask)&mask)return false;
        atomicAdd(&done[g],1u);
#else
        if(word&mask)return false;
        word|=mask;++done[g];
#endif
        return true;
    }
    GM_HD Result complete(Op op,u32 successful_pages,bool success) {
        if(!valid_op(op) || successful_pages>pages_per_group)return Invalid;
        const u32 g=group(op.key),id=group(op.target);
        auto& m=owners[g];auto& dst=blocks[id];
        if(!success) {
            dst.state=Retired;m.pending=missing;
            return Failed;
        }
        if(successful_pages!=pages_per_group || done[g]!=pages_per_group)return Invalid;
        auto& src=blocks[m.live];
        src.state=src.refs?Draining:Erasable;
        m.old=m.live;m.live=id;m.pending=missing;
        dst.state=Live;
        return Swapped;
    }
    // Called after a stream barrier, so no reader races the state transition.
    GM_HD void drain(u32 g) {
        if(g>=logical_groups)return;
        u32 id=owners[g].old;
        if(id==missing)return;
        auto& b=blocks[id];
        if(b.state==Draining && !b.refs)b.state=Erasable;
    }
    // Completion of a physical erase is a distinct event, never a consequence
    // of the version change alone. This is called only after drain.
    GM_HD bool reclaim(u32 g,Pin old,bool success) {
        if(g>=logical_groups || old.group>=media_groups)return false;
        auto& m=owners[g];auto& b=blocks[old.group];
        if(m.old!=old.group || b.refs || b.state!=Erasable || b.owner!=g || b.token!=old.token)return false;
        b.state=success?Free:Retired;b.owner=missing;
        m.old=missing;return true;
    }
};
}
#undef GM_HD
