// NVRTC translation unit, concatenated after gpu_ftl.hpp and gpu_maintenance.hpp.
using namespace gpu_maintenance;
using gpu_ftl::PageCommand;
using gpu_ftl::Completion;
using gpu_ftl::Window;
using u64=unsigned long long;
constexpr u32 op_limit=1024;
struct Control {
    Directory dir;
    u32 counts[2][logical_keys],heat[logical_keys],bits[logical_keys/32];
    Op ops[op_limit];
    u32 requested,committed,coalesced,exhausted,relocated,errors;
};
extern "C" __global__ void sample(Control* c,u32* result) {
    result[0]=c->errors;result[1]=c->dir.blocks[42].refs;result[2]=c->dir.blocks[43].refs;
}
extern "C" __global__ void state_size(u32* out){*out=sizeof(Control);}
extern "C" __global__ void reset(Control* c) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    c->dir.reset(i);
    if(i<logical_keys)c->heat[i]=phase(i);
}
extern "C" __global__ void stamp(u64* ticks,u32 index) {
    u64 t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    ticks[index]=t;
}
// A device-local record of the destination and version survives until ACK.
// Both acquisition and publication are phases on the same GPU stream.
extern "C" __global__ void submit(Control* c,const PageCommand* input,PageCommand* sq,
             Pin* pins,u32 first,u32 n,u32 epoch,u32 dynamic) {
    u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    u32 i=first+k;
    PageCommand cmd=input[i];
    if(!cmd.valid(epoch,n) || cmd.page()>=image_pages){atomicOr(&c->errors,1u);return;}
    if(dynamic){
        u32 physical=0;Pin pin{};
        if(!c->dir.snapshot(cmd.page(),pin,physical)){atomicOr(&c->errors,2u);return;}
        atomicAdd(&c->dir.blocks[pin.group].refs,1u);
        atomicAdd(&c->counts[(epoch-1)&1][key(cmd.page())],1u);
        pins[i]=pin;
        if(physical!=cmd.page())atomicAdd(&c->relocated,1u);
        cmd=gpu_ftl::encode(physical,cmd.destination,cmd.epoch);
    }
    reinterpret_cast<uint4*>(sq)[i]=make_uint4(cmd.local64,cmd.destination,cmd.channel_width,cmd.epoch);
}
extern "C" __global__ void publish(const Control* c,uint2* bells,u32 offset,u32 n,u32 epoch) {
    if(c->errors)return;
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i*256<n) {
        u32 count=min(256u,n-i*256);
        u64 val=(u64(count)<<32)|epoch;
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(bells+offset+i),"l"(val):"memory");
    }
}
__device__ bool unpin(Directory* dir,u32 page,Pin pin){
    if(!dir->matches(page,pin))return false;
    auto& b=dir->blocks[pin.group];
    u32 previous=atomicSub(&b.refs,1u);
    if(!previous){atomicAdd(&b.refs,1u);return false;}
    return true;
}
extern "C" __global__ void confirm(Control* c,const PageCommand* input,const Completion* cq,
       const Pin* pins,const u32* starts,u32* seen,u32* landed,u32 first,u32 n,u32 batch,u32 dynamic){
    u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    u32 i=first+k;
    uint4 v=reinterpret_cast<const uint4*>(cq)[i];
    Completion z{v.x,v.y,v.z,v.w};
    if(z.ordinal>=starts[32] || !Window::eligible(z.ordinal,i) || !z.epoch ||
       z.epoch>32 || ((z.epoch-1)>>1)!=batch) {atomicOr(&c->errors,4u);return;}
    PageCommand cmd=input[z.ordinal];
    u32 begin=starts[z.epoch-1],end=starts[z.epoch];
    if(!z.matches(cmd,z.ordinal,end-begin) || z.ordinal<begin || z.ordinal>=end){
        atomicOr(&c->errors,8u);return;
    }
    if(atomicCAS(seen+z.ordinal,0u,i+1u) ||
       atomicCAS(landed+begin+(z.destination%gpu_ftl::slot_pages),0u,i+1u)){
        atomicOr(&c->errors,16u);return;
    }
    if(dynamic && !unpin(&c->dir,cmd.page(),pins[z.ordinal]))atomicOr(&c->errors,32u);
}
// A warp per 32 logical keys records a sorted bitmap. Counters from the
// second group cannot leak into the first group's trigger decision.
extern "C" __global__ void charge(Control* c,u32 epoch) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=logical_keys)return;
    if(i<logical_groups)c->dir.drain(i);
    u32& tally=c->counts[(epoch-1)&1][i];
    u32 total=c->heat[i]+tally;
    tally=0;c->heat[i]=total%threshold;
    u32 fire=__ballot_sync(~0u,total>=threshold);
    if(!(i&31))c->bits[i>>5]=fire;
}
extern "C" __global__ void allocate_targets(Control* c,u32 epoch) {
    u32 lane=threadIdx.x;
    for(u32 base=0;base<logical_keys/32;base+=32) {
        u32 word=c->bits[base+lane];
        u32 occupied=__ballot_sync(~0u,word!=0);
        while(occupied) {
            u32 pos=__ffs(occupied)-1;
            u32 mask=__shfl_sync(~0u,word,pos);
            if(!lane)while(mask) {
                u32 k=(base+pos)*32+__ffs(mask)-1;
                if(c->requested>=op_limit)c->errors|=64u;
                else {
                    auto result=c->dir.request(k,epoch,c->ops[c->requested]);
                    if(result==Started)++c->requested;
                    else if(result==Coalesced)++c->coalesced;
                    else if(result==Exhausted)++c->exhausted;
                    else c->errors|=128u;
                }
                mask&=mask-1;
            }
            occupied&=occupied-1;
        }
    }
}
// Cost fixture only. The integrated HBF scheduler supplies its own write
// completion time. This fixture never charges a fake NAND duration.
extern "C" __global__ void page_fixture(Control* c) {
    for(u32 i=c->committed;i<c->requested;++i) {
        u32 row=blockIdx.x*blockDim.x+threadIdx.x;
        if(!c->dir.record_page(c->ops[i],row))atomicOr(&c->errors,512u);
    }
}
extern "C" __global__ void notify_fixture(Control* c) {
    while(c->committed<c->requested) {
        auto o=c->ops[c->committed++];
        if(c->dir.complete(o,pages_per_group,true)!=Swapped)c->errors|=256u;
    }
}
extern "C" __global__ void audit(Control* c,u32* counts,Op* ops) {
    u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<media_groups && c->dir.blocks[i].refs)atomicOr(counts+6,1u);
    if(i<c->requested)ops[i]=c->ops[i];
    if(!i) {
        counts[0]=c->requested;counts[1]=c->committed;
        counts[2]=c->coalesced;counts[3]=c->exhausted;counts[4]=c->relocated;counts[5]=c->errors;
    }
}
// Disjoint writes land on the original command's slot. A full 4 KiB is
// generated on device. This measures device payload stores, not PCIe reads.
extern "C" __global__ void write_pages(const Completion* cq,uint4* payload,u32 first,u32 n) {
    u32 lane=threadIdx.x&31;
    u32 k=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(k>=n)return;
    auto z=cq[first+k];
    if(z.status || z.destination>=2*gpu_ftl::slot_pages)return;
    uint4* dst=payload+size_t(z.destination)*256;
    #pragma unroll
    for(u32 j=lane;j<256;j+=32)dst[j]=make_uint4(z.ordinal,j,z.destination,z.epoch);
}
// Deliberately serialized adversarial sequence. Normal command processing,
// accounting and write completion bitmaps run with real parallel kernels.
extern "C" __global__ void faults(Control* c,u32* passed){
    auto& d=c->dir;
    u32 n=0;
    #define TEST(x) do { if(!(x)){passed[1]=__LINE__;return;} passed[0]=++n; } while(0)
    Pin old{},fresh{};u32 p{};Op a{},b{},bad{};
    TEST(!d.snapshot(image_pages,old,p));
    TEST(d.request(logical_keys,1,b)==Invalid);
    TEST(d.snapshot(123,old,p) && p==123);
    ++d.blocks[old.group].refs;
    TEST(d.request(123,1,a)==Started && a.target==2040*256+123);
    TEST(d.request(379,2,b)==Coalesced);
    TEST(d.request(2171,2,b)==Started && b.target==2032*256+123);
    bad=a;bad.epoch++;TEST(!d.record_page(bad,0));
    bad=a;bad.target++;TEST(d.complete(bad,0,false)==Invalid);
    bad=a;bad.target+=256;TEST(d.complete(bad,0,false)==Invalid);
    bad=a;bad.target=256*2048+123;TEST(d.complete(bad,0,false)==Invalid);
    bad=a;bad.key+=256;TEST(d.complete(bad,0,false)==Invalid);
    for(u32 i=0;i<2047;++i)TEST(d.record_page(a,i));
    TEST(!d.record_page(a,0) && !d.record_page(a,2048));
    TEST(d.complete(a,2048,true)==Invalid);
    TEST(d.owners[123].live==123 && d.record_page(a,2047));
    TEST(d.complete(a,2047,true)==Invalid);
    TEST(d.complete(a,2048,true)==Swapped && !d.record_page(a,0));
    TEST(d.complete(a,2048,true)==Invalid);
    TEST(!d.reclaim(123,old,true) && d.request(123,2,bad)==Coalesced);
    TEST(d.snapshot(123,fresh,p) && p==2040u*65536+123);
    ++d.blocks[fresh.group].refs;
    Pin forged=fresh;forged.token=old.token;
    TEST(!unpin(&d,123,forged));
    TEST(unpin(&d,123,old) && !unpin(&d,123,old) && d.blocks[fresh.group].refs==1);
    TEST(!d.reclaim(123,old,true));
    d.drain(123);
    TEST(d.reclaim(123,old,true) && !d.reclaim(123,old,true));
    TEST(unpin(&d,123,fresh) && !unpin(&d,123,fresh));
    TEST(d.complete(b,0,false)==Failed);
    TEST(d.owners[group(b.key)].live==group(b.key) && d.blocks[group(b.target)].state==Retired);
    TEST(d.request(b.key,3,bad)==Started && bad.target==2024*256+123);
    TEST(!d.record_page(b,0));
    TEST(d.complete(bad,0,false)==Failed);
    for(u32 i=18;i<256;++i)d.blocks[i*256+233].state=Retired;
    TEST(d.request(233,1,b)==Exhausted);
    d.owners[112].seq=missing;
    TEST(d.request(112,1,b)==Exhausted);
    passed[2]=1;
    #undef TEST
}
