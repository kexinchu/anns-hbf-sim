// Concatenated with gpu_ftl.hpp by the E039 NVRTC loader.
using namespace gpu_ftl;
namespace {
using Mask = unsigned long long;
constexpr int H=111727, Heads=2*H, Active=64*(93+38), Tiles=16384;
constexpr int Buckets=200, Cells=(Active+63)/64, Waves=512, G=slot_pages;
constexpr int N=256;
__device__ uint2 plus2(uint2 a, uint2 b) { return make_uint2(a.x+b.x, a.y+b.y); }
__device__ uint2 warp_prefix(uint2 v) {
    for (int d=1; d<32; d*=2) {
        unsigned x=__shfl_up_sync(0xffffffffu,v.x,d), y=__shfl_up_sync(0xffffffffu,v.y,d);
        if ((threadIdx.x&31)>=d) { v.x+=x; v.y+=y; }
    }
    return v;
}
// Inclusive sum. Block size must be a multiple of 32 up to 1024.
__device__ uint2 prefix(uint2 v) {
    __shared__ uint2 part[32];
    int lane=threadIdx.x&31, warp=threadIdx.x/32;
    v=warp_prefix(v);
    if (lane==31) part[warp]=v;
    __syncthreads();
    if (!warp) {
        auto w=warp_prefix(lane<blockDim.x/32?part[lane]:make_uint2(0,0));
        part[lane]=w;
    }
    __syncthreads();
    if (warp) v=plus2(v,part[warp-1]);
    __syncthreads();
    return v;
}
__device__ int2 clip(int4 src, int part) {
    int first=max(src.w,part*G), end=min(src.w+src.y,(part+1)*G);
    return make_int2(src.x+first-src.w,src.x+end-src.w);
}
__device__ void fail(u32* err, u32 bit) { atomicOr(err,bit); }
} // namespace

extern "C" __global__ void mark(const int* rank, Mask* owner, u32* err) {
    int i=blockIdx.x*N+threadIdx.x;
    if (i>=64*93) return;
    int q=i/93, k=i%93, h=rank[q*224+k];
    if (h<0 || h>=H) { fail(err,1); return; }
    auto bit=1ull<<q;
    atomicOr(owner+h,bit);
    if (k<38) atomicOr(owner+H+h,bit);
}
extern "C" __global__ void count_heads(const Mask* owner, const int* sizes, uint2* local, uint2* blocks) {
    int i=blockIdx.x*N+threadIdx.x;
    unsigned n=i<Heads && owner[i]?(sizes[i]+3)/4:0;
    auto v=prefix(make_uint2(n!=0,n));
    if (i<Heads) local[i]=v;
    if (threadIdx.x==N-1) blocks[blockIdx.x]=v;
}
extern "C" __global__ void sum_heads(uint2* blocks, uint2* summary, u32* err) {
    int i=threadIdx.x, n=(Heads+N-1)/N;
    auto v=prefix(i<n?blocks[i]:make_uint2(0,0));
    if (i<n) blocks[i]=v;
    if (i==n-1) {
        *summary=v;
        if (v.x>Active || !v.x || v.y<=G || v.y>2*G) fail(err,2);
    }
}
extern "C" __global__ void compact(const Mask* owner, const int* start, const int* sizes,
                                    const uint2* local, const uint2* blocks, int4* src, u32* err) {
    int i=blockIdx.x*N+threadIdx.x;
    if (i>=Heads || !owner[i] || !sizes[i] || *err) return;
    auto v=local[i];
    if (blockIdx.x) v=plus2(v,blocks[blockIdx.x-1]);
    int n=(sizes[i]+3)/4;
    if (!v.x || v.x>Active || start[i]<0 || (start[i]&3) || start[i]/4+n>9375000) {
        fail(err,4); return;
    }
    src[v.x-1]=make_int4(start[i]/4,n,i,v.y-n);
}
extern "C" __global__ void count_tiles(const int4* src, const uint2* summary, int part,
                                        u32* local, u32* blocks, const u32* err) {
    int i=blockIdx.x*N+threadIdx.x;
    int n=0;
    if (!*err && i<summary->x && i<Active) {
        auto r=clip(src[i],part);
        if (r.x<r.y) n=(r.y-1)/100-r.x/100+1;
    }
    auto v=prefix(make_uint2(n,0));
    if (i<Active) local[i]=v.x-n;
    if (threadIdx.x==N-1) blocks[blockIdx.x]=v.x;
}
extern "C" __global__ void sum_tiles(u32* blocks, const uint2* summary, int part, u32* header, u32* err) {
    int i=threadIdx.x, n=(Active+N-1)/N;
    auto v=prefix(make_uint2(i<n?blocks[i]:0,0));
    if (i<n) blocks[i]=v.x;
    if (i==n-1) {
        header[0]=part?summary->y-G:G;
        header[1]=v.x;
        if (!v.x || v.x>Tiles) fail(err,8);
    }
}
extern "C" __global__ void fragment(const int4* src, const uint2* summary, int part,
                                     const u32* local, const u32* blocks, const unsigned char* ties,
                                     int frozen, int4* fragments, uint2* tags, u32* hist, u32* err) {
    int i=blockIdx.x*N+threadIdx.x;
    if (*err || i>=summary->x || i>=Active) return;
    int4 s=src[i];
    auto r=clip(s,part);
    if (r.y<=r.x) return;
    u32 pos=local[i]+(blockIdx.x?blocks[blockIdx.x-1]:0);
    for (int t=r.x/100;t<=(r.y-1)/100;t++,pos++) {
        if (pos>=Tiles) { fail(err,8); return; }
        int start=max(t*100,r.x), end=min(t*100+100,r.y), bucket=t%Buckets;
        int cell=bucket*Cells+i/64;
        fragments[pos]=make_int4(start,end-start,s.z,s.w+start-s.x);
        // In production tie order is the natural source index. A frozen replay
        // supplies *only* the ordinal within this particular 64-source cell.
        u32 rank=0;
        if (frozen) rank=ties[pos];
        else {
            for (int h=i&~63;h<i;h++) {
                auto p=clip(src[h],part);
                if (p.y<=p.x) continue;
                int a=p.x/100, z=(p.y-1)/100;
                int b=a+(bucket+Buckets-a%Buckets)%Buckets;
                if (b<=z) rank+=1+(z-b)/Buckets;
            }
            rank+=(t-r.x/100)/Buckets;
        }
        tags[pos]=make_uint2(cell,rank);
        atomicAdd(hist+cell,1u);
    }
}
extern "C" __global__ void bucket_counts(const u32* hist, u32* base, u32* total, u32* err) {
    int i=threadIdx.x, cell=blockIdx.x*Cells+i;
    u32 n=i<Cells?hist[cell]:0;
    auto v=prefix(make_uint2(n,0));
    if (i<Cells) base[cell]=v.x-n;
    if (i==N-1) {
        total[blockIdx.x]=v.x;
        if (v.x>Waves) fail(err,16);
    }
}
extern "C" __global__ void wave_offsets(const u32* total, u32* addr) {
    u32 w=blockIdx.x, b=threadIdx.x, n=b<Buckets?total[b]:0;
    auto v=prefix(make_uint2(min(w,n),w<n));
    __shared__ u32 prior;
    if (b==N-1) prior=v.x;
    __syncthreads();
    if (w<n) addr[w*Buckets+b]=prior+v.y-1;
}
extern "C" __global__ void scatter(const int4* fragments, const uint2* tags, const u32* hist,
                                    const u32* base, const u32* addr, const u32* hdr,
                                    int4* ranges, u32* err) {
    int i=blockIdx.x*N+threadIdx.x;
    if (*err || i>=hdr[1] || i>=Tiles) return;
    uint2 t=tags[i];
    if (t.y>=hist[t.x]) { fail(err,32); return; }
    u32 wave=base[t.x]+t.y;
    if (wave>=Waves) { fail(err,16); return; }
    u32 dst=addr[wave*Buckets+t.x/Cells];
    auto s=fragments[i];
    if (dst>=hdr[1] || atomicCAS(&ranges[dst].y,0,s.y)!=0) { fail(err,64); return; }
    ranges[dst].x=s.x; ranges[dst].z=s.z; ranges[dst].w=s.w;
}
extern "C" __global__ void scan_lengths(const int4* ranges, const u32* hdr, u32* offsets, u32* err) {
    __shared__ u32 prior;
    if (!threadIdx.x) prior=0;
    __syncthreads();
    // Uniform number of iterations keeps barriers converged at the tail.
    for (u32 a=0;a<Tiles;a+=blockDim.x) {
        u32 i=a+threadIdx.x;
        u32 n=i<hdr[1]?ranges[i].y:0;
        auto v=prefix(make_uint2(n,0));
        offsets[i]=prior+v.x-n;
        __syncthreads();
        if (threadIdx.x==blockDim.x-1) prior+=v.x;
        __syncthreads();
    }
    if (!threadIdx.x && prior!=hdr[0]) fail(err,128);
}
extern "C" __global__ void expand_sq(const int4* ranges, const u32* offsets, const u32* hdr,
                                     u32 epoch, PageCommand* sq, u32* err) {
    u32 i=(blockIdx.x*N+threadIdx.x)/32;
    if (*err || i>=hdr[1] || i>=Tiles) return;
    int4 s=ranges[i];
    for (u32 k=threadIdx.x&31;k<s.y;k+=32) {
        u32 dst=offsets[i]+k;
        auto cmd=encode(s.x+k,s.w+k,epoch);
        if (dst>=hdr[0] || !cmd.valid(epoch,hdr[0])) { fail(err,256); return; }
        sq[dst]=cmd;
    }
}
extern "C" __global__ void publish_sq(const u32* hdr, u32 epoch, volatile uint2* door,
                                      const u32* err) {
    u32 i=blockIdx.x*N+threadIdx.x;
    if (*err || i*bell_pages>=hdr[0]) return;
    // Separate kernel after expand_sq, so all payload stores precede the
    // release of the epoch. The reader tests the epoch, not a stale length.
    door[i].x=min((i+1)*bell_pages,hdr[0]);
    __threadfence_system();
    door[i].y=epoch;
}

extern "C" __global__ void slot_open(Slot* slot, const u32* hdr, u32 epoch, u32* err) {
    if (!*err && !slot->open(epoch,hdr[0])) fail(err,512);
}
extern "C" __global__ void slot_commit(Slot* slot, const u32* hdr, u32* err) {
    if (!*err && !slot->publish(hdr[0])) fail(err,1024);
}
// Completion fixture only. Reverse every live credit window, including the
// final partial window. Its writes are not part of either measured FTL stage.
extern "C" __global__ void return_fixture(const Slot* slot, const PageCommand* sq, Completion* cq,
                                          const Window* w, u32 begin, const u32* err) {
    u32 i=blockIdx.x*N+threadIdx.x;
    if (*err || begin>=slot->pages) return;
    u32 n=min(credit_limit,slot->pages-begin);
    if (i<n) {
        u32 t=begin+n-1-i;
        PageCommand cmd=sq[t];
        cq[(w->returned+i)%credit_limit]={t,cmd.destination,cmd.epoch,0};
    }
}
extern "C" __global__ void drain_fixture(const Slot* slot, const PageCommand* sq, const Completion* cq,
                                         const Window* w, u32 begin, u32* landed, u32* err) {
    u32 i=blockIdx.x*N+threadIdx.x;
    if (*err || begin>=slot->pages) return;
    u32 n=min(credit_limit,slot->pages-begin);
    if (i>=n) return;
    auto ack=cq[(w->returned+i)%credit_limit];
    if (ack.ordinal<begin || ack.ordinal>=begin+n || slot->epoch!=ack.epoch ||
        !ack.matches(sq[ack.ordinal],ack.ordinal,slot->pages)) { fail(err,2048); return; }
    // A repeated destination is always an error, even with a different ticket.
    if (atomicExch(landed+(ack.destination%slot_pages),ack.epoch)==ack.epoch) fail(err,4096);
}
extern "C" __global__ void commit_fixture(Slot* slot, Window* w, u32 begin, u32* err) {
    if (*err || begin>=slot->pages) return;
    u32 n=min(credit_limit,slot->pages-begin);
    if (!slot->acknowledge(slot->epoch,n) || !w->retire(n)) fail(err,8192);
}
extern "C" __global__ void score_begin(Slot* slot, u32 epoch, u32* err) {
    if (!*err && !slot->score(epoch)) fail(err,16384);
}
extern "C" __global__ void score_done(Slot* slot, u32 epoch, u32* err) {
    if (!*err && !slot->release(epoch)) fail(err,32768);
}
extern "C" __global__ void clock_mark(unsigned long long* marks, u32 i) {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    marks[i]=ns;
}
extern "C" __global__ void issue_fixture(const Slot* slot, Window* w, u32 begin, u32* err) {
    if (*err || begin>=slot->pages) return;
    if (slot->phase!=Slot::Reading || slot->acked!=begin ||
        !w->issue(min(credit_limit,slot->pages-begin))) fail(err,65536);
}
