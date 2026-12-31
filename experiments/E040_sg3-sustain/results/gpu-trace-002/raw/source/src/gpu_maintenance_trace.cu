// Functional audit of completed virtual timing traces. Events are sequenced
// on one stream. No sampled CUDA running time from this file is a model cost.
struct Transfer { u32 epoch,key,target,expected; };
__device__ Op* lookup(Control* c,Transfer t){
    for(u32 i=0;i<c->requested;++i){
        auto& o=c->ops[i];
        if(o.epoch==t.epoch && o.key==t.key && o.target==t.target)return &o;
    }
    return nullptr;
}
extern "C" __global__ void real_copy(Control* c,const Transfer* spec,u32 ix,const uint4* src,uint4* dest) {
    Transfer t=spec[ix];
    u32 page=blockIdx.x;
    auto op=lookup(c,t);
    if(!op || !c->dir.valid_op(*op)){atomicOr(&c->errors,1024u);return;}
    u32 word=(ix*pages_per_group+page)*256+threadIdx.x;
    dest[word]=src[word];
}
__device__ bool equal_words(uint4 a,uint4 b){
    return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w;
}
extern "C" __global__ void verify_copy(Control* c,const Transfer* spec,u32 ix,const uint4* src,const uint4* dest) {
    Transfer t=spec[ix];
    u32 page=blockIdx.x;
    auto op=lookup(c,t);
    u32 word=(ix*pages_per_group+page)*256+threadIdx.x;
    bool match=equal_words(src[word],dest[word]);
    int passed=__syncthreads_and(match);
    if(!threadIdx.x && (!passed || !op || !c->dir.record_page(*op,page)))atomicOr(&c->errors,2048u);
}
extern "C" __global__ void transition(Control* c,const Transfer* spec,u32 ix,u32 stage,u32* counts) {
    Transfer t=spec[ix];
    if(stage)t.expected=0;
    if(c->errors)return;
    auto op=lookup(c,t);
    if(!op){c->errors|=4096u;return;}
    auto g=group(t.key);
    auto& m=c->dir.owners[g];
    if(stage==0){
        if(c->dir.blocks[m.live].refs!=t.expected ||
            c->dir.complete(*op,pages_per_group,true)!=Swapped){c->errors|=8192u;return;}
        ++c->committed;
        counts[0]+=t.expected;
    }else{
        c->dir.drain(g);
        if(m.old>=media_groups){c->errors|=16384u;return;}
        auto& b=c->dir.blocks[m.old];
        if(b.state!=Erasable || b.refs || t.expected){c->errors|=32768u;return;}
        if(stage==1)++counts[1];
        if(stage==2){
            if(!c->dir.reclaim(g,{m.old,b.token},true)){c->errors|=65536u;return;}
            ++counts[2];
        }
    }
}
extern "C" __global__ void trace_ack(Control* c,const PageCommand* input,const PageCommand* issued,
        const Pin* pins,const u32* physical,const u32* ordinals,const u32* starts,u32* seen,u32* landed,
        u32 first,u32 n,u32 published,const u32* target_index,const uint4* originals,const uint4* copies,
        u32* counts) {
    u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    u32 i=first+k,ticket=ordinals[i];
    if(ticket>=published || !Window::eligible(ticket,i)){atomicOr(&c->errors,1u<<17);return;}
    auto logical=input[ticket],out=issued[ticket];
    u32 e=logical.epoch;
    if(!e || e>32 || ticket<starts[e-1] || ticket>=starts[e] ||
       !out.valid(e,starts[e]-starts[e-1]) || logical.destination!=out.destination ||
       physical[ticket]!=out.page()){atomicOr(&c->errors,1u<<18);return;}
    if(atomicCAS(seen+ticket,0u,i+1u) ||
       atomicCAS(landed+starts[e-1]+(out.destination%gpu_ftl::slot_pages),0u,i+1u)){
        atomicOr(&c->errors,1u<<19);return;
    }
    auto pin=pins[ticket];
    if(pin.group!=group(key(out.page()))){atomicOr(&c->errors,1u<<20);return;}
    if(out.page()!=logical.page()) {
        u32 ix=target_index[pin.group];
        if(ix==missing || (out.page()&0x7ffffu)!=(logical.page()&0x7ffffu)){
            atomicOr(&c->errors,1u<<21);return;
        }
        u32 offset=(ix*pages_per_group+((out.page()>>8)&2047))*256;
        for(u32 j=0;j<256;++j)if(!equal_words(originals[offset+j],copies[offset+j])){
            atomicOr(&c->errors,1u<<22);return;
        }
        atomicAdd(&counts[3],1u);
    }
    if(!unpin(&c->dir,logical.page(),pin))atomicOr(&c->errors,1u<<23);
}
extern "C" __global__ void copy_fault(Control* c,const Transfer* test) {
    if(c->dir.request(test[0].key,test[0].epoch,c->ops[0])==Started)c->requested=1;
}
extern "C" __global__ void copy_fault_state(Control* c,const Transfer* test,u32* out) {
    u32 g=group(test[0].key);
    out[0]=c->errors;out[1]=c->dir.done[g];
    out[2]=c->committed;out[3]=(c->dir.owners[g].live==g);
}
