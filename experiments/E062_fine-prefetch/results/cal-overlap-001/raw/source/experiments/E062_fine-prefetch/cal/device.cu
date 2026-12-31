// Each selected list yields one contiguous SQ run. The epoch base is the prefix count
// of groups in previously admitted batches; all page offsets are known at publication.
extern "C" __global__ void emit(const int4* lists, const uint2* count, uint4* sq,
                                 unsigned first,unsigned slots,unsigned grain,unsigned* err) {
    unsigned i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(*err || i>=count->x || i>=8384)return;
    int4 r=lists[i];
    for(unsigned k=threadIdx.x&31;k<(unsigned)r.y;k+=32) {
        unsigned p=r.x+k, d=r.w+k;
        unsigned group=slots==2 ? unsigned(d>=327680): d/grain;
        unsigned local=d-group*(slots==2?327680:grain);
        unsigned epoch=first+group;
        if(d>=count->y || local>=grain){atomicOr(err,1u);return;}
        sq[d]=make_uint4((p/16)*64,((epoch-1)%slots)*grain+local,64+(p&15),epoch);
    }
}
extern "C" __global__ void bell(const uint4* sq,unsigned n,unsigned expected,uint2* door,unsigned* err){
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k*256>=n)return;
    if(sq[k*256].w!=expected)atomicOr(err,2u);
    door[k]=make_uint2(min(n,(k+1)*256),expected);
}
// CQ fixture is built outside measured service. The media simulator checks actual
// completion order and the 20,000-credit bound independently for each replay.
extern "C" __global__ void validate(const uint4* sq,const uint4* cq,unsigned* landed,
                                     unsigned n,unsigned base,unsigned epoch,unsigned* err) {
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n)return;
    uint4 ack=cq[k];
    if(ack.x>=n || ack.z!=epoch || ack.w || ack.y!=base+ack.x) {atomicOr(err,4u);return;}
    uint4 cmd=sq[ack.x];
    if(cmd.w!=ack.z || cmd.y!=ack.y || atomicExch(landed+ack.y,epoch)==epoch)atomicOr(err,8u);
}
