// Address probe only. Unchanged HBF address, channel, command order and generation.
extern "C" __global__ void probe(uint4 *sq, unsigned *pool, unsigned n, unsigned ordinal,
                                 unsigned epoch, unsigned src, unsigned dst, unsigned total,
                                 unsigned retire, unsigned *err) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    uint4 c=sq[i];
    if(c.w!=epoch || c.y!=(retire?dst:src)+i || dst+i>=total) {
        atomicOr(err,1u);return;
    }
    unsigned tag=ordinal+i+1;
    unsigned *p=pool+size_t(dst+i)*1024;
    if(retire){
        if(atomicExch(p,0u)!=tag)atomicOr(err,2u);
    }else{
        c.y=dst+i;sq[i]=c;
        if(atomicExch(p,tag))atomicOr(err,4u);
    }
}
