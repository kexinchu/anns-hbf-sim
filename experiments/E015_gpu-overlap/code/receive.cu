extern "C" __global__ void receive(uint4* dst,unsigned seed,unsigned pages) {
    for(unsigned p=blockIdx.x;p<pages;p+=gridDim.x) {
        unsigned i=p*256+threadIdx.x;
        unsigned v=(i^seed)*2654435761u;
        dst[i]=make_uint4(v,v^0xa500aa55u,~v,v*8191u);
    }
}
