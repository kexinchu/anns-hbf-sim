// Each warp evaluates a 7-bit RaBitQ extension. The query's sign contribution
// uses FP32. Four packed 6-bit magnitudes share one DP4A instruction.
extern "C" __global__ void refine(const long long* ids, const int* offsets,
    const unsigned char* hot, const unsigned char* cold, const float* q,
    const int* packed_q, const float* scale, const float* dc, int nlist,
    const float* sumq, const float* normq, int k, int hot_rows, float* out) {
    int row=blockIdx.y, rank=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(rank>=k) return;
    int slot=row*k+rank;
    int id=ids[slot];
    const unsigned char* data=id<hot_rows ? hot+512LL*id : cold+512LL*offsets[slot];
    float sign_ip=0;
    int mag_ip=0;
    for(int group=lane;group<128;group+=32) {
        unsigned word=reinterpret_cast<const unsigned*>(data)[group/8];
        unsigned bits=word>>(28-4*(group%8));
        for(int j=0;j<4;j++) if((bits>>(3-j))&1) sign_ip+=q[row*512+4*group+j];
        const unsigned char* p=data+64+3*group;
        unsigned w=(unsigned(p[0])<<16)|(unsigned(p[1])<<8)|p[2];
        int values=(w>>18)|(((w>>12)&63)<<8)|(((w>>6)&63)<<16)|((w&63)<<24);
        mag_ip=__dp4a(packed_q[row*128+group],values,mag_ip);
    }
    for(int step=16;step;step/=2){
        mag_ip+=__shfl_down_sync(0xffffffff,mag_ip,step);
        sign_ip+=__shfl_down_sync(0xffffffff,sign_ip,step);
    }
    if(!lane){
        const float* factors=reinterpret_cast<const float*>(data+448);
        int list=*reinterpret_cast<const int*>(data+456);
        out[slot]=normq[row]+dc[row*nlist+list]+factors[0]
               +factors[1]*(64.f*sign_ip+mag_ip*scale[row]-63.5f*sumq[row]);
    }
}
