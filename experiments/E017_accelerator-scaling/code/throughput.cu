extern "C" __global__ void fma12(float* dst,float a,float b){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float x[12];
    #pragma unroll
    for(int j=0;j<12;j++) x[j]=float(i%128+j)*.001f;
    #pragma unroll 8
    for(int k=0;k<768;k++){
        #pragma unroll
        for(int j=0;j<12;j++) x[j]=__fmaf_rn(x[j],a,b);
    }
    float y=0;
    #pragma unroll
    for(int j=0;j<12;j++) y+=x[j];
    dst[i]=y;
}
extern "C" __global__ void stream_write(uint4* dst,unsigned seed){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=make_uint4(seed+i,seed^i,seed-i,~i);
}
