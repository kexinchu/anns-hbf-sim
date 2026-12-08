#include "cutlass_smalln.cu"
extern "C" int probe(void* fn,int cfg,int resource,int* out,void* setter,void* getter){
 auto set=reinterpret_cast<cudaError_t(*)(const void*,cudaFuncAttribute,int)>(setter); auto get=reinterpret_cast<cudaError_t(*)(cudaFuncAttributes*,const void*)>(getter);
 int bytes=0;switch(cfg){
#define S(I,M,N,WM,WN) case I:bytes=sizeof(Config<M,N,WM,WN>::Storage);break;
 S(0,8,128,8,64) S(1,16,128,8,64) S(2,32,128,16,64) S(3,64,128,32,64) S(4,32,256,16,64) S(5,64,256,32,64)
 }
 out[0]=bytes;out[1]=set(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
 out[2]=resource?set(fn,cudaFuncAttributePreferredSharedMemoryCarveout,100):0;
 cudaFuncAttributes a{};out[3]=get(&a,fn);out[4]=a.numRegs;out[5]=a.sharedSizeBytes;out[6]=a.maxDynamicSharedSizeBytes;out[7]=a.preferredShmemCarveout;out[8]=a.maxThreadsPerBlock;out[9]=a.localSizeBytes;return 0;
}
