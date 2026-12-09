
__device__ unsigned long long timer(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
extern "C" __global__ void probe(const unsigned*x,const unsigned*noise,unsigned nodes,unsigned noise_nodes,unsigned long long*trace,unsigned long long*checks){
 extern __shared__ unsigned char pad[];
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12]=sm;trace[blockIdx.x*12+1]=timer();}
 const unsigned*base=x+(unsigned long long)blockIdx.x*nodes*32;
 for(int pass=0;pass<2;pass++){
 unsigned r0=((threadIdx.x/32)*8+0)*97u%nodes;unsigned r1=((threadIdx.x/32)*8+1)*97u%nodes;unsigned r2=((threadIdx.x/32)*8+2)*97u%nodes;unsigned r3=((threadIdx.x/32)*8+3)*97u%nodes;unsigned r4=((threadIdx.x/32)*8+4)*97u%nodes;unsigned r5=((threadIdx.x/32)*8+5)*97u%nodes;unsigned r6=((threadIdx.x/32)*8+6)*97u%nodes;unsigned r7=((threadIdx.x/32)*8+7)*97u%nodes;
 __syncthreads();unsigned long long t=timer(),c=clock64();
 for(int iter=0;iter<256;iter++){const unsigned*p0=base+(unsigned long long)r0*32+threadIdx.x%32;const unsigned*p1=base+(unsigned long long)r1*32+threadIdx.x%32;const unsigned*p2=base+(unsigned long long)r2*32+threadIdx.x%32;const unsigned*p3=base+(unsigned long long)r3*32+threadIdx.x%32;const unsigned*p4=base+(unsigned long long)r4*32+threadIdx.x%32;const unsigned*p5=base+(unsigned long long)r5*32+threadIdx.x%32;const unsigned*p6=base+(unsigned long long)r6*32+threadIdx.x%32;const unsigned*p7=base+(unsigned long long)r7*32+threadIdx.x%32;asm volatile("ld.global.ca.u32 %0, [%8]; ld.global.ca.u32 %1, [%9]; ld.global.ca.u32 %2, [%10]; ld.global.ca.u32 %3, [%11]; ld.global.ca.u32 %4, [%12]; ld.global.ca.u32 %5, [%13]; ld.global.ca.u32 %6, [%14]; ld.global.ca.u32 %7, [%15];":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7):"l"(p0),"l"(p1),"l"(p2),"l"(p3),"l"(p4),"l"(p5),"l"(p6),"l"(p7):"memory");}
 unsigned long long elapsed=clock64()-c;__syncthreads();
 if(threadIdx.x==0){trace[blockIdx.x*12+2+pass*3]=t;trace[blockIdx.x*12+3+pass*3]=timer();trace[blockIdx.x*12+4+pass*3]=elapsed;}
 checks[((unsigned long long)blockIdx.x*3+pass)*blockDim.x+threadIdx.x]=(unsigned long long)r0+(unsigned long long)r1+(unsigned long long)r2+(unsigned long long)r3+(unsigned long long)r4+(unsigned long long)r5+(unsigned long long)r6+(unsigned long long)r7;
 unsigned long long acc=0;
 if(pass==0){
  for(unsigned k=threadIdx.x;k<noise_nodes*32;k+=blockDim.x){unsigned v;const unsigned*p=noise+(unsigned long long)blockIdx.x*noise_nodes*32+k;
  asm volatile("ld.global.ca.u32 %0, [%1];":"=r"(v):"l"(p):"memory");acc+=v;}
  checks[((unsigned long long)blockIdx.x*3+2)*blockDim.x+threadIdx.x]=acc;
 }
 __syncthreads();
 }
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12+8]=sm;trace[blockIdx.x*12+9]=timer();}
}
