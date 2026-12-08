
__device__ unsigned long long timer(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
extern "C" __global__ void probe(const unsigned*x,const unsigned*noise,unsigned nodes,unsigned noise_nodes,unsigned long long*trace,unsigned long long*checks){
 extern __shared__ unsigned char pad[];
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12]=sm;trace[blockIdx.x*12+1]=timer();}
 const unsigned*base=x+(unsigned long long)blockIdx.x*nodes*32;
 for(int pass=0;pass<2;pass++){
 unsigned r0=((threadIdx.x/32)*16+0)*97u%nodes;unsigned r1=((threadIdx.x/32)*16+1)*97u%nodes;unsigned r2=((threadIdx.x/32)*16+2)*97u%nodes;unsigned r3=((threadIdx.x/32)*16+3)*97u%nodes;unsigned r4=((threadIdx.x/32)*16+4)*97u%nodes;unsigned r5=((threadIdx.x/32)*16+5)*97u%nodes;unsigned r6=((threadIdx.x/32)*16+6)*97u%nodes;unsigned r7=((threadIdx.x/32)*16+7)*97u%nodes;unsigned r8=((threadIdx.x/32)*16+8)*97u%nodes;unsigned r9=((threadIdx.x/32)*16+9)*97u%nodes;unsigned r10=((threadIdx.x/32)*16+10)*97u%nodes;unsigned r11=((threadIdx.x/32)*16+11)*97u%nodes;unsigned r12=((threadIdx.x/32)*16+12)*97u%nodes;unsigned r13=((threadIdx.x/32)*16+13)*97u%nodes;unsigned r14=((threadIdx.x/32)*16+14)*97u%nodes;unsigned r15=((threadIdx.x/32)*16+15)*97u%nodes;
 __syncthreads();unsigned long long t=timer(),c=clock64();
 for(int iter=0;iter<256;iter++){const unsigned*p0=base+(unsigned long long)r0*32+threadIdx.x%32;const unsigned*p1=base+(unsigned long long)r1*32+threadIdx.x%32;const unsigned*p2=base+(unsigned long long)r2*32+threadIdx.x%32;const unsigned*p3=base+(unsigned long long)r3*32+threadIdx.x%32;const unsigned*p4=base+(unsigned long long)r4*32+threadIdx.x%32;const unsigned*p5=base+(unsigned long long)r5*32+threadIdx.x%32;const unsigned*p6=base+(unsigned long long)r6*32+threadIdx.x%32;const unsigned*p7=base+(unsigned long long)r7*32+threadIdx.x%32;const unsigned*p8=base+(unsigned long long)r8*32+threadIdx.x%32;const unsigned*p9=base+(unsigned long long)r9*32+threadIdx.x%32;const unsigned*p10=base+(unsigned long long)r10*32+threadIdx.x%32;const unsigned*p11=base+(unsigned long long)r11*32+threadIdx.x%32;const unsigned*p12=base+(unsigned long long)r12*32+threadIdx.x%32;const unsigned*p13=base+(unsigned long long)r13*32+threadIdx.x%32;const unsigned*p14=base+(unsigned long long)r14*32+threadIdx.x%32;const unsigned*p15=base+(unsigned long long)r15*32+threadIdx.x%32;asm volatile("ld.global.cg.u32 %0, [%16]; ld.global.cg.u32 %1, [%17]; ld.global.cg.u32 %2, [%18]; ld.global.cg.u32 %3, [%19]; ld.global.cg.u32 %4, [%20]; ld.global.cg.u32 %5, [%21]; ld.global.cg.u32 %6, [%22]; ld.global.cg.u32 %7, [%23]; ld.global.cg.u32 %8, [%24]; ld.global.cg.u32 %9, [%25]; ld.global.cg.u32 %10, [%26]; ld.global.cg.u32 %11, [%27]; ld.global.cg.u32 %12, [%28]; ld.global.cg.u32 %13, [%29]; ld.global.cg.u32 %14, [%30]; ld.global.cg.u32 %15, [%31];":"=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7),"=r"(r8),"=r"(r9),"=r"(r10),"=r"(r11),"=r"(r12),"=r"(r13),"=r"(r14),"=r"(r15):"l"(p0),"l"(p1),"l"(p2),"l"(p3),"l"(p4),"l"(p5),"l"(p6),"l"(p7),"l"(p8),"l"(p9),"l"(p10),"l"(p11),"l"(p12),"l"(p13),"l"(p14),"l"(p15):"memory");}
 unsigned long long elapsed=clock64()-c;__syncthreads();
 if(threadIdx.x==0){trace[blockIdx.x*12+2+pass*3]=t;trace[blockIdx.x*12+3+pass*3]=timer();trace[blockIdx.x*12+4+pass*3]=elapsed;}
 checks[((unsigned long long)blockIdx.x*3+pass)*blockDim.x+threadIdx.x]=(unsigned long long)r0+(unsigned long long)r1+(unsigned long long)r2+(unsigned long long)r3+(unsigned long long)r4+(unsigned long long)r5+(unsigned long long)r6+(unsigned long long)r7+(unsigned long long)r8+(unsigned long long)r9+(unsigned long long)r10+(unsigned long long)r11+(unsigned long long)r12+(unsigned long long)r13+(unsigned long long)r14+(unsigned long long)r15;
 unsigned long long acc=0;
 if(pass==0){
  for(unsigned k=threadIdx.x;k<noise_nodes*32;k+=blockDim.x){unsigned v;const unsigned*p=noise+(unsigned long long)blockIdx.x*noise_nodes*32+k;
  asm volatile("ld.global.cg.u32 %0, [%1];":"=r"(v):"l"(p):"memory");acc+=v;}
  checks[((unsigned long long)blockIdx.x*3+2)*blockDim.x+threadIdx.x]=acc;
 }
 __syncthreads();
 }
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12+8]=sm;trace[blockIdx.x*12+9]=timer();}
}
