from pathlib import Path
s=Path('pipeline.cu').read_text();start=s.index('extern "C" __global__ void pack_queries');end=s.index('template<int BM,int BN,int WM,int WN> int launch_impl',start)
s=s[:start]+'''extern "C" __global__ void pack_queries(const float* q,float* qg,const int* count,const int* pairs,const int* ms,const LL* qp,int B){
 int l=blockIdx.x;__shared__ float tile[32][33];
 for(int r0=0;r0<ms[l];r0+=32)for(int d0=0;d0<200;d0+=32){
  for(int i=threadIdx.x;i<1024;i+=256){int r=r0+i/32,d=d0+i%32;tile[i/32][i%32]=(r<count[l]&&d<200)?q[(LL)(pairs[l*B+r]/256)*200+d]:0;}
  __syncthreads();
  for(int i=threadIdx.x;i<1024;i+=256){int r=r0+i%32,d=d0+i/32;if(r<ms[l]&&d<200)qg[qp[l]*200+(LL)d*ms[l]+r]=tile[i%32][i/32];}
  __syncthreads();
 }
}
'''+s[end:]
Path('pipeline_pack.cu').write_text(s)
