// Append to bigann_kernels.cu; no changes to the existing selection kernels.
// Each warp owns a candidate; signed shift is lossless for u8 values.
extern "C" __global__ void convert_i8(const unsigned char* x,const unsigned char* q,
 signed char* sx,signed char* sq,int* nx,int* nq,int R,int N){
 int r=blockIdx.y,i=blockIdx.x*8+threadIdx.x/32,l=threadIdx.x%32;
 if(i<R){
  int sum=0,qsum=0;
  for(int j=l;j<128;j+=32){
   int a=int(x[((U64)r*R+i)*128+j])-128;
   sx[((U64)r*R+i)*128+j]=(signed char)a;sum+=a*a;
   if(i==0){
    int b=int(q[r*128+j])-128;
    sq[(U64)r*N*128+j]=(signed char)b;qsum+=b*b;
    // Dummy columns represent zero in shifted space, not original u8 zero.
    for(int col=1;col<N;col++)sq[((U64)r*N+col)*128+j]=0;
   }
  }
  for(int s=16;s;s/=2){sum+=__shfl_down_sync(0xffffffff,sum,s);qsum+=__shfl_down_sync(0xffffffff,qsum,s);}
  if(l==0){nx[(U64)r*R+i]=sum;if(i==0)nq[r]=qsum;}
 }
}
extern "C" __global__ void make_keys_i8(const int* dots,const int* nx,const int* nq,
 const unsigned* ids,U64* keys,int R,int N){
 int r=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 if(i<R){
  // C is col-major [R,N]. Only column 0 is eligible for this query.
  int d=nx[(U64)r*R+i]+nq[r]-2*dots[(U64)r*N*R+i];
  keys[(U64)r*R+i]=((U64)(unsigned)d<<32)|ids[(U64)r*R+i];
 }
}
