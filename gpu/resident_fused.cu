// One CTA owns a query. Ordering is (squared distance, vertex id).
// Payload load, distance compute, and control are deliberately separate causal phases.
extern "C" __device__ unsigned long long ticks(){unsigned long long v;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(v));return v;}
extern "C" __global__ void search(const float*x,const unsigned*g,const float*q,
 unsigned char*flags,unsigned*out,int beam,int trace,int*tr,unsigned long long*times){
 extern __shared__ float tile[];
 __shared__ unsigned ids[384], fresh[128], front[4], sorted_fresh[128], next_ids[384];
 __shared__ float score[384], next_score[384];
 __shared__ int size,n,nf,rounds,eligible[384];
 __shared__ unsigned long long t;
 int lane=threadIdx.x;
 if(lane==0){size=0;n=4;nf=0;rounds=0;fresh[0]=0;fresh[1]=250000;fresh[2]=500000;fresh[3]=750000;for(int j=0;j<4;j++)flags[fresh[j]]=1;}
 __syncthreads();
 // step=-1 evaluates the same four seeds, without beam pruning.
 for(int step=-1;step<64;step++){
  int *row=trace&&step>=0?tr+step*650:nullptr;
  if(step>=0){
   if(lane==0&&trace)t=ticks();__syncthreads();
   for(int i=lane;i<size;i+=128)eligible[i]=!(flags[ids[i]]&2);
   __syncthreads();
   for(int i=lane;i<size;i+=128)if(eligible[i]){int rank=0;for(int j=0;j<i;j++)rank+=eligible[j];if(rank<4)front[rank]=ids[i];}
   if(lane==0){nf=0;for(int j=0;j<size;j++)nf+=eligible[j];if(nf>4)nf=4;}
   __syncthreads();
   if(lane==0&&trace){row[0]=nf;for(int j=0;j<nf;j++)row[4+j]=front[j];times[(step+1)*5]=ticks()-t;}
   if(!nf)break;
   if(lane==0&&trace)t=ticks();__syncthreads();
   if(lane<nf*32)fresh[lane]=g[(unsigned long long)front[lane/32]*32+lane%32];
   __syncthreads();if(lane==0&&trace)times[(step+1)*5+1]=ticks()-t;
   if(lane==0&&trace)t=ticks();__syncthreads();
   if(lane<nf*32){unsigned v=fresh[lane];int rank=0;for(int j=0;j<nf*32;j++)rank+=(fresh[j]<v||(fresh[j]==v&&j<lane));sorted_fresh[rank]=v;}
   __syncthreads();
   if(lane<nf*32){unsigned v=sorted_fresh[lane];eligible[lane]=(lane==0||v!=sorted_fresh[lane-1])&&!flags[v];}
   __syncthreads();
   if(lane<nf*32&&eligible[lane]){int rank=0;for(int j=0;j<lane;j++)rank+=eligible[j];unsigned v=sorted_fresh[lane];fresh[rank]=v;flags[v]=1;}
   if(lane<nf)flags[front[lane]]|=2;
   if(lane==0){n=0;for(int j=0;j<nf*32;j++)n+=eligible[j];}
   __syncthreads();
   if(lane==0&&trace){row[1]=n;for(int j=0;j<n;j++)row[8+j]=fresh[j];times[(step+1)*5+2]=ticks()-t;}
  }
  if(lane==0&&trace)t=ticks();__syncthreads();
  // Coalesced loading of all requested vectors, no host metadata exchange.
  for(int k=lane;k<n*128;k+=128)tile[(k/128)*129+k%128]=x[(unsigned long long)fresh[k/128]*128+k%128];
  __syncthreads();if(lane==0&&trace)times[(step+1)*5+3]=ticks()-t;
  if(lane==0&&trace)t=ticks();__syncthreads();
  if(lane<n){float sum=0;for(int j=0;j<128;j++){float d=tile[lane*129+j]-q[j];sum+=d*d;}ids[size+lane]=fresh[lane];score[size+lane]=sum;}
  __syncthreads();
  // Stable rank merge: old pool is sorted; compare new candidates in parallel.
  for(int i=lane;i<size+n;i+=128){
   unsigned id=ids[i];float value=score[i];int rank=0;
   if(i<size)rank=i;
   else {int lo=0,hi=size;while(lo<hi){int mid=(lo+hi)/2;bool less=score[mid]<value||(score[mid]==value&&ids[mid]<id);if(less)lo=mid+1;else hi=mid;}rank=lo;}
   for(int j=size;j<size+n;j++)rank+=(score[j]<value||(score[j]==value&&ids[j]<id));
   next_ids[rank]=id;next_score[rank]=value;
  }
  __syncthreads();
  if(lane==0){size+=n;if(step>=0&&size>beam)size=beam;}
  __syncthreads();
  for(int j=lane;j<size;j+=128){ids[j]=next_ids[j];score[j]=next_score[j];}
  __syncthreads();
  if(lane==0&&step>=0){rounds++;if(trace){row[2]=size;for(int j=0;j<size;j++){row[136+j]=ids[j];row[392+j]=(int)score[j];}}}
  __syncthreads();if(lane==0&&trace)times[(step+1)*5+4]=ticks()-t;
 }
 if(lane<10)out[lane]=lane<size?ids[lane]:0xffffffffu;
 if(lane==0&&trace)tr[64*650]=rounds;
}
