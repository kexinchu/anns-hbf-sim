#include <cuda_runtime.h>
extern "C" __global__ void addresses(const unsigned*pos,const unsigned*cells,const int*ends,const unsigned long long*offsets,unsigned long long*addr,int B,int R,unsigned pages0){
 int i=blockIdx.x*256+threadIdx.x,q=blockIdx.y;if(i>=R)return;unsigned p=pos[(long long)q*R+i];int lo=0,hi=317;while(lo<hi){int m=(lo+hi)/2;if((unsigned)ends[q*317+m]<=p)lo=m+1;else hi=m;}unsigned c=cells[q*317+lo],before=lo?ends[q*317+lo-1]:0;addr[(long long)q*R+i]=(offsets[c]+((c&1)?pages0:0))*4096ULL+(p-before)*132ULL;
}
extern "C" __global__ void admit(const unsigned*pages,int*map,unsigned*cachekeys,const int*lru,int cap,int clock,int n){int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;int slot=lru[(clock+i)%cap];unsigned old=cachekeys[slot],p=pages[i];map[old]=-1;cachekeys[slot]=p;map[p]=slot;}
// Reconstruct only demanded page fragments from immutable recorded payload.
// This is OFFLINE input preparation, never measured as HBF service or DMA.
// Atomic word stores make duplicate immutable references race-free.
extern "C" __global__ void seed(const unsigned*raw,const unsigned long long*frags,const unsigned long long*addr,const int*map,unsigned*cache,int n){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=n)return;unsigned long long f=frags[r],page=(f>>32)&0x7fffffffULL;unsigned pair=(unsigned)f;unsigned long long a=addr[pair];int slot=map[page];for(int j=lane;j<33;j+=32){unsigned long long b=a+j*4ULL;if((b>>12)==page)atomicExch(cache+(unsigned long long)slot*1024+(b&4095)/4,raw[(unsigned long long)r*33+j]);}
}
extern "C" __global__ void gather(const unsigned long long*frags,const unsigned long long*addr,const int*map,const unsigned*cache,unsigned*compact,unsigned*ids,int n){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=n)return;unsigned long long f=frags[r],page=(f>>32)&0x7fffffffULL;unsigned pair=(unsigned)f;unsigned long long a=addr[pair],b=a+4+lane*4ULL;int slot=map[page];compact[(unsigned long long)r*32+lane]=(b>>12)==page?cache[(unsigned long long)slot*1024+(b&4095)/4]:0;
 if(lane==0&&(a>>12)==page)ids[pair]=cache[(unsigned long long)slot*1024+(a&4095)/4];
}
extern "C" __global__ void distance(const unsigned long long*frags,const unsigned long long*addr,const unsigned*compact,const unsigned*queries,unsigned*dist,int n,int R){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=n)return;unsigned long long f=frags[r],page=(f>>32)&0x7fffffffULL;unsigned pair=(unsigned)f;unsigned long long a=addr[pair],b=a+4+lane*4ULL;unsigned x=compact[(unsigned long long)r*32+lane],q=(b>>12)==page?queries[(unsigned long long)(pair/R)*32+lane]:0;
 int v=__dp4a(x,x,0u)+__dp4a(q,q,0u)-2*__dp4a(x,q,0u);for(int s=16;s;s/=2)v+=__shfl_down_sync(0xffffffff,v,s);if(!lane){if((a>>12)==((a+131)>>12))dist[pair]=v;else atomicAdd(dist+pair,(unsigned)v);}
}
extern "C" __global__ void fused_page(const unsigned long long*frags,const unsigned long long*addr,const int*map,const unsigned*cache,const unsigned*queries,unsigned*dist,unsigned*ids,int n,int R){
 int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;if(r>=n)return;unsigned long long f=frags[r],page=(f>>32)&0x7fffffffULL;unsigned pair=(unsigned)f;unsigned long long a=addr[pair],b=a+4+lane*4ULL;int slot=map[page];bool valid=(b>>12)==page;unsigned x=valid?cache[(unsigned long long)slot*1024+(b&4095)/4]:0,q=valid?queries[(unsigned long long)(pair/R)*32+lane]:0;
 int v=__dp4a(x,x,0u)+__dp4a(q,q,0u)-2*__dp4a(x,q,0u);for(int s=16;s;s/=2)v+=__shfl_down_sync(0xffffffff,v,s);if(!lane){if((a>>12)==page)ids[pair]=cache[(unsigned long long)slot*1024+(a&4095)/4];if((a>>12)==((a+131)>>12))dist[pair]=v;else atomicAdd(dist+pair,(unsigned)v);}
}
extern "C" __global__ void keys(const unsigned*d,const unsigned*ids,unsigned long long*out,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)out[i]=((unsigned long long)d[i]<<32)|ids[i];}
