// Device-owned search control. Page payload is supplied in one of eight frames.
#define INT_MAX 2147483647
#define LLONG_MAX 9223372036854775807LL
__device__ long long adc(int u,const unsigned char* codes,const long long* lut){
 long long s=0;for(int m=0;m<16;m++)s+=lut[m*256+codes[u*16+m]];return s;
}
__device__ bool lesskey(long long a,int i,long long b,int j){return a<b||(a==b&&i<j);}
extern "C" __global__ void init(const unsigned char* codes,const long long* lut,long long* ap,int* pool,int* c,int n){
 if(threadIdx.x)return;
 int seeds[4]={0,n/4,n/2,3*n/4};int ns=0;
 for(int j=0;j<4;j++){int u=seeds[j];if(ap[u]>=0)continue;ap[u]=adc(u,codes,lut);pool[ns++]=u;}
 for(int i=1;i<ns;i++)for(int j=i;j>0&&lesskey(ap[pool[j]],pool[j],ap[pool[j-1]],pool[j-1]);j--){int t=pool[j];pool[j]=pool[j-1];pool[j-1]=t;}
 c[3]=ns;c[4]=1;c[7]=pool[0];c[8]=ns;
}
extern "C" __global__ void step(const int* page,const int* order,const int* inv,int n,const float* q,
 const unsigned char* codes,const long long* lut,long long* ap,int* ex,unsigned char* expanded,int* seen,
 int* pool,int* c,int* top,int beam,int k,long long* trace,int debug){
 __shared__ int ids[512],front[6],nc,nf,fresh,over;
 __shared__ long long keys[512];
 int t=threadIdx.x;int u=c[7],p=inv[u]/6;int nr=min(6,n-p*6);
 if(t==0){nc=0;fresh=0;over=0;}
 __syncthreads();
 // One warp per physical row. SIFT integer-valued coordinates give exact int distances.
 int row=t/32,lane=t%32;
 if(row<nr){int v=order[p*6+row];if((v==u||(k&&!expanded[v]))&&ex[v]<0){
 int s=0;for(int d=lane;d<128;d+=32){int z=(int)__int_as_float(page[row*160+d])-(int)q[d];s+=z*z;}
 for(int off=16;off;off/=2)s+=__shfl_down_sync(0xffffffff,s,off);
 if(lane==0){ex[v]=s;atomicAdd(c+2,1);}
 }}
 __syncthreads();
 if(t==0){front[0]=u;nf=1;int cand[6],count=0;
 if(k){for(int r=0;r<nr;r++){int v=order[p*6+r];if(v!=u&&!expanded[v])cand[count++]=v;}
 for(int i=1;i<count;i++)for(int j=i;j>0&&lesskey(ex[cand[j]],cand[j],ex[cand[j-1]],cand[j-1]);j--){int z=cand[j];cand[j]=cand[j-1];cand[j-1]=z;}
 for(int j=0;j<min(k,count);j++)front[nf++]=cand[j];c[5]+=count-(nf-1);}
 if(c[0]+nf>8192){c[6]=1;over=1;}
 }
 __syncthreads();if(over)return;
 int total=c[8]+nf+nf*32,token=c[1]+1;
 for(int i=t;i<512;i+=256){ids[i]=INT_MAX;keys[i]=LLONG_MAX;}
 __syncthreads();
 for(int i=t;i<total;i+=256){int v;
 if(i<c[8])v=pool[i];else if(i<c[8]+nf)v=front[i-c[8]];
 else {int z=i-c[8]-nf;v=page[(inv[front[z/32]]%6)*160+128+z%32];}
 if(atomicExch(seen+v,token)!=token){
 if(ap[v]<0){ap[v]=adc(v,codes,lut);atomicAdd(&fresh,1);}
 int j=atomicAdd(&nc,1);ids[j]=v;keys[j]=ap[v];}
 }
 __syncthreads();
 for(int size=2;size<=512;size*=2)for(int gap=size/2;gap;gap/=2){
 for(int i=t;i<512;i+=256){int j=i^gap;if(j>i){bool asc=(i&size)==0;bool sw=asc?lesskey(keys[j],ids[j],keys[i],ids[i]):lesskey(keys[i],ids[i],keys[j],ids[j]);if(sw){int vi=ids[i];ids[i]=ids[j];ids[j]=vi;long long ki=keys[i];keys[i]=keys[j];keys[j]=ki;}}}
 __syncthreads();}
 if(t==0){
 c[3]+=fresh;c[4]+=(fresh>0);
 for(int j=0;j<nf;j++){int v=front[j];expanded[v]=1;
 for(int h=0;h<10;h++)if(top[h]<0||lesskey(ex[v],v,ex[top[h]],top[h])){for(int z=9;z>h;z--)top[z]=top[z-1];top[h]=v;break;}}
 c[8]=min(beam,nc);for(int j=0;j<c[8];j++)pool[j]=ids[j];
 if(debug){long long* r=trace+c[1]*520;r[0]=nf;r[1]=c[8];for(int j=0;j<nf;j++)r[2+j]=front[j];for(int j=0;j<c[8];j++){r[8+j]=ids[j];r[264+j]=keys[j];}}
 c[0]+=nf;c[1]++;c[7]=-1;
 for(int j=0;j<c[8];j++)if(!expanded[pool[j]]){c[7]=pool[j];break;}
 if(c[7]<0||c[0]>=8192)c[6]=1;
 }
}
