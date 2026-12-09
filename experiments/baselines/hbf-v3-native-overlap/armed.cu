#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <libaio.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <thread>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
using namespace std;
#define CK(x) do{auto rc=(x);if(rc!=cudaSuccess)throw runtime_error(cudaGetErrorString(rc));}while(0)
using clk=chrono::steady_clock;
double us(clk::time_point a,clk::time_point b){return chrono::duration<double,micro>(b-a).count();}
template<class T> vector<T> load(string file,int n){vector<T> v(n);ifstream f(file,ios::binary);if(!f.read((char*)v.data(),n*sizeof(T)))throw runtime_error(file);return v;}
template<class T> T* device(vector<T>& v){T*p;CK(cudaMalloc(&p,v.size()*sizeof(T)));CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
__global__ void bound(const unsigned char*hi,const float*s,const unsigned char*lo,const float*q,double*out,int n,int*flag){
 int j=blockIdx.x,t=threadIdx.x;if(!j&&!t)atomicExch_system(flag,1);
 double sum=0;for(int d=t;d<512;d+=128){int sh=((d/4)&1)*4;
 int g=d/4, h=(hi[j*64+g/2]>>sh)&15,l=(lo[j*68+g/2]>>sh)&15;
 double a=q[d]-(double(s[(g*16+h)*4+d%4])+s[8192+(g*16+l)*4+d%4]);sum+=a*a;}
 __shared__ double tmp[128];tmp[t]=sum;__syncthreads();
 for(int k=64;k;k/=2){if(t<k)tmp[t]+=tmp[t+k];__syncthreads();}
 if(!t){double v=fmax(0.,sqrt(tmp[0])-*(const float*)(lo+j*68+64)-1e-10);out[j]=v*v;}
}
struct AIO{
 io_context_t ctx{};int raw,side,qd;char*buf;int next=0,active=0,reads=0;
 iocb cb[100];nvtxRangeId_t ranges[100];map<pair<bool,int>,int> slots;
 AIO(int depth):qd(depth){if(io_setup(64,&ctx))throw runtime_error("io_setup");raw=open("/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/exact.f32",O_DIRECT|O_RDONLY);side=open("suffix.pages",O_DIRECT|O_RDONLY);if(raw<0||side<0||posix_memalign((void**)&buf,4096,100*4096))throw runtime_error("open/align");}
 ~AIO(){io_destroy(ctx);close(raw);close(side);free(buf);}
 void reap(){io_event e;if(io_getevents(ctx,1,1,&e,nullptr)!=1||e.res!=4096)throw runtime_error("completion");--active;nvtxRangeEnd(ranges[(long)e.data]);}
 void issue(bool suffix,int page){if(slots.count({suffix,page}))return;while(active>=qd)reap();int i=next++;if(i>=100)throw runtime_error("slots");slots[{suffix,page}]=i;io_prep_pread(&cb[i],suffix?side:raw,buf+i*4096,4096,(long)page*4096);cb[i].data=(void*)(long)i;iocb*c=&cb[i];nvtxRangePushA(suffix?"suffix_submit":"raw_submit");if(io_submit(ctx,1,&c)!=1)throw runtime_error("submit");nvtxRangePop();ranges[i]=nvtxRangeStartA(suffix?"suffix_pending":"raw_pending");active++;reads+=!suffix;}
 void drain(){while(active)reap();}
 char* at(bool side,int page){return buf+slots.at({side,page})*4096;}
 void reset(){drain();slots.clear();next=reads=0;}
};
int main(int argc,char**argv){
 string split=argv[1];int R=stoi(argv[2]),N=stoi(argv[3]),Q=stoi(argv[4]),rep=stoi(argv[5]);
 string stem=split+to_string(R);auto ids=load<int>(stem+".ids",N*R);auto q=load<float>(split+".q",N*512);
 auto hv=load<unsigned char>(stem+".hi",N*R*64);auto sv=load<float>("books",16384);
 auto hi=device(hv);auto sc=device(sv);auto dq=device(q);unsigned char*dl,*hl;double*db;int*flag,*df;
 CK(cudaMalloc(&dl,R*68));CK(cudaMallocHost(&hl,R*68));CK(cudaMalloc(&db,R*sizeof(double)));CK(cudaHostAlloc(&flag,sizeof(int),cudaHostAllocMapped));CK(cudaHostGetDevicePointer(&df,flag,0));
 vector<double> lbs(R);AIO a(Q);cudaEvent_t beg,end;CK(cudaEventCreate(&beg));CK(cudaEventCreate(&end));
 vector<int> modes={-2,-1,0,1,2,4,8,32}; // -2 direct; -1 skip refinements touching only one tail raw page
 cout<<"q,mode,raw,suffix,pruned,early,wasted,submitted_before_gpu_done,kernel_us,wall_us,answer\n";
 for(int i=-1;i<N;i++){int qi=max(i,0);rotate(modes.begin(),modes.begin()+1,modes.end());
 for(int mi=0;mi<(int)modes.size();mi++){int mode=modes[(mi+rep)%modes.size()];a.reset();int* id=&ids[qi*R];
 auto start=clk::now();string label="case_"+to_string(qi)+"_"+to_string(mode);nvtxRangePushA(label.c_str());
 map<int,set<int>> groups;for(int j=10;j<R;j++)groups[id[j]/60].insert(id[j]/2);
 set<int> refine;for(int j=10;j<R;j++)if(mode>=0||(mode==-1&&groups[id[j]/60].size()>1))refine.insert(j);
 for(int j=0;j<R;j++)if(!refine.count(j))a.issue(false,id[j]/2);
 for(int j:refine)a.issue(true,id[j]/60);
 a.drain();
 auto dist=[&](int j){auto vec=(float*)a.at(false,id[j]/2)+(id[j]%2)*512;double s=0;for(int d=0;d<512;d++){double t=(double)vec[d]-q[qi*512+d];s+=t*t;}return s;};
 double tau=0;for(int j=0;j<10;j++)tau=max(tau,dist(j));
 set<int> early,keep;int before=0,pruned=0;float ku=0;
 if(!refine.empty()){
 memset(hl,0,(R-10)*68);for(int j:refine)memcpy(hl+(j-10)*68,a.at(true,id[j]/60)+(id[j]%60)*68,68);
 CK(cudaMemcpy(dl,hl,(R-10)*68,cudaMemcpyHostToDevice));*flag=0;std::thread issuer;std::atomic<bool> armed(false);
 if(mode>0){issuer=std::thread([&]{
 vector<int> todo;vector<iocb*> ptr;
 for(int j:refine){int p=id[j]/2;if(a.slots.count({false,p}))continue;
 int slot=a.next++;a.slots[{false,p}]=slot;early.insert(p);todo.push_back(slot);
 io_prep_pread(&a.cb[slot],a.raw,a.buf+slot*4096,4096,(long)p*4096);
 a.cb[slot].data=(void*)(long)slot;ptr.push_back(&a.cb[slot]);if((int)ptr.size()>=min(mode,Q))break;}
 armed.store(true);while(!__atomic_load_n(flag,__ATOMIC_ACQUIRE)){}
 if(!ptr.empty()){nvtxRangePushA("raw_submit");int n=io_submit(a.ctx,ptr.size(),ptr.data());nvtxRangePop();if(n!=(int)ptr.size())abort();
 for(int slot:todo)a.ranges[slot]=nvtxRangeStartA("raw_pending");a.active+=n;a.reads+=n;}
 });while(!armed.load()){}}
 CK(cudaEventRecord(beg));
 bound<<<R-10,128>>>(hi+(qi*R+10)*64,sc,dl,dq+qi*512,db,R-10,df);CK(cudaEventRecord(end));
 if(issuer.joinable())issuer.join();
 CK(cudaEventSynchronize(end));CK(cudaEventElapsedTime(&ku,beg,end));ku*=1000;
 CK(cudaMemcpy(lbs.data(),db,(R-10)*sizeof(double),cudaMemcpyDeviceToHost));
 }
 for(int j=0;j<R;j++)if(!refine.count(j)||lbs[j-10]<=tau+1e-10){keep.insert(j);a.issue(false,id[j]/2);}else pruned++;
 a.drain();vector<pair<double,int>> results;set<int> needed;for(int j:keep){results.emplace_back(dist(j),id[j]);needed.insert(id[j]/2);}sort(results.begin(),results.end());int wasted=0;for(int p:early)wasted+=!needed.count(p);
 auto finish=clk::now();nvtxRangePop();if(i>=0){cout<<qi<<','<<mode<<','<<a.reads<<','<<a.next-a.reads<<','<<pruned<<','<<early.size()<<','<<wasted<<','<<before<<','<<ku<<','<<us(start,finish)<<',';for(int h=0;h<10;h++)cout<<(h?" ":"")<<results[h].second;cout<<'\n';}
 }}
}
