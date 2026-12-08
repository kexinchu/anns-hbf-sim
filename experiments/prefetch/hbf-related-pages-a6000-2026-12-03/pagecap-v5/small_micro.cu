#include "kernels.cuh"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<std::endl;return 2;}}while(0)
int main(){CK(cudaSetDevice(0));Dev a{};State state{};state.beam=128;cudaMalloc(&a.s,sizeof(State));cudaMalloc(&a.cache,17*4096);cudaMalloc(&a.pages,17*4);U*order;cudaMalloc(&order,51*4);a.order=order;float*q;cudaMalloc(&q,200*4);a.queries=q;cudaMalloc(&a.front,512*8);cudaMalloc(&a.keys,1024*8);cudaMemset(a.front,0,512*8);
 std::vector<float>cache(17*1024,.02f),query(200,.03f);std::vector<U>pages(17),ids(51);for(int i=0;i<17;i++)pages[i]=i;for(int i=0;i<51;i++)ids[i]=i;
 cudaMemcpy(a.cache,cache.data(),cache.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(a.pages,pages.data(),17*4,cudaMemcpyHostToDevice);cudaMemcpy(order,ids.data(),51*4,cudaMemcpyHostToDevice);cudaMemcpy(q,query.data(),800,cudaMemcpyHostToDevice);
 cudaStream_t st;cudaStreamCreate(&st);cudaEvent_t start,end;cudaEventCreate(&start);cudaEventCreate(&end);std::ofstream out("small_micro.jsonl");constexpr int ITERS=256;
 for(int n=1;n<=17;n++){state.npage=n;cudaMemcpy(a.s,&state,sizeof(State),cudaMemcpyHostToDevice);
 for(int kind=0;kind<2;kind++){cudaGraph_t g;cudaGraphExec_t ex;CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));for(int i=0;i<ITERS;i++){score_pages<<<max(4,(n*3*32+127)/128),128,0,st>>>(a,0,n);if(kind)merge_front<<<1,128,0,st>>>(a,0,n);}CK(cudaStreamEndCapture(st,&g));CK(cudaGraphInstantiate(&ex,g,0,0,0));for(int i=0;i<3;i++)cudaGraphLaunch(ex,st);cudaStreamSynchronize(st);
 for(int rep=0;rep<7;rep++){cudaEventRecord(start,st);cudaGraphLaunch(ex,st);cudaEventRecord(end,st);cudaStreamSynchronize(st);float ms;cudaEventElapsedTime(&ms,start,end);out<<"{\"pages\":"<<n<<",\"kind\":"<<kind<<",\"rep\":"<<rep<<",\"us\":"<<ms*1000/ITERS<<"}\n";}
 cudaGraphExecDestroy(ex);cudaGraphDestroy(g);}}
 CK(cudaDeviceSynchronize());return 0;}
