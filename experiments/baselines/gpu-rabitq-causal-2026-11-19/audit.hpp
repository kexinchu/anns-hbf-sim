#pragma once
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace stageaudit {
inline cudaEvent_t ev[32]; inline const char* names[32]; inline double cpu[32];inline int n=0;inline bool ready=false;inline bool enabled=false;
inline double now(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline void init(){enabled=std::getenv("STAGES");if(enabled&&!ready){for(auto &e:ev)cudaEventCreate(&e);ready=true;}}
inline void begin(){n=0;}
inline void mark(const char* name,cudaStream_t s){if(!enabled)return;names[n]=name;cpu[n]=now();cudaEventRecord(ev[n++],s);}
inline void dump(){if(!enabled)return;for(int i=1;i<n;i++){float ms;cudaEventElapsedTime(&ms,ev[i-1],ev[i]);printf("STAGE %s %.9f %.9f\n",names[i],ms,(cpu[i]-cpu[i-1])/1000);}}
}
