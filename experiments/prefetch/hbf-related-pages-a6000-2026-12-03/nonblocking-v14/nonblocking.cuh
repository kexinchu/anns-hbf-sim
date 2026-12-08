#pragma once
__global__ void score_spec(Dev a,K*buffer,const int*offset){
 int v=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
 if(v>=a.s->npage*3)return;
 U p=a.pages[v/3];int r=v%3;K result=0;
 if(p*3+r<N){U id=a.order[p*3+r];const float*x=(const float*)(a.cache+(size_t)(a.s->ncache+v/3)*4096+r*1056);float val=0;
  for(int d=l;d<200;d+=32)val+=x[d]*a.queries[(size_t)a.s->qi*200+d];for(int o=16;o;o/=2)val+=__shfl_down_sync(0xffffffff,val,o);result=key(val,id);}
 if(!l)buffer[*offset*3+v]=result;
}
__global__ void set_commit_spec(int*n,int*off,int count,int offset){if(!threadIdx.x){*n=count;*off=offset;}}
__global__ void commit_spec(Dev a,const K*keys,const U*pages,const int*n,const int*off){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<*n*3)a.keys[*off+i]=keys[i];
 if(i<*n)a.seen[pages[i]]=a.s->epoch;
}
