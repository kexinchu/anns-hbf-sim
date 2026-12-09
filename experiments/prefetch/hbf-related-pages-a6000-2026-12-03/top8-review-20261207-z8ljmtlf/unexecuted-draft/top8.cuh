#pragma once
// Incremental exact top128 is a shadow only: the search frontier is untouched.
// Nonfinal scoring batches only, matching v22's early-recognition population.
__global__ void advance_top8(Dev a,const int*offset,K*partial,K*work,unsigned long long*serial,FreshInfo*out){
 int t=threadIdx.x,n=a.s->npage,prior=*offset,oldcache=a.s->ncache;
 if(prior+n>=a.s->ndemand){if(!t)a.s->ncache+=n;return;}
 work[t]=prior?partial[t]:a.front[t];
 for(int j=t;j<n*3;j+=128)work[128+j]=a.keys[128+prior*3+j];
 __syncthreads();select_top(work,128+n*3,partial,128);
 __shared__ U sources[8],dest[512],result[64];__shared__ int ns,nout;
 if(!t){ns=0;int eligible=0;for(int j=0;j<128&&eligible<8;j++){K k=partial[j];if(!k)continue;U id=ident(k);if(a.expanded[id]==(U)a.s->epoch)continue;++eligible;U slot=a.slot[a.inv[id]/3];if(slot>=(U)oldcache&&slot<(U)(oldcache+n))sources[ns++]=id;}}
 __syncthreads();
 for(int j=t;j<512;j+=128){U d=0xffffffff;if(ns&&j<ns*64){U id=sources[j%ns],loc=a.inv[id];const U*adj=(const U*)(a.cache+(size_t)a.slot[loc/3]*4096+(loc%3)*1056+800);U v=adj[j/ns];if(v<N)d=a.inv[v]/3;}dest[j]=d;}
 __syncthreads();
 if(!t){nout=0;for(int j=0;j<ns*64&&nout<64;j++){U p=dest[j];if(p==0xffffffff||a.seen[p]==(U)a.s->epoch||a.prefetch_tag[p]==(U)a.s->epoch)continue;a.prefetch_tag[p]=a.s->epoch;result[nout++]=p;}a.s->ncache+=n;if(nout){out->best=partial[0];out->source=sources[0];out->source_count=ns;for(int j=0;j<ns;j++)out->sources[j]=sources[j];out->sequence=++*serial;}}
 __syncthreads();if(nout&&t<64){out->pages[t]=t<nout?result[t]:0xffffffff;__threadfence_system();}
}
