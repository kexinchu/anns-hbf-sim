#pragma once
// 0 none; 1 legacy per-anchor1; 2/3 global edge votes32/128;
// 4/5 query-parent-rank weighted votes32/128; 6 early weighted128;
// 7 scaled weighted min(128,ceil(demand/8)), rounded down to32, no seed prefetch.
__device__ int policy_budget(Dev a){
 int r=a.s->extra;
 if(a.s->done||!a.s->ndemand)return 0;
 if(r==6&&a.s->round>2)return 0;
 if(r==7){if(a.s->round==0)return 0;return min(128,(a.s->ndemand/8)/32*32);}
 return (r==2||r==4)?32:128;
}
__global__ void reset_policy(Dev a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i==0)a.s->nvote=0;
 if(i<a.s->ndemand)a.anchor_weight[a.pages[i]]=a.s->round==0?1:0;
}
__global__ void rank_anchor_weight(Dev a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(a.s->round==0||!policy_budget(a)||i>=a.s->nchosen*64)return;
 U id=a.chosen[i/64],p=a.inv[id]/3,r=a.inv[id]%3;
 U v=((U*)(a.cache+(size_t)a.slot[p]*4096+r*1056+800))[i%64];
 atomicMax(a.anchor_weight+a.inv[v]/3,U(64-i/64));
}
__global__ void policy_votes(Dev a){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(!policy_budget(a)||i>=a.s->ndemand*32)return;
 U anchor=a.pages[i/32],dest=a.dir[(size_t)anchor*32+i%32];
 if(dest==0xffffffff||a.seen[dest]==(U)a.s->epoch)return;
 U weight=a.counts[(size_t)anchor*32+i%32];
 if(a.s->extra>=4)weight*=a.anchor_weight[anchor];
 if(!weight)return;
 U ver=(U(a.s->epoch)<<12)|U(a.s->round);K old=a.votes[dest],prior;
 do{prior=old;K next=(K(ver)<<32)|U((U(prior>>32)==ver?U(prior):0)+weight);old=atomicCAS(a.votes+dest,prior,next);}while(old!=prior);
 if(U(prior>>32)!=ver){int j=atomicAdd(&a.s->nvote,1);if(j<MAXV)a.vtouch[j]=dest;else atomicExch(&a.s->error,9);}
}
__global__ void policy_shards(Dev a,K*out){
 int k=policy_budget(a);if(!k)return;
 int lo=(long long)a.s->nvote*blockIdx.x/gridDim.x,hi=(long long)a.s->nvote*(blockIdx.x+1)/gridDim.x;
 select_top(a.vkeys+lo,hi-lo,out+blockIdx.x*128,k);
}
__global__ void policy_merge(Dev a,K*in){
 int k=policy_budget(a);if(!k)return;
 // Each shard writes k items at stride128. Compact into an independent buffer
 // is unnecessary: select directly from all32*k valid positions in parallel.
 __shared__ K packed[4096];
 for(int i=threadIdx.x;i<32*k;i+=128)packed[i]=in[(i/k)*128+i%k];
 __syncthreads();select_top(packed,32*k,a.pkeys,k);
}
__global__ void policy_append(Dev a,U*pref){
 int i=threadIdx.x,k=policy_budget(a);if(i>=k)return;
 K key=a.pkeys[i];if(!key)return;U p=ident(key);
 if(atomicExch(a.seen+p,U(a.s->epoch))!=(U)a.s->epoch){pref[p]=a.s->epoch;int j=atomicAdd(&a.s->npage,1);if(j<MAXP)a.pages[j]=p;else atomicExch(&a.s->error,10);}
}
// Cheap query-directed candidate generation from the top1/top4 chosen parents.
__global__ void mark_demand_epoch(Dev a){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<a.s->ndemand)a.anchor_weight[a.pages[i]]=(U(a.s->epoch)<<12)|U(a.s->round);}
__global__ void top_parent_prefetch(Dev a,U*pref,int parents){
 // A single256-thread block covers all64/256 sources. No thread-local return
 // before the barrier: all choices observe the identical demand/cache snapshot.
 if(a.s->round==0||a.s->done)return;
 if(a.s->extra==10){bool useful=false;for(int j=0;j<10;j++)if(a.front[j]&&a.s->nchosen&&ident(a.front[j])==a.chosen[0])useful=true;if(!useful)return;}
 int i=threadIdx.x;
 if(i<min(parents,a.s->nchosen)*64){
  U id=a.chosen[i/64],p=a.inv[id]/3,r=a.inv[id]%3;
  U v=((U*)(a.cache+(size_t)a.slot[p]*4096+r*1056+800))[i%64],anchor=a.inv[v]/3;
  U ver=(U(a.s->epoch)<<12)|U(a.s->round);
  if(a.anchor_weight[anchor]==ver){
   for(int j=0;j<32;j++){U dest=a.dir[(size_t)anchor*32+j];if(dest==0xffffffff||a.seen[dest]==(U)a.s->epoch)continue;
    U history=atomicAdd(a.prefetch_round+dest,0u);
    if(a.s->nonblocking && (history>>12)==(U)a.s->epoch && history!=ver)continue;
    // Publish epoch and round together; never expose an epoch paired with an old round.
    if(atomicExch(a.prefetch_round+dest,ver)!=ver){pref[dest]=a.s->epoch;int at=atomicAdd(&a.s->npage,1);if(at<MAXP)a.pages[at]=dest;else atomicExch(&a.s->error,11);}break;
   }
  }
 }
 __syncthreads();
 int at=a.s->ndemand+i;if(!a.s->nonblocking&&at<a.s->npage&&at<MAXP)a.seen[a.pages[at]]=a.s->epoch;
}
// v16: cheap query-progress gate and deferred-frontier lookahead.
// All inputs are committed frontier scores and already cached neighbor lists.
__global__ void deferred_prefetch(Dev a,U*pref){
 if(a.s->round==0||a.s->done)return;
 __shared__ U parent;
 if(threadIdx.x==0){parent=0xffffffff;for(int j=0;j<a.s->beam;j++){
  K k=a.front[j];if(k&&a.expanded[ident(k)]!=(U)a.s->epoch){parent=ident(k);break;}
 }}
 __syncthreads();
 int i=threadIdx.x;if(parent==0xffffffff||i>=64)return;
 U p=a.inv[parent]/3,r=a.inv[parent]%3;
 U v=((U*)(a.cache+(size_t)a.slot[p]*4096+r*1056+800))[i];U dest=a.inv[v]/3;
 if(a.seen[dest]==(U)a.s->epoch)return;
 U ver=(U(a.s->epoch)<<12)|U(a.s->round),history=atomicAdd(a.prefetch_round+dest,0u);
 if((history>>12)==(U)a.s->epoch&&history!=ver)return;
 if(atomicExch(a.prefetch_round+dest,ver)!=ver){pref[dest]=a.s->epoch;int at=atomicAdd(&a.s->npage,1);if(at<MAXP)a.pages[at]=dest;else atomicExch(&a.s->error,11);}
}

// Shared vote buffers are query-private; only immutable graph metadata is shared.
static void enqueue_policy(Dev a,U*pref,int policy,cudaStream_t st){
 if(!policy)return;
 if(policy==11){deferred_prefetch<<<1,256,0,st>>>(a,pref);return;}
 if(policy>=8){top_parent_prefetch<<<1,256,0,st>>>(a,pref,policy==9?4:1);return;}
 if(policy==1){related_per_anchor<<<32,128,0,st>>>(a,pref);mark_extras<<<256,128,0,st>>>(a);return;}
 reset_policy<<<256,128,0,st>>>(a);
 if(policy>=4)rank_anchor_weight<<<32,128,0,st>>>(a);
 policy_votes<<<1024,128,0,st>>>(a);
 vote_keys<<<4096,128,0,st>>>(a);
 // vtouch is no longer used after vote_keys: use its allocation as4096 K scratch.
 policy_shards<<<32,128,0,st>>>(a,(K*)a.vtouch);
 policy_merge<<<1,128,0,st>>>(a,(K*)a.vtouch);
 policy_append<<<1,128,0,st>>>(a,pref);
}
