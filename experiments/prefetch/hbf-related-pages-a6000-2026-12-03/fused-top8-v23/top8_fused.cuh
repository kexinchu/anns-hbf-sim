#pragma once
// Exactly the first 8 unexpanded nodes of the partial top-BEAM, with unchanged
// distance/tie keys. New nodes can never enter this top8 if already pruned from
// its previous prefix. Expanded nodes are only in the old committed frontier.
__global__ void advance_top8_signal(Dev a,const int*offset,K*prefix8,unsigned long long*serial,FreshInfo*out){
 __shared__ K sk[128];__shared__ U sv[128],sources[8],dest[512],emit[64];
 __shared__ U table[1024],firstpos[1024],slots[512];
 using Scan=cub::BlockScan<int,128>;__shared__ typename Scan::TempStorage scan_temp;
 __shared__ int old_rank[8],new_key[8];
 __shared__ int oldcache,nemit;int t=threadIdx.x;
 if(!t){oldcache=a.s->ncache;nemit=0;}if(t<64)emit[t]=0xffffffff;__syncthreads();
 faiss::gpu::BlockSelect<K,U,true,faiss::gpu::Comparator<K>,32,4,128> q(0,0,sk,sv,8);
 int prior=*offset==0?SEARCH_BEAM:8;int n=prior+a.s->npage*3;int lim=n/128*128;
 for(int i=t;i<lim;i+=128){K k=i<prior?(*offset==0?a.front[i]:prefix8[i]):a.keys[SEARCH_BEAM+*offset*3+i-prior];if(i<prior&&*offset==0&&k&&a.expanded[ident(k)]==(U)a.s->epoch)k=0;q.add(k,0);}
 int i=lim+t;if(i<n){K k=i<prior?(*offset==0?a.front[i]:prefix8[i]):a.keys[SEARCH_BEAM+*offset*3+i-prior];if(i<prior&&*offset==0&&k&&a.expanded[ident(k)]==(U)a.s->epoch)k=0;q.addThreadQ(k,0);}
 q.reduce();__syncthreads();
 // old frontier is sorted. Every new key greater than a top8 key must
 // itself occur earlier in this top8 (new nodes are unexpanded this wave).
 // Thus global rank = count(old keys greater) + count(new-prefix keys greater)+1.
 // Binary search avoids serial random expanded[] reads for every old node.
 if(t<8){K k=sk[t];prefix8[t]=k;sources[t]=0xffffffff;int lo=0,hi=SEARCH_BEAM;while(lo<hi){int mid=(lo+hi)/2;if(a.front[mid]>k)lo=mid+1;else hi=mid;}old_rank[t]=lo;new_key[t]=k&&(lo==SEARCH_BEAM||a.front[lo]!=k);}
 __syncthreads();
 if(t<8&&sk[t]){int rank=old_rank[t]+1;for(int j=0;j<t;j++)rank+=new_key[j];U id=ident(sk[t]),slot=a.slot[a.inv[id]/3];if(rank<=SEARCH_BEAM&&slot>=oldcache&&slot<oldcache+a.s->npage)sources[t]=id;}
 __syncthreads();
 bool has_source=__syncthreads_or(t<8&&sources[t]!=0xffffffff);
 if(!has_source){if(!t)a.s->ncache+=a.s->npage;return;}
 for(int j=t;j<1024;j+=128){table[j]=0xffffffff;firstpos[j]=0xffffffff;}
 __syncthreads();
 // Round-robin graph neighbor positions across score-ranked sources. This is
 // fixed, query-legal ordering; no future page usefulness is consulted.
 for(int j=t;j<512;j+=128){U id=sources[j%8],page=0xffffffff;if(id!=0xffffffff){U loc=a.inv[id];const U*adj=(const U*)(a.cache+(size_t)a.slot[loc/3]*4096+(loc%3)*1056+800);U v=adj[j/8];if(v<N){U p=a.inv[v]/3;if(a.seen[p]!=(U)a.s->epoch)page=p;}}dest[j]=page;}
 __syncthreads();
 // Parallel first-occurrence dedup; retain exactly the old round-robin
 // packet order. Only the selected64 destinations acquire attempted tags.
 for(int j=t;j<512;j+=128){U p=dest[j],slot=0xffffffff;if(p!=0xffffffff&&a.prefetch_tag[p]!=(U)a.s->epoch){slot=(p*2654435761u)&1023;while(true){U found=atomicCAS(table+slot,0xffffffff,p);if(found==0xffffffff||found==p)break;slot=(slot+1)&1023;}atomicMin(firstpos+slot,(U)j);}slots[j]=slot;}
 __syncthreads();int valid[4],rank[4],total;
 #pragma unroll
 for(int k=0;k<4;k++){int j=t*4+k;U slot=slots[j];valid[k]=slot!=0xffffffff&&firstpos[slot]==(U)j;}
 Scan(scan_temp).ExclusiveSum(valid,rank,total);
 #pragma unroll
 for(int k=0;k<4;k++)if(valid[k]&&rank[k]<64){U p=dest[t*4+k];a.prefetch_tag[p]=a.s->epoch;emit[rank[k]]=p;}
 if(!t){nemit=min(64,total);a.s->ncache+=a.s->npage;}
 __syncthreads();
 // Empty extraction writes no mapped host signal. Ranking and page selection
 // execute inside the already-required post-score advance kernel.
 if(nemit){if(!t){U first=0xffffffff;for(int j=0;j<8;j++)if(sources[j]!=0xffffffff){first=sources[j];break;}out->best=sk[0];out->source=first;out->sequence=++*serial;}if(t<64){out->pages[t]=emit[t];__threadfence_system();}}
}
