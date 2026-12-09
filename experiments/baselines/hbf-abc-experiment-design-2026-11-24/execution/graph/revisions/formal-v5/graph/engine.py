"""A/B/C graph generators, actual dependent read -> GPU -> next read.

NumPy is a CPU correctness backend. CuPy uses the same explicit semantics with
GPU distances, dedup, frontier and expansion decisions. This first implementation
is a correctness instrument, NOT a strongest-kernel performance baseline.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import time
import numpy as np


@dataclass
class Read:
    kind: str
    ids: np.ndarray
    reason: str
    dependency: int


class Engine:
    def __init__(self,assets,backend='cpu',beam=768,width=4,rerank=128,
                 probes=512,local_steps=16,router_beam=1024):
        self.a=assets; self.xp=np if backend=='cpu' else __import__('cupy')
        self.backend=backend;self.beam=beam;self.width=width;self.rerank=rerank
        self.probes=probes;self.local_steps=local_steps;self.router_beam=router_beam
        xp=self.xp
        self.labels=xp.asarray(assets.labels);self.centers=xp.asarray(assets.centers)
        self.region_order=xp.asarray(assets.order);self.region_offsets=xp.asarray(assets.offsets)
        self.pivots=xp.asarray(assets.pivots);self.centroid=xp.asarray(assets.centroid)
        self.router=None if assets.router_graph is None else xp.asarray(assets.router_graph)
        self.phases=[];self.transfers=[];self.feedback_transfers=[];self.max_live_search_bytes=0
        self.window_routes=[];self.native_router=None;self.route_history=[]
        self.payload_cache={};self.cache_valid={}
        if backend=='gpu':
            self.pinned_stage=xp.cuda.alloc_pinned_memory(64*1024**2)
            module=xp.RawModule(code=r'''
            extern "C" __global__ void lut_kernel(const float*q,const float*mean,
              const float*p,const int*chunks,float*out,int M,int D){
              int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=M*256)return;
              int m=i/256,c=i%256;float sum=0;
              for(int d=chunks[m];d<chunks[m+1];d++){
                float z=(q[d]-mean[d])-p[c*D+d];sum+=z*z;
              }out[i]=sum;
            }
            extern "C" __global__ void score_kernel(const float*lut,const unsigned char*codes,
              float*out,int N,int M){
              int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
              if(i>=N)return;float z=0;
              for(int m=lane;m<M;m+=32)z+=lut[m*256+codes[(long long)i*M+m]];
              for(int s=16;s;s/=2)z+=__shfl_down_sync(0xffffffff,z,s);
              if(!lane)out[i]=z;
            }''',options=('--fmad=false',))
            self.lut_kernel=module.get_function('lut_kernel');self.score_kernel=module.get_function('score_kernel')
            self.chunks=xp.asarray(assets.chunks,dtype=xp.int32)

    def enable_payload_cache(self,organization):
        """Fully budgeted addressable slots, lazy population, initially invalid.

        Codes+R64 adjacency fit the selected 8 GiB point. Raw vectors use only
        same-barrier union sharing in the runner, not an unbounded hidden cache.
        """
        xp=self.xp;a=self.a
        kinds=['codes'] if organization=='A' else ['codes','adj']
        for kind in kinds:
            columns=a.codes.shape[1] if kind=='codes' else a.degree+1
            self.payload_cache[kind]=xp.empty((a.n,columns),xp.uint8 if kind=='codes' else xp.uint32)
            self.cache_valid[kind]=xp.zeros(a.n,xp.bool_)

    def enable_native_router(self,index_path=None,mode='graph'):
        if self.backend!='gpu':return
        self.router_mode=mode
        if mode=='centroid':
            self.native_router=True  # exact resident centroid control, no graph index
            return
        from cuvs.neighbors import cagra
        from pathlib import Path
        self.cagra=cagra
        if index_path is not None and Path(index_path).exists():self.native_router=cagra.load(str(index_path))
        else:
            self.native_router=cagra.build(cagra.IndexParams(metric='sqeuclidean',intermediate_graph_degree=64,
                graph_degree=32,build_algo='nn_descent'),self.centers)
            if index_path is not None:cagra.save(str(index_path),self.native_router)
        self.centroid_graph=self.xp.asarray(self.native_router.graph)
        self.xp.cuda.runtime.deviceSynchronize()

    def route_window(self,queries):
        if self.native_router is None:return
        dq=self.upload(np.asarray(queries,np.float32))
        with self.phase('A_'+self.router_mode+'_batch_route'):
            if self.router_mode=='centroid':
                handle=self.xp.cuda.device.get_cublas_handle()
                self.xp.cuda.cublas.setMathMode(handle,self.xp.cuda.cublas.CUBLAS_DEFAULT_MATH)
                distances=self.xp.sum(dq*dq,axis=1)[:,None]+self.xp.sum(self.centers*self.centers,axis=1)[None,:]-2*(dq@self.centers.T)
                routes=self.xp.argsort(distances,axis=1)[:,:self.probes]
            else:
                native_k=min(1024,self.probes)
                dd,ii=self.cagra.search(self.cagra.SearchParams(itopk_size=min(1024,max(self.router_beam,native_k)),
                    search_width=self.width,algo='multi_cta'),self.native_router,dq,native_k)
                dd=self.xp.asarray(dd);ii=self.xp.asarray(ii)
                # cuVS candidates can be unsorted. Small per-row deterministic sort.
                if self.router_mode=='graph' and self.probes>1024:
                    selected=[]
                    for q in range(len(queries)):
                        candidates=ii[q].astype(self.xp.int64)
                        while len(candidates)<self.probes:
                            more=self.xp.unique(self.xp.concatenate((candidates,self.centroid_graph[candidates].ravel())))
                            if len(more)==len(candidates):raise RuntimeError('centroid graph cannot reach requested probe count')
                            candidates=more.astype(self.xp.int64)
                        delta=self.centers[candidates]-dq[q]
                        scores=self.xp.sum(delta*delta,axis=1,dtype=self.xp.float32)
                        selected.append(self.top(candidates,scores,self.probes)[0])
                    routes=self.xp.stack(selected)
                else:routes=self.xp.stack([self.top(ii[q].astype(self.xp.int64),dd[q],self.probes)[0] for q in range(len(queries))])
        self.window_route_phase=len(self.phases)
        self.window_routes=[routes[q] for q in range(len(queries))]
        self.route_history.extend(self.host(routes))

    def host(self,x):
        if self.backend=='cpu':return np.asarray(x)
        self.xp.cuda.nvtx.RangePush('GRAPH_FUNCTIONAL_D2H')
        b=self.xp.cuda.Event();e=self.xp.cuda.Event();b.record()
        out=self.xp.asnumpy(x);e.record();e.synchronize()
        self.xp.cuda.nvtx.RangePop()
        self.feedback_transfers.append(dict(bytes=int(out.nbytes),pci_d2h_ms=float(self.xp.cuda.get_elapsed_time(b,e))))
        return out

    def upload(self,x):
        """Functional host->GPU delivery; measured separately, never HBF compute."""
        if self.backend=='cpu':return np.asarray(x)
        if isinstance(x,self.xp.ndarray):return x
        x=np.ascontiguousarray(x)
        out=self.xp.empty(x.shape,x.dtype);flat=x.ravel();dest=out.ravel()
        chunk=64*1024**2//x.dtype.itemsize;ms=0.
        self.xp.cuda.nvtx.RangePush('GRAPH_FUNCTIONAL_H2D')
        for lo in range(0,len(flat),chunk):
            hi=min(lo+chunk,len(flat));staged=np.frombuffer(self.pinned_stage,dtype=x.dtype,count=hi-lo)
            np.copyto(staged,flat[lo:hi])
            b=self.xp.cuda.Event();e=self.xp.cuda.Event();b.record()
            dest[lo:hi].set(staged);e.record();e.synchronize()
            ms+=float(self.xp.cuda.get_elapsed_time(b,e))
        self.xp.cuda.nvtx.RangePop()
        self.transfers.append(dict(bytes=int(out.nbytes),pci_h2d_ms=ms))
        return out

    def region_ids(self,region):
        # The directory is declared resident; CPU reads its scalar bounds only
        # to launch the GPU slice. Full member IDs come from the GPU directory.
        lo,hi=self.a.offsets[int(region):int(region)+2]
        with self.phase('resident_region_directory'):
            ids=self.region_order[int(lo):int(hi)].astype(self.xp.int64)
        return ids

    @contextmanager
    def phase(self,name):
        wall=time.perf_counter_ns()
        if self.backend=='gpu':
            self.xp.cuda.nvtx.RangePush('GRAPH_COMPUTE:'+name)
            b=self.xp.cuda.Event();e=self.xp.cuda.Event();b.record()
        yield
        if self.backend=='gpu':
            e.record();e.synchronize();ms=float(self.xp.cuda.get_elapsed_time(b,e))
            self.xp.cuda.nvtx.RangePop()
        else: ms=None
        self.phases.append(dict(name=name,gpu_ms=ms,host_ns=time.perf_counter_ns()-wall))

    def top(self,ids,dist,limit):
        xp=self.xp
        if len(ids)>limit*4:
            threshold=xp.partition(dist,limit-1)[limit-1]
            keep=dist<=threshold;ids,dist=ids[keep],dist[keep]
        keys=(ids,dist) if self.backend=='cpu' else xp.stack((ids.astype(xp.float64),dist.astype(xp.float64)))
        ix=xp.lexsort(keys)[:limit]
        return ids[ix],dist[ix]

    def lut(self,q):
        xp=self.xp;rows=[]
        if self.backend=='gpu':
            M=len(self.a.chunks)-1;out=xp.empty((M,256),xp.float32)
            self.lut_kernel(((M*256+255)//256,),(256,),(q,self.centroid,self.pivots,self.chunks,out,np.int32(M),np.int32(self.a.d)))
            return out
        for lo,hi in zip(self.a.chunks[:-1],self.a.chunks[1:]):
            diff=(q[lo:hi]-self.centroid[lo:hi])-self.pivots[:,lo:hi]
            rows.append(xp.sum(diff*diff,axis=1,dtype=xp.float32))
        return xp.stack(rows)

    def score(self,lut,codes):
        xp=self.xp
        if self.backend=='gpu':
            out=xp.empty(len(codes),xp.float32)
            if len(codes):self.score_kernel(((len(codes)+3)//4,),(128,),(lut,codes,out,np.int32(len(codes)),np.int32(codes.shape[1])))
            return out
        # Bounded intermediate: code chunks are 256 columns; inputs are region-sized.
        return xp.sum(lut[xp.arange(codes.shape[1])[None,:],codes],axis=1,dtype=xp.float32)

    def query(self,q,organization):
        if organization=='A': return self.a_query(q)
        if organization in ('B','C'):return self.graph_query(q,organization)
        raise ValueError(organization)

    def finish(self,q,ids,dist):
        xp=self.xp
        with self.phase('select_rerank'):
            ids,dist=self.top(ids,dist,self.rerank)
        hids=self.host(ids).astype(np.int64)
        raw=yield Read('raw',hids,'terminal exact FP32 rerank',len(self.phases))
        x=self.upload(raw)
        with self.phase('exact_rerank'):
            delta=x-q
            exact=xp.sum(delta*delta,axis=1,dtype=xp.float32)
            ans,dd=self.top(ids,exact,10)
        return dict(ids=self.host(ans),distances=self.host(dd))

    def a_query(self,query):
        xp=self.xp;a=self.a
        if self.router is None and not self.window_routes:raise ValueError('A requires centroid router graph')
        q=self.upload(np.asarray(query,np.float32))
        with self.phase('A_graph_route'):
            lut=self.lut(q)
            if self.window_routes:
                route_ids=self.window_routes.pop(0)
            else:
                seen=xp.zeros(len(a.centers),dtype=xp.bool_);expanded=xp.zeros_like(seen)
                ids=xp.array([0],dtype=xp.int64);seen[ids]=True
                dist=xp.sum((self.centers[ids]-q)**2,axis=1)
                for _ in range(len(a.centers)):
                    avail=ids[~expanded[ids]][:self.width]
                    if not len(avail):break
                    expanded[avail]=True;new=xp.unique(self.router[avail].ravel()).astype(xp.int64)
                    new=new[~seen[new]];seen[new]=True
                    dd=xp.sum((self.centers[new]-q)**2,axis=1)
                    ids,dist=self.top(xp.concatenate((ids,new)),xp.concatenate((dist,dd)),max(self.router_beam,self.probes))
                route_ids=ids[:self.probes]
            best=xp.empty(0,xp.int64);bd=xp.empty(0,xp.float32)
        routes=self.host(route_ids).astype(np.int64)
        # Region order is fixed once routing finishes. Tile boundaries are NOT
        # newly discovered algorithm dependencies; every address is legal now.
        known_dependency=getattr(self,'window_route_phase',len(self.phases))
        with self.phase('A_all_region_addresses'):
            parts=[self.region_order[int(a.offsets[r]):int(a.offsets[r+1])] for r in routes]
            dids=xp.concatenate(parts).astype(xp.int64)
        hids=self.host(dids)
        for lo in range(0,len(hids),32768):
            tile=hids[lo:lo+32768]
            codes=yield Read('codes',tile,'A known region stream',known_dependency)
            dc=self.upload(codes)
            with self.phase('A_code_scan_merge'):
                ii=dids[lo:lo+32768];dd=self.score(lut,dc)
                best,bd=self.top(xp.concatenate((best,ii)),xp.concatenate((bd,dd)),self.rerank)
        return (yield from self.finish(q,best,bd))

    def graph_query(self,query,org):
        xp=self.xp;a=self.a
        q=self.upload(np.asarray(query,np.float32))
        with self.phase('graph_init'):
            lut=self.lut(q)
            seen=xp.zeros(a.n,xp.bool_);expanded=xp.zeros(a.n,xp.bool_)
            ids=xp.array([a.entry],xp.int64);seen[ids]=True
            dist=xp.zeros(1,xp.float32)
            # 2 bitmaps/query are explicitly charged. No CPU unbounded frontier.
            self.max_live_search_bytes=max(self.max_live_search_bytes,2*a.n+lut.nbytes+self.beam*32)
        entry=yield Read('codes',np.array([a.entry],np.int64),'entry scoring',len(self.phases))
        dc=self.upload(entry)
        with self.phase('entry_score'):dist=self.score(lut,dc)
        count=0
        while True:
            with self.phase('select_expansion'):
                avail=ids[~expanded[ids]][:self.width if org=='C' else 1]
            if not len(avail):break
            if org=='C':
                selected=self.host(avail).astype(np.int64)
                adj=yield Read('adj',selected,'C frontier wave adjacency',len(self.phases))
                rows=self.upload(adj)
                with self.phase('C_discover_ids'):
                    expanded[avail]=True
                    edges=rows[:,1:];mask=xp.arange(a.degree)[None,:]<rows[:,:1]
                    new=xp.unique(edges[mask]).astype(xp.int64);new=new[~seen[new]]
                    seen[new]=True
                if len(new):
                    hnew=self.host(new).astype(np.int64)
                    codes=yield Read('codes',hnew,'C newly discovered neighbor codes',len(self.phases))
                    dc=self.upload(codes)
                    with self.phase('C_score_merge'):
                        nd=self.score(lut,dc)
                        ids,dist=self.top(xp.concatenate((ids,new)),xp.concatenate((dist,nd)),self.beam)
                count+=len(selected)
            else:
                with self.phase('B_select_region'):
                    region_dev=self.labels[avail[0]]
                region=int(self.host(region_dev))
                member=self.region_ids(region);members=self.host(member)
                # Full local package; both arrays must arrive before local search.
                rc,ra=yield Read('region',members,'B same-known-time codes+adjacency package including all exits',len(self.phases))
                dc=self.upload(rc)
                rows=self.upload(ra)
                with self.phase('B_local_progress'):
                    order=xp.argsort(member);sorted_ids=member[order]
                    codes=dc
                    exits=[]
                    for _ in range(self.local_steps):
                        local=ids[(~expanded[ids])&(self.labels[ids]==region)][:self.width]
                        if not len(local):break
                        expanded[local]=True;rowpos=order[xp.searchsorted(sorted_ids,local)]
                        selected_rows=rows[rowpos]
                        mask=xp.arange(a.degree)[None,:]<selected_rows[:,:1]
                        new=xp.unique(selected_rows[:,1:][mask]).astype(xp.int64)
                        new=new[~seen[new]];seen[new]=True
                        inlocal=self.labels[new]==region;inside=new[inlocal];outside=new[~inlocal]
                        if len(outside):exits.append(outside)
                        if len(inside):
                            pp=order[xp.searchsorted(sorted_ids,inside)]
                            nd=self.score(lut,codes[pp])
                            ids,dist=self.top(xp.concatenate((ids,inside)),xp.concatenate((dist,nd)),self.beam)
                        count+=len(local)
                    new=xp.concatenate(exits) if exits else xp.empty(0,xp.int64)
                    # No outgoing edge is deleted. External IDs are unscored,
                    # retained until codes arrive; global frontier stays live.
                if len(new):
                    codes=yield Read('codes',self.host(new).astype(np.int64),'B exit codes after local progress',len(self.phases))
                    dc=self.upload(codes)
                    with self.phase('B_exit_score_merge'):
                        nd=self.score(lut,dc)
                        ids,dist=self.top(xp.concatenate((ids,new)),xp.concatenate((dist,nd)),self.beam)
                del rc,ra
            if count>a.n:raise RuntimeError('expanded more than N distinct nodes')
        result=yield from self.finish(q,ids,dist)
        result['expanded']=count
        return result
