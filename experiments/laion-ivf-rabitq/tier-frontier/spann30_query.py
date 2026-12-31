"""Run the GPU SPANN search and replay demanded HBF page ranges on LAION 30M."""
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np
from cuvs.common import Resources
from cuvs.neighbors import cagra

from spann30_media import demand_ms

HERE = Path(__file__).resolve().parent
PAGE = 4096
B = 4
K = 10
TILE = 64
LIMIT = 7 << 30
RECORD = np.dtype([("id","<u4"),("x","<f2",512)])


def api_time():
    return perf_counter_ns()/1e6


def write_csv(path, rows):
    tmp=path.with_suffix(".partial")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def head_edges(root, head_x):
    directory=root/"index/HeadIndex"
    raw=np.fromfile(directory/"graph.bin","<i4")
    graph=raw[2:].reshape(tuple(raw[:2]))
    assert len(graph)==len(head_x) and graph.max()<len(graph)
    parents,slots=np.where(graph < -1)
    if len(parents):
        # BKT encodes a tree leaf of identical vectors in the last graph slot.
        # Materialize it as a cycle through those heads, using their existing
        # edge back to the representative. All other search edges are preserved.
        tree=np.fromfile(directory/"tree.bin","<i4")
        start=2+int(tree[0])
        nodes=tree[start:].reshape(int(tree[start-1]),3)
        for parent,slot in zip(parents,slots):
            representative,first,last=nodes[-2-graph[parent,slot]]
            assert representative==parent and slot==graph.shape[1]-1 and first<0
            children=nodes[-first:last,0]
            assert len(children) and (head_x[children]==head_x[parent]).all()
            assert (graph[children,0]==parent).all()
            graph[parent,slot]=children[0]
            graph[children[:-1],0]=children[1:]
    return np.where(graph<0,np.arange(len(graph),dtype="i4")[:,None],graph).astype("u4")


class Search:
    def __init__(self,root,*,route_only=False,resident_fixture=False):
        self.resident_fixture=resident_fixture
        self.root=root
        directory=np.load(root/"directory.npz")
        self.ids=directory["heads"].astype("u4")
        self.counts=directory["counts"].astype("i4")
        self.offsets=directory["offsets"].astype("i4")
        self.heads=len(self.ids)
        assert np.array_equal(np.diff(self.offsets),(self.counts.astype("i8")*1028+4095)//4096)
        with (root/"index/SPTAGHeadVectors.bin").open("rb") as f:
            shape=np.fromfile(f,"<i4",2)
            assert tuple(shape)==(self.heads,512)
            self.head_x=np.fromfile(f,"<f4").reshape(-1,512).astype("f2")
        edges=head_edges(root,self.head_x)
        self.edges=cp.asarray(edges)
        self.hvec=cp.asarray(self.head_x)
        self.graph_data=self.hvec.astype("f4")
        self.resources=Resources(stream=cp.cuda.Stream.null.ptr)
        self.index=cagra.from_graph(self.edges,self.graph_data,resources=self.resources)
        module=cp.RawModule(code=(HERE/"spann30_query.cu").read_text(),options=("-std=c++17",))
        self.head_score,self.tile_top,self.list_top,self.batch_top=[module.get_function(k) for k in
                                      ("head_scores","tile_top","list_top","batch_top")]
        self.q=cp.empty((B,512),"f4")
        self.result=cp.empty((B,K),"i4")
        self.configs={}
        self.host=self.device=self.scan=None
        self.fd=None if route_only else os.open(root/"posting.f16.img",os.O_RDONLY)
        self.peak=0

    def configure(self,probes):
        width=max(K,probes)
        if width not in self.configs:
            params=cagra.SearchParams(max_queries=B,itopk_size=max(64,((width+31)//32)*32),search_width=2)
            self.configs[width]=(params,cp.empty((B,width),"u4"),cp.empty((B,width),"f4"))
        return self.configs[width]

    def route(self,queries,probes):
        width=max(K,probes)
        params,neighbors,dist=self.configure(probes)
        t=api_time()
        self.q.set(queries)
        cagra.search(params,self.index,self.q,width,neighbors=neighbors,distances=dist,resources=self.resources)
        self.head_score(((width+7)//8,B),(256,),(self.hvec,self.q,neighbors,np.int32(width),dist))
        order=cp.argsort(dist,axis=1)
        rank=cp.take_along_axis(neighbors,order,axis=1).get()
        scores=cp.take_along_axis(dist,order,axis=1).get()
        cap=scores[:,0:1]*1.8
        active=(scores[:,:probes] <= cap) | (cap<=.1)
        active &= self.counts[rank[:,:probes]]>0
        owner=np.broadcast_to(np.arange(B,dtype="i4")[:,None],(B,probes))[active]
        requested=rank[:,:probes][active]
        unique,inverse=np.unique(requested,return_inverse=True)
        lengths=self.counts[requested]
        tiles=np.cumsum((lengths+TILE-1)//TILE,dtype="i4")
        per_query=np.cumsum(active.sum(1),dtype="i4")
        headkeys=(scores[:,:K].copy().view("u4").astype("u8")<<32) | self.ids[rank[:,:K]]
        pages=self.offsets[unique+1]-self.offsets[unique]
        slots=np.cumsum(np.r_[0,pages],dtype="i4")[:-1]
        return dict(probes=probes, headkeys=headkeys,rank=rank,active=active,owner=owner,unique=unique,
                    inverse=inverse,counts=lengths,ends=tiles,per_query=per_query,pages=pages,
                    slots=slots,route_ms=api_time()-t)

    def fill(self,plans):
        unique=np.unique(np.concatenate([r["unique"] for r in plans]))
        starts=self.offsets[unique]
        lens=self.offsets[unique+1]-starts
        dest=np.cumsum(np.r_[0,lens],dtype="i4")
        size=int(dest[-1])*PAGE
        reserve=(128<<20) if self.resident_fixture else 0
        if self.device is None or self.device.size<size+reserve:
            self.host=self.device=self.scan=None
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            allocated=((size+reserve+(16<<20)-1)//(16<<20))*(16<<20)
            free,total=cp.cuda.runtime.memGetInfo()
            buffers=1 if self.resident_fixture else 2
            if total-free+buffers*allocated+(128<<20)>LIMIT:
                raise MemoryError(f"Staging {size} bytes would exceed budget")
            self.device=cp.empty(allocated,"u1")
            if not self.resident_fixture:
                self.scan=cp.empty(allocated,"u1")
            self.host=np.frombuffer(cp.cuda.alloc_pinned_memory(allocated),"u1")
        for src,count,slot in zip(starts,lens,dest):
            a=int(slot)*PAGE
            n=int(count)*PAGE
            got=os.preadv(self.fd,[self.host[a:a+n]],int(src)*PAGE)
            if got!=n: raise IOError("incomplete posting payload")
        self.device[:size].set(self.host[:size])
        cp.cuda.Stream.null.synchronize()
        return unique,dest

    def score(self,plan,unique,dest):
        # Restage only this configuration's delivered pages in a compact receive buffer.
        # This replaces fixture I/O, ends before timing, and avoids scoring postings left
        # warm in the previous configuration's execution buffer.
        source=dest[np.searchsorted(unique,plan["unique"])]
        if self.resident_fixture:
            slots=source
            payload=self.device
        else:
            slots=plan["slots"]
            payload=self.scan
            for src,dst,pages in zip(source,slots,plan["pages"]):
                cp.cuda.runtime.memcpyAsync(self.scan.data.ptr+int(dst)*PAGE,
                    self.device.data.ptr+int(src)*PAGE,int(pages)*PAGE,
                    cp.cuda.runtime.memcpyDeviceToDevice,cp.cuda.Stream.null.ptr)
            cp.cuda.Stream.null.synchronize()
        t=api_time()
        meta=np.empty((len(plan["counts"]),4),"i4")
        meta[:,0]=slots[plan["inverse"]]
        meta[:,1]=plan["counts"]
        meta[:,2]=plan["owner"]
        meta[:,3]=0
        gpu_meta=cp.asarray(meta)
        tile_ends=cp.asarray(plan["ends"])
        q_ends=cp.asarray(plan["per_query"])
        heads=cp.asarray(plan["headkeys"])
        ntiles=int(plan["ends"][-1]) if len(meta) else 0
        group=cp.empty((len(meta),K),"u8")
        if ntiles:
            partial=cp.empty((ntiles,K),"u8")
            self.tile_top((ntiles,),(256,),(payload,self.q,gpu_meta,tile_ends,np.int32(len(meta)),partial))
            self.list_top((len(meta),),(128,),(partial,tile_ends,group))
        self.batch_top((B,),(128,),(group,q_ends,heads,self.result))
        ans=self.result.get()
        elapsed=api_time()-t
        free,total=cp.cuda.runtime.memGetInfo()
        self.peak=max(self.peak,total-free)
        if self.peak>LIMIT: raise RuntimeError(f"Peak VRAM = {self.peak} bytes")
        return ans,elapsed

    def audit(self,q,plan,unique,dest,answer):
        requests=plan["unique"][plan["inverse"]]
        m={int(h):int(s)*PAGE for h,s in zip(unique,dest)}
        for b in range(B):
            best=plan["headkeys"][b].astype("u4")
            vec=self.head_x[plan["rank"][b,:K]].astype("f8")
            d=((vec-q[b])**2).sum(1)
            for h in requests[plan["owner"]==b]:
                r=np.frombuffer(self.host,RECORD,int(self.counts[h]),m[int(h)])
                delta=r['x'].astype('f8')-q[b]
                # Any vector outside a list's exact top ten cannot enter the union top ten.
                scores=np.einsum("ij,ij->i",delta,delta)
                cut=np.lexsort((r['id'],scores))[:K]
                best=np.r_[best,r['id'][cut]]
                d=np.r_[d,scores[cut]]
            order=np.lexsort((best,d))
            keys=list(dict.fromkeys(best[order]))[:K]
            if set(keys)!=set(answer[b]):
                vals=dict(zip(best,d))
                assert max(vals[i] for i in answer[b])<=vals[keys[-1]]+2e-6

    def __del__(self):
        if getattr(self,"fd",None) is not None: os.close(self.fd)


def main(a):
    rawq=np.load("build/laion-ivf/graph-v1/query.npy")[:a.n]
    truth=np.load(f"build/laion-ivf/scale/data/{a.scale}m.gt.npy")[256:256+a.n]
    root=Path(a.root)
    output=root/a.output
    output.mkdir(exist_ok=True,parents=True)
    search=Search(root)
    knobs=a.probes
    # Compile kernels and exercise every planned query configuration before timing it.
    for p in knobs:
        warm=search.route(rawq[:B],p)
        u,d=search.fill([warm])
        search.score(warm,u,d)
    rng=np.random.default_rng(30047)
    by_p={p:[] for p in knobs}
    saved=[]
    for rep in range(a.repeat):
        for i,lo in enumerate(rng.permutation(np.arange(0,a.n,B))):
            queries=rawq[lo:lo+B]
            plans=[search.route(queries,int(p)) for p in rng.permutation(knobs)]
            u,d=search.fill(plans)
            for plan in plans:
                p=plan["probes"]
                answers,score_ms=search.score(plan,u,d)
                if i==0: search.audit(queries,plan,u,d,answers)
                assert (np.diff(np.sort(answers,axis=1),axis=1)!=0).all()
                uniq=plan["unique"]
                wait=demand_ms(search.offsets[uniq],search.offsets[uniq+1]) if len(uniq) else 0.
                hits=(answers[:,:,None]==truth[lo:lo+B,None,:]).any(1).sum()
                by_p[p].append((rep,int(lo),hits,plan["route_ms"],score_ms,wait,int(plan["pages"].sum()),
                                int(bool(len(uniq))),len(plan["owner"]),int(plan["counts"].sum())))
                saved.append((rep,int(lo),p,answers,plan["rank"],uniq,plan["active"]))
            if i%32==0:print("rep",rep,"batches",i+1,"/",len(rawq)//B,flush=True)
        for p in knobs:
            current=np.asarray(by_p[p][-a.n//B:])
            recall=current[:,2].sum()/(a.n*K)
            qps=a.n*1000/current[:,3:6].sum()
            print(f"pass={rep+1} lists={p} recall={recall:.6f} qps={qps:.1f}",flush=True)
    save_results(output,by_p,saved,a.n,a.repeat,search.peak)


def save_results(output,by_p,saved,n,repeat,peak):
    rows=[]
    for p,data in by_p.items():
        data=np.asarray(sorted(data))
        ordered=sorted((v for v in saved if v[2]==p),key=lambda x:x[:2])
        continuous=np.cumsum([0]+[len(v[5]) for v in ordered])
        np.savez_compressed(output/f"p{p}.npz",data=data,columns=["rep","query_index","hits","route_ms","score_ms",
                            "wait_ms","physical_pages","rounds","posting_lists","rows_scored"],
                            answers=np.concatenate([v[3] for v in ordered]),selected_heads=np.concatenate([v[4] for v in ordered]),
                            page_lists=np.concatenate([v[5] for v in ordered]),offsets=continuous,
                            active=np.concatenate([v[6] for v in ordered]))
        gpu=data[:,3]+data[:,4]
        service=gpu+data[:,5]
        rows.append(dict(setting=f"lists={p}",recall=data[:,2].sum()/(n*repeat*K),
                    qps=1000*n*repeat/service.sum(),pages_q=data[:,6].mean()/B,rounds=data[:,7].mean(),
                    wait_ms=data[:,5].mean(),gpu_ms=gpu.mean(),mean_ms=service.mean(),p99_ms=np.percentile(service,99),
                    route_ms=data[:,3].mean(),score_ms=data[:,4].mean(),peak_gib=peak/(1<<30),
                    queries=n,repeat=repeat))
    write_csv(output/"frontier.csv",rows)
    print(json.dumps(rows,indent=1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scale",type=int,default=30)
    p.add_argument("--root",default="build/tier30/spann")
    p.add_argument("--output",default=".")
    p.add_argument("--n",type=int,default=1024)
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--probes",nargs="+",type=int,default=[4,8,16,24,32,48,64,96,128])
    args=p.parse_args()
    assert args.n%B==0 and 0<args.n<=1024
    main(args)
