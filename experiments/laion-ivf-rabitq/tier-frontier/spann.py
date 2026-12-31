"""Search the 1M official SPANN postings using either the official graph on GPU or exact head routing.

The graph path needs cuVS 26.06 (cagra.from_graph), CuPy and the compatible CUDA
runtime. In both cases every ready posting is fetched into the staged FP16 image.
"""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import cupy as cp
import numpy as np

from spann_index import PAGE, RECORD, ROOT, INDEX
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scale256/stream30"))
import media

BATCH = 4
RATIO = 1.8


def elapsed(fn, repeats):
    a, b = cp.cuda.Event(), cp.cuda.Event()
    samples, wall = [], []
    for _ in range(repeats):
        start=perf_counter_ns()
        a.record()
        value = fn()
        b.record()
        b.synchronize()
        wall.append((perf_counter_ns()-start)/1e6)
        samples.append(cp.cuda.get_elapsed_time(a, b))
    return value, np.array(samples), np.array(wall)


def audit(q, head_x, head_ids, heads, page_counts, image, offsets, lengths, got):
    ids = list(head_ids[heads[:10]])
    deltas = head_x[heads[:10]].astype("f4") - q
    distances = list((deltas*deltas).sum(axis=1))
    for h, num in zip(heads,page_counts):
        if num:
            rows = np.frombuffer(image, RECORD, int(lengths[h]), offset=int(offsets[h])*PAGE)
            ids.extend(rows["id"])
            delta = rows["x"].astype("f4") - q
            distances.extend((delta*delta).sum(axis=1))
    ordered = np.lexsort((ids, distances))
    ref = list(dict.fromkeys(np.asarray(ids)[ordered]))[:10]
    assert set(ref)==set(got), (ref, got)


def run(args):
    raw = cp.RawModule(code=(HERE/"spann.cu").read_text(),options=("-std=c++17",))
    rate, desc, scan, merge = [raw.get_function(n) for n in ("rate_heads","descriptors","scan_list","merge")]
    directory = np.load(ROOT/"directory.npz")
    heads, offsets, counts = (directory[s] for s in ("heads","offsets","counts"))
    with (INDEX/"SPTAGHeadVectors.bin").open("rb") as f:
        n, d = np.fromfile(f, "<i4", 2)
        head_x = np.fromfile(f, "<f4").reshape(n,d).astype("f2")
    assert n==len(heads) and d==512
    output = ROOT if args.router=="exhaustive" else ROOT/"graph-head"
    if args.trial is not None:
        output=output / f"trial{args.trial}"
    output.mkdir(exist_ok=True,parents=True)
    length, base_ids, hvec = cp.asarray(counts), cp.asarray(heads), cp.asarray(head_x)
    if args.router=="graph":
        from cuvs.common import Resources
        from cuvs.neighbors import cagra
        graph_file=np.fromfile(INDEX/"HeadIndex/graph.bin",dtype="<i4")
        graph=graph_file[2:].reshape(tuple(graph_file[:2]))
        assert len(graph)==n and graph.min()==-1 and graph.max()<n
        # SPTAG stores variable degree as -1 padding. Self-loops preserve its topology.
        edges=cp.asarray(np.where(graph>=0,graph,np.arange(n,dtype="i4")[:,None]).astype("u4"))
        resources=Resources(stream=cp.cuda.Stream.null.ptr)
        graph_data=hvec.astype("f4")
        hindex=cagra.from_graph(edges,graph_data,metric="sqeuclidean",resources=resources)
        selected_dist=raw.get_function("rate_selected")
    image = np.memmap(ROOT/"posting.f16.img","u1","r")
    q = np.load("build/laion-ivf/graph-v1/query.npy")[:args.queries]
    truth = np.load("build/laion-ivf/graph-v1/truth.npy")[:len(q)]
    assert len(q)%BATCH==0
    gq = cp.empty((BATCH,512),"f4")
    hs = cp.empty((BATCH,int(n)),"f4")
    span = max(16, 1<<(int(counts.max())-1).bit_length())
    pmax = max(args.probes)
    size_max = int(np.diff(offsets).max())*BATCH*pmax*PAGE
    stage = cp.empty(size_max,"u1")
    hstage = np.empty(size_max,"u1")
    out = cp.empty((BATCH,10),"i4")
    rows=[]
    warmed=False
    for probes in args.probes:
        width = max(10,probes)
        if args.router=="graph":
            graph_param=cagra.SearchParams(max_queries=BATCH,itopk_size=max(64,((width+31)//32)*32),
                                           search_width=2)
            neighbors=cp.empty((BATCH,width),"u4")
            approx=cp.empty((BATCH,width),"f4")
        pcount = cp.empty((BATCH,probes),"i4")
        part = cp.empty((BATCH,probes,10),"u8")
        npages, scanned, answers, selected, all_need, timings = [], [], [], [], [], []
        waits=[]
        events=[]
        need_chunk=[]
        requests=np.arange(0,len(q),BATCH)
        if args.trial is not None:
            np.random.default_rng(args.trial*10000+probes).shuffle(requests)
        for iteration,lo in enumerate(requests):


            def route():
                gq.set(q[lo:lo+BATCH])
                if args.router=="graph":
                    cagra.search(graph_param,hindex,gq,width,neighbors=neighbors,distances=approx,
                                 resources=resources)
                    rank=neighbors.view("i4")
                    selected_dist(((width+7)//8,BATCH),(256,),(hvec,gq,rank,np.int32(width),n,hs))
                    scores=cp.take_along_axis(hs,rank,axis=1)
                    rank=cp.take_along_axis(rank,cp.argsort(scores,axis=1),axis=1)
                else:
                    rate(((int(n)+7)//8,BATCH),(256,),(hvec,gq,n,hs))
                    rank = cp.argsort(hs,axis=1)[:,:width].astype("i4",order="C")
                desc(((probes+127)//128,BATCH),(128,),(rank,hs,length,n,np.int32(width),
                       np.int32(probes),np.float32(RATIO),pcount))
                ends=cp.cumsum(pcount.ravel(), dtype=cp.int32)
                rh,pg=rank.get(),pcount.get()
                requested=np.unique(rh[:,:probes][pg>0])
                ranges=np.stack((offsets[requested],offsets[requested+1]),axis=1)
                return rank,ends,rh,pg,ranges

            (rank,ends,rh,pg,ranges),first_event,first = elapsed(route,args.repeats if warmed else args.repeats+2)
            selected.append(rh)
            all_need.append(pg)
            # This copies precisely the returned posting pages into a bounded device buffer.
            # Host file and PCIe transfers supply trace payloads off-clock. The simulator
            # supplies the latency of these same physical pages on the target HBF link.
            cursor=0
            for h, count in zip(rh[:,:probes].ravel(),pg.ravel()):
                if count:
                    start=int(offsets[h])
                    count=int(count)
                    hstage[cursor*PAGE:(cursor+count)*PAGE]=image[start*PAGE:(start+count)*PAGE]
                    cursor+=count
            distinct=np.concatenate([np.arange(a,z,dtype="i4") for a,z in ranges]) if len(ranges) else np.empty(0,"i4")
            need_chunk.append([distinct,None])
            stage[:cursor*PAGE].set(hstage[:cursor*PAGE])
            cp.cuda.get_current_stream().synchronize()

            def score():
                scan((probes,BATCH),(256,),(stage,ends,rank,length,gq,np.int32(width),
                     np.int32(probes),np.int32(span),part),shared_mem=span*8)
                merge((BATCH,),(128,),(part,rank,hs,base_ids,n,np.int32(width),np.int32(probes),out))

                return out.get()

            got,last_event,last=elapsed(score,args.repeats if warmed else args.repeats+2)
            warmed=True
            gpu=np.stack([first[-args.repeats:],last[-args.repeats:]],axis=-1)
            timings.append(gpu)
            events.append(np.stack([first_event[-args.repeats:],last_event[-args.repeats:]],axis=-1))
            answers.append(got)
            npages.append(len(distinct))
            scanned.append(pg.astype(bool).sum())
            if lo in (0,128,512):
                for j in range(BATCH):
                    audit(q[lo+j],head_x,heads,rh[j],pg[j],image,offsets,counts,got[j])
            if len(need_chunk)==8 or iteration+1==len(requests):
                segments=np.median(np.array(timings[-len(need_chunk):]),axis=1)
                tr=media.prepare(segments,[[None,None] for _ in need_chunk],need_chunk)
                isolated=media.isolate(tr,False)
                assert isolated['no_tail']
                waits.extend(isolated['service_ms']-segments.sum(axis=1))
                need_chunk=[]
        order=np.argsort(requests)
        def ordered(v):
            return np.asarray(v)[order]
        ans=np.concatenate(ordered(answers))
        hits=(ans[:,:,None]==truth[:,None,:]).any(axis=2).sum(axis=1)
        t=ordered(timings)
        gpu=np.median(t,axis=1).sum(axis=1)
        waits=ordered(waits)
        total=gpu+waits
        np.savez_compressed(output/f"p{probes}.npz", answers=ans, hits=hits, rank=np.concatenate(ordered(selected)),
                 req_pages=np.concatenate(ordered(all_need)), gpu_wall_ms=t, gpu_event_ms=ordered(events), wait_ms=waits, pages=ordered(npages))
        rows.append(dict(method=f"SPANN ({args.router} GPU head + postings)",scale_m=1,setting=f"lists={probes}",
             queries=len(q),batch=BATCH,recall=hits.mean()/10,qps=1000*len(q)/sum(total),
             gpu_ms=gpu.mean(),wait_ms=np.mean(waits),pages_q=sum(npages)/len(q),
             route_ms=np.median(t,axis=1)[:,0].mean(),lists_q=sum(scanned)/len(q),
             mean_ms=total.mean(),p99_ms=np.percentile(total,99),
             traffic_gbs=sum(npages)*PAGE/(sum(total)*1e6),
             peak_reserved_bytes=cp.cuda.runtime.memGetInfo()[1]-cp.cuda.runtime.memGetInfo()[0]))
        if rows[-1]["peak_reserved_bytes"] > 7*(1<<30):
            raise RuntimeError("SPANN exceeded the 7 GiB VRAM budget")
        print(rows[-1],flush=True)
        with (output/"metrics.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",type=int)
    p.add_argument("--router",choices=["graph","exhaustive"],default="exhaustive")
    p.add_argument("--probes",type=int,nargs="+",default=[8,32,4,64,16,128])
    p.add_argument("--queries",type=int,default=1024)
    p.add_argument("--repeats",type=int,default=3)
    run(p.parse_args())
