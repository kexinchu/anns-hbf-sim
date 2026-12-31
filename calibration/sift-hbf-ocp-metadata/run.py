"""Fetch live IVF-PQ lists or native graph neighbors and replay a CECC-marked metadata block."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import numpy as np
from images import BUILD, HERE, WORK, DATA, SERVER, PIN, PAGE, digest, padding, paths

sys.path.insert(0,str(HERE.parents[1]/"tests"))
from hbf_ftl_address_layout import AddressMedia, decode

TIMING=(2,2,2_720_000,20_000_000,100_000_000,1)

def status(media,command):
    media.send(command)
    label,*fields=media.receive()
    assert label==command.split()[0]
    return list(map(int,fields))

def algorithm(mode,cache):
    prior=HERE.parent/("sift-hbf-ivfpq" if mode=="ivfpq" else "sift-hbf-adjacency")
    sys.path.insert(0,str(prior))
    spec=importlib.util.spec_from_file_location("search",prior/"replay.py")
    search=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    archive=json.loads((prior/("aligned-x0.json" if mode=="ivfpq" else "device-x0.json")).read_text())
    # Original fully checked per-request byte manifest. Compare in arbitrary completion order.
    archived={}
    with gzip.open(prior/archive["ledger"],"rt") as records:
        for row in csv.DictReader(records,delimiter="\t"):
            key=(int(row["query"]),int(row.get("round",0)),row.get("stage",row.get("label")),int(row["page"]))
            assert key not in archived
            archived[key]=row["sha256"]
    if mode=="graph":
        sift=search.sift
        queries=sift.vec_file(DATA/"sift_query.fvecs",128,"<f4")
        words,offsets,entry=sift.rpath(DATA,BUILD/"sift-1m-check")["graph"]
        target=131072+entry//32
        def run_query(i,fetch):
            q=queries[i]
            fronts=[]
            def distances(ids,step):
                fronts.append(sift.ids_digest(ids))
                got=fetch(np.unique(ids//8).tolist(),"vector",step)
                rows=np.stack([np.frombuffer(got[int(n)//8],"<f4",128,512*int(n%8)) for n in ids])
                return sift.score(rows,q)
            def neighbors(nodes,step):
                got=fetch(sorted({131072+n//32 for n in nodes}),"adjacency",step)
                output=[]
                for n in nodes:
                    row=np.frombuffer(got[131072+n//32],"<u4",32,(n%32)*128)
                    actual=row[row!=2**32-1].tolist()
                    assert actual==words[offsets[n]+1:offsets[n+1]].tolist()
                    output.append(actual)
                return output
            answer,parents,visited=search.graph(q,entry,distances,neighbors)
            original=archive["cases"][i]
            assert (answer,parents,visited,fronts)==(original["answer"],original["parents"],original["visited"],original["frontier_digests"])
            return dict(answer=answer,official_hits=original["official_hits"],frontiers=fronts,parents=parents,visited=visited)
    else:
        import faiss
        faiss.omp_set_num_threads(1)
        qmat=search.vecs(DATA/"sift_query.fvecs",128,"<f4")
        official=search.vecs(DATA/"sift_groundtruth.ivecs",100,"<i4")
        first=131072+np.load(cache/"page offsets.npy")
        sizes=np.load(cache/"sizes.npy")
        centers=np.load(cache/"coarse.npy")
        pq=np.load(cache/"pq.npy")
        native=faiss.read_index(str(cache/"sift-IVF1024-PQ16x8.faiss"))
        native.use_precomputed_table=-1
        assert native.nprobe==8 and native.by_residual and native.code_size==16
        def cells(q):
            return np.lexsort((np.arange(len(centers)),((centers-q)**2).sum(axis=1)))[:8]
        target=int(first[cells(qmat[0])[0]])
        def run_query(i,fetch):
            q=qmat[i]
            choices=cells(q)
            assert np.array_equal(native.quantizer.search(q[None,:],8)[1][0],choices)
            req=[p for c in choices for p in range(first[c],first[c+1])]
            got=fetch(req,"list",0)
            row_ids=[];scores=[]
            for c in choices:
                buf=b"".join(got[p] for p in range(first[c],first[c+1]))
                n=int(sizes[c])
                codes=np.frombuffer(buf,"u1",16*n).reshape(n,16)
                row_ids.append(np.frombuffer(buf,"<i8",n,16*n))
                scores.append(search.adc(q,centers[c],pq,codes))
                assert buf[24*n:]==bytes(len(buf)-24*n)
            ids=np.concatenate(row_ids);approx=np.concatenate(scores)
            native_d,native_i=native.search(q[None,:],len(ids))
            ix=np.argsort(ids); iy=np.argsort(native_i[0])
            assert np.array_equal(ids[ix],native_i[0,iy])
            np.testing.assert_allclose(approx[ix],native_d[0,iy],rtol=8e-7,atol=1e-3)
            frontier=ids[np.lexsort((ids,approx))[:256]]
            assert np.array_equal(frontier,native_i[0,:256])
            got=fetch(np.unique(frontier//8).tolist(),"vector",0)
            rows=np.stack([np.frombuffer(got[int(n)//8],"<f4",128,512*int(n%8)) for n in frontier])
            exact=np.sum((rows.astype(np.int32)-q.astype(np.int32))**2,axis=1,dtype=np.int64)
            answer=frontier[np.lexsort((frontier,exact))[:10]].tolist()
            original=archive["cases"][i]
            assert (frontier.tolist(),answer)==(original["ordered_frontier"],original["reranked_top10"])
            hits=len(set(answer)&set(official[i,:10].tolist()))
            assert hits==original["exact_rerank_hits"]
            return dict(answer=answer,official_hits=hits,frontier256=frontier.tolist(),cells=choices.tolist(),
                        adc_values=len(ids),max_adc_error=float(np.max(np.abs(approx[ix]-native_d[0,iy]))))
    return target,run_query,archived

def run(mode,fault):
    cache,mapping,payload=paths(mode)
    mirror=WORK/f"{mode}.image"
    assert digest(SERVER)==PIN
    meta=json.loads((HERE/f"{mode}-image.json").read_text())
    assert digest(mirror)==meta["sha256"] and digest(payload)==meta["payload_sha256"]
    target,run_query,archived=algorithm(mode,cache)
    listed=np.loadtxt(mapping,dtype=np.int64)
    assert np.all(np.diff(listed)>0)
    raw=np.memmap(payload,dtype=np.uint8,mode="r").reshape(-1,PAGE)
    name=mode+("-cecc" if fault else "-clean")
    trace=WORK/f"{name}.trace"
    extra=["--ocp-block-replay",mirror]
    if fault:extra.extend(("--cecc-at",target,1))
    rows=[];inspected=set()
    with AddressMedia(SERVER,(mapping,payload),TIMING,1024,True,trace,options=extra) as media:
        print(name,"native PID",media.process.pid,"metadata target",target,flush=True)
        begin_map=media.mapping(target)
        initial=media.inventory()
        limit=status(media,f"READ-LIMIT {target}")
        assert limit==[1024,1,0,1024]
        for i in range(4):
            groups=[]
            def fetch(pages,kind,step):
                begin=media.now
                got=media.fetch_pages(pages,0,PAGE)
                h=hashlib.sha256()
                for p in pages:
                    key=(i,step,kind,p)
                    assert key not in inspected
                    inspected.add(key)
                    val=got[p]
                    j=np.searchsorted(listed,p)
                    assert listed[j]==p and val==raw[j].tobytes()
                    assert hashlib.sha256(val).hexdigest()==archived[key]
                    h.update(int(p).to_bytes(4,"little")); h.update(val)
                groups.append(dict(stage=kind,step=step,pages=len(pages),sha256=h.hexdigest(),begin_ps=begin,end_ps=media.now))
                return got
            begin=media.now
            result=run_query(i,fetch)
            rows.append(dict(qid=i,begin_ps=begin,end_ps=media.now,total_ps=media.now-begin,groups=groups,**result))
        assert inspected==set(archived)
        query_end=media.now
        media.command("DRAIN")
        drained=media.now
        after_map=media.mapping(target)
        phy=status(media,f"MEDIA-MAP {target}")
        reported=status(media,"CECC")
        counters=media.counts()
        senses=media.physical_counts()
        hbm=status(media,"HBM-STAGE")
        inventory=media.inventory()
        assert begin_map==(0,*decode(target)) and after_map==(int(fault),*decode(target))
        assert phy==[target,*after_map] and inventory==initial
        assert reported==[int(fault)]*3
        assert counters==dict(refreshes=int(fault),copy_reads=0,programs=256*int(fault),erases=int(fault),copy_senses=0,inflight=0)
        assert not senses["senses_above_x"]
        # Entire original physical block including all uninstalled exported slots.
        # Read these only after sampling search and maintenance counters.
        z=target-(target//64%256)*64
        checked=[]; pad_count=0; d=hashlib.sha256()
        for start in range(0,256,32):
            ps=[z+64*o for o in range(start,start+32)]
            got=media.fetch_pages(ps,0,PAGE)
            for p in ps:
                idx=np.searchsorted(listed,p)
                if idx<len(listed) and listed[idx]==p:
                    value=raw[idx].tobytes()
                else:
                    value=padding(p);pad_count+=1
                assert got[p]==value
                d.update(value)
                checked.append(hashlib.sha256(value).hexdigest())
        post=media.counts()
        assert post==counters
    record=dict(mode=mode,cecc=fault,binary_sha256=PIN,target=target,target_block=z,mirror_sha256=meta["sha256"],limits=limit,
                initial_mapping=begin_map,final_mapping=after_map,final_media_mapping=phy,pool=inventory,
                timings=TIMING,results=rows,query_finish_ps=query_end,drain_finish_ps=drained,
                query_ftl=counters,query_senses=senses,query_hbm=hbm,cecc_counts=reported,
                postcheck_pages=len(checked),postcheck_padding_pages=pad_count,postcheck_sha256=d.hexdigest(),
                postcheck_per_page_sha256=checked)
    (HERE/f"{name}.json").write_text(json.dumps(record,separators=(",",":"))+"\n")
    print(name,"finish",[(r["qid"],r["total_ps"]) for r in rows],counters,flush=True)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("graph","ivfpq"))
    cli.add_argument("arm",choices=("clean","cecc"))
    args=cli.parse_args()
    run(args.mode,args.arm=="cecc")
