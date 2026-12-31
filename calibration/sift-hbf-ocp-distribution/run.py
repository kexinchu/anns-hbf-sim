"""Run one persistent same-DLU SIFT1M service and verify all foreground bytes and frontiers."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import time
import numpy as np
from image import HERE,INPUT,IMAGE,WORK,SIFT,BUILD,sha

FROZEN=HERE.parent/"sift-hbf-service-distribution"
spec=importlib.util.spec_from_file_location("distribution", FROZEN/"replay.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
sift=ref.sift
PIN="215959560f278ea49bed431a0058bbf27b9f91ada3633b915eed27e482e6fe80"
EXPECTED=BUILD/"sift-service-distribution-audit/expected.json"


def run(mode,x,server):
    image=json.loads((HERE/"image.json").read_text())
    assert sha(server)==PIN and sha(IMAGE)==image["canonical_sha256"]
    original=json.loads((FROZEN/f"{mode}-forward-s1-x336.json").read_text())
    independent=json.loads(EXPECTED.read_text())
    assert sha(EXPECTED)=="13a99239c6236b228e37cd9c9c8392a1e6e24c96275717aed08b61fce0de7cfb"
    assert original["media_timing"]==list(ref.TIMING) and original["frames"]==64
    qids=independent["qids"]
    assert np.array_equal(qids,np.random.default_rng(ref.SEED).permutation(10000)[:128])
    assert [r["qid"] for r in original["queries"]]==qids
    reference=independent["reference"][mode]
    meta=sift.rpath(SIFT,INPUT)[mode]
    vectors=sift.vec_file(SIFT/"sift_base.fvecs",128,"<f4")
    queries=sift.vec_file(SIFT/"sift_query.fvecs",128,"<f4")
    search=sift.ivf if mode=="ivf" else sift.graph_search
    trace=WORK/f"{mode}-x{x}.trace"
    start=time.monotonic()
    results=[]
    with sift.AddressMedia(server,(INPUT/"full.pages",INPUT/"full.payload"),ref.TIMING,x,True,trace,
                           options=("--ocp-512gib","--hbm-stacks",1,"--ocp-block-replay",IMAGE),frames=64) as media:
        print(mode,x,"native PID",media.process.pid,"READY",flush=True)
        begin_pool=media.inventory()
        limits=[]
        for page in (0,65536,124999):
            media.send(f"READ-LIMIT {page}")
            label,*v=media.receive()
            assert label=="READ-LIMIT" and list(map(int,v))==[x,1,0,x]
            limits.append([page,*map(int,v)])
        previous=media.counts()
        for position,qid in enumerate(qids):
            expected=reference[str(qid)]
            old=original["queries"][position]
            query=queries[qid]
            digest=hashlib.sha256()
            frontiers=[]
            begin=media.now
            def fetch(ids):
                pages=np.unique(ids//8).tolist()
                id_sha=sift.ids_digest(ids)
                assert [len(pages),id_sha]==expected["frontier"][len(frontiers)]
                assert [len(pages),id_sha]==old["frontier"][len(frontiers)][::2]
                before=media.now
                actual=media.fetch_pages(pages,0,sift.PAGE)
                digest.update(struct.pack("<I",len(pages)))
                for p in pages:
                    assert actual[p]==vectors[p*8:p*8+8].tobytes()
                    digest.update(struct.pack("<I",p))
                    digest.update(actual[p])
                frontiers.append([len(pages),media.now-before,id_sha])
                return sift.score(np.stack([np.frombuffer(actual[int(i)//8],"<f4",128,int(i%8)*512) for i in ids]),query)
            answer,_=search(query,meta,fetch)
            assert answer==expected["answer"]==old["answer"]
            assert digest.hexdigest()==expected["payload_sha256"]==old["payload_sha256"]
            assert len(frontiers)==len(expected["frontier"])
            duration=media.now-begin
            assert duration==sum(t for _,t,_ in frontiers)
            counts=media.counts()
            results.append(dict(qid=qid,answer=answer,payload_sha256=digest.hexdigest(),frontier=frontiers,
                pages=expected["pages"],duration_ps=duration,official_hits=expected["official_hits"],
                inflight_begin=previous["inflight"],inflight_end=counts["inflight"],
                commits=counts["refreshes"]-previous["refreshes"],programs=counts["programs"]-previous["programs"]))
            previous=counts
            if (position+1)%32==0:
                print(mode,x,position+1,"queries",counts["refreshes"],"commits",round(time.monotonic()-start,1),"s",flush=True)
        query_end=media.now
        media.command("DRAIN")
        drained=media.now
        final=media.counts()
        physical=media.physical_counts()
        end_pool=media.inventory()
        media.send("HBM-STAGE")
        stage=media.receive()
    result=dict(method=mode,queries=results,X=x,strict=True,limits=limits,frames=64,
                timings_ps=list(ref.TIMING),host_image_sha256=image["canonical_sha256"],
                binary_sha256=PIN,independent_sha256=sha(EXPECTED),original_arm_sha256=sha(FROZEN/f"{mode}-forward-s1-x336.json"),
                query_end_ps=query_end,drained_ps=drained,ftl=final,physical=physical,
                start_pool=begin_pool,final_pool=end_pool,hbm_stage=list(map(int,stage[1:])))
    assert stage[0]=="HBM-STAGE"
    path=HERE/f"{mode}-x{x}.json"
    path.with_suffix(".part").write_text(json.dumps(result,separators=(",",":"))+"\n")
    path.with_suffix(".part").replace(path)
    print(mode,x,"finished",final,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["ivf","graph"])
    parser.add_argument("x",type=int)
    parser.add_argument("--server",type=Path,default=WORK/f"rolling_page_server-{PIN[:8]}")
    args=parser.parse_args()
    run(args.mode,args.x,args.server)
