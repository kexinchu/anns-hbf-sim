"""Cross-check independent published workload bytes, host DLUs, NAND commands and HBM usage."""
import argparse
import bisect
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import numpy as np
from images import HERE,WORK,DATA,PAGE,digest,paths,padding

def pack(name):
    raw=WORK/f"{name}.trace"; target=HERE/f"{name}.events.gz"
    with raw.open("rb") as src, target.open("wb") as out:
        with gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0,compresslevel=6) as gz:
            for line in src:
                s=line.split(None,2)
                if s[0]==b"NAND" and s[1] not in (b"sense-issue",b"sense-finish",b"erase-issue",b"erase-finish",b"program-issue",b"program-finish"):
                    continue
                if s[0] in (b"NAND",b"FG-ISSUE",b"FG-COMPLETE",b"CECC-SENSE",b"CECC-HOST",b"START",b"COMMIT",b"RESERVE",b"RET-DUE",b"WL-DUE",b"PROGRAM-FAIL",b"READ-FAULT") or s[0].startswith(b"OCP-"):
                    gz.write(line)

def check(mode,arm,refresh):
    name=f"{mode}-{arm}"
    r=json.loads((HERE/f"{name}.json").read_text())
    fault=int(arm=="cecc")
    file=HERE/f"{name}.events.gz"
    if refresh or not file.exists():pack(name)
    events=defaultdict(list)
    with gzip.open(file,"rt") as stream:
        for s in map(str.split,stream):
            if s[0]=="NAND":events[s[1]].append(list(map(int,s[2:])))
            else:events[s[0]].append(list(map(int,s[1:])))
    assert events["OCP-REPLAY-GEOMETRY"]==[[2,16,256,64,32]]
    spec=HERE.parent/("sift-hbf-ivfpq" if mode=="ivfpq" else "sift-hbf-adjacency")
    prev=json.loads((spec/("aligned-x0.json" if mode=="ivfpq" else "device-x0.json")).read_text())
    catalog=defaultdict(dict)
    with gzip.open(spec/prev["ledger"],"rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            key=int(row["query"]),int(row.get("round",0)),row.get("stage",row.get("label"))
            page=int(row["page"])
            assert page not in catalog[key]
            catalog[key][page]=row["sha256"]
    cache,address_map,payload=paths(mode)
    pages=np.loadtxt(address_map,dtype=np.int64)
    raw=np.memmap(payload,"u1","r").reshape(-1,PAGE)
    def expected(p):
        loc=np.searchsorted(pages,p)
        return raw[loc].tobytes() if loc<len(pages) and pages[loc]==p else padding(p)
    official=np.memmap(DATA/"sift_groundtruth.ivecs","<i4","r").reshape(-1,101)
    groups=[]; keys=[]
    for i,(row,old) in enumerate(zip(r["results"],prev["cases"],strict=True)):
        assert i==row["qid"]==old["qid"] and official[i,0]==100
        assert row["official_hits"]==len(set(row["answer"])&set(official[i,1:11]))
        assert row["answer"]==old["reranked_top10" if mode=="ivfpq" else "answer"]
        if mode=="graph":assert row["frontiers"]==old["frontier_digests"] and row["parents"]==old["parents"]
        else:assert row["frontier256"]==old["ordered_frontier"] and row["cells"]==old["cells"]
        for g in row["groups"]:
            key=i,g["step"],g["stage"]
            refs=catalog[key]
            assert len(refs)==g["pages"]
            if g["stage"]=="list":
                starts=131072+np.load(cache/"page offsets.npy")
                ordered=[p for c in old["cells"] for p in range(starts[c],starts[c+1])]
            else:ordered=sorted(refs)
            h=hashlib.sha256()
            for p in ordered:
                value=expected(p)
                assert hashlib.sha256(value).hexdigest()==refs[p]
                h.update(int(p).to_bytes(4,"little"));h.update(value)
            assert h.hexdigest()==g["sha256"]
            keys.append(key);groups.append(g)
    assert set(keys)==set(catalog)
    end_times=[g["end_ps"] for g in groups]
    starts=[g["begin_ps"] for g in groups]
    assert starts==[0]+end_times[:-1]
    actual=defaultdict(set); post=[]; by_id={}
    fg=events["FG-ISSUE"]
    for id,addr,n,t in fg:
        p,o=divmod(addr,PAGE)
        assert o==0 and n==PAGE and id not in by_id
        by_id[id]=(p,t)
        gi=bisect.bisect_right(end_times,t)
        if gi<len(groups):
            assert starts[gi]<=t and p not in actual[gi]
            actual[gi].add(p)
        else:post.append(p)
    assert len(by_id)==len(events["FG-COMPLETE"])
    completed=set()
    for id,addr,n,t in events["FG-COMPLETE"]:
        assert id not in completed and by_id[id][0]*PAGE==addr and t>by_id[id][1]
        completed.add(id)
    for j,key in enumerate(keys):assert actual[j]==set(catalog[key])
    target=r["target"];ch=target%2; local=target//2
    row,within=divmod(local,2*16*256)
    offset,lane=divmod(within,32);die,bank=divmod(lane,16)
    zero=(row*2*16*256+lane)*2+ch
    assert r["initial_mapping"]==[0,ch,die,bank,row,offset]
    assert r["final_mapping"]==[fault,ch,die,bank,row,offset]
    assert r["final_media_mapping"]==[target,fault,ch,die,bank,row,offset]
    assert zero==r["target_block"]
    exported=[zero+64*i for i in range(256)]
    assert sorted(post)==exported
    expected_pages=[expected(p) for p in exported]
    assert r["postcheck_per_page_sha256"]==[hashlib.sha256(b).hexdigest() for b in expected_pages]
    assert r["postcheck_sha256"]==hashlib.sha256(b"".join(expected_pages)).hexdigest()
    positions=np.searchsorted(pages,exported)
    listed=(positions<len(pages)) & (pages[np.minimum(positions,len(pages)-1)]==exported)
    assert r["postcheck_padding_pages"]==int((~listed).sum())
    assert r["cecc_counts"]==[fault]*3 and r["query_ftl"]==dict(refreshes=fault,copy_reads=0,programs=256*fault,erases=fault,copy_senses=0,inflight=0)
    for tag in ("RESERVE","RET-DUE","WL-DUE","PROGRAM-FAIL","READ-FAULT"):assert not events[tag]
    for tag in ("CECC-SENSE","CECC-HOST","START","COMMIT","erase-issue","erase-finish"):assert len(events[tag])==fault
    for tag in ("OCP-REPLAY-WRITE","OCP-PROGRAM","program-issue","program-finish"):assert len(events[tag])==256*fault
    if fault:
        sensed,=events["CECC-SENSE"]; delivered,=events["CECC-HOST"]
        start,=events["START"];commit,=events["COMMIT"]
        assert sensed[:4]==[target,zero,1,2] and delivered[1:4]==[zero,5,2]
        pid,t0=by_id[delivered[0]]
        assert pid==target and t0<sensed[-1]<delivered[-1]<=start[-1]<commit[-1]
        tg=bisect.bisect_right(end_times,t0)
        assert keys[tg][0]==0 and keys[tg][2]==("list" if mode=="ivfpq" else "adjacency")
        assert start[:2]==[zero,0] and commit[:2]==[zero,1]
        erase,=events["erase-issue"];erased,=events["erase-finish"]
        assert erase[2:]==erased[2:]==[ch,die,bank,row,0] and erase[0]<erased[0]
        last=start[-1]
        for j,(w,c,s,e) in enumerate(zip(*(events[n] for n in ("OCP-REPLAY-WRITE","OCP-PROGRAM","program-issue","program-finish")),strict=True)):
            assert w[:4]==[zero,ch,zero//2+j*32,PAGE] and c[:4]==[zero,ch,zero//2+j*32,j]
            assert s[2:]==e[2:]==[ch,die,bank,row,j] and s[1]==e[1]
            assert last<=w[-1]<s[0]<e[0]==c[-1]
            if j==0:assert w[-1]<=erase[0]<erased[0]<=s[0]
            last=e[0]
        assert last<=commit[-1]<=r["query_finish_ps"]
        assert not any(start[-1]<=t<=commit[-1] and (c,d)==(ch,die) for t,_,c,d,*_ in events["sense-issue"])
    service_end=r["query_finish_ps"]
    reads=[s for s in events["sense-issue"] if s[0]<service_end]
    assert len(reads)==r["query_senses"]["total_senses"]==r["query_senses"]["demand_senses"]
    foreground=sum(g["pages"] for g in groups)
    bursts=r["query_hbm"][6::2]
    assert len(bursts)==16 and bursts==[(2*foreground+256*fault)*8]*16
    tag="list" if mode=="ivfpq" else "adjacency"
    return dict(frontiers=len(groups),verified_pages=foreground,metadata_pages=sum(g["pages"] for g in groups if g["stage"]==tag),
                q0_by_stage_ps=dict((kind,sum(g["end_ps"]-g["begin_ps"] for g in r["results"][0]["groups"] if g["stage"]==kind)) for kind in (tag,"vector")),
                official_top10_hits=[row["official_hits"] for row in r["results"]],query_service_ps=[row["total_ps"] for row in r["results"]],
                query_finish_ps=service_end,drain_tail_ps=r["drain_finish_ps"]-service_end,senses=len(reads),
                maintenance=r["query_ftl"],foreground_bursts=foreground*256,maintenance_bursts=fault*32768,
                observed_hbm_bursts=sum(bursts),target=target,target_block=zero,local_first_dlu=zero//2,channel=ch,die=die,bank=bank,block=row,
                readback_listed_pages=int(listed.sum()),readback_padding_pages=int((~listed).sum()),readback_block_sha256=r["postcheck_sha256"],
                input_sha256=digest(HERE/f"{name}.json"),trace_sha256=digest(file))

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refresh-traces",action="store_true")
    refresh=cli.parse_args().refresh_traces
    result={}
    for mode in ("ivfpq","graph"):
        clean=check(mode,"clean",refresh)
        fault=check(mode,"cecc",refresh)
        for k in ("verified_pages","metadata_pages","frontiers","official_top10_hits","target","readback_block_sha256"):
            assert clean[k]==fault[k]
        assert clean["query_service_ps"][1:]==fault["query_service_ps"][1:]
        result[mode]=dict(clean=clean,cecc=fault,q0_added_ps=fault["query_service_ps"][0]-clean["query_service_ps"][0])
    (HERE/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({m:r["q0_added_ps"] for m,r in result.items()}))
