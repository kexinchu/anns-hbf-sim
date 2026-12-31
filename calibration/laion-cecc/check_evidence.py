"""Recheck the archived CUDA/CECC experiment on CPU and local LAION data."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import decode, trace_counts


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("evidence",type=Path)
    args=p.parse_args()
    report=json.loads((args.evidence/"result.json").read_text())
    base=np.load(args.archive/"data/base.npy",mmap_mode="r")
    graph=args.archive/"graph-v1"
    query=np.load(graph/"query.npy",mmap_mode="r")[0]
    checks={}
    for arm,data in report["arms"].items():
        plan=json.load(gzip.open(args.evidence/(arm+"-resident.json.gz"),"rt"))
        groups=plan["groups"]
        corpus_hashes={int(p):h for p,h in plan["payload_sha256"].items()}
        archive_answer=np.load(graph/f"{arm}-b1-i24-p40-s0-n4096.npy",mmap_mode="r")[0].tolist()
        assert report["query_sha256"]==digest(query.tobytes()) and plan["answer"]==archive_answer
        with np.load(graph/f"{arm}-b1-i24-p40-s0-n4-validation-pages.npz") as npz:
            assert all(sorted(g)==sorted(npz[f"arr_{i}"].tolist()) for i,g in enumerate(groups))
        for p,h in corpus_hashes.items():
            assert digest(base[2*p:2*p+2].tobytes())==h
        if arm=="ivf":
            ids=np.asarray(plan["candidates"])
            delta=base[ids]-query
            scores=np.square(delta).sum(axis=1)
            assert ids[np.lexsort((ids,scores))[:10]].tolist()==archive_answer
        else:
            assert len(groups)==len(plan["beam"])==24
            assert digest(json.dumps(plan["beam"],separators=(",",":")).encode())==data["resident_beam_sha256"]
        profile_checks={}
        for name,item in data["profiles"].items():
            trace=args.evidence/(arm+"-"+name+".events.gz")
            assert item["trace"]["trace_sha256"]==digest(trace.read_bytes())
            counter,migrations=trace_counts(trace,0)
            assert counter==item["physical"] and migrations["migration_commits"]==int(name=="cecc")
            records=item["records"]
            with gzip.open(args.evidence/(arm+"-"+name+"-pages.tsv.gz"),"rt") as f:
                assert f.readline().split()==["query","round","original_page","round_start_ps","page_ready_ps"]
                for run in records:
                    old=run["query_start_ps"]
                    total=0
                    for i,g in enumerate(groups):
                        times=[]
                        returned=[]
                        for _ in g:
                            q,r,page,before,after=map(int,next(f).split())
                            assert q==0 and r==i and after>=before>=old
                            returned.append(page);times.append((before,after))
                        assert set(returned)==set(g) and len(returned)==len(set(returned))
                        assert len(set(t[0] for t in times))==1
                        new=max(t[1] for t in times)
                        total+=new-times[0][0]
                        old=new
                    assert total==run["service_media_ps"] and archive_answer==run["ordered_top10"]
                assert not f.read()
            fg=Counter()
            programs=[]
            senses=[]
            for row in gzip.open(trace,"rt"):
                field=row.split()
                if field[0]=="FG-ISSUE":
                    assert int(field[3])==4096
                    fg[int(field[2])//4096]+=1
                if field[:2]==["NAND","sense-issue"]:
                    senses.append((int(field[2]),tuple(map(int,field[4:]))))
                if field[:2]==["NAND","program-finish"]:
                    programs.append(tuple(map(int,field[4:])))
            expected=Counter(p for _ in range(2) for g in groups for p in g)
            assert fg==expected
            relocated_sense_ticks=[]
            if name=="cecc":
                assert item["trace"]["stages"]["CECC-SENSE"][0][0]==plan["target"]
                assert {x[2] for x in item["trace"]["stages"]["CECC-HOST"]}=={5}
                dest=decode(item["trace"]["stages"]["RESERVE"][0][2])
                assert programs==[(*dest[:4],i) for i in range(256)]
                target_address=(*dest[:4],decode(plan["target"])[4])
                commit=item["trace"]["stages"]["COMMIT"][0][-1]
                relocated_sense_ticks=[t for t,physical in senses if physical==target_address and t>commit]
                assert relocated_sense_ticks and any(t>=records[1]["query_start_ps"] for t in relocated_sense_ticks)
                assert records[1]["acked_target_map"][0]==1
            else:
                assert not programs and records[1]["acked_target_map"][0]==0
            profile_checks[name]=dict(total_4KiB_payloads=sum(fg.values()),media_physical_senses=counter["total_senses"],
                                      program_finishes=len(programs),target_reads=fg[plan["target"]],
                                      relocated_target_senses_ps=relocated_sense_ticks)
        checks[arm]=dict(unique_original_pages=len(corpus_hashes),rounds_per_query=len(groups),profiles=profile_checks)
    print(json.dumps(checks,indent=2))

if __name__=="__main__":
    main()
