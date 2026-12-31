"""Recompute staged-error evidence against full LAION vectors and independent CUDA archives."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tests"))
from hbf_ftl_address_layout import decode,sha256,trace_counts


def inspect(name,case,folder,ref,archive,base):
    arm="ivf" if name.startswith("ivf-") else "graph-exact"
    profile=name.removeprefix(arm+"-")
    plan_path=ref/(arm+"-resident.json.gz")
    assert sha256(plan_path)==case["reference_sha256"]
    plan=json.load(gzip.open(plan_path,"rt"))
    target,groups=plan["target"],plan["groups"]
    target_coord=tuple(decode(target))
    truth=np.load(archive/"graph-v1/truth.npy",mmap_mode="r")[0].tolist()
    assert truth==plan["answer"]
    with np.load(archive/"graph-v1"/(arm+"-b1-i24-p40-s0-n4-validation-pages.npz")) as acc:
        for i,g in enumerate(groups): assert set(acc[f"arr_{i}"].tolist())==set(g)
    path=folder/(name+"-pages.json.gz")
    assert sha256(path)==case["pages_sha256"]
    rows=json.load(gzip.open(path,"rt"))
    nerr=nval=media=0
    for i,entry in enumerate(rows):
        obs=entry["observations"]
        assert sorted(p for p,_,_ in obs)==sorted(groups[i])
        assert entry["before"]<=obs[0][1] and [t for _,t,_ in obs]==sorted(t for _,t,_ in obs)
        assert entry["end"]==obs[-1][1]
        media+=entry["end"]-entry["before"]
        for page,t,value in obs:
            if value=="ReadRetryBudgetExhausted":
                assert page==target and profile=="exhausted"
                nerr+=1
            else:
                assert value==plan["payload_sha256"][str(page)]
                assert value==hashlib.sha256(base[2*page:2*page+2]).hexdigest()
                nval+=1
    assert media==case["simulated_media_ps"] and nval==case["wire_valid_pages"]
    if profile=="exhausted":
        assert (len(rows),len(case["wire_errors"]),nerr)==(1,1,1)
        assert case["top10"] is None and case["rounds_scored"]==case["cuda_pages_consumed"]==0
    else:
        assert nerr==0 and case["rounds_scored"]==len(groups) and case["cuda_pages_consumed"]==nval
        assert case["top10"]==plan["answer"]==truth
    trace=folder/(name+".trace.gz")
    assert sha256(trace)==case["trace"]["evidence_sha256"]
    physical,pressure=trace_counts(trace,0)
    assert physical==case["physical"] and not pressure["migration_commits"]
    faults,host,retry_nand,wires=[],[],[],defaultdict(list)
    target_senses=[]
    for ln in gzip.open(trace,"rt"):
        f=ln.split()
        if f[0]=="READ-FAULT":faults.append(list(map(int,f[1:])))
        elif f[0]=="READ-ERROR-HOST":host.append(list(map(int,f[1:])))
        elif f[0]=="WIRE":
            assert f[6:9]==["ordinary","R","64"]
            wires[(int(f[3]),int(f[4]),int(f[10]))].append((f[2],int(f[1])))
        elif f[:2]==["NAND","retry-sense"]:
            assert tuple(map(int,f[4:]))==target_coord
            retry_nand.append(int(f[2]))
        elif f[:2]==["NAND","sense-issue"] and tuple(map(int,f[4:]))==target_coord:
            target_senses.append(int(f[2]))
    expect=[] if profile=="off" else [3] if profile=="exhausted" else [3,6]
    assert len(faults)==len(host)==(2 if expect else 0) and len(retry_nand)==len(expect)
    assert [k[2] for k in wires]==expect and len({k[1] for k in wires})==bool(expect)
    for (cmd,unit,stage),timeline in wires.items():
        assert [a for a,_ in timeline]==["handoff","accepted","response"]
        assert sorted(t for _,t in timeline)==[t for _,t in timeline]
        index=expect.index(stage)
        assert host[index][-1]<=timeline[0][1]<=timeline[1][1]<=retry_nand[index]<=timeline[-1][1]
    for i,(f,h) in enumerate(zip(faults,host)):
        assert f[0]==target and h[1]==target*4096+f[2]
        assert h[2:5]==f[3:6]==[[0,6,3],[3,6,6]][i]
        assert f[-1]<=h[-1] and h[5]==int(i<len(expect))
    assert set(retry_nand)<=set(target_senses)
    return dict(full_returned_pages=nval,failed_pages=nerr,wire_retry_stages=expect,
                target_sense_issue_ps=target_senses,scored_rounds=case["rounds_scored"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"build/laion-ivf")
    p.add_argument("--ref",type=Path,default=ROOT/"calibration/laion-cecc")
    p.add_argument("--folder",type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    result=json.loads((a.folder/"result.json").read_text())
    base=np.load(a.archive/"data/base.npy",mmap_mode="r")
    checked={name:inspect(name,case,a.folder,a.ref,a.archive,base) for name,case in result["cases"].items()}
    (a.folder/"independent.json").write_text(json.dumps(checked,indent=2)+"\n")
    print("Independent wire, physical sense and archived page audits passed for",len(checked),"searches.")
