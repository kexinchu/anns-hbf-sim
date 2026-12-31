"""Cross-check saved page returns, frontier causality, and foreground HBF time stamps."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def audit(folder, archive):
    main=json.loads((folder/"result.json").read_text())
    base=np.load(archive/"data/base.npy",mmap_mode="r")
    truth=np.load(archive/"graph-v1/truth.npy",mmap_mode="r")
    summary={}
    for name in main["cases"]:
        case=json.loads((folder/(name+".json")).read_text())
        issues={}
        finishes=defaultdict(list)
        with gzip.open(folder/case["trace_evidence"],"rt") as stream:
            for line in stream:
                if line.startswith(("FG-ISSUE ","FG-COMPLETE ")):
                    op,request,address,size,tick=line.split()
                    request,address,size,tick=map(int,(request,address,size,tick))
                    assert size==4096 and address%4096==0
                    if op=="FG-ISSUE":
                        assert request not in issues
                        issues[request]=(address//4096,tick)
                    else:
                        page,issue=issues.pop(request)
                        assert page==address//4096 and issue<tick
                        finishes[page].append((issue,tick))
        assert not issues
        rows=defaultdict(list)
        per_page=defaultdict(list)
        with gzip.open(folder/case["page_evidence"],"rt") as stream:
            for row in csv.DictReader(stream,delimiter="\t"):
                p,ready=int(row["page"]),int(row["ready_ps"])
                assert row["sha256"]==hashlib.sha256(base[2*p:2*p+2]).hexdigest()
                key=(row["query"],int(row["round"]))
                rows[key].append((p,ready,int(row["tag"])))
                per_page[p].append((ready,key))
        assert per_page.keys()==finishes.keys()
        unique_delays=defaultdict(list)
        for p in finishes:
            completions=sorted(finishes[p],key=lambda pair:pair[1])
            returned=sorted(per_page[p])
            assert len(completions)==len(returned)
            for (issue,done),(ready,key) in zip(completions,returned):
                assert done<=ready
                if len(returned)==1: # Match issue to host tag only when unambiguous.
                    q,r=key
                    offered=case["queries"][q]["timeline"][r]["offered_ps"]
                    assert offered<=issue
                    unique_delays[q].append(issue-offered)
        assert sum(map(len,per_page.values()))==case["checked_pages"]
        for q,data in case["queries"].items():
            prev=data["arrival_ps"]
            sets_file=archive/"graph-v1"/("ivf" if q=="ivf-q1" else "graph-exact")
            sets_file=sets_file.with_name(sets_file.name+"-b1-i24-p40-s0-n4-validation-pages.npz")
            with np.load(sets_file) as page_sets:
                for r,step in enumerate(data["timeline"]):
                    values=rows.pop((q,r))
                    pages={p for p,_,_ in values}
                    assert len(pages)==len(values)==step["pages"]
                    pos=1 if q=="ivf-q1" else r
                    assert pages==set(map(int,page_sets[f"arr_{pos}"]))
                    assert {tag for _,_,tag in values}=={step["tag"]}
                    assert min(v for _,v,_ in values)==step["first_page_ps"]
                    assert max(v for _,v,_ in values)==step["last_page_ps"]
                    assert prev<step["offered_ps"]<step["first_page_ps"]
                    prev=step["last_page_ps"]
            assert prev<data["completed_ps"]
            assert data["answer"]==truth[1 if q=="ivf-q1" else 0].tolist()
        assert not rows
        summary[name]=dict(returns=case["checked_pages"],address_unique_issue_assignment={
            q:dict(pages=len(v),mean_wait_from_offer_to_issue_ps=round(sum(v)/len(v),1),
                   max_wait_from_offer_to_issue_ps=max(v)) for q,v in unique_delays.items()},
            ambiguous_due_to_address_reuse=sum(len(r) for r in per_page.values() if len(r)>1))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--archive",type=Path,default=ROOT/"build/laion-ivf")
    a=p.parse_args()
    data=audit(a.out,a.archive)
    (a.out/"independent.json").write_text(json.dumps(data,indent=2)+"\n")
    print(f"Validated {len(data)} cases and {sum(v['returns'] for v in data.values())} complete page returns.")
