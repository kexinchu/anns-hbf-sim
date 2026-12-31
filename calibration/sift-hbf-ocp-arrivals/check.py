"""Pair native runs and recompute query durations and simultaneous traffic from compressed ledgers."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import struct

HERE=Path(__file__).resolve().parent

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check_arm(name):
    run=json.loads((HERE/f"dual-{name}.json").read_text())
    assert run["driver_sha256"]==sha(HERE/"replay.py")
    assert run["search_algorithm_sha256"]==sha(HERE.parent/"sift-hbf/replay.py")
    assert sha(HERE/run["page_archive"])==run["page_sha256"]
    assert sha(HERE/run["wire"]["event_archive"])==run["wire"]["event_sha256"]
    queries={q["qid"]:q for q in run["queries"]}
    phases={}
    with gzip.open(HERE/run["page_archive"],"rt") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            tag,qid,n,p,o,t=(int(row[k]) for k in ("tag","qid","phase","page","offered_ps","returned_ps"))
            q=queries[qid]
            phase=q["phases"][n]
            assert q["method"]==row["method"] and phase["tag"]==tag and phase["offer"]==o and o<t
            entry=phases.setdefault(tag,dict(rows={},t=[]))
            assert p not in entry["rows"]
            entry["rows"][p]=row["sha256"]
            entry["t"].append(t)
    assert len(phases)==run["offers"] and sum(len(p["rows"]) for p in phases.values())==run["pages"]
    for q in queries.values():
        assert all(a["last_return"]==b["offer"] for a,b in zip(q["phases"],q["phases"][1:]))
        for phase in q["phases"]:
            p=phases[phase["tag"]]
            assert [len(p["rows"]),min(p["t"]),max(p["t"])]==[phase["n"],phase["first_return"],phase["last_return"]]
        assert q["done"]==q["phases"][-1]["last_return"] and q["arrival"]==q["phases"][0]["offer"]
    return run,{(q["qid"],n):phases[g["tag"]]["rows"] for q in queries.values() for n,g in enumerate(q["phases"])}


if __name__=="__main__":
    clean,baseline=check_arm("control")
    cecc,pressure=check_arm("cecc")
    assert baseline==pressure
    for key in ("server_sha256","search_algorithm_sha256","driver_sha256","mirror_sha256","reference_sha256","first16_frozen_qids","pages","offers"):
        assert clean[key]==cecc[key]
    diffs=[]
    for a,b in zip(clean["queries"],cecc["queries"],strict=True):
        for key in ("qid","method","arrival","answer","official_hits","payload_sha256"):
            assert a[key]==b[key]
        assert [(s["n"],s["candidate_ids_sha256"]) for s in a["phases"]]==[(s["n"],s["candidate_ids_sha256"]) for s in b["phases"]]
        diffs.append(dict(qid=a["qid"],method=a["method"],arrival_ps=a["arrival"],control_response_ps=a["response"],
                          cecc_response_ps=b["response"],added_ps=b["response"]-a["response"]))
    summary={}
    for method in ("ivf","graph"):
        group=[r for r in diffs if r["method"]==method]
        summary[method]={mode:dict(min=min(r[mode] for r in group),median=statistics.median(r[mode] for r in group),
                                    max=max(r[mode] for r in group)) for mode in ("control_response_ps","cecc_response_ps","added_ps")}
        summary[method]["official_hits_of_80"]=sum(q["official_hits"] for q in clean["queries"] if q["method"]==method)
    output=dict(pages=clean["pages"],bytes=4096*clean["pages"],native_offers=clean["offers"],
                input_query_count=len(diffs),server_sha256=clean["server_sha256"],algorithm_sha256=clean["search_algorithm_sha256"],
                driver_sha256=clean["driver_sha256"],summary=summary,per_query=diffs,
                last_return_ps={r["arm"]:r["last_return_ps"] for r in (clean,cecc)},
                drain_ps={r["arm"]:r["drain_ps"] for r in (clean,cecc)},
                peak_native_concurrent_clients={r["arm"]:r["wire"]["peak_distinct_queries_in_native_FG_ISSUE_to_FG_COMPLETE"] for r in (clean,cecc)},
                maintenance_witness=cecc["wire"])
    (HERE/"result.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({k:v for k,v in output.items() if k!="per_query"},indent=2))
