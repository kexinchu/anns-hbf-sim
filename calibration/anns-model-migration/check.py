"""Verify the published aggregates against the per-query records, using only the standard library."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
root=json.loads((HERE/"result.json").read_text())
raw=(HERE/root["per_query_file"]).read_bytes()
assert hashlib.sha256(raw).hexdigest()==root["per_query_sha256"]
assert hashlib.sha256((HERE/"probe.py").read_bytes()).hexdigest()==root["program_sha256"]
detail=json.loads(gzip.decompress(raw))
for ds,corpus in root["cohorts"].items():
    for start,groups in corpus["fractions"].items():
        rows=detail[ds][start]
        assert len(rows)==len({r["qid"] for r in rows})==corpus["queries"]
        for r in rows:
            assert r["known"]==round(float(start)*corpus["docs"])+r["position"]*root["budget"]
            old,anchor=r["old_window"],r["all_new_anchors"]
            assert old["documents"]==anchor["documents"]==root["budget"]
            assert (anchor["top10_hits"]-old["top10_hits"]==
                    anchor["recovered_outside_old_paid_window"]-anchor["lost_inside_old_paid_window"])
            via=r["known"]/corpus["docs"]>=root["progress_gate"]
            assert r["progress_gate"]==(anchor if via else old)
            assert r["gated_token_capped"]==(r["all_new_token_capped"] if via else old)
            assert r["gated_token_capped"]["documents"]<=old["documents"]
            assert r["gated_token_capped"]["approx_new_tokens"]<=old["approx_new_tokens"]
        for group,subset in (("first",[r for r in rows if r["position"]==0]),
                             ("later",[r for r in rows if r["position"]>0]),("all",rows)):
            agg=groups[group]
            assert len(subset)==agg["n"]
            for method,reported in agg["means"].items():
                for metric,y in reported.items():
                    assert math.isclose(mean(r[method][metric] for r in subset),y,abs_tol=1e-10)
            for pair,metrics in agg["paired"].items():
                a,b=pair.split("_minus_")
                for metric,y in metrics.items():
                    delta=[r[a][metric]-r[b][metric] for r in subset]
                    assert math.isclose(mean(delta),y["mean"],abs_tol=1e-10)
                    assert sum(d>1e-10 for d in delta)==y["wins"]
                    assert sum(d< -1e-10 for d in delta)==y["losses"]
                    assert len(delta)-y["wins"]-y["losses"]==y["ties"]
print("Two aligned corpora, three initial fractions, all per-query budgets, gates, reported means and paired counts verified.")
