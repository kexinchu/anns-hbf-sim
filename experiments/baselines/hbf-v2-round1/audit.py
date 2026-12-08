import csv,json,hashlib
from pathlib import Path
import numpy as np
from collections import Counter
r=Path(__file__).resolve().parent
src=r/'search_sample.csv'
rows=list(csv.DictReader(src.open()))
t=np.sort([int(x['server_timestamp_epoch_ms']) for x in rows])
z={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'rows':len(t),'sessions':len(set(x['session_id_hash'] for x in rows)),'min_gap_ms':int(np.diff(t).min()),'max_gap_ms':int(np.diff(t).max()),'span_days':float(np.ptp(t)/86400000),'eligible_pairs':{w:sum(int(np.count_nonzero(t[i+1:]-a<=w)) for i,a in enumerate(t)) for w in (1,10,100,1000)},'natural_reversal_rate':None,'incremental_QPS':None}
# Counterfactual packing diagnostic only. No timestamps are attached to LAION IDs.
ids=np.load(r.parent/'hbf-anns-gate1-2026-11-12/candidates-rabitq7-p1024-test.npz')['ids'][:,:16]
z['laion_all_ready_diagnostic']=[]
for records in (7,15,32,64):
    groups=[set(map(int,row//records)) for row in ids]
    c=Counter(p for g in groups for p in g)
    z['laion_all_ready_diagnostic'].append(dict(assumed_records_per_refine_page=records,query_page_pairs=sum(c.values()),multi_consumer_pages=sum(v>1 for v in c.values()),queries_with_any_shared_page=sum(any(c[p]>1 for p in g) for g in groups),total_queries=len(ids)))
(r/'results.json').write_text(json.dumps(z,indent=2));print(z)
