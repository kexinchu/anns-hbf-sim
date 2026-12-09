import numpy as np,json
from pathlib import Path
from prepare_gt import fbin
p=Path(__file__).resolve().parent
x=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin')
q=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
a=np.load(p/'gt-v2/exact_l2_ids.npy')
b=np.load('/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy')
rows=[]
for i in json.loads((p/'gt-v2/validation.json').read_text())['existing_mismatch_queries']:
    old=sorted(map(int,set(b[i])-set(a[i])))
    new=sorted(map(int,set(a[i])-set(b[i])))
    od=np.square(x[old].astype('f8')-q[i].astype('f8')).sum(1)
    nd=np.square(x[new].astype('f8')-q[i].astype('f8')).sum(1)
    rows.append(dict(query=i,old_only=old,new_only=new,old_distances=od.tolist(),new_distances=nd.tolist(),exact_equal_distance_multiset=bool(np.array_equal(np.sort(od),np.sort(nd))),old_minus_new_sum=float(od.sum()-nd.sum())))
out=dict(differences=len(rows),exact_tie_queries=sum(r['exact_equal_distance_multiset'] for r in rows),rows=rows)
(p/'gt-v2/old_gt_disagreements.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
print('max old excess',max(r['old_minus_new_sum'] for r in rows))
short=np.load(p/'gt-v2/exhaustive_fp32_top100.npy',mmap_mode='r');margins=[]
for lo in range(0,len(short),32):
    exact=np.square(x[short[lo:lo+32]].astype('f8')-q[lo:lo+32,None,:].astype('f8')).sum(2)
    exact.sort(axis=1);margins.extend((exact[:,99]-exact[:,9]).tolist())
audit=dict(queries=len(short),minimum_top100_to_top10_fp64_margin=min(margins),queries_margin_le_1e_6=np.flatnonzero(np.asarray(margins)<=1e-6).tolist(),scope='shortlist truncation diagnostic, not a proof of all-corpus floating-point error bounds')
(p/'gt-v2/shortlist_margin_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit))
