"""Resolve queries whose equal-distance set reaches the exhaustive top100 boundary."""
import json,hashlib,shutil,time
from pathlib import Path
import numpy as np
from prepare_gt import fbin,sha
p=Path(__file__).resolve().parent;src=p/'gt-v2';dst=p/'gt-v3';dst.mkdir(exist_ok=False)
ids=np.load(src/'exact_l2_ids.npy');dist=np.load(src/'exact_l2_dist.npy')
qi=json.loads((src/'shortlist_margin_audit.json').read_text())['queries_margin_le_1e_6']
x=fbin('/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin');q=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin')
started=time.perf_counter();bi=np.full((len(qi),10),-1,np.int64);bd=np.full((len(qi),10),np.inf)
for lo in range(0,len(x),32768):
    xb=x[lo:lo+32768].astype(np.float64)
    for j,query in enumerate(qi):
        delta=xb-q[query].astype(np.float64);dd=np.einsum('ij,ij->i',delta,delta)
        threshold=np.partition(dd,9)[9];keep=np.flatnonzero(dd<=threshold)
        mi=np.concatenate((bi[j],keep+lo));md=np.concatenate((bd[j],dd[keep]))
        order=np.lexsort((mi,md))[:10];bi[j]=mi[order];bd[j]=md[order]
audit=[]
for j,query in enumerate(qi):
    audit.append(dict(query=query,previous=ids[query].tolist(),canonical=bi[j].tolist(),changed=not np.array_equal(ids[query],bi[j]),distances=bd[j].tolist()))
    ids[query]=bi[j];dist[query]=bd[j]
np.save(dst/'exact_l2_ids.npy',ids);np.save(dst/'exact_l2_dist.npy',dist)
v=json.loads((src/'validation.json').read_text());v.update(version='v3',parent_gt_sha256=sha(src/'exact_l2_ids.npy'),output_sha256=sha(dst/'exact_l2_ids.npy'),canonical_tie_full_corpus_checks=audit,source_tie_correction_sha256=sha(__file__),tie_correction_seconds=time.perf_counter()-started,pass_first_round_tune_and_eval_unchanged=bool(np.array_equal(ids[:512],np.load(src/'exact_l2_ids.npy')[:512]) and np.array_equal(ids[4608:4736],np.load(src/'exact_l2_ids.npy')[4608:4736])))
(dst/'validation.json').write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps(dict(audit=audit,elapsed_seconds=time.perf_counter()-started,first_round_unchanged=v['pass_first_round_tune_and_eval_unchanged'])),flush=True)
