import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,hashlib,platform,subprocess
from pathlib import Path
import numpy as np
import faiss
ROOT=Path(__file__).resolve().parent
io=json.loads((ROOT/'io_summary.json').read_text());fb=json.loads((ROOT/'feedback_choices.json').read_text());surf=np.load(ROOT/'feedback_surface.npz');batch=json.loads((ROOT/'batch_summary.json').read_text());z=np.load(ROOT/'index_arrays.npz')
assert len(io['rows'])==3*128*3
for r in io['rows']:
 qi=r['qid'];a=fb[r['policy']][qi];assert abs(r['recall']-surf['recall'][qi,a])<1e-12
 pg=surf['feedback_pages'] if r['policy'].startswith('exact') else surf['pages'];assert r['pages']==pg[qi,a]
for q in range(128,256):
 for pol in ['static_256','no_feedback_256','exact_feedback32_256']:
  rows=[r for r in io['rows'] if r['qid']==q and r['policy']==pol];assert len({tuple(r['ids']) for r in rows})==1
assert all(all(e==0 for e in r['max_abs_error'].values()) for r in batch['rows'])
rng=np.random.default_rng(20261118)
def bootstrap(a,b):
 samples=rng.integers(0,len(a),(10000,len(a)));delta=(a[samples].mean(1)/b[samples].mean(1)-1)*100
 return dict(percent_change=float((a.mean()/b.mean()-1)*100),ci95=np.quantile(delta,[.025,.975]).tolist())
def series(policy,key):return np.array([np.mean([r[key] for r in io['rows'] if r['qid']==q and r['policy']==policy]) for q in range(128,256)])
cmp={k:bootstrap(series('exact_feedback32_256',k),series('no_feedback_256',k)) for k in ['native_io_ms','read_plus_page_copy_ms','pages']}
rr=series('exact_feedback32_256','recall')-series('no_feedback_256','recall');samples=rng.integers(0,128,(10000,128));cmp['recall_difference_pp']=dict(mean=float(rr.mean()*100),ci95=np.quantile(rr[samples].mean(1)*100,[.025,.975]).tolist())
# Check trace ADC scores against Faiss IVFPQ on the same index and routes.
faiss.omp_set_num_threads(1);idx=faiss.read_index(str(ROOT/'index.faiss'));check=[]
for qi in [0,31,127,128,191,255]:
 t=np.load(ROOT/'traces'/f'q{qi:03d}.npz')
 for p in [8,64]:
  idx.nprobe=p;ds,ids=idx.search(z['queries'][qi:qi+1],1024);end=int(t['ends'][p-1]);lookup={int(id):float(d) for id,d in zip(t['ids'][:end],t['approx'][:end])};delta=max(abs(lookup[int(i)]-float(d)) for i,d in zip(ids[0],ds[0]));assert delta<.2,delta
  own=t['ids'][:end][np.lexsort((t['ids'][:end],t['approx'][:end]))[:1024]];overlap=len(np.intersect1d(own,ids[0]))/1024
  check.append(dict(qid=qi,nprobe=p,max_abs_score_difference=delta,top1024_overlap=overlap))
out=dict(checks=dict(io_rows=1152,io_outputs_match_offline_labels=True,physical_pages_match_accounting=True,repeats_identical=True,all_batch_active_scores_bit_exact=True,adc_faiss=check),
 paired_feedback_vs_no_feedback=cmp,host=platform.uname()._asdict(),numpy=np.__version__,faiss=faiss.__version__,
 source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.iterdir() if p.suffix in ['.py','.cpp','.so']},
 protocol_limits=['SIFT1M only','IVFPQ rather than full Recast/RaBitQ/QBAT implementations','ridge policy is a probe, not strongest learned selector','I/O replay excludes ADC/model and exact-feedback CPU time','batch operator is full-vector refinement after PQ selection, not progressive bit-level pruning','related-query sets are deliberately constructed from actual query vectors, not an observed arrival trace','BLAS baseline includes per-call norms; indexed sparse winner is sufficient but all alternative implementations are not optimal'])
(ROOT/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
