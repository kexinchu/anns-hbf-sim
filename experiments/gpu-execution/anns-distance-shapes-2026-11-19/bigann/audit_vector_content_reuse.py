"""Exact 128-byte equality sanity check, public frozen BIGANN payload; CPU only."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np,json,hashlib,time,argparse,datetime
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();P=Path(a.data);O=Path(a.out);O.mkdir(exist_ok=True,parents=True)
X=np.load(P/'vectors.npy',mmap_mode='r');IDs=np.load(P/'ids.npy',mmap_mode='r');assert X.shape==(1024,20000,128) and X.dtype==np.uint8 and IDs.shape==(1024,20000)
start=time.monotonic();rows=[]
# np.void compares every byte, including embedded zero bytes; no probabilistic hash equality.
for lo in range(0,1024,128):
 t=time.monotonic();q_content=[];q_ids=[];qcounts=[]
 for q in range(lo,lo+128):
  rec=np.asarray(X[q]).view(np.dtype('V128')).reshape(-1)
  u=np.unique(rec);v=np.unique(IDs[q]);q_content.append(u);q_ids.append(v)
  qcounts.append(dict(query_row=q,unique_vector_contents=len(u),unique_ids=len(v),duplicate_vector_occurrences=20000-len(u),duplicate_id_occurrences=20000-len(v)))
 n=128*20000;cs=sum(map(len,q_content));ci=sum(map(len,q_ids));uc=len(np.unique(np.concatenate(q_content)));ui=len(np.unique(np.concatenate(q_ids)))
 r=dict(row_begin=lo,row_end=lo+128,batch=128,candidate_occurrences=n,per_query_content_unique_sum=cs,per_query_id_unique_sum=ci,batch_unique_vector_contents=uc,batch_unique_ids=ui,within_query_duplicate_content_occurrences=n-cs,within_query_duplicate_id_occurrences=n-ci,cross_query_redundant_content_occurrences=cs-uc,cross_query_redundant_id_occurrences=ci-ui,cross_query_content_reuse_fraction_of_query_deduplicated=(cs-uc)/cs,cross_query_id_reuse_fraction_of_query_deduplicated=(ci-ui)/ci,total_content_redundancy_fraction=(n-uc)/n,total_id_redundancy_fraction=(n-ui)/n,additional_union_reduction_from_content_vs_id=ui-uc,additional_union_reduction_fraction_of_candidates=(ui-uc)/n,queries=qcounts,cpu_wall_seconds=time.monotonic()-t)
 rows.append(r);print(json.dumps({k:v for k,v in r.items() if k!='queries'}),flush=True)
 totals={k:sum(r[k] for r in rows) for k in ['candidate_occurrences','per_query_content_unique_sum','per_query_id_unique_sum','batch_unique_vector_contents','batch_unique_ids','within_query_duplicate_content_occurrences','within_query_duplicate_id_occurrences','cross_query_redundant_content_occurrences','cross_query_redundant_id_occurrences','additional_union_reduction_from_content_vs_id']}
 for kind in ['content','id']:
  totals[f'cross_query_{kind}_reuse_fraction_of_query_deduplicated']=totals[f'cross_query_redundant_{kind}_occurrences']/totals[f'per_query_{kind}_unique_sum']
 totals['additional_union_reduction_fraction_of_candidates']=totals['additional_union_reduction_from_content_vs_id']/totals['candidate_occurrences']
 report=dict(complete=len(rows)==8,cpu_only=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_manifest_sha256=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest(),method='Exact np.unique on V128 records; query dedup first, then 128-query union. Every byte compared, no hash collisions. Original IDs counted separately.',semantics='Counts redundant candidate occurrences after per-query content dedup, not number of shared pairs or scheduler speedup. Identical bytes with distinct IDs may share distance arithmetic but cannot drop IDs before exact top10 tie-breaking. Fixed contiguous batches; no GPU or I/O-scheduling measurement.',threads_requested=1,rows=rows,totals=totals,cpu_wall_seconds=time.monotonic()-start)
 (O/'vector_content_reuse.json').write_text(json.dumps(report,indent=2))
md=['# Exact vector-content reuse sanity check','','Public real BIGANN frozen candidates; 1024 queries, R=20000, uint8 D=128. Eight consecutive B=128 batches. CPU-only exact 128-byte comparisons.','','| Rows | Within-query duplicate bytes occurrences | Cross-query repeated byte occurrences | Cross-query repeated ID occurrences | Extra union reduction from bytes |','|---|---:|---:|---:|---:|']
for r in rows:md.append(f'| {r["row_begin"]}:{r["row_end"]} | {r["within_query_duplicate_content_occurrences"]} | {r["cross_query_redundant_content_occurrences"]} | {r["cross_query_redundant_id_occurrences"]} | {r["additional_union_reduction_from_content_vs_id"]} |')
md+=['',f'Across batches, content cross-query reuse after within-query dedup: {totals["cross_query_content_reuse_fraction_of_query_deduplicated"]*100:.6f}%; ID reuse: {totals["cross_query_id_reuse_fraction_of_query_deduplicated"]*100:.6f}%. Additional union reduction from grouping exact contents instead of IDs: {totals["additional_union_reduction_fraction_of_candidates"]*100:.6f}% of all candidate occurrences.','',report['semantics'],'','This is content sharing only. It does not rule out locality within cache lines, shared prefixes, compressed representation reuse, or other non-identical-data efficiencies. It is not a bound on whole-system speedup.','']
(O/'vector_content_reuse.md').write_text('\n'.join(md))
print('COMPLETE',json.dumps(totals),flush=True)
