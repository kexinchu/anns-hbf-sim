import json,statistics as s
from pathlib import Path
out={}
for filename in ['results_final.json','multiwarp_control.json','results_stream.json','results_tensor.json','occupancy_control.json']:
 d=json.load(open(filename));rows=[]
 for refresh in (False,True):
  for job in sorted({r['job'] for r in d['rows']}):
   rr=[r for r in d['rows'] if r['job']==job and r['refresh']==refresh];t=s.mean(r['wall_ms'] for r in rr);f=s.mean(r['useful_flops'] for r in rr)
   row=dict(job=job,refresh=refresh,samples=len(rr),wall_ms=t,min_ms=min(r['wall_ms'] for r in rr),max_ms=max(r['wall_ms'] for r in rr),useful_TFLOPs=f/t/1e9,qps=2048000/t,stages_ms={k:s.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},recall=s.mean(r['recall'] for r in rr),agreement=min(r['set_agreement'] for r in rr),useful_flops=f)
   for k in ['logical_gemm_flops','tile_fma_flops','score_bytes','gpu_live_bytes','device_free_bytes']:
    if k in rr[0]:row[k]=s.mean(r[k] for r in rr)
   if 'gemm' in row['stages_ms'] and 'local_top10' in row['stages_ms']:
    z=t-row['stages_ms']['local_top10']-row['stages_ms']['global_merge'];row['counterfactual_free_selection_ms']=z;row['counterfactual_free_selection_TFLOPs']=f/z/1e9
    if row.get('tile_fma_flops'):
     z2=z-row['stages_ms']['gemm']+row['stages_ms']['gemm']*f/row['tile_fma_flops'];row['linear_work_scaling_no_tile_padding_or_selection_ms']=z2;row['linear_work_scaling_no_tile_padding_or_selection_TFLOPs']=f/z2/1e9
   rows.append(row)
 out[filename]=dict(best=d.get('best'),summary=rows)
rows=out['multiwarp_control.json']['summary'];primary=[r for r in rows if not r['refresh']]
allraw=[r for fn in ['results_final.json','multiwarp_control.json'] for r in json.load(open(fn))['rows']]
out['memory_audit']=dict(max_live_GiB=max(r.get('gpu_live_bytes',r.get('live_pool_bytes',0)) for r in allraw)/1024**3,min_free_GiB=min(r['device_free_bytes'] for r in allraw)/1024**3,note='A6000 approximately48GiB total; minimum free above16GiB verifies sampled physical usage below32GiB.')
Path('final_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(primary=primary,padding=out['results_final.json']['summary'],memory=out['memory_audit']),indent=2))
