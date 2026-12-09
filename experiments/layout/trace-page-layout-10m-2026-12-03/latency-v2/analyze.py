import json,csv
from pathlib import Path
from trace_io import P,read_trace
import numpy as np

def main():
 assert json.loads((P/'runs/COMPLETE.json').read_text())['pass_']
 out=P/'analysis';out.mkdir(exist_ok=True);rows=[]
 for f in sorted((P/'runs').glob('*/PASS.json')):
  passed=json.loads(f.read_text());folder=f.parent;rr=[json.loads(l) for l in (folder/'result.jsonl').read_text().splitlines()];s=rr[-1];qq=rr[:-1];r={k:passed[k] for k in ['name','split','tag','tile','score_kernel_calls']};r['mode']=r['tag'].split('_')[0]
  r.update(mean_response_us=float(np.mean([q['response_ps'] for q in qq]))/1e6,makespan_us=s['makespan_ps']/1e6,pages=float(np.mean([q['pages'] for q in qq])),scores=float(np.mean([q['scores'] for q in qq])),reserved_HBM_bytes=s['reserved_HBM_bytes'],peak_frames=s['peak_frames'],peak_read_credits=s['peak_read_credits'])
  for key in ['HBF_outstanding_union','GPU_busy_union','overlap','score_service','merge_service','control_service']:r[key+'_us']=s[key+'_ps']/1e6
  r['HBF_only_us']=r['HBF_outstanding_union_us']-r['overlap_us'];r['GPU_only_us']=r['GPU_busy_union_us']-r['overlap_us'];r['neither_us']=r['makespan_us']-r['GPU_busy_union_us']-r['HBF_only_us'];assert r['neither_us']>=-1e-6
  traces=[read_trace(p) for p in (P/'data'/r['split']/(r['tag']+'.list')).read_text().splitlines()]
  truth=np.load(P/'data'/('gt_cal8.npy' if r['split']=='cal' else 'gt_test8.npy'));r['recall_latency_cohort']=float(np.mean([len(set(map(int,t['answers']))&set(map(int,g)))/10 for t,g in zip(traces,truth)]))
  r['rounds']=float(np.mean([t['stats'][1] for t in traces]));r['navigation_epochs']=float(np.mean([len(t['waves']) for t in traces]));r['navigation_admissions']=float(np.mean([sum(len(w['nav']) for w in t['waves']) for t in traces]));r['cached_later_admissions']=float(np.mean([sum(len(set(map(int,w['nav']))-set(map(int,w['ids']))) for w in t['waves']) for t in traces]));rows.append(r)
 lookup={r['name']:r for r in rows};br=json.loads((P/'runs/brackets.json').read_text());matched={}
 keys=['mean_response_us','makespan_us','pages','scores','rounds','navigation_epochs','navigation_admissions','cached_later_admissions','score_kernel_calls','HBF_outstanding_union_us','GPU_busy_union_us','overlap_us','score_service_us','merge_service_us','control_service_us','HBF_only_us','GPU_only_us','neither_us']
 for mode,b in br.items():
  l=lookup[f"test_{b['lower']['tag']}_t{b['tile']}"];h=lookup[f"test_{b['upper']['tag']}_t{b['tile']}"];alpha=b['upper_weight'];r={k:(1-alpha)*l[k]+alpha*h[k] for k in keys}
  r.update(mode=mode,lower=b['lower']['tag'],upper=b['upper']['tag'],upper_weight=alpha,tile=b['tile'],target_recall=.955)
  for k in ['pages','rounds','scored']:r['quality4096_'+k]=None if b['lower'][k] is None else (1-alpha)*b['lower'][k]+alpha*b['upper'][k]
  matched[mode]=r
 deltas={}
 for a,b in [('A','Ac'),('Ac','B'),('B','C'),('Ac','C'),('A','C')]:deltas[b+'/'+a]={k:100*(matched[b][k]/matched[a][k]-1) for k in ['mean_response_us','makespan_us','pages','scores','score_kernel_calls','rounds','quality4096_pages','quality4096_rounds']}
 result=dict(conditional_simulation=True,GPU_stage_model_validated=True,physical_HBF_calibrated=False,hardware_search_accepted=False,quality_target=.955,quality_queries=4096,latency_queries=8,matched=matched,deltas=deltas,endpoints=rows,brackets=br,selected=json.loads((P/'runs/selected.json').read_text()))
 (out/'results.json').write_text(json.dumps(result,indent=2))
 with (out/'endpoints.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(dict(matched=matched,deltas=deltas),indent=2))
if __name__=='__main__':main()
