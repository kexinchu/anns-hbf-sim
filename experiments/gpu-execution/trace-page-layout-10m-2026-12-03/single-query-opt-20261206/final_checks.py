from pathlib import Path
import json,csv,hashlib
P=Path(__file__).resolve().parent
for f in ['GPU_COMPLETE.json','EVENT_COMPLETE.json','FAST_EVENT_COMPLETE.json','EVENT_GATE.json','fast_cta/GPU_COMPLETE.json']:
 assert json.loads((P/f).read_text())['pass_'],f
checks=[]
for m in ['A','Ac','B','C']:
 for q in range(2):
  base=json.loads((P/'events'/f'{m}_q{q}_warp_split0/PASS.json').read_text())
  for k in ['warp','cta','ctafast']:
   for sp in [0,1]:
    name=f'{m}_q{q}_{k}_split{sp}';p=P/'events'/name;c=json.loads((p/'PASS.json').read_text());a=c['query'];s=c['summary'];b=base['query'];bs=base['summary']
    assert c['check']['pass_']
    assert (a['pages'],a['scores'],a['cache_bytes'])==(b['pages'],b['scores'],b['cache_bytes'])
    assert set(c['first_request_ps'])==set(base['first_request_ps'])
    assert s['reserved_HBM_bytes']==bs['reserved_HBM_bytes']<=8<<30
    assert s['peak_read_credits']<=32 and s['peak_frames']<=32 and s['peak_ready_leases']<=128
    assert s['HBM_write_bytes']==4096*a['pages'] and a['cache_bytes']<=256<<20
    assert s['merge_service_ps']==bs['merge_service_ps'] and s['control_service_ps']==bs['control_service_ps']
    assert s['GPU_busy_union_ps']==sum(s[x] for x in ['score_service_ps','merge_service_ps','control_service_ps'])<=a['response_ps']
    assert not s['physical_HBF_calibrated'];checks.append(name)
for source in [P,P/'fast_cta']:
 r=json.loads((source/'resident_results.json').read_text())['results'];assert len(r)==80 and all(x['recall']==1 for x in r)
 for m in ['A','Ac','B','C']:
  for q in range(2):assert len({x['path_sha256'] for x in r if x['mode']==m and x['query']==q})==1
(P/'FINAL_CHECKS.json').write_text(json.dumps(dict(pass_=True,event_cases=len(checks),resident_timing_runs=160,resource_and_path_counts_verified=True,checks=checks),indent=2))
excluded={'cupy','cuda','__pycache__'}
hashes={str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest() for p in P.rglob('*') if p.is_file() and p.name!='SHA256.json' and not (set(p.relative_to(P).parts)&excluded)}
(P/'SHA256.json').write_text(json.dumps(hashes,indent=2));print('FINAL PASS',len(checks),'event cases,160 resident timing repetitions')
