import json,concurrent.futures,hashlib,time
from checks import P,V,run
assert json.loads((P/'GPU_COMPLETE.json').read_text())['pass_'] and json.loads((P/'EVENT_GATE.json').read_text())['pass_']
cal=json.loads((P/'calibration.json').read_text());assert all(r['reserve_ns']>0 and r['publish_ns']>0 and r['dispatch_ns']>0 for r in cal['producer'])
manifest=dict(goals=[1,8,16,32],calibration_query=0,test_queries=[0,1],frames=32,readycap=128,cache_MiB=256,concurrency=1,workers=4,producer_agent_CTA=1,conditional=True,hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['replay','replay.cpp','queue.cu','queue.cubin','cost_s0.txt','cost_s1.txt','checks.py','run_matrix.py']})
mh=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();(P/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
def job(j):
 splitset,m,q,s,g=j;dest=P/'events'/f'{splitset}_{m}_q{q}_s{s}_g{g}'
 if (dest/'VALIDATED.json').exists():
  v=json.loads((dest/'VALIDATED.json').read_text());assert v['manifest']==mh;return v
 print('START',dest.name,flush=True);r=run(V/'data'/splitset/f'{m}_w16'/f'{q:04}.bin',V/'data'/('train_paths.inv' if m=='C' else 'graph_bnp.inv'),P/f'cost_s{s}.txt',dest,s,g)
 v=dict(manifest=mh,method=m,query=q,split=s,goal=g,latency_ps=r['query']['response_ps'],name=dest.name);(dest/'VALIDATED.json').write_text(json.dumps(v));print('PASS',dest.name,flush=True);return v

def execute(jobs):
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  # Limited active window; failure cannot spawn an unbounded backlog.
  result=[]
  for i in range(0,len(jobs),4):result += [f.result() for f in [pool.submit(job,j) for j in jobs[i:i+4]]]
  return result
calrows=execute([('cal',m,0,s,g) for m in ['A','Ac','B','C'] for s in [0,1] for g in [1,8,16,32]])
selected={m:{str(s):min((r for r in calrows if r['method']==m and r['split']==s),key=lambda r:r['latency_ps'])['goal'] for s in [0,1]} for m in ['A','Ac','B','C']}
(P/'SELECTED.json').write_text(json.dumps(selected,indent=2));print('SELECTED',selected,flush=True)
testjobs=[('test',m,q,s,g) for m in ['A','Ac','B','C'] for q in [0,1] for s in [0,1] for g in sorted(set(selected[m].values()))]
testrows=execute(testjobs)
(P/'COMPLETE.json').write_text(json.dumps(dict(pass_=True,cal_cases=len(calrows),test_cases=len(testrows),manifest=mh)))
