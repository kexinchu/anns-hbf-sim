import json,concurrent.futures
from event_checks import P,V,run
assert json.loads((P/'EVENT_GATE.json').read_text())['pass_']
assert json.loads((P/'GPU_COMPLETE.json').read_text())['pass_']
# Same actual recall checked on these frozen two queries, no latency-based query choice.
r=json.loads((P/'resident_results.json').read_text())['results'];assert len({v['recall'] for v in r})==1,'pilot methods do not have identical recall'
jobs=[(m,q,k,s) for m in ['A','Ac','B','C'] for q in range(2) for k in ['warp','cta'] for s in [0,1]]
def job(j):
 m,q,k,s=j;name=f'{m}_q{q}_{k}_split{s}';dest=P/'events'/name
 if (dest/'PASS.json').exists():return
 print('START',name,flush=True)
 run(V/'data/test'/f'{m}_w16'/f'{q:04}.bin',V/'data'/('train_paths.inv' if m=='C' else 'graph_bnp.inv'),P/f'cost_{k}.txt',dest,s)
 print('PASS',name,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for i in range(0,len(jobs),4):
  fs=[pool.submit(job,j) for j in jobs[i:i+4]]
  for f in fs:f.result()
(P/'EVENT_COMPLETE.json').write_text(json.dumps(dict(pass_=True,cases=len(jobs),concurrency=1,workers=4)))
