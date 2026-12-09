import json,time,concurrent.futures
from event_checks import P,V,run
assert json.loads((P/'fast_cta/GPU_COMPLETE.json').read_text())['pass_']
assert all(r['recall']==1 for r in json.loads((P/'fast_cta/resident_results.json').read_text())['results'])
# Freeze original control/merge costs; only replace S by this additional CTA implementation.
s=[l for l in (P/'fast_cta/cost_cta.txt').read_text().splitlines() if l.startswith('S ')]+[l for l in (P/'cost_warp.txt').read_text().splitlines() if not l.startswith('S ')]
cost=P/'cost_ctafast.txt';cost.write_text('\n'.join(s)+'\n')
while not (P/'EVENT_COMPLETE.json').exists():time.sleep(5)
assert json.loads((P/'EVENT_COMPLETE.json').read_text())['pass_']
jobs=[(m,q,s) for m in ['A','Ac','B','C'] for q in range(2) for s in [0,1]]
def job(j):
 m,q,s=j;name=f'{m}_q{q}_ctafast_split{s}';dest=P/'events'/name
 if (dest/'PASS.json').exists():return
 print('START',name,flush=True)
 run(V/'data/test'/f'{m}_w16'/f'{q:04}.bin',V/'data'/('train_paths.inv' if m=='C' else 'graph_bnp.inv'),cost,dest,s)
 print('PASS',name,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for i in range(0,len(jobs),4):
  fs=[pool.submit(job,j) for j in jobs[i:i+4]]
  for f in fs:f.result()
(P/'FAST_EVENT_COMPLETE.json').write_text(json.dumps(dict(pass_=True,cases=len(jobs),workers=4)))
