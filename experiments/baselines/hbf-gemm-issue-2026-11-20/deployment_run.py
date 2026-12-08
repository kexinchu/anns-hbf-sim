from pathlib import Path
exec(Path('/home/kec23008/hbf-gemm-issue-2026-11-20/cache_run.py').read_text().split('for policy in [-1')[0])
for p in [-1,50]:measure(p,-1)
rows=[]
for rep in range(20):
 for policy in ([-1,50] if rep%2==0 else [50,-1]):
  ans,r=measure(policy,rep);rows.append(r)
 DEST.joinpath('deployment_results.json').write_text(json.dumps(rows,indent=2));print('paired',rep,[(r['policy'],r['wall_ms']) for r in rows[-2:]],flush=True)
print('COMPLETE',flush=True)
