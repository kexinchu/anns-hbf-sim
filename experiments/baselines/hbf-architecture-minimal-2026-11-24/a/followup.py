"""Predeclared tune-only follow-up and executed rate intervention."""
from pathlib import Path
import json,subprocess,sys,time
import numpy as np
root=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24');a=root/'a';out=a/'followup';out.mkdir(exist_ok=True)
for n in [256,512]:
 ids=np.load(a/'tune256-1408/np1408-float16-candidates.npy')[:n,:32];counts=np.bincount((ids//2).ravel(),minlength=5002240);rand=np.random.default_rng(20261124).permutation(len(counts));rank=rand[np.argsort(-counts[rand],kind='stable')];np.save(out/f'rank256-r32-n{n}.npy',rank)
plan=dict(reason='PQ256R32 already met the original tune safety margin .96699 before heldout; complete this strong candidate and specialized materialized fine control before interpreting rate crossing',tune_quality='0:512',selection_queries='256:512',test_queries='512:4608',selection_rule='max tune validation throughput with full tune recall>=.965 and validation recall>=.96; no test feedback',cap_bytes_per_second=1e9,gate='shared VisibleRateStore; artificial per-window completion visibility intervention, not HBF')
(out/'plan-before-runs.json').write_text(json.dumps(plan,indent=2))
def run(name,pq,R,inner,refine,start,count,rank,cap=0,cache=-1):
 path=out/name;assert not path.exists();idx='pq128-fixed' if pq==128 else 'pq256-fixed-v2';args=[sys.executable,str(a/'bench_supply.py'),'--index',str(a/'shared'/idx/'index.bin'),'--shared',str(a/'shared/pq64'),'--rank',str(rank),'--out',str(path),'--mode','candidate','--nprobe','1408','--r',str(R),'--batch','128','--internal-batch',str(inner),'--lut','float16','--refine',refine,'--start',str(start),'--count',str(count),'--repeats','2','--cache-pages',str(cache),'--reserve-mib','128','--prefault-host','--visible-gbps',str(cap)]
 print('RUN',name,flush=True)
 with (out/(name+'.log')).open('w') as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 row=dict(name=name,pq=pq,R=R,inner=inner,refine=refine,rank=str(rank),cap=cap,cache=cache,path=str(path),returncode=r.returncode,args=args)
 if r.returncode==0:
  row['summary']=json.loads((path/'summary.json').read_text());tl=[json.loads(s) for s in (path/'timeline.jsonl').read_text().splitlines()];v=[x for x in tl if 256<=x['lo']<512];row['validation_qps']=sum(x['hi']-x['lo'] for x in v)/sum(x['wall_s'] for x in v) if v else None;row['validation_recall']=sum(x['recall_at10']*(x['hi']-x['lo']) for x in v)/sum(x['hi']-x['lo'] for x in v) if v else None
 else:row['error_tail']=(out/(name+'.log')).read_text()[-2000:]
 print(json.dumps(row),flush=True);return row
rows=[]
for fine in ['native','stream']:
 for inner in [16,32,64,128]:
  rows.append(run(f'tune256-r32-{fine}-i{inner}',256,32,inner,fine,0,512,out/'rank256-r32-n256.npy'));(out/'tuning.json').write_text(json.dumps(rows,indent=2))
old=json.loads((a/'endpoints-v2/frozen.json').read_text());scfg=json.loads((a/'endpoints-v2/tune-pq128-i32-stream-cache-1/config.json').read_text());fused_cache=scfg['store']['cache_pages']-131072-4096
fused=run('tune128-r2048-fused-i32',128,2048,32,'fused',256,256,a/'rank128-r2048-tune256.npy',cache=fused_cache);rows.append(fused);(out/'tuning.json').write_text(json.dumps(rows,indent=2))
good=[r for r in rows if r['pq']==256 and r['returncode']==0 and r['validation_recall']>=.96 and all(s['recall_at10']>=.965 for s in r['summary']['results'])];assert good
high=max(good,key=lambda r:r['validation_qps']);low=dict(pq=128,R=2048,inner=32,refine='stream',cache=-1,rank=str(a/'rank128-r2048.npy'))
oldlow=old['chosen']['128']['qps']
if fused['returncode']==0 and fused['validation_recall']>=.96 and fused['validation_qps']>oldlow:low.update(inner=32,refine='fused',cache=fused_cache)
high.update(rank=str(out/'rank256-r32-n512.npy'));chosen=[low,high];(out/'frozen.json').write_text(json.dumps(dict(plan=plan,chosen=chosen,selection_complete_before_followup_test=True),indent=2))
results=[]
for r in chosen:
 for cap in [0,1]:
  results.append(run(f'test-pq{r["pq"]}-r{r["R"]}-{r["refine"]}-i{r["inner"]}-cap{cap}',r['pq'],r['R'],r['inner'],r['refine'],512,4096,Path(r['rank']),cap=cap,cache=r['cache']));(out/'test_results.json').write_text(json.dumps(results,indent=2))
print('COMPLETE',flush=True)
