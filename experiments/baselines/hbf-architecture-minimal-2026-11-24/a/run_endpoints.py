"""Run the common actual page materialization endpoint; no HBF emulation."""
import argparse,json,subprocess,time,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('phase',choices=['tune','test']);a=p.parse_args()
root=Path('/home/kec23008/hbf-architecture-minimal-2026-11-24');out=root/'a/endpoints-v2';out.mkdir(exist_ok=True)
configs={128:dict(index='pq128-fixed',r=2048,rank='rank128-r2048.npy'),256:dict(index='pq256-fixed-v2',r=64,rank='rank256-r64.npy')}
def run(pq,inner,refine,phase,cache=-1):
 c=configs[pq];name=f'{phase}-pq{pq}-i{inner}-{refine}-cache{cache}';dest=out/name
 assert not dest.exists(),str(dest)
 args=[sys.executable,str(root/'a/bench_stream.py'),'--index',str(root/'a/shared'/c['index']/'index.bin'),'--shared',str(root/'a/shared/pq64'),'--rank',str(root/'a'/(c['rank'].replace('.npy','-tune256.npy') if phase=='tune' else c['rank'])),'--out',str(dest),'--mode','candidate','--nprobe','1408','--r',str(c['r']),'--batch','128','--internal-batch',str(inner),'--lut','float16','--refine',refine,'--start','256' if phase=='tune' else '512','--count','256' if phase=='tune' else '4096','--repeats','2','--cache-pages',str(cache),'--reserve-mib','128','--prefault-host']
 print('RUN',name,flush=True)
 with (out/(name+'.log')).open('w') as f:res=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 record=dict(pq=pq,inner=inner,refine=refine,cache=cache,phase=phase,returncode=res.returncode,path=str(dest),args=args)
 if res.returncode==0:
  summ=json.loads((dest/'summary.json').read_text());record['summary']=summ;record['qps']=sum(x['loop_qps'] for x in summ['results'])/len(summ['results'])
 else:record['error_tail']=(out/(name+'.log')).read_text()[-2000:]
 print(json.dumps(record),flush=True);return record
if a.phase=='tune':
 rows=[];chosen={}
 for pq in [128,256]:
  for refine in ['native','stream']:
   for inner in [16,32,64,128]:
    rows.append(run(pq,inner,refine,'tune'));(out/'tuning.json').write_text(json.dumps(rows,indent=2))
  good=[x for x in rows if x['pq']==pq and x['returncode']==0 and all(r['recall_at10']>=.96 for r in x['summary']['results'])];assert good,'No valid endpoint'
  best=max(good,key=lambda x:x['qps'])
  chosen[str(pq)]={k:best[k] for k in ['pq','inner','refine','path','qps']}
  (out/'tuning.json').write_text(json.dumps(rows,indent=2))
 freeze=dict(tune_queries='quality0:512; cachetrain0:256 and endpoint selection256:512; final cache retrain0:512',test_queries='512:4608 untouched at freeze',target_recall=.96,route_nprobe=1408,configs=configs,chosen=chosen,notes='native internal batch and native/arrival-streaming fine selected only on tune. Static cache ranked using tune and remaining pages seed random. Hardware backend is real host RAM/PCIe, not HBF.')
 (out/'frozen.json').write_text(json.dumps(freeze,indent=2));print(json.dumps(freeze),flush=True)
else:
 frozen=json.loads((out/'frozen.json').read_text());rows=[]
 for pq in [128,256]:
  best=frozen['chosen'][str(pq)]
  for cache in [-1,0]:
   rows.append(run(pq,best['inner'],best['refine'],'test',cache));(out/'test_results.json').write_text(json.dumps(rows,indent=2))
