from pathlib import Path
import os,time,subprocess,json,random,statistics
r=Path('/home/kexin/gpu-rabitq-online-20261119')
while not (r/'bench_order_control').exists():time.sleep(2)
p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
if p.stdout.strip():raise RuntimeError(p.stdout)
e=os.environ.copy();e.update(POOL='1',HIGH_DIM='1',DEVICE_CACHE='1');e['LD_LIBRARY_PATH']=':'.join(str(p) for p in Path('/home/kexin/GPU-CPU-ANNS/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
cwd='/data/gpu-rabitq-feedback-highdim'
def run(out,v,sort,warm,stale,j,calibrate=False,count=False):
 name=f'{v}_s{sort}_w{warm}_st{stale}_r{j}';env=e.copy();env.update(MIN_SORT_PAIRS=str(sort),WARMUP=str(warm),OUT=str(out/name))
 if calibrate:env['CALIBRATE']='1'
 if stale:env['STALE_CONTROL']='1'
 if count:env.update(COUNT_PATH=str(out/name),LIMIT='128')
 with open(out/(name+'.jsonl'),'w') as f,open(out/(name+'.err'),'w') as err:subprocess.run([str(r/('bench_order_'+v)),'32','64','1' if count else ('5' if calibrate else '7')],cwd=cwd,env=env,stdout=f,stderr=err,check=True)
 a=[json.loads(x) for x in (out/(name+'.jsonl')).read_text().splitlines() if x.startswith('{')];a=[x for x in a if x['repeat']>=0]
 result={'variant':v,'sort':sort,'warmup':warm,'stale':stale,'repeat':j,'median_ms':statistics.median(x['ms'] for x in a),'recall_min':min(x['recall'] for x in a),'recall_max':max(x['recall'] for x in a)};print(name,result,flush=True);return result
out=r/'order_calibrate';out.mkdir(exist_ok=True);jobs=[(v,s,w) for v in ['baseline','control'] for s in [0,1000000] for w in [0,1,4]];random.Random(44).shuffle(jobs)
results=[run(out,v,s,w,0,0,True) for v,s,w in jobs]
base=min((x for x in results if x['variant']=='baseline' and x['recall_min']>=.95),key=lambda x:x['median_ms'])
best=min((x for x in results if x['variant']=='control' and x['recall_min']>=.95),key=lambda x:x['median_ms'])
(r/'order_selection.json').write_text(json.dumps({'baseline':base,'consumer':best,'calibration':results},indent=2))
configs=set([('baseline',0,1,0),('control',0,1,0),('control',0,1,1),('baseline',base['sort'],base['warmup'],0),('control',base['sort'],base['warmup'],0),('control',best['sort'],best['warmup'],0),('control',best['sort'],best['warmup'],1)])
out=r/'order_evaluate';out.mkdir(exist_ok=True);jobs=[(*x,j) for j in range(3) for x in sorted(configs)];random.Random(45).shuffle(jobs)
results=[run(out,*x) for x in jobs];(r/'order_results.json').write_text(json.dumps(results,indent=2))
out=r/'counts';out.mkdir(exist_ok=True)
for s,w in sorted(set([(0,1),(best['sort'],best['warmup'])])):
 for stale in [0,1]:run(out,'control',s,w,stale,0,count=True)
print('ORDER_DONE',flush=True)
