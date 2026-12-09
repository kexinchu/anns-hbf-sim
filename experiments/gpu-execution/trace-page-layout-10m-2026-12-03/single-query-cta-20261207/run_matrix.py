import json,hashlib,concurrent.futures
from checks import P,V,run
assert json.loads((P/'GPU_COMPLETE.json').read_text())['pass_'] and json.loads((P/'EVENT_GATE.json').read_text())['extra_negative']
manifest=dict(goals=[1,8,16,32],cal_query=0,test_queries=[0,1],frames=32,readycap=128,cache_MiB=256,concurrency=1,workers=4,producer_CTA_threads=32,conditional=True,profile='observed CTA lead relative to last observed CTA; last CTA conservatively at batch end',hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['replay','replay.cpp','queue.cu','queue.cubin','cost_s0.txt','cost_s1.txt','lead_s0.txt','lead_s1.txt','checks.py','run_matrix.py']})
mh=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();(P/'MANIFEST.json').write_text(json.dumps(manifest,indent=2))
def job(j):
 subset,m,q,kind,g=j;s=int(kind=='split');early=int(kind!='batch');dest=P/'events'/f'{subset}_{m}_q{q}_{kind}_g{g}'
 if (dest/'VALIDATED.json').exists():
  v=json.loads((dest/'VALIDATED.json').read_text());assert v['manifest']==mh;return v
 print('START',dest.name,flush=True);r=run(V/'data'/subset/f'{m}_w16'/f'{q:04}.bin',V/'data'/('train_paths.inv' if m=='C' else 'graph_bnp.inv'),P/f'cost_s{s}.txt',dest,s,g,early=early)
 v=dict(manifest=mh,method=m,query=q,kind=kind,goal=g,latency_ps=r['query']['response_ps'],name=dest.name);(dest/'VALIDATED.json').write_text(json.dumps(v));print('PASS',dest.name,flush=True);return v

def execute(js):
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  rows=[]
  for i in range(0,len(js),4):rows += [f.result() for f in [pool.submit(job,j) for j in js[i:i+4]]]
  return rows
cal=execute([('cal',m,0,k,g) for m in ['A','Ac','B','C'] for k in ['batch','cta','split'] for g in [1,8,16,32]])
selected={m:{k:min((r for r in cal if r['method']==m and r['kind']==k),key=lambda r:r['latency_ps'])['goal'] for k in ['batch','cta','split']} for m in ['A','Ac','B','C']}
(P/'SELECTED.json').write_text(json.dumps(selected,indent=2));print('SELECTED',selected,flush=True)
# All get same-goal controls including previous8; batch controls isolate per-CTA change under current costs.
js=[('test',m,q,k,g) for m in selected for q in [0,1] for k in ['cta','split'] for g in sorted({8,*selected[m].values()})]
js += [('test',m,q,'batch',g) for m in selected for q in [0,1] for g in sorted({8,selected[m]['cta'],selected[m]['batch']})]
rows=execute(js);(P/'COMPLETE.json').write_text(json.dumps(dict(pass_=True,cal_cases=len(cal),test_cases=len(rows),manifest=mh)))
