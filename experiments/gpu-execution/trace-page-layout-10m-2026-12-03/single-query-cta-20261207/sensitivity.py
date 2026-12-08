import json,concurrent.futures,hashlib
from checks import P,V,run
assert json.loads((P/'COMPLETE.json').read_text())['pass_']
a=json.loads((P/'profile_analysis.json').read_text());rows=[]
for r in a['summary']:
 if r['split']==0:
  for i,ns in enumerate(r['mean_upper_ns']):rows.append(f"{r['pages']} {i} {round(max(0,ns)*1000)}")
lead=P/'lead_optimistic_s0.txt';lead.write_text('\n'.join(rows)+'\n');manifest=dict(scope='One-sided conditional sensitivity favorable to coupled, NOT a fair point estimate or certified physical bound. Earliest observer-origin alignment compatible with mean Nsight intervals. Split remains main calibrated-relative model.',lead_sha256=hashlib.sha256(lead.read_bytes()).hexdigest(),goals=[1,8,16,32]);(P/'SENSITIVITY_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
def job(j):
 subset,m,q,g=j;dest=P/'sensitivity'/f'{subset}_{m}_q{q}_g{g}';print('START',dest.name,flush=True)
 r=run(V/'data'/subset/f'{m}_w16'/f'{q:04}.bin',V/'data'/('train_paths.inv' if m=='C' else 'graph_bnp.inv'),P/'cost_s0.txt',dest,0,g,early=1,lead=lead);print('PASS',dest.name,flush=True)
 return dict(subset=subset,method=m,query=q,goal=g,latency_ps=r['query']['response_ps'])
def execute(js):
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  out=[]
  for i in range(0,len(js),4):out += [f.result() for f in [pool.submit(job,j) for j in js[i:i+4]]]
  return out
cal=execute([('cal',m,0,g) for m in ['A','Ac','B','C'] for g in [1,8,16,32]])
sel={m:min((x for x in cal if x['method']==m),key=lambda x:x['latency_ps'])['goal'] for m in ['A','Ac','B','C']}
test=execute([('test',m,q,sel[m]) for m in sel for q in [0,1]])
(P/'SENSITIVITY_COMPLETE.json').write_text(json.dumps(dict(pass_=True,selected=sel,cal=cal,test=test),indent=2))
