import json,hashlib,pathlib,numpy as np,socket
assert socket.gethostname()=='kexin-server'
R=pathlib.Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'selector_dev_screen_v2';B=pathlib.Path('/data/bigann1b-gate')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_text())
c=load(D/'complete.json');assert sha(D/'native_rows.json')==c['native_rows_sha256'];rows=load(D/'native_rows.json')['rows']
scores={m:float(np.mean([np.median([v['wall_ms'] for v in rows if v['method']==m and v['qid']==q and v['r']==k]) for q in c['query_ids'] for k in (20000,50000,100000)])) for m in sorted({v['method'] for v in rows})};winner=min(scores,key=lambda m:(scores[m],m));old=load(O/'partial_adc64_cpu_root_freeze_v1.json')
inputs=[pathlib.Path(__file__),D/'complete.json',D/'native_rows.json',O/'selector_dev_screen_watchdog_v2/terminal.json',B/'imi-layout.npz',B/'query.bin',B/'gt.bin',O/'validation2000_routes.npz',O/'partial_adc64_cpu_root_freeze_v1.json'];cases=[]
for qi in c['query_ids']:
 sets=[];seen=set()
 for v in rows:
  if v['method']!=winner or v['qid']!=qi:continue
  for key in ('artifact','event_artifact'):
   z=v[key];assert sha(z['path'])==z['sha256']
   if z['path'] in seen:continue
   seen.add(z['path']);inputs.append(pathlib.Path(z['path']));sets.append(dict(name=f"{winner}_r{v['r']}_{len(sets)}",path=z['path'],positions_key='positions',R=v['r']))
 for k in (20000,50000,100000):
  p=O/'partial_adc64_v1'/f'q{qi}_d8_r{k}.npz';inputs.append(p);sets.append(dict(name=f'exact_r{k}',path=str(p),positions_key='positions',R=k))
 cases.append(dict(qid=qi,cells_path=sets[0]['path'],sets=sets))
F=dict(authorized=True,authorization='Root one CPU bare selector audit after GPUterminal',scope='selector_eight_development_only',source_sha256=sha(R/'audit_selector_bare_quality.py'),wall_seconds=600,cases=cases,gpu_complete=str(D/'complete.json'),gpu_terminal=str(O/'selector_dev_screen_watchdog_v2/terminal.json'),layout=str(B/'imi-layout.npz'),queries=str(B/'query.bin'),gt=str(B/'gt.bin'),old_routes=str(O/'validation2000_routes.npz'),raw_paths=old['raw_paths'],raw_stats={p:old['input_stats'][p] for p in old['raw_paths']},inputs={str(p):sha(p) for p in inputs},output=str(O/'selector_bare_quality_v1'),raw_page_byte_cap=16*1024**3,winner=winner,timing_scores_ms=scores)
p=O/'selector_bare_quality_root_freeze_v1.json';assert not p.exists();p.write_text(json.dumps(F,indent=2));print(json.dumps(dict(path=str(p),sha256=sha(p),winner=winner,scores=scores,sets=sum(len(z['sets']) for z in cases),source=F['source_sha256'])))
