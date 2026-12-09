import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,time
from pathlib import Path
from candidate_twophase_experiment import R,load,load_scores,evaluate
p=R/'candidate_prequeue_provisional_selection.json'
for i in range(180):
 if p.exists():break
 time.sleep(2)
else:raise RuntimeError('prequeue selection missing')
w=json.loads(p.read_text())['selections'];d=load('validation');sc=load_scores('validation','pq8t');prof=json.loads((R/'gpu_candidate_gate_wide_profile.json').read_text());out={}
for l,r in w.items():
 s=r['spec'];ref=evaluate(d[:32],'validation',l,s,prof,sc);off=dict(s,skip_ready_frontier=False);res=evaluate(d[:32],'validation',l,off,prof,sc)
 out[l]={'screen_on':ref,'screen_off':res,'full256_skipped_if_screen_more_than_2pct_slower':True}
 if res['summary']['time_us']<=1.02*ref['summary']['time_us']:out[l]['full256_off']=evaluate(d,'validation',l,off,prof,sc)
 (R/'candidate_ready_gate_ablation.json').write_text(json.dumps(out,indent=2))
 print(l,ref['summary']['time_us'],res['summary']['time_us'],'full256_off' in out[l],flush=True)
