import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json
from candidate_twophase_experiment import R,load,load_scores,evaluate
D=load('validation');S=load_scores('validation','pq8t');P=json.loads((R/'gpu_candidate_gate_wide_profile.json').read_text());w=json.loads((R/'candidate_prequeue_provisional_selection.json').read_text())['selections'];out={}
for l,v in w.items():
 s=v['spec'];ref=evaluate(D[:32],'validation',l,s,P,S);out[l]={'reference32':ref,'screen':[],'full256':[]}
 for g in [2.,4.,1e9]:
  ss=dict(s,gate=g);r=evaluate(D[:32],'validation',l,ss,P,S);out[l]['screen'].append(r)
  if r['summary']['time_us']<ref['summary']['time_us']:out[l]['full256'].append(evaluate(D,'validation',l,ss,P,S))
  (R/'candidate_boundary_gates.json').write_text(json.dumps(out,indent=2));print(l,g,r['summary']['time_us'],r['summary']['time_us']<ref['summary']['time_us'],flush=True)
