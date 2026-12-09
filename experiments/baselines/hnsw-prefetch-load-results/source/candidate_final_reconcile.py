import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,multiprocessing as mp,sys,datetime
from pathlib import Path
from candidate_twophase_experiment import R,load,load_scores,evaluate
D=None;P=None;PNO=None;S=None;PP=None;PNOP=None

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def job(a):
 l,s=a;no=s.get('no_gate',False);r=evaluate(D,'validation',l,s,PNO if no else P,S);r['profile_path']=str(PNOP if no else PP);return l,s,r
if __name__=='__main__':
 pp=Path(sys.argv[1]);PP=pp;PNOP=Path(sys.argv[2]);P=json.loads(pp.read_text());PNO=json.loads(PNOP.read_text());D=load('validation');S=load_scores('validation','pq8t')
 old=json.loads((R/'gpu_cost_profile_optimized_frozen.json').read_text());assert P['common_exact']==old['common_exact'] and P['exact_cache']==old['exact_cache']
 pre=json.loads((R/'candidate_prequeue_validation.json').read_text());wide=json.loads((R/'candidate_wide_finalists.json').read_text());boundary=json.loads((R/'candidate_boundary_gates.json').read_text());specs={}
 for l in ['gorder','porder']:
  rows=list(pre[l]['256'].values())+list(wide[l].values())+boundary[l]['full256']
  specs[l]={json.dumps(v['spec'],sort_keys=True):v['spec'] for v in rows}
  best=json.loads((R/'candidate_prequeue_provisional_selection.json').read_text())['selections'][l]['spec'];no=dict(best,no_gate=True,gate=1e9);specs[l][json.dumps(no,sort_keys=True)]=no
 out={};dest=R/'candidate_final_rows';dest.mkdir(exist_ok=True)
 with mp.get_context('fork').Pool(2) as pool:
  for l,s,r in pool.imap_unordered(job,[(l,s) for l,v in specs.items() for s in v.values()]):
   k=json.dumps(s,sort_keys=True);p=dest/(l+'_'+hashlib.sha256(k.encode()).hexdigest()[:16]+'.json');save(p,r);out.setdefault(l,{})[k]={**{a:b for a,b in r.items() if a!='rows'},'rows_file':str(p)}
   save(R/'candidate_final_validation.json',out);print(l,s['mode'],s['new_k'],s['gate'],s.get('pre_queue_k'),r['summary']['time_us'],flush=True)
 ordinary=json.loads((R/'ordinary_expanded_frozen.json').read_text())['selections'];selection={}
 for l,v in out.items():
  ranked=sorted(v.values(),key=lambda r:r['summary']['time_us'])
  selection[l]={'ordinary':{'spec':ordinary[l]['spec'],'profile_path':str(pp),'validation_us':ordinary[l]['summary']['time_us'],'rows_file':ordinary[l]['rows_file']},'candidate':{'spec':ranked[0]['spec'],'profile_path':ranked[0]['profile_path'],'validation_us':ranked[0]['summary']['time_us'],'rows_file':ranked[0]['rows_file']},'runnerups_diagnostic_only':ranked[1:3]}
 freeze={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':socket.gethostname(),'selection_queries':'original validation256 after validation32 staged screening; confirmation527 never loaded','profile':str(pp),'profile_sha256':sha(pp),'additional_profiles':{str(PNOP):sha(PNOP)},'module':'candidate_twophase_experiment','module_path':str(R/'candidate_twophase_experiment.py'),'module_sha256':sha(R/'candidate_twophase_experiment.py'),'simulator_path':str(R/'twophase_scenario_simulator.py'),'simulator_sha256':sha(R/'twophase_scenario_simulator.py'),'evaluate_interface':'evaluate(queries, split, layout, spec, profile, flat_scores_or_None)','profile_valid_domains':{'hybrid_pq8t':'new_k1/2 measured worst gate cost; two-phase prequeue1/4/8','standalone_pq8t':'new_k4/8 measured frontier plus exactqueue0 stable merge','ordinary':'common exact costs unchanged; no PQ scoring'},'memory_budget_mib':16,'confirmation_latency_evaluated':False,'selections':selection}
 save(R/'candidate_final_frozen.json',freeze)
 print('FROZEN',json.dumps({l:{'ordinary_us':v['ordinary']['validation_us'],'candidate_us':v['candidate']['validation_us'],'spec':v['candidate']['spec']} for l,v in selection.items()}),flush=True)
