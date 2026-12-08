import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,math,time,multiprocessing as mp
from pathlib import Path
from shared_adapter import run_case
D=Path(__file__).resolve().parent
OUT=D/'confirmation_load';OUT.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(job):
    name,args=job
    path=OUT/(name+'.json')
    if path.exists():return name,json.loads(path.read_text())['metrics']
    r=run_case(**args)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(r));tmp.replace(path)
    return name,r['metrics']
if __name__=='__main__':
    frozen=D/'load_tuning/frozen_selection_refined.json'
    while not frozen.exists():time.sleep(20)
    f=json.loads(frozen.read_text())
    jobs=[];plan={'frozen_sha256':sha(frozen),'seeds':[20261119,20261120],'selection_rule':'nearest log-rate validation anchor, frozen before held-out load runs','warmup_cycles':1,'measure_cycles':4,'held_out_scope':'527 queries previously used in single-query study, untouched by this load tuning','jobs':[]}
    for layout in ['gorder','porder']:
      for mode,rates in [('dispatch_microbatch_max32',[1000,8000,12000,16000,20000,24000,28000,32000]),('persistent_serial_lane1',[1000,2000,3000,4000,4500,6000])]:
        anchors=[x for x in f['selection'] if x['cell']['layout']==layout and x['cell']['gpu_mode']==mode]
        for rate in rates:
          anchor=min(anchors,key=lambda x:abs(math.log(rate/x['cell']['rate'])))
          for family in ['ordinary','candidate']:
            for seed in plan['seeds']:
              name=f'{layout}_{mode}_{rate}_{family}_{seed}'
              args=dict(split='confirmation527',layout=layout,spec=anchor[family]['spec'],gpu_mode=mode,rate=rate,seed=seed,warmup_cycles=1,measure_cycles=4,bootstrap_reps=0)
              jobs.append((name,args))
              plan['jobs'].append(dict(name=name,anchor=anchor['cell'],args=args))
        anchor=max(anchors,key=lambda x:x['cell']['rate'])
        for family in ['ordinary','candidate']:
          for seed in plan['seeds']:
            name=f'{layout}_{mode}_closed_{family}_{seed}'
            args=dict(split='confirmation527',layout=layout,spec=anchor[family]['spec'],gpu_mode=mode,rate=1,seed=seed,warmup_cycles=1,measure_cycles=2,closed_loop=True)
            jobs.append((name,args));plan['jobs'].append(dict(name=name,anchor=anchor['cell'],args=args))
    p=OUT/'frozen_test_plan.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:p.write_text(json.dumps(plan,indent=2))
    print('FROZEN TEST',len(jobs),flush=True)
    summary={}
    with mp.get_context('fork').Pool(32) as pool:
      for i,(name,metrics) in enumerate(pool.imap_unordered(one,jobs),1):
        summary[name]=metrics
        (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
        print(i,len(jobs),name,metrics.get('p99_response_us'),flush=True)
    print('COMPLETE',flush=True)
