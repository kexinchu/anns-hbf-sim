"""Freeze from tune-only endpoint runs, then execute matched serving passes."""
import json,os,subprocess,statistics,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',OMP_WAIT_POLICY='PASSIVE',LD_LIBRARY_PATH='/home/kec23008/miniconda3/envs/gpu-anns/lib')
python='/home/kec23008/miniconda3/envs/gpu-anns/bin/python'
rows={mode:json.loads((p/f'cagra-tune-{mode}-v2/summary.json').read_text()) for mode in ['native','fused']}
assert all(all(r['quality']['recall']>=.96 for r in rs) for rs in rows.values())
mode=min(rows,key=lambda m:statistics.median(r['loop_seconds'] for r in rows[m]))
frozen=dict(candidate=json.loads((p/'cagra-candidates-v2/selected.json').read_text()),refine=mode,endpoint_tune_queries=[256,512],cache_tune_training_queries=[0,256],final_cache_training_queries=[0,512],selection='minimum median endpoint loop time among passing native/fused same-window tune settings',script_sha256=hashlib.sha256((p/'cagra_endpoint.py').read_bytes()).hexdigest())
(p/'cagra_frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
base=[python,str(p/'cagra_endpoint.py'),'--index',str(p/'cagra-native-vpq256/index.bin'),'--selected',str(p/'cagra-candidates-v2/selected.json'),'--candidate-root',str(p/'cagra-candidates-v2'),'--refine',mode]
for cache in ['trained','none']:
    name=f'cagra-test-{cache}';cmd=base+['--out',str(p/name),'--start','512','--count','4096','--repeats','3','--cache',cache]
    print('RUN',name,flush=True)
    with (p/(name+'.log')).open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    summary=json.loads((p/name/'summary.json').read_text());assert all(x['quality']['recall']>=.96 for x in summary), 'held-out quality failed'
    print(json.dumps(dict(name=name,summary=summary)),flush=True)
print('FINAL_ENDPOINTS_COMPLETE',flush=True)
