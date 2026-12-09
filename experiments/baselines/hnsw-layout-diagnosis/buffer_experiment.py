"""Decompose fixed-layout waiting into first-touch pages and eviction re-reads."""
from pathlib import Path
import json
import numpy as np
from buffer_replay import Config, replay_query

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'hnsw-layout-generalization'
trace=json.loads((SOURCE/'test_io_trace.json').read_text())
N=1_000_000
names=['original','gorder4096_strict','porder4096_strict','frontier_io4096_strict','oracle']
modes={'slots2':{},'slots4':{'slots':4},'slots8':{'slots':8},
       'unlimited_bank':{'slots':125000},
       'host256':{'host_cache_pages':256},'unlimited_host':{'host_cache_pages':-1}}
result={}
for name in names:
    if name=='original':
        pages=np.arange(N)//8; banks=None
    elif name=='oracle':
        pages=np.load(SOURCE/'frontier_oracle_resident.npy')
        banks=np.load(SOURCE/'frontier_oracle_resident_banks.npy')
    else:
        data=np.load(SOURCE/'layouts'/f'{name}.npy')
        pages=data//8 if data.max()>=N//8+1 else data
        banks=np.load(SOURCE/'layouts'/f'{name}_banks.npy')
    result[name]={}
    for mode,kwargs in modes.items():
        cfg=Config(vector_bytes=512,**kwargs)
        rows=[replay_query(q,pages,banks,cfg) for q in trace]
        scalar=[key for key,value in rows[0].items() if isinstance(value,(int,float))]
        summary={k:float(np.mean([r[k] for r in rows])) for k in scalar}
        summary['p95_us']=float(np.quantile([r['time_us'] for r in rows],.95))
        summary['miss_hist_sum']=np.sum([r['miss_wave_count_hist'] for r in rows],axis=0).tolist()
        summary['cold_hist_sum']=np.sum([r['cold_wave_count_hist'] for r in rows],axis=0).tolist()
        for row in rows:
            row.pop('miss_wave_count_hist');row.pop('cold_wave_count_hist')
            row.pop('wave_details')
        result[name][mode]={'summary':summary,'per_query':rows}
        print(name,mode,{k:round(summary[k],5) for k in ['time_us','senses','sense_waves','compulsory_waves','reread_only_waves','reread_senses','single_cold_blocker_waves']},flush=True)
        (ROOT/'buffer_results.json').write_text(json.dumps(result,indent=2))
    assert abs(result[name]['unlimited_bank']['summary']['senses']-result[name]['slots2']['summary']['compulsory_pages'])<1e-6
    assert abs(result[name]['unlimited_host']['summary']['senses']-result[name]['slots2']['summary']['compulsory_pages'])<1e-6
print('COMPLETE',flush=True)
