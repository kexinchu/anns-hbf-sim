"""One-core W1 replay for each calibration. Main frontier is unaffected."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import grid
from graph_extra import GRID,append_tail
from graph_finalize import write
from graph_trace import DATA,FROZEN,N,make,windows,recall,sha

def main(raw,primary,extra,primary_sq,extra_sq,build):
    root=primary.parents[1]
    src=[root/f'graph-cal-00{i}/raw/native' for i in range(1,4)]
    extra_src=[root/f'graph-cal-extra-001/raw/repeat{i}' for i in range(3)]
    gt=np.load(DATA/'scale/data/30m.gt.npy',mmap_mode='r')[256:1280]
    frozen,ids,_=windows(FROZEN,4)
    truth=recall(ids,gt)
    assert truth==0.95087890625
    exe=root/build/'raw/replay'
    manifest={str(exe):sha(exe)}
    for rid in ['graph-cal-001','graph-cal-002','graph-cal-003','graph-cal-extra-001',
                primary.parent.name,extra.parent.name,primary_sq,extra_sq]:
        record=root/rid/'run.json'
        assert json.loads(record.read_text())['status']=='completed'
        manifest[str(record)]=sha(record)
    (raw/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    result=[]
    for b in (128,256,*GRID,512,1024):
        fragmented=b in GRID
        active=extra if fragmented else primary
        config=f'bang_b{b}'
        sq=extra_sq if fragmented else primary_sq
        n=N//b*b
        with np.load(active/'traces'/f'{config}.npz') as file:
            chosen=dict(file)
        for j,driver in enumerate(extra_src if fragmented else src):
            window,diag=make(b,driver,frozen[:n],truth,gt[:n],int(chosen['shared_bytes']))
            if fragmented:
                with np.load(primary/'traces'/f'bang_b{N-n}.npz') as tail:
                    window=append_tail(window,dict(tail))
            matches=all(np.array_equal(window[k],chosen[k]) for k in chosen)
            folder=raw/f'{config}_r{j}'
            folder.mkdir()
            trace=folder/f'{config}.npz'
            with trace.open('xb') as out:
                np.savez(out,**window)
            h=grid.data(folder,trace,sq)
            data=subprocess.check_output([exe,folder/f'{config}.txt',h['sq_file'],'1','fast'])
            (folder/'w1.json').write_bytes(data)
            stats=json.loads(data)
            durations=np.asarray(stats['batches'])
            latency=np.repeat((durations[:,1]-durations[:,0])/3e9,b)[:N]
            assert len(latency)==N and durations[0,0]==0 and durations[-1,1]==stats['wall']
            assert np.array_equal(durations[1:,0],durations[:-1,1])
            assert stats['pages']==len(window['pages']) and stats['rx']==stats['pages']*4096
            assert h['shared']+h['private']+h['sqcq']<=7*2**30
            row=dict(B=b,W=1,rep=j,chosen=int(matches),qps=N*3e12/stats['wall'],mean_ms=latency.mean(),
                     p99_ms=np.quantile(latency,.99,method='higher'),useful_GBs=h['useful']*3000/stats['wall'],
                     any_pct=stats['wire_any_ps']*300/stats['wall'],exposed_ms=(stats['wall']-stats['gpu'])/3e9/h['nb'],
                     app_us=diag['app_us'],host_us=diag['host_us'])
            result.append(row)
            print(row,flush=True)
        assert sum(r['chosen'] for r in result[-3:])==1
    write(raw/'runs.csv',result)
if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),*sys.argv[4:])
