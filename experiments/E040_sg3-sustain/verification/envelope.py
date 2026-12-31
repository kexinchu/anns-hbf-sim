"""Application-only hard bounds with full cache credit and no overlap penalty."""
import json
from pathlib import Path
import numpy as np
from baseline import ROOT, BASE, N, LIMIT, HERE, TICKS, rows, digest


def optimistic(fs,k,peaks,spacing=3000,hold=2034000):
    # Nonnegativity, in-order port and release before next production only.
    # Give k arbiters per bank, all 16 bank-local cache slots initially useful,
    # and one additional arbitrated operation partially complete at first issue.
    free=[0,0]
    wire=0
    for i,(f,loads) in enumerate(zip(fs,peaks,strict=True)):
        j=i%2
        release=max(f['front_ticks'],free[j])+f['publish_ticks']
        start=max(wire,release)
        pages=f['pages']
        misses=max(0,loads[k]-(16//k)-1)
        earliest=max((pages-1)*spacing,pages*4096,misses*hold*3)
        wire=start+pages*spacing
        # Scores on opposite slots are allowed to run concurrently.
        free[j]=start+earliest+f['pre_ticks']+f['free_ticks']+f['post_ticks']
    t=max(free)
    return dict(ticks=t,qps_cap=1024*TICKS/t,within_window=t<=LIMIT)


def main():
    base=json.loads((HERE/'baseline-001.json').read_text())
    assert base['cases'][0]['sq']==base['cases'][1]['sq']
    path=BASE/'raw/input/commands0.bin'
    assert digest(path)==base['cases'][0]['sq']
    sq=np.memmap(path,'<u4','r').reshape(N,4)
    fees=rows(BASE/'raw/input/fees.csv')
    peaks=[]
    start=0
    widths=(1,2,4,8)
    dies=np.zeros(64,dtype=np.int64)
    for f in fees[:32]:
        n=f['pages']
        cmd=sq[start:start+n]
        page=cmd[:,0]//64*16+(cmd[:,2]&15)
        assert len(np.unique(page))==n
        assert fees[len(peaks)+32]['pages']==n
        peaks.append({k:int(np.bincount(page%(k*256)).max()) for k in widths})
        dies+=np.bincount((page%16)*4+(page//16%4),minlength=64)
        start+=n
    assert start==N
    bounds=[]
    for r in (0,1):
        fs=fees[r*32:(r+1)*32]
        bounds.append(dict(rep=r,cases={k:optimistic(fs,k,peaks) for k in widths}))
    # Per-die occupancy assuming a periodic replay, no coalescing or resets
    # on adjacent public blocks. Count gross media time only, no foreground.
    hottest=int(dies.max())
    calls=float(hottest*38_000/1024/1e6)
    work={}
    for k,target in ((8,False),(8,True),(1,False)):
        copy_ps=2_000_000+2*(32_000*k+2000)+100_000+100_000_000
        net_ps=copy_ps*(2048//k)+(1+int(target))*(8//k)*1_000_000_000
        work[f'width{k}_target{int(target)}']=dict(min_work_ms=net_ps/1e9,
            peak_load_fraction=calls*net_ps/1e12,threshold_if_no_reads=hottest*38_000/1024*net_ps/1e12)
    print(json.dumps(dict(cases=bounds,peaks=peaks,die_loads=dies.tolist(),max_die_pages=hottest,
                          max_die_jobs_per_sec=calls,maintenance=work),indent=2))


if __name__=='__main__':
    if not __debug__:raise SystemExit(1)
    main()
