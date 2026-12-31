"""Retest the best screened operating point on longer, independent arrival traces."""
import json
import sys
from load import trial
from bench import Bench, S, LAT_MS, MODES

if __name__=='__main__':
    count=int(sys.argv[1])
    ep=Bench(count)
    rd=S/'results'
    ep.params=json.loads((rd/f'{count}m.cal.json').read_text())['picked']
    ep.raw[:,0,0].astype('f8').sum()
    if 'vram-exact' in sys.argv[2:]:
        import cupy as cp
        ep.device_corpus=cp.asarray(ep.raw)
    for mode in sys.argv[2:] or MODES:
        screen=json.loads((rd/f'load-{count}m-{mode}.json').read_text())
        if not screen['best']:raise RuntimeError(f'no qualified load for {mode}')
        rates={}
        for row in screen['attempts']:
            if row['pass_slo']:
                rates[row['b']]=max(row['rate'],rates.get(row['b'],0.))
        attempts=[]
        passed=False
        while rates and len(attempts)<20:
            b=max(rates,key=rates.get)
            rate=rates.pop(b)
            trials=[trial(ep,mode,b,rate,seed,8.) for seed in (7017,25017)]
            passed=all(max(t['lat_ms'],t['late_mean_ms'])<=LAT_MS and t['busy']<1.
                       and t['completed_qps']>=.975*rate for t in trials)
            attempts.append(dict(b=b,rate=rate,trials=trials,passed=passed))
            if passed:break
            next_rate=round(.95*rate,1)
            mean_service=min(t['busy'] for t in trials)*1000*b/rate
            mean_fill=1000*(b-1)/(2*next_rate)
            if mean_service+mean_fill<LAT_MS:
                rates[b]=next_rate
        if not passed:raise RuntimeError(f'qualified load not found: {mode}')
        ep.memory()
        out=dict(count=count,mode=mode,b=b,rate=rate,trials=trials,attempts=attempts,peak=ep.peak)
        (rd/f'confirm-{count}m-{mode}.json').write_text(json.dumps(out,indent=2))
        print('verified',count,mode,rate,b,[round(t['lat_ms'],2) for t in trials],flush=True)
    ep.disk.disk_close()
    ep.lib.ivf_close(ep.handle)
