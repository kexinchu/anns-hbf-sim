"""Verify the selected rate with independent 8-second arrival traces."""
import json
import sys
import numpy as np
import cupy as cp
from load import trial
from service import OUT, MODES, small, freeze
from spill import Spill
from qualify import qualifies
def confirm(ep,m):
    file=OUT/f'{ep.count}m.{m}.load.json'
    res=json.loads(file.read_text())
    if 'confirmation' in res:return
    passed=[t for t in res['attempts'] if t['passed']]
    rates={}
    for t in passed:rates[t['b']]=max(rates.get(t['b'],0),t['rate'])
    res['screened_best']=res['best']
    res['best']=None
    res['confirmation']=[]
    for _ in range(15):
        if not rates:break
        b=max(rates,key=rates.get);rate=rates.pop(b)
        sample=json.loads((OUT/f'{ep.count}m.{m}.{b}.json').read_text())
        ep.params={'fixed':(sample['p'],256)}
        if ep.count!=30:freeze(ep,b,sample['p'])
        trials=[trial(ep,m,b,rate,s,8.) for s in (12933,84519)]
        entry=dict(b=b,rate=rate,trials=trials,passed=all(qualifies(t,rate) for t in trials))
        res['confirmation'].append(entry)
        if entry['passed']:
            res['best']=entry;break
        rate=round(.92*rate,1)
        if np.mean(sample['times'])+(b-1)*500/rate<10:
            rates[b]=rate
    ep.memory();res['peak']=max(res['peak'],ep.peak/2**30)
    file.write_text(json.dumps(res,indent=2))
    print('confirmed',ep.count,m,res['best'] and res['best']['rate'],flush=True)

if __name__=='__main__':
    n=int(sys.argv[1]);ep=Spill(n) if n==30 else small(n)
    if n==30:
        ep.k,p=json.loads((OUT/'30m.spillcal.json').read_text())['selected'];ep.freeze_short(p)
    for m in MODES:
        if (m=='dram' and n==30) or (m=='vram-exact' and n!=1):continue
        if m=='dram':fixture=ep.raw;ep.raw=np.array(fixture)
        if m=='vram-exact':ep.device_corpus=cp.asarray(ep.raw)
        confirm(ep,m)
        if m=='dram':ep.raw=fixture
        if m=='vram-exact':ep.device_corpus=None;cp.get_default_memory_pool().free_all_blocks();ep.peak=0
