"""T073. Reprice the active groups, elapsed GPU increments and overlap resources."""
from common import *
from collections import defaultdict
from statistics import median
R=67/14.56128

def raw_gpu(gpu):
    old={(int(r['i']),int(r['j']),r['ref_run']):r for r in rows(guard(BASE/'bills.csv'))
        if r['case']=='parallel_cold' and r['path']=='span'}
    assert len(old)==128
    inputs={}
    for r in rows(guard(gpu/'counts.csv')):
        k=(int(r['b']),int(r['j']),r['mode'])
        assert k not in inputs and ix[k[0]]==int(r['i'])
        inputs[k]=r
    assert len(inputs)==384
    ts=defaultdict(list)
    for r in rows(guard(gpu/'timing.csv')):
        k=(int(r['b']),int(r['j']),r['mode'])
        assert ix[k[0]]==int(r['i']) and inputs[k]['records']==r['records']
        assert all(float(r[z])>0 for z in ('cold_ms','hot_ms','list_ms','merge_ms','release_ms'))
        assert r['mode'] in ['base','owners',r['family'],r['family']+'_normal'] and r['family'] in ('box','fine')
        assert int(r['jobs'])==(2 if k[1]==0 else 0)
        ts[(*k,r['family'])].append(r)
    assert len(ts)==512 and {k[:3] for k in ts}==set(inputs)
    times={}
    for k,o in ts.items():
        assert sorted(int(t['trial']) for t in o)==list(range(7))
        assert len(set(t['tiles'] for t in o))==1
        times[k]={f:median(float(t[f]) for t in o) for f in o[0] if f.endswith(('_ms','_wall'))}
    return old,inputs,times

def price(gpu,sim):
    old,inputs,times=raw_gpu(gpu)
    debits=defaultdict(dict)
    target={(run,m,m) for run in ('main-001','confirm-001') for m in modes}
    target|={('confirm-001',m,'no_fee') for m in modes if m!='base'}
    for bill in rows(guard(sim/'bills.csv')):
        run,m,case=key(bill)
        assert (run,m,case) in target and bill['path']=='span'
        b,i,j=[int(bill[x]) for x in ('b','i','j')]
        assert ix[b]==i and j in (0,1) and (b,j) not in debits[run,m,case]
        x=inputs[b,j,m];prev=old[i,j,run]
        family='fine' if m.startswith('fine') else 'box'
        a=times[b,j,'base',family];y=times[b,j,m,family]
        assert prev['scored']==inputs[b,j,'base']['records']
        same(bill,scored=int(x['records']),pages=int(x['pages']),rows=int(x['rows']),lanes=int(x['span_rows']))
        storage,work=capacity(m)
        # Keep measured scoring changes even when waiving control costs.
        z=a if case=='no_fee' else y
        graph=z['span_ms']-a['span_ms']
        host=max(0,z['span_wall']-a['span_wall']-graph)
        prep=max(0,z['prep_wall']-a['prep_wall'])
        pad=.005 if j==0 and case==m and m!='base' else 0.
        ctrl=graph/R+host+pad
        f=lambda k:float(prev[k+'_ms'])
        cold=y['cold_ms']/a['cold_ms'];hot=y['hot_ms']/a['hot_ms']
        free,busy,dt=f('free'),f('busy'),0.
        if m!='base':
            traffic=int(x['records'])*1040
            free=max(free*max(cold,hot),traffic/4.8e9)
            busy=max(free,traffic/1.8e9)
            assert trace[i,14]>=132
            def projected(t):
                floor=lambda ms,s:min(ms,max(ms/s,.001))
                return floor(t['list_ms'],R)+floor(t['merge_ms'],R*64/132)+t['release_ms']
            dt=projected(y)-projected(a)
        same(bill,gated=0,feedback_ms=0,index_bytes=storage,workspace_bytes=work,graph_delta=graph,host_delta=host,pad=pad,
            prep_delta=prep,cold_ratio=cold,hot_ratio=hot,tail_delta=dt,extra_ms=ctrl+prep,
            front_ms=f('front')+ctrl,prep_ms=f('prep')+prep,free_ms=free,busy_ms=busy,
            cq_ms=f('cq'),tail_ms=f('tail')+dt)
        debits[run,m,case][b,j]=bill
    assert set(debits)==target and all(len(q)==64 for q in debits.values())
    print('PASS GPU observations',len(times),'groups,',7*len(times),'times,',64*len(debits),'slab bills',flush=True)
    return debits
if __name__=='__main__':price(*[raw(k) for k in sys.argv[1:]])
