"""T061. Recover two-slab descriptor, tile-prefix and totals from local E019 positions."""
from reference import *
from statistics import median
@lru_cache(maxsize=None)
def plans():
    with np.load(X/'staged/p35.npz') as f:
        active=f['active'];heads=f['selected_heads']
    off=np.load(X/'directory.npz')['record_offsets']
    info={}
    for b,i in enumerate(ix):
        with np.load(guard(REF/f'64_{i}.npz')) as z:
            pos=z['pos'];end=z['ends']
        idx=slice(b*64,b*64+64)
        selected=heads[idx][active[idx]]
        q=np.where(active[idx])[0];n=len(q)
        lengths=off[selected+1]-off[selected]
        assert np.array_equal(lengths.cumsum(),end)
        first=np.add.reduceat((pos<4*C).astype('i4'),np.r_[0,end[:-1]])
        meta=np.zeros((2,2240,4),'<i4')
        meta[1,:,0]=C
        meta[:,:n,2]=q
        meta[0,:n,1]=first
        meta[0,:n,3]=off[selected]
        meta[1,:n,1]=lengths-first
        meta[1,:n,3]=off[selected]+first
        assert np.all(meta[:,:,1]>=0) and meta[:,:,1].sum()==d[i,15]
        tile_prefix=((meta[:,:,1]+63)//64).cumsum(1,dtype='<i4')
        totals=tile_prefix[:,-1]
        sha=hashlib.sha256(meta.tobytes()+tile_prefix.tobytes()+totals.tobytes()).hexdigest()
        info[i]=(sha,totals)
    return info
def verify(run):
    raw=E/'results'/run/'raw'
    cfg=json.loads((E/'configs/grid.json').read_text())
    data=rows(guard(raw/'split.csv'))
    random=np.random.default_rng(cfg['seed']+99)
    expected=plans()
    at=0
    for i in ix:
        sha,tiles=expected[i]
        for block in range(4):
            for trial in range(-cfg['warmup'],cfg['repeats']):
                for mode in random.permutation(['old','parallel']):
                    if trial<0:continue
                    x=data[at];at+=1
                    assert (int(x['i']),int(x['block']),int(x['trial']),x['mode'])==(i,block,trial,mode)
                    assert x['meta_sha']==sha and np.array_equal([int(x['tiles0']),int(x['tiles1'])],tiles)
                    assert 0<float(x['first_ms'])<=float(x['device_ms'])
                    assert 0<float(x['wall_ms'])<10
    assert at==len(data)
    print('PASS split',run,len(expected),'complete plans',at,'measured rows')
    for b in range(4):
        for m in ('old','parallel'):
            grp=[r for r in data if r['mode']==m and int(r['block'])==b]
            print(b,m, *(round(1000*np.mean([median(float(z[k]) for z in grp if int(z['i'])==i) for i in ix]),3) for k in ['device_ms','wall_ms']))
def charges(run):
    from prices import base
    prior,device=base()
    raw=E/'results'/run/'raw'
    cmd=json.loads((raw.parent/'run.json').read_text())['command'].split()
    z=cmd.index('split_sim')
    split,first,second=cmd[z+1:z+4]
    data=rows(guard(E/'results'/split/'raw/split.csv'))
    groups={}
    for x in data:
        groups.setdefault((int(x['i']),int(x['block']),x['mode']),[]).append(x)
    def fee(i,b,m,o):return median(float(x[o+'_ms']) for x in groups[i,b,m])
    archive=rows(guard(raw/'bills.csv'))
    assert len(archive)==2*2*5*64
    for k,ref in enumerate([first,second]):
        original=[r for r in rows(guard(E/'results'/ref/'raw/bills.csv')) if r['case']=='control']
        assert len(original)==2*64
        lookup={(x['i'],x['j'],x['path']):x for x in original}
        current=[z for z in archive if z['ref_run']==original[0]['ref_run']]
        assert len(current)==5*128
        for x in current:
            y=lookup[x['i'],x['j'],x['path']]
            i=int(x['i'])
            assert all(x[b]==y[b] for b in x if b not in ('case','prep_ms'))
            b=k+2*int('cold' in x['case'])
            value=fee(i,b,'parallel','device')
            target=float(y['prep_ms'])
            if x['case']!='control':
                if x['case'].endswith('wall'):
                    target=max(value,target+fee(i,b,'parallel','wall')-fee(i,b,'old','wall'))
                else:
                    target+=value-min(device,fee(i,b,'old','device'))
            assert abs(target-float(x['prep_ms']))<1.e-10
    print('PASS',run,len(archive),'charged segments, no other fees changed')
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name.startswith('parallel'):charges(name)
        else:verify(name)
