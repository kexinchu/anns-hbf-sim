"""Check T181 traces against the original application decisions and footprint."""
from list_shapes import *
from collections import defaultdict
from itertools import groupby

def verify(path,raw):
    log=json.loads((path.parents[2]/'run.json').read_text())
    assert log['status']=='completed'
    assert log['raw_sha256'][str(path.relative_to(X.parents[1]))]==sha(path)
    with np.load(path) as a:t=dict(a)
    m=str(t['method']);b=int(t['B']);lv=str(t['level'])
    direct='variant' in t
    assert not direct or (m=='spann' and lv=='L0')
    h,active,truth,off,size,count,records=raw[m]
    assert L.signature(truth)==str(t['answer_sha'])
    assert np.array_equal(t['hits_q'],L.hits(truth,L.inputs()[1]))
    assert float(t['recall'])==float(t['hits_q'].sum()/10240)
    z=parent(m,b)
    np.testing.assert_array_equal(t['useful_bytes'],z['useful_bytes'])
    assert len(t['pre_us'])==len(t['post_us'])==len(t['batch'])==len(t['cuts'])-1
    peak=0;scratch=0
    for j,(a,k) in enumerate(L.batches(m,b)):
        sub=h[a:k][active[a:k]]
        if direct:keys=sub
        elif lv=='L0':keys=np.sort(sub)
        else:keys=np.unique(sub)
        peak=max(len(keys),peak)
        scratch=max(scratch,int(np.sum(100+((count[sub]+63)//64)*80)))
        first,last=np.searchsorted(t['batch'],[j,j+1])
        assert first<last
        u,v=t['list_cuts'][[first,last]]
        spans=t['spans'][u:v]
        assert np.array_equal(spans[:,0],off[keys]) and np.array_equal(spans[:,1],size[keys])
        assert t['scored_n'][first:last].sum()==count[sub].sum()
        if m=='spann':
            assert last==first+1
        else:
            idx=0;groups=[]
            for n in size[keys].tolist():
                if idx+n>8192: groups.append(idx);idx=0
                idx+=n
            groups.append(idx)
            np.testing.assert_array_equal(np.diff(t['cuts'][first:last+1]),groups)
    assert np.array_equal(np.diff(t['cuts']),np.add.reduceat(t['spans'][:,1],t['list_cuts'][:-1]))
    mx=int(np.diff(t['cuts']).max())
    if m=='spann':
        assert t['private_bytes']==4096*mx+scratch+b*(512*4+35*24+10*12+4)
        if b!=256:
            assert np.allclose(t['pre_us'],t['base_pre_us']+t['planner_us'])
            assert np.allclose(t['base_pre_us'],z['pre_us']-np.minimum(z['pre_host_us'],np.median(t['paired_directory_us'][:,1],axis=1)))
            assert np.allclose(t['post_us'],np.maximum(z['post_us'],z['post_host_us']+z['post_bytes']/4.8e6))
    else:
        assert int(t['private_bytes'])==8192*4096+b*32768*4+peak*(16+4*((b+31)//32))+80*b*peak+b*(512*4+80)
        if not int(t.get('invalid',0)):
            if lv=='L0' and b!=1:
                with np.load(path.parents[1]/'calibration/traces'/f'rummy_b{b}.npz') as k:z=dict(k)
                np.testing.assert_array_equal(z['answers'],truth)
            costs=sum(np.maximum(z[key+'_us'],z[key+'_host_us']+z[key+'_bytes']/4.8e6).sum() for key in ('pre','overlap','post'))
            assert np.isclose(costs,t['pre_us'].sum()+t['post_us'].sum())
    vram=int(t['private_bytes'])+int(t['shared_bytes'])+32*mx
    assert (vram>7<<30)==bool(t.get('invalid',False))
    return dict(method=m,B=b,level=lv,variant='direct' if direct else 'main',rounds=len(t['batch']),pages=int(t['cuts'][-1]),vram=vram,
        scored=int(t['scored_n'].sum()),useful_bytes=int(t['useful_bytes'].sum()),app_ms=round(float((t['pre_us'].sum()+t['post_us'].sum())/1000),5) if vram<=7<<30 else '',
        run=path.parents[2].name)
if __name__=='__main__':
    out=Path(sys.argv[1]);raw={m:L.get(m) for m in ('rummy','spann')}
    rows=[verify(f,raw) for rid in sys.argv[2:] for f in sorted((X/'results'/rid/'raw/traces').glob('*.npz'))]
    got={(r['method'],r['B'],r['level'],r['variant']) for r in rows}
    assert len(got)==len(rows)==82
    for m,b in lookup:
        for lv in ('L0','L1'):assert (m,b,lv,'main') in got
        if m=='spann':assert (m,b,'L0','direct') in got
    with (out/'audit.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('T181 PASS: all 62 primary list traces and 20 query-order SPANN checks, including VRAM-invalid configurations.')
