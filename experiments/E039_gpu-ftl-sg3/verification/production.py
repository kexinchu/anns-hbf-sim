"""Audit no-sidecar GPU outputs and isolate the graph launch effect."""
import json
import numpy as np
from statistics import median,mean
from ledger import H,ROOT,digest,rows,E38
from producer import table,G,D


def artifact(name):
    d=G/name
    m=json.loads((d/'summary.json').read_text())
    assert m['status']=='completed' and m['started']<=m['finished']
    assert m['reserve']==str(ROOT/'build/laion-ivf/scale/data/30m.gpu.lock')
    for p,sha in m['code'].items():
        assert digest((ROOT if '/' in p else G)/p)==sha
    for p,sha in m.get('outputs',{}).items():
        assert digest(d/p)==sha
    return d,m


def main():
    ab,meta=artifact('ablation-001')
    assert meta['sha']==digest(ab/'ablation.csv')
    assert meta['production_sha']==digest(D/'production.npz')
    assert meta['inputs_sha']==digest(G/'reference-001/inputs.npz')
    data=table(ab/'ablation.csv')
    assert len(data)==32
    modes=('staged_direct','resident_direct','resident_graph','stable_graph')
    contrasts=[]
    for rep in (0,1):
        before={}
        for mode in modes:
            a=[r for r in data if r['rep']==rep and r['mode']==mode]
            assert sorted(r['trial'] for r in a)==[-1,0,1,2]
            assert all(0<r['front_ns']+r['publish_ns']<r['cuda_ms']*1e6 for r in a)
            before[mode]=median(r['cuda_ms'] for r in a if r['trial']>=0)
            assert before[mode]==meta['medians_ms'][mode][rep]
        count=before['staged_direct']-before['resident_direct']
        graph=before['resident_direct']-before['resident_graph']
        contrasts.append(dict(rep=rep,median_cuda_ms=before,
            count_and_allocation_ms=count,graph_launch_delta_ms=graph,
            graph_fraction=graph/(count+graph)))
    d,m=artifact('stable-001')
    assert m['inputs_sha']==meta['production_sha']
    assert 'ties' not in m['memory']
    assert m['device_bytes_after_timing']<7*2**30
    with np.load(D/'production.npz') as v:
        assert set(v.files)=={'start','sizes','rank'}
    groups=rows(E38/'input-001/raw/fees.csv')
    timings=table(d/'trials.csv')
    costs=table(d/'cost.csv')
    assert len(timings)==8 and len(costs)==256
    expected=json.loads((H/'stable-001.json').read_text())['passes']
    by_rep=[]
    with np.load(d/'ranges.npz') as stable, np.load(E38/'input-001/raw/sq.npz') as original:
        assert len(stable.files)==64 and set(stable.files)==set(original.files)
        for rep in (0,1):
            r=m['stable'][rep]
            assert r['sha']==expected[rep]['expected_sq_sha256']==m['outputs'][f'commands{rep}.bin']
            assert r['pages']==11559448 and r['pairs']==49491635 and r['rep']==rep and not r['frozen']
            times=[r for r in timings if r['rep']==rep]
            assert sorted(r['trial'] for r in times)==[-1,0,1,2]
            assert all(r['mode']=='resident' and not r['scalar_waits'] and not r['scalar_d2h_bytes'] for r in times)
            per=[]
            changed=0
            for pos in range(32):
                k,j=divmod(pos,2)
                key=f'sq-{16*rep+k:02}-{j}'
                a=stable[key]; b=original[key]
                assert np.array_equal(a[np.argsort(a[:,3])],b[np.argsort(b[:,3])])
                changed+=int(np.any(a!=b,axis=1).sum())
                c=[r for r in costs if (r['rep'],r['batch'],r['group'])==(rep,k,j)]
                assert sorted(r['trial'] for r in c)==[-1,0,1,2]
                assert all(r['pages']==groups[32*rep+pos]['pages'] and r['rounds']==(r['pages']+19999)//20000 for r in c)
                assert all((r['front_ns']>0)==(j==0) and min(r[x] for x in ('publish_ns','drain_ns','slot_ns'))>0 for r in c)
                per.append({x:median(r[x] for r in c if r['trial']>=0) for x in ('front_ns','publish_ns','drain_ns','slot_ns')})
            by_rep.append(dict(rep=rep,changed_descriptors=changed,matched_groups=32,
                median_total_cuda_ms=median(r['cuda_ms'] for r in times if r['trial']>=0),
                mean_per_B64_us={key.removesuffix('_ns'):sum(r[key] for r in per)/16000 for key in per[0]}))
    print(json.dumps(dict(stable_manifest=digest(d/'summary.json'),ablation_manifest=digest(ab/'summary.json'),
        contrasts=contrasts,production=by_rep),indent=2))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    main()
