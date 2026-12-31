"""Compare device-001 outputs, timestamps and paired treatment definitions."""
from ledger import H, ROOT, E38, digest
import csv
import json
import numpy as np
from statistics import mean, median

G=H.parent/'gpu'
D=G/'device-001'


def table(p):
    with p.open(newline='') as f:
        return [{k:(v if k=='mode' else float(v) if k=='cuda_ms' else int(v)) for k,v in r.items()} for r in csv.DictReader(f)]


def main():
    dev=json.loads((D/'summary.json').read_text())
    assert dev['status']=='completed' and dev['started']<dev['finished']
    assert dev['reserve']==str(ROOT/'build/laion-ivf/scale/data/30m.gpu.lock')
    assert dev['inputs_sha']==digest(G/'reference-001/inputs.npz')
    for name,sha in dev['outputs'].items():
        assert digest(D/name)==sha
    for name,sha in dev['code'].items():
        assert digest(ROOT/name)==sha,(name,sha)
    assert dev['device_bytes_after_both_variants']<7*2**30
    assert 'ties' not in dev['stable_memory']
    assert dev['memory']['cq']==20000*16 and dev['memory']['sq0']==dev['memory']['sq1']==524288*16
    assert dev['memory']['landed']==524288*2*4
    with np.load(D/'production.npz') as p, np.load(G/'reference-001/inputs.npz') as ref:
        assert set(p.files)=={'start','rank','sizes'}
        for key in p.files:
            assert np.array_equal(p[key],ref[key])
    with np.load(D/'ranges.npz') as p, np.load(E38/'input-001/raw/sq.npz') as ref:
        assert len(p.files)==64 and set(p.files)==set(ref.files)
        for key in p.files:
            assert np.array_equal(p[key],ref[key])
    for mode,name in (('stable','stable-001.json'),('frozen','source-001.json')):
        tests=json.loads((H/name).read_text())['passes']
        for i,row in enumerate(dev[mode]):
            assert i==row['rep'] and row['pages']==11559448 and row['frozen']==(mode=='frozen')
            assert row['sha']==tests[i]['expected_sq_sha256']
            if mode=='frozen':
                assert row['sha']==dev['outputs'][f'commands{i}.bin']
    exp={'overcredit':65536,'overwriting_live_slot':512,'early_score_release':32768,
         'status':2048,'wrong_epoch':2048,'wrong_destination':2048,'duplicate':4096,'illegal_tie':32}
    assert all(dev['cases'][k]&v for k,v in exp.items())
    trials=table(D/'trials.csv')
    samples=table(D/'cost.csv')
    prices=table(E38/'input-001/raw/fees.csv')
    assert len(trials)==16 and len(samples)==512
    ver=[]
    for rep in (0,1):
        for mode in ('resident','staged'):
            choose=lambda r:r['mode']==mode and r['rep']==rep
            times=sorted(filter(choose,trials),key=lambda r:r['trial'])
            assert [r['trial'] for r in times]==[-1,0,1,2]
            assert all((r['scalar_waits'],r['scalar_d2h_bytes'])==((0,0) if mode=='resident' else (16,128)) for r in times)
            detail={(r['trial'],r['batch'],r['group']):r for r in filter(choose,samples)}
            assert len(detail)==128
            fields=('front_ns','publish_ns','drain_ns','slot_ns')
            for r in times:
                wh=0
                for b in range(16):
                    for j in range(2):
                        x=detail[r['trial'],b,j]
                        assert x['pages']==prices[32*rep+2*b+j]['pages']
                        assert x['rounds']==(x['pages']+19999)//20000
                        assert (x['front_ns']>0)==(not j) and all(x[k]>0 for k in fields[1:])
                        wh+=sum(x[k] for k in fields)
                assert 0<wh<=r['cuda_ms']*1e6
            per={f:mean(sum(median(detail[t,b,j][f] for t in range(3)) for j in (0,1)) for b in range(16))/1000 for f in fields}
            ver.append(dict(rep=rep,mode=mode,median_whole_cuda_ms=median(r['cuda_ms'] for r in times[1:]),
                median_whole_wall_ms=median(r['wall_ns'] for r in times[1:])/1e6,
                mean_per_batch_us={k.removesuffix('_ns'):v for k,v in per.items()}))
    print(json.dumps(dict(gpu='RTX 4060 Laptop',manifest_sha256=digest(D/'summary.json'),
        frozen_SQ_words_checked=2*4*11559448,stable_hashes_checked=2,matched_range_arrays=64,
        frozen_bytes=sum(dev['memory'].values()),stable_bytes=sum(dev['stable_memory'].values()),
        errors_detected=dev['cases'],trials=ver),indent=2))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    main()
