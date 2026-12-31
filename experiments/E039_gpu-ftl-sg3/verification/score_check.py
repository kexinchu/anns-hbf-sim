"""Read-only verification of E039 FP16 payload diagnostics and return checks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import numpy as np

from ledger import H, ROOT, E38, check_run, digest


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main(run):
    m=check_run(run)
    assert m['environment']['resource']=='gpu' and not m['environment']['processes']
    raw=run/'raw'
    sources=json.loads((raw/'inputs.json').read_text())
    for p,expected in sources.items():
        assert digest(ROOT/p)==expected,p
    command_paths=[Path(p) for p in sources if Path(p).name.startswith('commands')]
    assert len(command_paths)==2
    stable=all(p.parent.name=='stable-001' for p in command_paths)
    expected=json.loads((H/('stable-001.json' if stable else 'source-001.json')).read_text())['passes']
    for p,sha in sources.items():
        if Path(p).name.startswith('commands'):
            assert sha==expected[int(Path(p).stem[-1])]['expected_sq_sha256']
    cfg=json.loads((E38.parent/'input/contract.json').read_text())
    gt=ROOT/cfg['truth']
    assert digest(gt)==cfg['truth_sha256']
    truth=np.load(gt)[256:1280]
    original=Path(cfg['source_tree'])/'experiments/E036_locality-service/results/host-rangescore-001/raw/answers.npz'
    used=json.loads((raw/'stats.json').read_text())
    assert used['peak_bytes']<=7*2**30 and used['slot_bytes']==4*2**30
    hits=[]
    with np.load(original) as ref, np.load(raw/'keys.npz') as got:
        assert len(got.files)==32
        for rep in (0,1):
            num=0
            keys=hashlib.sha256()
            for k in range(16):
                b=16*rep+k
                observed=got[f'keys{b:02}']
                assert observed.dtype=='<u8' and observed.shape==(64,10)
                assert np.array_equal(ref[f'plain{b:02}'],observed)
                keys.update(observed.tobytes())
                for q,row in enumerate(observed):
                    ids=set(row.astype('u4'))
                    assert len(ids)==10
                    num+=len(ids.intersection(truth[k*64+q]))
            assert keys.hexdigest()==expected[rep]['ordered_answers_sha256']
            hits.append(num)
    assert hits==used['hits']==[9742,9742]
    scores=read(raw/'scores.csv')
    ret=read(raw/'return.csv')
    assert len(scores)==384 and len(ret)==96
    samples={}
    fees=read(E38/'input-001/raw/fees.csv')
    for r in scores:
        rep,k,j,t,busy=(int(r[x]) for x in ('rep','batch','group','trial','busy'))
        key=(rep,k,j,t,busy)
        assert key not in samples
        assert int(r['pages'])==int(fees[32*rep+2*k+j]['pages'])
        assert int(r['write_bytes'])==busy*2**31
        assert float(r['cuda_ms'])>0 and float(r['wall_ms'])>0 and ((float(r['write_ms'])>0)==bool(busy))
        samples[key]=r
    assert len({(int(r['rep']),int(r['batch']),int(r['trial'])) for r in ret})==96
    assert all(int(r['bytes'])==5120 and min(float(r[x]) for x in ('cuda_ms','wall_ms'))>0 for r in ret)
    groups=[]
    for j in (0,1):
        paths=[(r,k,j,t) for r in (0,1) for k in range(16) for t in range(3)]
        single=np.array([float(samples[p+(0,)]['cuda_ms']) for p in paths])
        joint=np.array([float(samples[p+(1,)]['cuda_ms']) for p in paths])
        write=np.array([float(samples[p+(1,)]['write_ms']) for p in paths])
        timing={}
        if 'concurrent_ns' in scores[0]:
            collisions=[]
            for p in paths:
                for x in (0,1):
                    r=samples[p+(x,)]
                    a,b,c,d,v=(int(r[k]) for k in ('score_begin_ns','score_end_ns','rx_begin_ns','rx_end_ns','concurrent_ns'))
                    assert a<b and 0<=(b-a)/1e6<=float(r['cuda_ms'])+.01
                    assert v==max(0,min(b,d)-max(a,c)) and bool(v)==bool(x)
                    if x:
                        assert 0<(d-c)/1e6<=float(r['write_ms'])+.01
                        collisions.append(v/1e6)
            timing=dict(overlapping=len(collisions),median_overlap_ms=median(collisions),min_overlap_ms=min(collisions))
        groups.append(dict(group=j,samples=len(paths),**timing,median_single_ms=median(single),
            median_joint_ms=median(joint),median_writer_ms=median(write),
            median_joint_over_single=median(joint/single),
            median_joint_minus_single_and_writer_ms=median(joint-single-write)))
    print(json.dumps(dict(run=run.name,manifest_sha256=digest(run/'run.json'),gpu=m['environment']['gpu'],
        original_keys=20480,hits=hits,peak_standalone_job_bytes=used['peak_bytes'],
        scoring=groups,median_return_wall_us=1000*median(float(r['wall_ms']) for r in ret),
        median_return_cuda_us=1000*median(float(r['cuda_ms']) for r in ret)),indent=2))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('requires assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    main(ap.parse_args().run.resolve())
