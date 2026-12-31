"""T195. Compare each key and CUDA trial against pinned baseline references."""
import csv
import hashlib
import sys
from statistics import median
import numpy as np
from inputs import E, ROOT, E39, N, G, C, sha, source, load, keys_and_pages
from audit import receipt


def scores(run,sizes):
    rec=receipt(run)
    assert rec['environment']['lock']==str(ROOT/'build/laion-ivf/scale/data/30m.gpu.lock')
    assert rec['environment']['processes']==''
    raw=run/'raw'
    meta=load(raw/'stats.json')
    paths=load(raw/'inputs.json')
    for f,h in paths.items():
        assert sha(f)==h, f
    kernel=source(E39/'score-004/raw/source/experiments/E039_gpu-ftl-sg3/code/score.cu')
    assert paths[str(kernel)]==sha(kernel)
    assert meta['slot_bytes']==2*G*4096 and meta['peak_bytes']<=7*2**30
    assert meta['scratch_bytes']==1800*2**20
    cuts=meta['cuts']
    assert len(cuts)==len(set(cuts))
    chk=np.load(raw/'keys.npz')
    ref=np.load(source(E39/'score-004/raw/keys.npz'))
    truth=np.load(ROOT/C['truth'])[256:1280]
    assert len(chk.files)==32*len(cuts) and meta['checked_keys']==20480*len(cuts)
    with (raw/'checks.csv').open() as fd:
        checks={(int(x['cut']),int(x['rep']),int(x['batch'])):x for x in csv.DictReader(fd)}
    assert len(checks)==32*len(cuts)
    with (raw/'scores.csv').open() as fd:
        samples=list(csv.DictReader(fd))
    timings={}
    for s in samples:
        c,r,b,j,t,w,p,n=(int(s[k]) for k in ('cut','rep','batch','group','trial','busy','position','pages'))
        order=cuts[b%len(cuts):]+cuts[:b%len(cuts)]
        assert (order[::-1] if r else order)[p]==c
        assert 0<n==(sizes[b]-c if j else c)<=G
        duration=int(s['score_ns'])
        overlap=int(s['overlap_ns'])
        assert 0<duration and 0<=overlap<=duration
        assert float(s['cuda_ms'])>0 and (float(s['write_ms'])>0)==bool(w)
        assert w or overlap==0
        timings[c,r,b,j,t,w]=float(s['cuda_ms'])
    assert len(samples)==len(timings)==32*2*3*2*len(cuts)
    for c in cuts:
        hits=[0,0]
        lengths=[0.,0.]
        for r in range(2):
            for b in range(16):
                offset=16*r+b
                key=chk[f'c{c}_keys{offset:02}']
                assert np.array_equal(key,ref[f'keys{offset:02}'])
                ck=checks[c,r,b]
                assert hashlib.sha256(key).hexdigest()==ck['sha']
                seen=int((key.astype(np.uint32)[:,:,None]==truth[64*b:64*b+64,None,:]).any(axis=2).sum())
                assert seen==int(ck['hits'])
                hits[r]+=seen
                for j in (0,1):
                    for w in (0,1):
                        lengths[w]+=median(timings[c,r,b,j,t,w] for t in range(3))
        assert hits==meta['hits']==[9742,9742]
        print(f"{c}: {hits}, per-batch medians summed then averaged across 32 batches, local GPU ms",*(f"{v/32:.5f}" for v in lengths))
    print(f"PASS {meta['checked_keys']} ordered score keys, {len(samples)} scoring samples, fixture peak {meta['peak_bytes']/2**30:.6f} GiB")


if __name__=='__main__':
    assert __debug__
    scores(E/'results'/(sys.argv[1] if len(sys.argv)>1 else 'score-003'),keys_and_pages())
