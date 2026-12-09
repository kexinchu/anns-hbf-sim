"""Independent result/accounting checks; no claim of HBF hardware validation."""
from pathlib import Path
import collections,csv,hashlib,json
import numpy as np
R=Path(__file__).resolve().parent
SRC=R.parent.parent/'Ideas/hbf-quantization-coldpage-screen-2026-11-05'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
x=np.load(SRC/'data/x.npy',mmap_mode='r');q=np.load(SRC/'data/q.npy');pm=np.load(SRC/'data/page_map.npy')
sel=json.loads((R/'local_selections.json').read_text());checks={}
for key,s in sel.items():
    z=s['evaluation'];assert s['calibration']['passes'];assert z['resident_bytes']<=z['cap_mib']*1024**2
    config,width=z['key'].split('|R');codec=config.split('|')[0];width=int(width.split('|')[0])
    ids=np.load(SRC/f'results/ranks-{codec}.npz')['ids'][:,:width]
    meta=json.loads((SRC/'data/input.json').read_text());rr=[];pages=[]
    for qi in meta['evaluation']:
        exact=np.square(x[ids[qi]].astype(np.float64)-q[qi].astype(np.float64)).sum(1)
        with np.load(SRC/f'data/truth-{qi}.npz') as truth:
            rr.append(float(min(10,(exact<=float(truth['kth'])+float(truth['tolerance'])).sum())/10))
        pages.append(len(set(map(int,pm[ids[qi]]))))
    assert abs(np.mean(rr)-z['mean_recall'])<1e-12
    if 'compressed-only' not in z['key']:assert abs(np.mean(pages)-z['mean_pages_before_cache'])<1e-12
checks['selected_local_quality_and_raw_pages_recomputed']=True
checks['selected_local_allocations_within_declared_envelopes']=True
nv=json.loads((R/'remote-evidence/nvme_replay.json').read_text())
for z in nv['results']:
    prefix=R/'remote-evidence'/f'replay-{z["strategy"]}-{z["repeat"]}'
    rr=list(csv.DictReader(Path(str(prefix)+'-queries.csv').open()))
    assert len(rr)==1024
    assert sum(int(a['reads']) for a in rr)==z['reads']
    assert sum(int(a['cache_hits']) for a in rr)==z['cache_hits']
    assert z['reads']+z['cache_hits']==16384 and z['mean_recall']==1.
    assert abs(z['host_bytes']-4096*z['reads'])<=4096
    for a in rr:
        assert float(a['arrival_s'])<=float(a['admission_s'])<=float(a['completion_s'])
    with Path(str(prefix)+'_ids.bin').open('rb') as f:
        shape=np.fromfile(f,dtype='<u4',count=2);a=np.fromfile(f,dtype='<i4').reshape(tuple(shape))
    assert a.shape==(1024,10) and (a>=0).all() and (a<2_000_000).all()
    assert all(len(set(row))==10 for row in a)
checks['nine_native_NVMe_runs_IO_bytes_counts_answers_and_timestamps']=True
test=np.load(R/'candidates-rabitq7-p1024-test.npz')['ids'][:,:16]//2
assert len(set(test.reshape(-1)))==16093
checks['perfect_whole_test_dedup_bound_recomputed']=True
model=json.loads((R/'gpu_candidate_io_model.json').read_text())
assert all(r['mean_service_us']>=r['mean_dependency_LB_us']-1e-8 for r in model)
checks['model_service_respects_dependency_lower_bounds']=True
gpu=json.loads((R/'gpu_results.json').read_text())
assert gpu['shape']==[2_000_000,512] and gpu['raw_bytes']==4_096_000_000
checks['GPU_corpus_and_declared_capacity_scope']=True
out=dict(status='PASS',checks=checks,not_verified=['physical HBF','above-HBM deployment','GPU+NVMe concurrent timing',
    'official RaBitQ9/default QUANT modes: resource guard prevented execution','RaBitQ-SSD or Lychee full reproduction',
    'online P99/SLO','minimum achievable GPU scanning time'])
(R/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
files=[p for p in R.rglob('*') if p.is_file() and p.suffix in ('.py','.cpp','.md','.json','.csv','.log','.npz','.tgz','.bin') and '__pycache__' not in str(p) and p.name not in ('manifest.json','verify.log')]
(R/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(R)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)},
    source_arrays={str(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in [SRC/'data/x.npy',SRC/'data/q.npy',SRC/'data/page_map.npy']},
    scope='no files outside this experiment directory were modified; remote artifacts retained at cloudsys01:/home/kec23008/hbf-anns-gate1-20261112'),indent=2)+'\n')
print(json.dumps(out,indent=2))
