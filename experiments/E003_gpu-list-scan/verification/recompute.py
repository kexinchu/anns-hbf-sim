"""Independent CPU check of E003 paired-001. Run from repository root."""
import csv
import hashlib
import heapq
import json
from pathlib import Path
import numpy as np


def media_time(pages):
    banks = np.zeros(20000, dtype=np.int64)
    channels = np.zeros(16, dtype=np.int64)
    events = []
    pages = iter(pages)
    def submit(now):
        p = next(pages, None)
        if p is not None:
            bank = p % 20000
            banks[bank] = max(now, banks[bank])+60000
            heapq.heappush(events,(banks[bank],p%16))
    for _ in range(20000):
        submit(0)
    while events:
        t,c = heapq.heappop(events)
        if c==16:
            submit(t)
        else:
            channels[c]=max(t,channels[c])+64
            heapq.heappush(events,(channels[c],16))
    return t/3000000


def check_distances(head_x,directory,root,q,selected,active,returned):
    rec=np.dtype([('id','<u4'),('x','<f2',512)])
    x=head_x[selected[:10]].astype('f8')
    d=[np.square(x-q).sum(1)]
    ids=[directory['heads'][selected[:10]]]
    with (root/'posting.f16.img').open('rb') as fd:
        for h in selected[active]:
            fd.seek(int(directory['offsets'][h])*4096)
            data=np.fromfile(fd,dtype=rec,count=int(directory['counts'][h]))
            ids.append(data['id'])
            d.append(np.square(data['x'].astype('f8')-q).sum(1))
    ix,dist=np.concatenate(ids),np.concatenate(d)
    unique,loc=np.unique(ix,return_index=True)
    order=np.lexsort((unique,dist[loc]))
    reference=unique[order[:10]]
    np.testing.assert_array_equal(reference,returned)


exp=Path('experiments/E003_gpu-list-scan')
run=exp/'results/paired-001'
m=json.loads((run/'run.json').read_text())
assert m['status']=='completed' and m['exit_code']==0
for hashes in (m['raw_sha256'],m['source_versions']['sha256'],m['dataset']['sha256']):
    for f,digest in hashes.items():
        with open(f,'rb') as reader:
            assert hashlib.file_digest(reader,'sha256').hexdigest()==digest,f
    print('checked',len(hashes),'hashes')
image=m['dataset']['page_image']
stat=Path(image['path']).stat()
assert stat.st_size==image['bytes'] and stat.st_mtime_ns==image['mtime_ns']
f=np.load(run/'raw/batches.npz')
d={k:v for k,v in zip(f['columns'],f['data'].T)}
root=Path('build/tier30/spann')
directory=dict(np.load(root/'directory.npz'))
gt=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
q=np.load('build/laion-ivf/graph-v1/query.npy')[:1024]
printed=json.loads((run/'raw/stdout.log').read_text().splitlines()[0])
for k,v in [('query_sha256',q),('truth_sha256',gt)]:
    assert hashlib.sha256(v.tobytes()).hexdigest()==printed[k]
ids,heads,active=f['ids'],f['heads'],f['active']
assert ids.shape==(512,2,4,10) and heads.shape==active.shape==(512,4,35)
assert np.array_equal(ids[:,0],ids[:,1])
assert (np.diff(np.sort(ids,axis=3),axis=3)>0).all()
assert (ids>=0).all() and (ids<30_000_000).all() and max(d['peak_bytes'])<=7*2**30
qidx=d['query_offset'].astype(int)
assert np.array_equal(np.sort(qidx),np.repeat(np.arange(0,1024,4),2))
idx=np.argsort(qidx+1024*d['repeat'])
for rep in [0,1]:
    np.testing.assert_array_equal(np.sort(qidx[d['repeat']==rep]),np.arange(0,1024,4))
for key in ['scan_first','pub_first']:
    assert np.all(d[key][idx].reshape(2,-1).sum(0)==1)
off=directory['offsets']
head_x=np.memmap(root/'index/SPTAGHeadVectors.bin',dtype='<f4',mode='r',offset=8).reshape(-1,512)
membership=dict(np.load(root/'validation/gt_final.npz'))
positions=np.searchsorted(membership['ids'],gt)
np.testing.assert_array_equal(membership['ids'][positions],gt)
truth_heads=membership['heads'][positions]
selected_cases=[0,47,101,227,267,355,411,506]
for i,j in enumerate(qidx):
    routes=heads[i][active[i]]
    selected=np.unique(routes)
    assert (off[selected+1]-off[selected]).sum()==d['pages'][i]
    hits=0
    for lane in range(4):
        h=heads[i,lane]
        correct=set(gt[j+lane])&set(ids[i,0,lane])
        hits+=len(correct)
        visible=directory['heads'][h[:10]]
        lists=h[active[i,lane]]
        truth_mask=np.isin(truth_heads[j+lane],lists).any(1)
        truth_mask &= ~membership['ids_that_are_heads'][positions[j+lane]]
        truth_mask |= np.isin(gt[j+lane],visible)
        assert set(gt[j+lane,truth_mask])==correct
    assert hits==d['hits'][i]
    if i in selected_cases:
        pages=(p for h in selected for p in range(off[h],off[h+1]))
        assert abs(media_time(pages)-d['hbf_ms'][i])<1e-8
        lane=i%4
        check_distances(head_x,directory,root,q[j+lane],heads[i,lane],active[i,lane],ids[i,0,lane])
print('coverage/page checks 512 batches; independent FP64 and heap samples',len(selected_cases))
print('missing',sum(d['missing']),'hits by pass',[int(sum(d['hits'][d['repeat']==r])) for r in (0,1)])
print('peak GiB',d['peak_bytes'].max()/2**30, 'physical pages/q',sum(d['pages'])/2048)
reported={r['path']:r for r in csv.DictReader((exp/'analysis/paired.csv').open())}
sample=np.random.default_rng(73007).integers(0,256,size=(5000,256))
for pub in ['gpu','host']:
    for score in ['old','warp']:
        tag=pub+'-'+score
        t=d['graph_ms']+d['hbf_ms']+d[pub+'_pub_ms']+d[score+'_ms']
        if tag=='gpu-old':
            base=t
        ratio=base.sum()/t.sum()
        pooled_qps=2048000/t.sum()
        record=reported[tag]
        assert abs(pooled_qps-float(record['qps']))<1e-7
        assert abs(np.quantile(t,.99)-float(record['p99_ms']))<1e-7
        assert abs(d['hits'].sum()/20480-float(record['recall']))<1e-7
        assert abs(ratio-float(record['speedup']))<1e-7
        def resample(a):
            return a[idx].reshape(2,-1).sum(0)[sample].sum(1)
        interval=np.quantile(resample(base)/resample(t),[.025,.975])
        by_first=[round(base[d[k]==r].sum()/t[d[k]==r].sum(),5)
                  for k in ['pub_first','scan_first'] for r in (0,1)]
        print(tag,'qps',round(pooled_qps,2),'p99',round(np.quantile(t,.99),5),
              'speedup',round(ratio,6),'95% CI',interval.round(5),'pub/scan order strata',by_first)
