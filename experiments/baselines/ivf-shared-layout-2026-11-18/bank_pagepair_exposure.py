"""Frozen descriptive counter. All numerical execution is cloudsys01-only."""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import argparse, hashlib, json, pathlib, socket, time
import numpy as np

SIZES=(1024,8192,31744,126976)
SEED=20261127
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def digest_bytes(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def decode_rank(n,rank):
    lo,hi=0,n-1
    while lo+1<hi:
        mid=(lo+hi)//2
        if mid*(2*n-mid-1)//2<=rank: lo=mid
        else: hi=mid
    i=lo; return i,i+1+rank-i*(2*n-i-1)//2
def sample_pages(holdout,base,seed=SEED):
    rng=np.random.default_rng(seed);pages=[];pairs=[]
    for row in holdout:
        ps=np.unique(base[row]);n=len(ps);total=n*(n-1)//2
        ranks=np.arange(total) if total<64 else rng.choice(total,64,replace=False)
        pp=[]
        for r in ranks:
            i,j=decode_rank(n,int(r));pp.append((int(ps[i]),int(ps[j])))
        pages.append(ps);pairs.append(pp)
    return pages,pairs
def build_csr(train,base,npage,out):
    """Dedup within rows before sorting page*Q+query keys in a disk-backed array."""
    nq=len(train);keypath=out/'page_query_keys.u64';nnz=0
    with open(keypath,'xb') as f:
        for first in range(0,nq,2048):
            ps=np.sort(base[train[first:first+2048]],axis=1)
            keep=np.ones(ps.shape,dtype=bool);keep[:,1:]=ps[:,1:]!=ps[:,:-1]
            qi=np.broadcast_to(np.arange(first,first+len(ps),dtype=np.uint64)[:,None],ps.shape)
            keys=ps[keep].astype(np.uint64)*nq+qi[keep]
            keys.astype('<u8',copy=False).tofile(f);nnz+=len(keys)
    keys=np.memmap(keypath,mode='r+',dtype='<u8',shape=(nnz,));keys.sort();keys.flush()
    counts=np.zeros(npage,dtype=np.int64)
    for first in range(0,nnz,1<<20):
        p=(keys[first:first+(1<<20)]//nq).astype(np.int64)
        if p.size and p[-1]>=npage: raise ValueError('page range')
        counts+=np.bincount(p,minlength=npage)
    offsets=np.empty(npage+1,dtype='<u8');offsets[0]=0;np.cumsum(counts,out=offsets[1:])
    qpath=out/'page_query_csr.u32';qids=np.memmap(qpath,mode='w+',dtype='<u4',shape=(nnz,))
    for first in range(0,nnz,1<<20):qids[first:first+(1<<20)]=keys[first:first+(1<<20)]%nq
    qids.flush();offsets.tofile(out/'page_query_offsets.u64');del keys
    return offsets,qids,nnz
def measurements(pages,pairs,offsets,qids,sizes):
    sizes=np.asarray(sizes,dtype=np.uint64)
    def row(p):return qids[int(offsets[p]):int(offsets[p+1])]
    touched=np.unique(np.concatenate(pages))
    exposure=np.zeros((len(offsets)-1,len(sizes)),dtype=np.uint32)
    for p in touched:exposure[p]=np.searchsorted(row(p),sizes,side='left')
    results=[]
    for qi,(ps,pp) in enumerate(zip(pages,pairs)):
        recurrence=np.empty((len(pp),len(sizes)),dtype=np.uint32)
        for i,(a,b) in enumerate(pp):
            common=np.intersect1d(row(a),row(b),assume_unique=True)
            recurrence[i]=np.searchsorted(common,sizes,side='left')
        bysize=[]
        for j,n in enumerate(sizes):
            r=recurrence[:,j];bysize.append(dict(train_queries=int(n),page_seen_fraction=float(np.mean(exposure[ps,j]>0)) if len(ps) else None,
                pair_zero_fraction=float(np.mean(r==0)) if len(r) else None,pair_one_fraction=float(np.mean(r==1)) if len(r) else None,
                pair_multiple_fraction=float(np.mean(r>=2)) if len(r) else None,pair_mean_recurrence=float(np.mean(r)) if len(r) else None))
        results.append(dict(row=qi,pages=len(ps),sampled_pairs=len(pp),by_size=bysize,recurrence=recurrence.tolist()))
    return results,touched,exposure[touched]
def load_manifest(path):
    m=json.loads(path.read_text());root=path.parent;arrays={};paths={}
    expected={'train':((126976,1024),'<u4'),'holdout':((1024,1024),'<u4'),'base':((10000000,),'<u4'),
              'train_query_ids':((126976,),'<u8'),'holdout_query_ids':((1024,),'<u8')}
    if m['sizes']!=list(SIZES) or not m['policy_fingerprint']:raise ValueError('policy/sizes')
    for name,(shape,dtype) in expected.items():
        spec=m['files'][name];p=root/spec['path'];paths[name]=p
        if tuple(spec['shape'])!=shape or spec['dtype']!=dtype:raise ValueError('shape/dtype '+name)
        if p.stat().st_size!=int(np.prod(shape))*np.dtype(dtype).itemsize or sha(p)!=spec['sha256']:raise ValueError('file binding '+name)
        arrays[name]=np.memmap(p,mode='r',dtype=dtype,shape=shape)
    ti,hi=arrays['train_query_ids'],arrays['holdout_query_ids']
    if len(np.unique(ti))!=len(ti) or len(np.unique(hi))!=len(hi) or np.intersect1d(ti,hi).size:raise ValueError('query identity overlap')
    for n in SIZES:
        if digest_bytes(ti[:n])!=m['prefix_query_id_sha256'][str(n)]:raise ValueError('prefix order')
    if digest_bytes(np.sort(ti[:31744]))!=m['prior31744_sorted_query_id_sha256']:raise ValueError('reused31744 membership')
    for name in ('train','holdout'):
        a=arrays[name]
        for first in range(0,len(a),2048):
            s=np.sort(a[first:first+2048],axis=1)
            if np.any(s[:,1:]==s[:,:-1]) or (s.size and s.max()>=10000000):raise ValueError('candidate identity/range '+name)
    if arrays['base'].max()>=2000000:raise ValueError('base range')
    if not np.all(np.bincount(arrays['base'],minlength=2000000)==5):raise ValueError('base capacity')
    return m,arrays,paths
def run(manifest,out):
    start=time.monotonic();out.mkdir(exist_ok=False,parents=True);m,a,paths=load_manifest(manifest);manifest_sha=sha(manifest)
    pages,pairs=sample_pages(a['holdout'],a['base'])
    sampled=dict(seed=SEED,manifest_sha256=manifest_sha,source_sha256=sha(__file__),numpy_version=np.__version__,rows=[dict(row=i,source_query_id=int(a['holdout_query_ids'][i]),pages=len(pages[i]),pairs=pairs[i]) for i in range(len(pages))])
    pairpath=out/'sampled_pairs.json';pairpath.write_text(json.dumps(sampled,separators=(',',':'))+'\n');pair_sha=sha(pairpath)
    # Pair artifact is frozen before any recurrence computation or fitted-map evaluation.
    offsets,qids,nnz=build_csr(a['train'],a['base'],2000000,out)
    rows,touched,exposure=measurements(pages,pairs,offsets,qids,SIZES)
    for r in rows:r['source_query_id']=int(a['holdout_query_ids'][r['row']])
    (out/'per_query.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');touched.astype('<u4').tofile(out/'exposed_page_ids.u32');exposure.astype('<u4').tofile(out/'page_prefix_occurrences.u32')
    means=[]
    for j,n in enumerate(SIZES):
        d={'train_queries':n}
        for k in ('page_seen_fraction','pair_zero_fraction','pair_one_fraction','pair_multiple_fraction','pair_mean_recurrence'):
            vals=[r['by_size'][j][k] for r in rows if r['by_size'][j][k] is not None];d[k]=float(np.mean(vals)) if vals else None
        means.append(d)
    for name,p in paths.items():
        if sha(p)!=m['files'][name]['sha256']:raise ValueError('input changed')
    if sha(manifest)!=manifest_sha or sha(pairpath)!=pair_sha or sha(__file__)!=sampled['source_sha256']:raise ValueError('manifest/pairs/source changed')
    summary=dict(complete=True,host=socket.gethostname(),manifest_sha256=manifest_sha,source_sha256=sha(__file__),pair_sha256=pair_sha,
        sizes=list(SIZES),queries=len(rows),sample_pairs=sum(map(len,pairs)),csr_entries=nnz,means=means,seconds=time.monotonic()-start,
        observation_unit='query; no pair-independent confidence interval',scope='fixed exposed-development page-pair sample, not full edge coverage or population qualification',
        outputs={p.name:sha(p) for p in (out/'per_query.json',out/'exposed_page_ids.u32',out/'page_prefix_occurrences.u32')})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
def self_test(out):
    out.mkdir(exist_ok=False,parents=True)
    for n in range(2,100):
        ref=[(i,j) for i in range(n) for j in range(i+1,n)]
        assert [decode_rank(n,r) for r in range(len(ref))]==ref
    base=np.array([0,0,1,1,2,2,3,3],dtype=np.uint32)
    train=np.array([[0,1,2,3],[0,2,4,5],[4,5,6,7],[0,1,6,7]],dtype=np.uint32)
    hold=np.array([[0,1,2,3],[0,2,4,6]],dtype=np.uint32);pages,pairs=sample_pages(hold,base)
    assert (pages[0]==[0,1]).all() and pairs[0]==[(0,1)]
    assert pairs==sample_pages(hold,base)[1] and len(set(pairs[1]))==6
    offsets,qs,nnz=build_csr(train,base,4,out);rows,ts,ex=measurements(pages,pairs,offsets,qs,(1,2,4))
    sets=[set(map(int,base[row])) for row in train]
    for r,pp in zip(rows,pairs):
        ref=[[sum(a in s and b in s for s in sets[:n]) for n in (1,2,4)] for a,b in pp]
        assert r['recurrence']==ref
    assert nnz==sum(map(len,sets))
    for p,counts in zip(ts,ex):assert counts.tolist()==[sum(int(p) in s for s in sets[:n]) for n in (1,2,4)]
    (out/'unit_result.json').write_text(json.dumps(dict(pass_=True,rank_sizes=98,csr_entries=nnz,independent_reference='Python sets per training query',source_sha256=sha(__file__)))+'\n')
    print((out/'unit_result.json').read_text())
if __name__=='__main__':
    if not socket.gethostname().startswith('cloudsys01'):raise RuntimeError('remote cloudsys01 execution only')
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test(args.output)
    elif args.manifest:run(args.manifest,args.output)
    else:p.error('--manifest is required for the counter')
