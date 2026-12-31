"""T073. Compare all independently reconstructed page records with each CPU and GPU archive."""
from common import *
COLUMNS='pages rows records span_rows query_pages query_rows shared_queries shared_lists overlap_pages query_list_pages'.split()
cohorts=['all','ordinary','zero']
def verify_keys(gpu,n):
    z=np.load(guard(gpu/'trace.npz'))
    np.testing.assert_array_equal(z['cuts'],cuts[:n+1])
    assert list(z['modes'])==modes and int(z['peak'])<=7<<30
    keys=z['keys']
    assert keys.shape==(n,len(modes),3,64,10) and keys.dtype=='u8'
    prior=np.load(A/'oracle.npz')
    for j,k in enumerate(['seed','first','final']):
        expected=prior[k][:n*64].reshape(n,1,64,10)
        assert np.array_equal(keys[:,:,j],np.broadcast_to(expected,keys[:,:,j].shape))
    np.testing.assert_array_equal(keys[:,0,2].reshape(-1,10).astype('i4'),np.load(S/'staged/p35.npz')['answers'][:n*64])
    if n==32:
        truth=np.load(DB/'30m.gt.npy')[256:1280]
        ans=keys[:,0,2].reshape(2,1024,10,1).astype('i4')
        hits=(ans==truth[None,:,None,:]).any(3).sum((1,2))
        assert (hits==9735).all()
    print('PASS',keys.size,'keys vs E023 CPU oracle, peak',int(z['peak']),flush=True)

def check_cpu(ref,stat,digests,tau,per_query):
    def batch(r):return int(r['b']),int(r['j']),modes.index(r['mode'])
    def check(r,v):assert [int(r[k]) for k in COLUMNS]==v.tolist(),(r,v)
    counts=rows(guard(ref/'counts.csv'));cs=rows(guard(ref/'cohorts.csv'))
    totals=rows(guard(ref/'totals.csv'));qs=rows(guard(ref/'queries.csv'))
    assert len(counts)==len({batch(x) for x in counts})==384
    assert len(cs)==len({(batch(x),x['cohort']) for x in cs})==1152
    assert len(totals)==len({(x['mode'],x['cohort']) for x in totals})==18
    assert len(qs)==len({(x['mode'],x['q']) for x in qs})==12288
    for r in counts:
        b,j,k=batch(r)
        assert int(r['orig_pages'])==min(C,cuts[b+1]-cuts[b]-j*C)
        assert [r[t+'_sha'] for t in ['page','masks','refs']]==digests[b,j,k].tolist()
        check(r,stat[b,j,k,0])
    for r in cs:
        b,j,k=batch(r)
        assert int(r['i'])==ix[b]
        check(r,stat[b,j,k,cohorts.index(r['cohort'])])
    for r in totals:
        c=cohorts.index(r['cohort'])
        assert int(r['queries'])==[2048,2044,4][c]
        check(r,stat[:,:,modes.index(r['mode']),c].sum((0,1)))
    for r in qs:
        i=int(r['q']);k=modes.index(r['mode'])
        assert int(r['b'])==i//64 and float(r['tau'])==tau[i] and r['cohort']==('zero' if tau[i]==0 else 'ordinary')
        assert [int(r[x]) for x in ('query_pages','exclusive_pages')]==per_query[i//64,k,i%64].tolist()
    print('PASS T072 counts, 1152 cohort rows, 18 totals, 12288 query rows and 384 slot digest triples',flush=True)

def check_gpu(gpu,stat,digests,n):
    verify_keys(gpu,n)
    count=rows(guard(gpu/'counts.csv'))
    assert len(count)==len({(r['b'],r['j'],r['mode']) for r in count})==12*n
    addresses=np.memmap(guard(gpu/'old.pages.i32'),'<i4','r')
    assert len(addresses)==cuts[n]
    gm=np.memmap(guard(gpu/'masks.u8'),'u1','r').reshape(len(modes),-1)
    gr=np.memmap(guard(gpu/'refs.u16'),'<u2','r').reshape(len(modes),-1)
    assert gm.shape==gr.shape==(len(modes),cuts[n])
    prior=exp(23)/'results/gpu-001/raw'
    e23_m=np.memmap(guard(prior/'masks.u8'),'u1','r').reshape(5,-1)
    e23_r=np.memmap(guard(prior/'refs.u16'),'<u2','r').reshape(5,-1)
    np.testing.assert_array_equal(gm[0],e23_m[0,:cuts[n]])
    np.testing.assert_array_equal(gr[0],e23_r[0,:cuts[n]])
    for b in range(n):
        np.testing.assert_array_equal(addresses[cuts[b]:cuts[b+1]],pages(ix[b]))
    for r in count:
        b,j,k=int(r['b']),int(r['j']),modes.index(r['mode'])
        assert int(r['i'])==ix[b]
        s=slice(cuts[b]+C*j,min(cuts[b+1],cuts[b]+C*(j+1)))
        m=gm[k,s];v=gr[k,s]
        assert np.array_equal(m==0,v==0) and m.max()<=15
        assert digest(addresses[s])==digests[b,j,k,0]
        assert digest(m)==digests[b,j,k,1]==r['masks_sha']
        assert digest(v)==digests[b,j,k,2]==r['refs_sha']
        assert [int(r[x]) for x in COLUMNS[:4]]==stat[b,j,k,0,:4].tolist()
    print('PASS',int(cuts[n])*len(modes),'slot masks and reference multiplicities, fine vs E023 differences',
            np.count_nonzero(gm[3]!=e23_m[2,:cuts[n]]),np.count_nonzero(gr[3]!=e23_r[2,:cuts[n]]),flush=True)

def skew(stat,per_query,tau,write):
    diag=[]
    for k in [2,3]:
        for c,sel in [(1,tau>0),(2,tau==0)]:
            delta=(per_query[:,0,:,0]-per_query[:,k,:,0]).ravel()[sel]
            assert delta.min()>=0
            saved=stat[:,:,0,c,0].sum()-stat[:,:,k,c,0].sum()
            shared=stat[:,:,0,c,4].sum()-stat[:,:,k,c,4].sum()
            assert shared==delta.sum()
            out=dict(mode=modes[k],cohort=cohorts[c],n=sel.sum(),benefit=(delta>0).sum(),
                     pages_before=stat[:,:,0,c,0].sum(),pages_saved=saved,logical_saved=delta.sum(),
                     median=np.median(delta),p95=np.percentile(delta,95),p99=np.percentile(delta,99),
                     max_saved=delta.max(),top10_share=np.sort(delta)[-10:].sum()/max(1,delta.sum()))
            print(out,flush=True)
            diag.append(out)
    p=V/'skew.csv'
    if write:
        with p.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=diag[0]);w.writeheader();w.writerows(diag)
    else:assert rows(p)==[{k:str(v) for k,v in r.items()} for r in diag]
if __name__=='__main__':
    z=np.load(V/'independent.npz')
    stat,digests,tau,per_query=[z[k] for k in ['stats','digests','tau','per_query']]
    if '--skew' in sys.argv:skew(stat,per_query,tau,'--write' in sys.argv)
    for rid in sys.argv[1:]:
        if rid.startswith('--'):continue
        if rid.startswith('ref'):check_cpu(raw(rid),stat,digests,tau,per_query)
        else:check_gpu(raw(rid),stat,digests,1 if rid.startswith(('smoke','profile')) else 32)
