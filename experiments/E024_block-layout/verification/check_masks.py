"""T069. Cross-check packed CPU traces against independent addresses and GPU. Compare both layouts pairwise by page ancestry."""
from common import *
LENGTHS=np.array([0]+[x.bit_length()-(x&-x).bit_length()+1 for x in range(1,16)],'u1')
def verify_keys(gpu):
    z=np.load(guard(gpu/'trace.npz'))
    np.testing.assert_array_equal(z['cuts'],cuts)
    assert list(z['modes'])==modes and int(z['peak'])<=7<<30
    keys=z['keys'].reshape(32,16,3,64,10).transpose(1,2,0,3,4).reshape(16,3,2048,10)
    prior=np.load(A/'oracle.npz')
    frozen=np.load(S/'staged/p35.npz')['answers']
    truth=np.load(DB/'30m.gt.npy')[256:1280]
    assert keys.dtype=='u8'
    for k,w in enumerate(keys):
        np.testing.assert_array_equal(w[0],prior['seed'])
        np.testing.assert_array_equal(w[1],prior['first'] if k<8 else keys[8,1])
        np.testing.assert_array_equal(w[2],prior['final'])
        np.testing.assert_array_equal(w[2].astype('i4'),frozen)
        assert np.all(np.diff((w[:,:,-1]>>32).astype('u4').view('f4'),axis=0)<=0)
        hits=(w[2].reshape(2,1024,10,1).astype('i4')==truth[None,:,None,:]).any(3).sum((1,2))
        assert (hits==9735).all()
    print('PASS',keys.size,'keys, changed first Top-10 rows',np.count_nonzero(np.any(keys[8,1]!=prior['first'],axis=1)),flush=True)

def remap(ref,gpu=None):
    baseline=exp(23)/'results/gpu-001/raw'
    oldmask=np.memmap(baseline/'masks.u8','u1','r',shape=(int(cuts[-1]),))
    oldrefs=np.memmap(baseline/'refs.u16','<u2','r',shape=(int(cuts[-1]),))
    delta=np.load(guard(ref/'delta.npz'))
    counts={(int(r['b']),int(r['j']),r['layout']+'_'+r['p']):r for r in rows(guard(ref/'counts.csv'))}
    assert len(counts)==1024
    real=read(V/'layout.json')
    if gpu:
        verify_keys(gpu)
        gm,gr=slots(gpu)
        table={(int(r['b']),int(r['j']),r['mode']):r for r in rows(guard(gpu/'counts.csv'))}
        assert table.keys()==counts.keys()
    base={}
    for name in ('old','new'):
        files=tuple(np.memmap(guard(ref/(name+'.'+k)),t,'r') for k,t in
                    [('pages.i32','<i4'),('mask.u8','u1'),('refs.u16','<u2')])
        base[name]=files
        if gpu:assert sha(guard(gpu/(name+".pages.i32")))==sha(ref/(name+".pages.i32"))
        assert all(len(x)==cuts[-1] for x in files)
        for b in range(32):
            sl=slice(cuts[b],cuts[b+1])
            np.testing.assert_array_equal(active(name,b),files[0][sl])
    np.testing.assert_array_equal(base['old'][1],oldmask)
    np.testing.assert_array_equal(base['old'][2],oldrefs)
    lookup=np.empty(N//4,'i4');back=np.empty(cuts[-1],'i4')
    for b in range(32):
        sl=slice(cuts[b],cuts[b+1])
        lookup[active('new',b)]=np.arange(cuts[b],cuts[b+1],dtype='i4')
        back[sl]=lookup[page_map()[active('old',b)]]
        for i in (1,2):np.testing.assert_array_equal(base['old'][i][sl],base['new'][i][back[sl]])
    print('PASS original and permuted page IDs, masks, refs and histogram invariance',flush=True)
    previous={}
    comparisons=[]
    for p in [0,*P]:
        paired={}
        for name in ['old','new']:
            mode=f'{name}_{p}'
            orig,ma,re=base[name]
            ma=ma.copy();re=re.copy()
            if p:
                diff=delta[mode];pos=(diff>>24).astype('i4')
                assert np.all(np.diff(pos)>0) and pos[0]>=0 and pos[-1]<len(ma)
                ma[pos]=diff.astype('u1');re[pos]=(diff>>8).astype('u2')
                if name in previous:
                    before,prev=previous[name]
                    assert ((before&~ma)==0).all() and (prev<=re).all()
                previous[name]=(ma,re)
            assert np.array_equal(ma==0,re==0)
            if gpu:
                k=modes.index(mode)
                np.testing.assert_array_equal(gm[k],ma)
                np.testing.assert_array_equal(gr[k],re)
            totals=0
            for b in range(32):
                for j in (0,1):
                    s=slice(cuts[b]+C*j,min(cuts[b]+C*(j+1),cuts[b+1]))
                    y=counts[b,j,mode];t=ma[s];v=re[s]
                    assert int(y['i'])==ix[b] and y['page_sha']==digest(orig[s])
                    assert y['masks_sha']==digest(t) and y['refs_sha']==digest(v)
                    same(y,pages=np.count_nonzero(t),records=v.sum(),rows=np.bitwise_count(t).sum(),
                         span_rows=LENGTHS[t].sum(),orig_pages=len(t))
                    if gpu:
                        r=table[b,j,mode]
                        assert all(r[k]==y[k] for k in ('i','pages','records','rows','span_rows','masks_sha','refs_sha'))
                    totals+=int(y['groups'])
            if p:assert totals==real['calls'][name][str(p)]
            paired[name]=(ma,re)
        om,orr=paired['old'];nm,nrr=paired['new']
        nm=nm[back];nrr=nrr[back]
        saved=(om>0)&(nm==0);added=(om==0)&(nm>0)
        assert np.count_nonzero(om)-np.count_nonzero(nm)==saved.sum()-added.sum()
        batch_impact=np.add.reduceat(saved.astype('i4')-added,cuts[:-1])
        cols=dict(p=p,old_pages=np.count_nonzero(om),new_pages=np.count_nonzero(nm),removed=saved.sum(),added=added.sum(),
             net_saved=saved.sum()-added.sum(),batches_better=(batch_impact>0).sum(),batches_worse=(batch_impact<0).sum(),
             net_references=int(orr.sum())-int(nrr.sum()),old_groups=real['calls']['old'].get(str(p),0),
             new_groups=real['calls']['new'].get(str(p),0))
        print(*cols.values(),flush=True);comparisons.append(cols)
    if '--write' in sys.argv:
        with (V/'trade.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
    else:assert rows(V/'trade.csv')==[{k:str(x) for k,x in v.items()} for v in comparisons]
    print('PASS per-slot data and pairwise layout comparison',flush=True)
if __name__=='__main__':remap(*[raw(k) for k in sys.argv[1:] if k!='--write'])
