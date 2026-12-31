"""Recheck post-hoc live page membership timelines and all aggregate metrics."""
from grid import *
@lru_cache(maxsize=1)
def live_inputs(run):
    out=E/'results'/run/'raw'
    z=np.load(guard(out/'online.npz'))
    def get(name,ty):
        return np.concatenate([np.fromfile(out/f'{j}.{name}',ty) for j in range(16)])
    pp=get('pages.i32','i4')
    refs=get('refs.i32','i4')
    masks=get('mask.u8','u1')
    width=np.zeros(16,'u1')
    for m in range(1,16):
        valid=np.flatnonzero(m&(1<<np.arange(4)))
        width[m]=1+valid[-1]-valid[0]
    counts=z['counts']
    assert counts[:,1].sum()==len(masks)==len(pp)==len(refs)
    return z,counts,np.r_[0,counts[:,1].cumsum()].astype('i4'),pp,refs,width[masks]
def online(name,reference='online-001',all_events=False):
    raw=E/'results'/name/'raw'
    points=rows(guard(raw/'online.csv'))
    tl=np.load(guard(raw/'timeline.npz'))
    z,counts,off,pp,logical,span=live_inputs(reference)
    useful=1024*counts[:,3].sum()
    assert len(points)==4
    n=0
    for r in points:
        case=r['case'];path=r['path'];key=case+'_'+path
        old_raw=E/'results'/case/'raw';orig=np.load(old_raw/'timeline.npz')
        selection=f'graph_{path}_2048_2_2_0_0'
        old_row=next(t for t in rows(old_raw/'grid.csv') if t['key']==selection)
        live=orig['livecost_full_2048_2_2_0_0_meta'][:,4]
        bound=orig['graph_full_2048_2_2_0_0_meta'][:,4]
        x=orig[selection+'_meta'];y=orig[selection+'_work']
        a=tl[key];st=tl[key+'_stat'];m=tl[key+'_meta'];w=tl[key+'_work']
        charge=np.tile(counts[:,2],2)/x[:,2]
        lower=np.maximum(1.,charge)
        np.testing.assert_array_equal(m[:,1:3],np.vstack([counts[:,1:3]]*2))
        np.testing.assert_array_equal(m[:,3],np.tile(off[:-1],2))
        eqt(m[:,4],live if path=='full' else x[:,4]+np.maximum(0.,live-bound))
        eqt(m[:,5:7],x[:,5:7]*lower[:,None])
        eqt(w[:,1],y[:,1]*np.repeat(lower,2))
        eqt(w[::2,0],y[::2,0]);eqt(w[:,2:],y[:,2:])
        eqt(w[1::2,0],y[1::2,0]*np.maximum(1.,(m[:,1]-524288)/(x[:,1]-524288)))
        lat=[];ms=[]
        for rep,ids in enumerate(labels.reshape(2,16)):
            sub=a[np.isin(a[:,0],ids)]
            sl=slice(16*rep,16*rep+16)
            times,wall,b=dispatch(rep,2048,4096,2,sub,m[sl,4],counts[:,1])
            lat.extend(times);ms.append(wall)
            expected=logical.astype('i8').cumsum()
            ends=np.concatenate([np.array([o+524288,e]) for o,e in zip(off[:-1],off[1:])])
            demand=np.diff(np.r_[0,expected[ends-1]])
            np.testing.assert_array_equal(b[:,15],demand)
            frac=demand/np.repeat(counts[:,2],2)
            work=w[2*sl.start:2*sl.stop]
            eqt(b[:,8]-b[:,7],work[:,0]);eqt(b[:,10]-b[:,9],work[:,2])
            eqt(b[:,16],np.repeat(m[sl,5],2)*frac+work[:,1])
            eqt(b[:,17],np.maximum(b[:,16],np.repeat(m[sl,6],2)*frac))
            eqt(b[:,9]-b[:,8],b[:,16]+b[:,12],2)
            eqt(wall,st[rep,0])
            if all_events or case=='main-001':
                n+=media(rep,2048,4096,path,sub,st[rep],(ids,off,pp,logical,span))
        wire=4096*len(pp) if path=='full' else 1024*span.sum()
        assert_row(r,dict(qps=2048000/sum(ms),mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),
           same_ordered=z['same'].sum(),recall=z['hits'].sum()/10240,active_lists=counts[:,4].sum(),
           pages_q=len(pp)/1024,distinct_MB_q=useful/1024e6,vram_gib=float(old_row['vram_gib']),
           bw0=useful/1.e6/ms[0],bw1=useful/1.e6/ms[1],wire_gbs=2*wire/1.e6/sum(ms),
           useful_gbs=2*useful/1.e6/sum(ms)))
        print('PASS live',key,r['qps'],r['useful_gbs'],n,'cumulative pages',flush=True)
if __name__=='__main__':online(*sys.argv[1:])
