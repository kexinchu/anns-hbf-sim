"""T057. Verify SQ scans by rebuilding a rank-major stream from raw bank counts."""
from grid import *
def run():
    source=E/'results/bank-001/raw';target=E/'results/bank-replay-001/raw'
    raw=rows(guard(source/'cost.csv'));charges=rows(guard(target/'charge.csv'))
    assert len(raw)==320 and [int(a['i']) for a in charges]==list(labels)
    by_rep=[]
    for rep in range(2):
        ids,ends,p,refs,span=pages(rep)
        pieces=[]
        for n,i in enumerate(ids):
            a=charges[16*rep+n]
            timings=[r for r in raw if int(r['i'])==i]
            assert len(timings)==10 and sum(int(r['warmup']) for r in timings)==3
            valid=[r for r in timings if int(r['warmup'])==0]
            selected,=[r for r in timings if int(r['chosen'])]
            wall=np.median([float(r['wall_ms']) for r in valid])
            assert float(selected['wall_ms'])==wall
            assert max(int(r['workspace_bytes']) for r in timings)<=28*2**20
            stages=np.array([float(selected[s+'_ms']) for s in ['zero','place','count','scan','pack']])
            total=stages.sum();ratio=min(1.,wall/total)
            projected=wall-ratio*(total-stages[3])*(1.-14.56128/67)
            assert_row(a,dict(projected=projected,wall=wall,free=0.))
            offsets=np.fromfile(guard(source/f'{i}.i32'),'i4')
            ns=ends[n+1]-ends[n]
            assert len(offsets)==ns and np.all(np.bincount(offsets,minlength=ns)==1)
            order=offsets+ends[n];pieces.append(order)
            assert not int(a['overflow'])
            for g in (0,524288):
                cap=min(g+524288,ns)
                segment=offsets[g:cap]
                assert segment.min()>=g and segment.max()<cap
                banks=p[ends[n]+g:ends[n]+cap]%20000
                occ=np.bincount(banks,minlength=20000)
                expected=np.nonzero(occ[None,:]>np.arange(occ.max())[:,None])[1]
                assert occ.max()<=64
                np.testing.assert_array_equal(expected,p[order[g:cap]]%20000)
        idx=np.concatenate(pieces)
        by_rep.append((ids,ends,p[idx],refs[idx],span[idx]))
    print('PASS 32 SQ permutations, 320 records, rank/bank sequences and charge',flush=True)
    points=rows(guard(target/'bank.csv'));assert len(points)==12
    zz=np.load(guard(target/'timeline.npz'));u=np.array([float(t['unique_bytes']) for t in rows(HERE/'limits.csv')])
    sampled=0
    for r in points:
        case,path,charge=(r[k] for k in ['run','path','charge'])
        key='_'.join((case,path,charge))
        a=zz[key];st=zz[key+'_stat'];m=zz[key+'_meta']
        other=E/'results'/case/'raw';archive=np.load(guard(other/'timeline.npz'))
        orig=f'graph_{path}_2048_2_2_0_0'
        orig_r=next(r0 for r0 in rows(other/'grid.csv') if r0['key']==orig)
        m0=archive[orig+'_meta'];add=np.array([float(t[charge]) for t in charges])
        eqt(m[:,4],m0[:,4]+add)
        eqt(m[:,5:],m0[:,5:]);np.testing.assert_array_equal(m[:,:3],m0[:,:3])
        times=[];lat=[]
        for rep,(ids,ends,p,refs,span) in enumerate(by_rep):
            sub=a[np.isin(a[:,0],ids)]
            z=slice(16*rep,16*rep+16)
            np.testing.assert_array_equal(m[z,3],ends[:-1])
            duration,wall,b=dispatch(rep,2048,4096,2,sub,m[z,4]);rates(rep,2048,b)
            eqt(wall,st[rep,0]);times.append(wall);lat.extend(duration)
            if case=='main-001' and charge=='projected':
                sampled+=media(rep,2048,4096,path,sub,st[rep],by_rep[rep])
        ms=sum(times);v=st.sum(0)
        wire=np.array([float(t['page_bytes' if path=='full' else 'span_bytes']) for t in rows(HERE/'limits.csv')])
        np.testing.assert_allclose(wire,st[:,9]*3.e9)
        original=float(orig_r['qps']);bw=u/np.array(times)/1e6
        assert_row(r,dict(extra_us=add.mean()*1000,
            qps=2048000/ms,mean_ms=np.mean(lat),p99_ms=np.percentile(np.repeat(lat,64),99),bw0=bw[0],bw1=bw[1],
            wire_gbs=wire.sum()/ms/1.e6,useful_gbs=u.sum()/ms/1.e6,avg_qd=v[5]/ms,active_pct=v[1]*100/ms,
            wire_active_gbs=wire.sum()/v[1]/1.e6,wait_us=a[:,11].sum()*1000/32,contention_us=a[:,12].sum()*1000/32,
            original_qps=original,gain_pct=(2048000/ms/original-1)*100,recall=9735/10240,
            original_useful=float(orig_r['useful_gbs']),vram_gib=float(orig_r['vram_gib'])+28/1024))
    print('PASS bank rows',len(points),'independent media samples',sampled)
if __name__=='__main__':run()
