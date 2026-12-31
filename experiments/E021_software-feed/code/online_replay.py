"""Post-hoc, real live lists and FP16 answer check. Different quality from the primary gate."""
import sys
import numpy as np
from pathlib import Path
from calibrate import E,write,read
from test_service import compile_engine,call,validate
out=Path(sys.argv[1])
online=E/'results'/sys.argv[2]/'raw'
real=np.load(online/'online.npz')
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
assert np.array_equal(real['hits'],(real['answers'][:,:,None]==truth[:,None,:]).any(2).sum(1))
for f in sys.argv[3:5]:
    assert np.array_equal(real['counts'][:,1],
       np.load(E/'results'/f/'raw/checks.npz')['live_n'][:16])
def concat(ext,t):
    return np.concatenate([np.fromfile(online/f'{j}.{ext}',dtype=t) for j in range(16)])
pages=concat('pages.i32','i4');refs=concat('refs.i32','i4')
masks=concat('mask.u8','u1')
span=np.array([0]+[z.bit_length()-(z&-z).bit_length()+1 for z in range(1,16)],'u1')
u=np.bitwise_count(masks).sum().item()*1024
assert len(pages)==len(refs)==len(masks) and u==real['counts'][:,3].sum()*1024
lanes={'full':np.full_like(masks,4),'span':span[masks]}
engine=compile_engine(E/'code/service.cpp',out/'clock.so')
logs={};results=[]
for case in sys.argv[5:]:
    archive=E/'results'/case/'raw'
    z=np.load(archive/'timeline.npz')
    for path in ('full','span'):
        key=f'graph_{path}_2048_2_2_0_0'
        origin=next(x for x in read(archive/'grid.csv') if x['key']==key)
        m=z[key+'_meta'];work=z[key+'_work']
        # Use actual CAGRA->live-head graph times. For span only, charge at
        # least the full fixed-span cost, including any measured increment.
        live=z['livecost_full_2048_2_2_0_0_meta']
        if path=='full':m[:,4]=live[:,4]
        else:m[:,4]+=np.maximum(0.,live[:,4]-z['graph_full_2048_2_2_0_0_meta'][:,4])
        times=[];a=[];s=[]
        for rep in range(2):
            offset=0
            rows=m[rep*16:rep*16+16];w=work[rep*32:rep*32+32]
            for j,(_,n,records,distinct,nlists) in enumerate(real['counts']):
                row=rows[j];oldn,oldr=row[1:3]
                assert 524288<n<1048576 and 524288<oldn<1048576
                # Reuse original segmented score, CQ, merge and preparation.
                # Charge increases but do not accelerate for less work.
                f=max(1.,records/oldr)
                row[5:7]*=f
                w[2*j:2*j+2,1]*=f
                w[2*j+1,0]*=max(1.,(n-524288)/(oldn-524288))
                row[1:4]=[n,records,offset]
                offset+=n
            args=(rows,w,pages,refs,lanes[path])
            log,stats=call(engine,524288,1048576,2,args)
            validate(524288,1048576,2,args,log,stats)
            for row in rows:
                batch=log[log[:,0]==row[0]]
                times.extend([batch[-1,10]-batch[0,2]]*64)
            a.append(log);s.append(stats)
        k=case+'_'+path
        logs[k]=np.vstack(a);logs[k+'_stat']=np.array(s);logs[k+'_meta']=m;logs[k+'_work']=work
        ms=sum(v[0] for v in s)
        row=dict(case=case,path=path,recall=real['hits'].sum()/10240,same_ordered=real['same'].sum(),
          pages_q=len(pages)/1024,active_lists=real['counts'][:,4].sum(),distinct_MB_q=u/1024e6,
          qps=2048000/ms,mean_ms=np.mean(times),p99_ms=np.percentile(times,99),
          bw0=u/1e6/s[0][0],bw1=u/1e6/s[1][0],useful_gbs=2*u/ms/1e6,
          wire_gbs=lanes[path].sum().item()*2048/ms/1e6,vram_gib=float(origin['vram_gib']))
        print(row,flush=True)
        results.append(row)
write(out/'online.csv',results)
np.savez_compressed(out/'timeline.npz',**logs)
