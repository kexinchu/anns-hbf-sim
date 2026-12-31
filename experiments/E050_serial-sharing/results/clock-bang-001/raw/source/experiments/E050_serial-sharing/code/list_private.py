"""T181 private RUMMY-style. Same physical sort, group/computation and partial Top10.
One logical list per (query,head), no shared reads, even if two list IDs match.
"""
from list_shapes import *
import list_rummy as R
from list_common import wall, wall0, cp, duration
import os
def plan(B,q0,h,words):
    s=R.s;t0=wall0();s.gq.set(s.queries[q0:q0+B]);R.a.record()
    dc=s.norm[None,:]-2*((s.gq@s.rot)@s.cent.T)
    selected=cp.argpartition(dc,299,axis=1)[:,:300];R.b.record()
    pred=selected.get()
    t1=wall0()
    order=np.argsort(h.ravel(),kind='stable')
    u=h.ravel()[order];qq=(order//300).astype('i4');ls=np.arange(len(u),dtype='i4')
    m=np.zeros((len(u),words),'u4')
    m[ls,qq>>5]=np.uint32(1)<<(qq&31)
    sz=s.sizes[u];counts=s.pages[u];start=s.starts[u]
    steps=L.group_cuts(counts);offsets=np.r_[0,counts.cumsum()]
    dest=offsets[:-1]-np.repeat(offsets[steps[:-1]],np.diff(steps))
    meta=np.column_stack((4*start,sz,np.zeros(len(u),'i4'),4*dest)).astype('i4')
    mx=np.maximum.reduceat(sz,steps[:-1])
    s.meta[:len(u)].set(meta);s.mask[:len(u)].set(m);s.sync()
    elapsed=wall(t0);pl=(t0-t1)/1e3+elapsed;device=duration(R.a,R.b)
    timers[B,q0]=min(elapsed,pl)
    diff=int((np.sort(pred,axis=1)!=np.sort(h,axis=1)).any(1).sum())
    assert len(steps)-1==len(mx)
    np.testing.assert_array_equal(u,h[qq,order%300])
    assert int(np.bitwise_count(m).sum() if hasattr(np,'bitwise_count') else np.count_nonzero(m))==len(u)
    return meta,m,steps,mx,qq,ls,steps,elapsed,device,diff
def main():
    global timers
    timers={}
    root=Path(sys.argv[1]);widths=list(map(int,sys.argv[2:]))
    stage=root/'calibration';stage.mkdir();(stage/'traces').mkdir()
    R.out=stage;R.begin=R.ns();R.RBS=widths
    originals={b:parent('rummy',b) for b in widths}
    R.source=lambda m,b:layout_rummy(b,originals[b])
    R.plan=plan;R.initialize();R.s.buffers[1]=R.s.buffers[0]
    (root/'dependencies.json').write_text(json.dumps({str(p):sha(p) for p in [
        Path(R.__file__), E/'code/list_common.py',E/'code/list_layout.py',L.T/'rummy_frontier.py',
        L.T/'rummy_scan.cu',L.RR,L.RA,L.Q,L.GT]},indent=2))
    tasks,items,res=R.prepare()
    assert max(x[7]-x[6] for x in tasks)<=128
    print('tasks',len(tasks),flush=True)
    R.scans(tasks,items,res)
    R.finish(items,res)
    for b in widths:
        with np.load(stage/'traces'/f'rummy_b{b}.npz') as f:z=dict(f)
        assert int(z['private_bytes'])==rprivate(b,b*300)+8192*4096
        assert int(z['shared_bytes'])==int(originals[b]['shared_bytes'])
        np.testing.assert_array_equal(z['answers'],originals[b]['answers'])
        timings=np.array([timers[b,q] for q in range(0,1024,b)])
        # If GPU event rounding exceeds the synchronous window, clip only the
        # reported diagnostic subset. Full plan and all control are charged.
        u=serialize(z,'L0',np.minimum(timings,z['pre_us'][z['pre_us']>0]))
        u['raw_planner_us']=timings
        assert int(u['private_bytes'])==rprivate(b,b*300)
        save(root,u)
if __name__=='__main__':main()
