"""Post-hoc page-set test. Disable filtering only for queries whose current kth distance equals zero."""
from common import *
def audit(layout,ref,write):
    q=np.load(ROOT/'build/laion-ivf/graph-v1/query.npy')[:1024]
    st=np.load(S/'staged/p35.npz')
    hd=np.load(A/'oracle.npz')['heads']
    k=np.flatnonzero(hd[:,9]==0)
    np.testing.assert_array_equal(k,[471,952,1495,1976])
    assert np.array_equal(q[471].view('u4'),q[952].view('u4'))
    assert np.unique(q.view('u4'),axis=0).shape[0]==1023
    assert ((hd[k]==0).sum(1)==11).all()
    order=np.fromfile(guard(layout/'inverse.i32'),'<i4')
    pos=np.empty_like(order);pos[order]=np.arange(N,dtype='i4')
    off=np.load(S/'directory.npz')['record_offsets']
    post=np.memmap(S/'posting_ids.i32','<i4','r')
    slots=[]
    for j in k:
        b=j//64
        lists=st['selected_heads'][j,st['active'][j]]
        addresses=np.concatenate([post[off[h]:off[h+1]] for h in lists])
        target=np.unique(pos[addresses]>>2)
        original=active('new',int(b));local=np.searchsorted(original,target)
        np.testing.assert_array_equal(original[local],target)
        slots.append(cuts[b]+local)
    slots=np.unique(np.concatenate(slots))
    d=np.load(guard(ref/'delta.npz'));n=int(cuts[-1])
    rows_out=[]
    for p in P:
        diff=d['new_'+str(p)]
        gone=(diff[diff.astype('u1')==0]>>24).astype('i8')
        # Every original page with even one reference from the disabled
        # queries must be live. The other page slots are unaffected.
        restored=np.intersect1d(gone,slots,assume_unique=True)
        row=dict(p=p,pages_saved=len(gone),restored=len(restored),remaining_saved=len(gone)-len(restored),
                 restored_pct=100*len(restored)/len(gone),remaining_saved_pct=100*(len(gone)-len(restored))/n)
        print(row);rows_out.append(row)
    if write:
        with (V/'duplicate.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows_out[0]));w.writeheader();w.writerows(rows_out)
    else:assert rows(V/'duplicate.csv')==[{k:str(x) for k,x in v.items()} for v in rows_out]
if __name__=='__main__':audit(raw(sys.argv[1]),raw(sys.argv[2]),'--write' in sys.argv[3:])
