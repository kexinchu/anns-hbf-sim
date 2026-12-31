"""T057. Verify E020 control equivalence and primary-window shared paths."""
from fixed import *
bat={p:np.load(guard(E/'results'/p/'raw/timeline.npz')) for p in ('main-001','window-001','confirm-001')}
m,w,c=bat.values()
assert w.files==c.files
common=set(m.files)&set(w.files)
for k in common:
    np.testing.assert_array_equal(m[k],w[k])
print('PASS common fields',len(common))
old=np.load(guard(E20/'timeline.npz'))
fee={int(r['i']):float(r['mask_ms']) for r in rows(guard(E20/'gpu_fit.csv')) if r['shards']=='32'}
for path in ('full','span'):
    akey=f'old_{path}_2048_2_2_0_0'
    bkey=path+'_main_0_0_0_1'
    np.testing.assert_array_equal(m[akey+'_stat'],old[bkey+'_stat'])
    a=m[akey];b=old[bkey]
    assert np.all(a[:,23]==0)
    z=np.array([fee[int(i)] if path=='span' and j==0 else 0. for i,j in b[:,:2]])
    np.testing.assert_allclose(b[:,23],z,rtol=1.e-8,atol=1.e-9)
    a[:,23]=z
    np.testing.assert_allclose(a[:,23],b[:,23],rtol=1.e-8,atol=1.e-9)
    np.testing.assert_array_equal(np.delete(a,23,axis=1),np.delete(b,23,axis=1))
    print('PASS identical',path,'timeline boundaries and statistics; E020 separate mask us',z.sum()*1000/32)
