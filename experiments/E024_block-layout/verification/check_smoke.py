"""Small startup cross-check before the full calibration terminates."""
from common import *
gpu,ref=raw(sys.argv[1]),raw(sys.argv[2])
counts={(r['layout']+'_'+r['p'],r['j']):r for r in rows(guard(ref/'counts.csv')) if int(r['b'])==0}
measured=rows(guard(gpu/'counts.csv'))
assert len(counts)==len(measured)==32
for r in measured:
    o=counts[r['mode'],r['j']]
    assert all(o[k]==r[k] for k in ('b','i','j','pages','rows','records','span_rows','masks_sha','refs_sha'))
for l in ('old','new'):
    np.testing.assert_array_equal(np.fromfile(guard(gpu/(l+'.pages.i32')),'i4'),active(l,0))
z=np.load(guard(gpu/'trace.npz'))
keys=z['keys'][0];o=np.load(A/'oracle.npz')
assert keys.shape==(16,3,64,10) and int(z['peak'])<=7<<30
for i,w in enumerate(keys):
    assert np.array_equal(w[0],o['seed'][:64]) and np.array_equal(w[2],o['final'][:64])
    assert np.array_equal(w[1],o['first'][:64] if i<8 else keys[8,1])
print('PASS 16 smoke modes, all 32 first-batch counts and both address sequences')
