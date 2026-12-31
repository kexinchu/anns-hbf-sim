"""Independent verification of ragged trace targets, physical payloads and calibration tails."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
old=E/'results/ivf-trace-001/raw/traces'
truth=np.load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
verified=np.load(E/'results/ivf-app-002/raw/verified.npz')
def verify(root):
    src=E/'results'/root/'raw'
    costs={(int(x['B']),x['stage']):x for x in csv.DictReader((src/'calibration.csv').open())}
    assert len(costs)==33
    n=0
    for meth,width,stop in [('ivf',256,256),('fusion',32,96)]:
        a=np.load(f'build/tier-frontier/ivf/30m.p350.w{width}.n1024.npz')
        flat=a['pages']; off=a['offsets']; nr=1+stop//width
        for b in (96,112,120):
            z=np.load(src/'traces'/f'{meth}_b{b}.npz')
            tail=np.load(old/f'{meth}_b{1024%b}.npz')
            sq=json.loads((src/f'{meth}_b{b}.json').read_text())
            packed=np.fromfile(sq['path'],dtype=np.uint32)
            assert hashlib.sha256(packed.tobytes()).hexdigest()==sq['packed']
            np.testing.assert_array_equal((packed>>6)*16+(packed&15),z['pages'])
            ans=verified['answer'+str(width)]
            np.testing.assert_array_equal(ans,z['answers'])
            np.testing.assert_array_equal((ans[:,:,None]==truth[:,None,:]).any(2).sum(1),z['hits'])
            assert int(z['hits'].sum())==9758
            sizes=z['batch_size']
            assert np.array_equal(sizes,np.array([b]*(1024//b)+[1024%b]))
            assert np.array_equal(z['batch'],np.repeat(np.arange(len(sizes)),nr))
            assert z['cuts'][-1]==len(packed) and np.diff(z['cuts']).min()>0
            peak=0
            for j,size in enumerate(sizes):
                first=j*b
                cold=set()
                for k in range(first//4,(first+int(size))//4):
                    p=k*(nr+1)
                    cold.update(flat[off[p]:off[p+1]].tolist())
                ids=a['candidates'][first:first+size,:stop]
                assert int(z['useful_bytes'][j])==len(set(ids.ravel().tolist()))*1024
                requested=[cold];seen=set()
                for v in range(0,stop,width):
                    touch=set((ids[:,v:v+width].ravel()//4).tolist())
                    requested.append(touch-seen);seen.update(touch)
                for step,want in enumerate(requested):
                    x=j*nr+step
                    start,end=z['cuts'][x:x+2]
                    assert z['pages'][start:end].tolist()==sorted(want)
                peak=max(peak,len(seen),len(cold))
            assert int(z['landing_pages'])==peak
            assert int(z['private_bytes'])==4096*peak+13480*b+20
            assert int(z['shared_bytes'])>=int(tail['shared_bytes'])
            for tag in ('pre','overlap','post'):
                for suffix in ('us','host_us','bytes'):
                    key=tag+'_'+suffix
                    np.testing.assert_array_equal(z[key][-nr:],tail[key][-nr:])
                    assert np.isfinite(z[key]).all() and (z[key]>=0).all()
                assert np.all(z[tag+'_us']>=z[tag+'_host_us'])
            for field,price in [('us','target_us'),('host_us','host_us')]:
                val=lambda key:float(costs[b,key][price])
                expect_pre=[val('short')+val('cold')]+[val(f'plan{width}r{j}') for j in range(nr-1)]
                expect_post=[val('decode')]+[val(f'score{width}r{j}') for j in range(nr-1)]
                for label,want in [('pre',expect_pre),('post',expect_post)]:
                    np.testing.assert_allclose(z[label+'_'+field][:-nr],np.tile(want,len(sizes)-1),atol=1.e-7,rtol=0)
            print(meth,b,'last',sizes[-1],'pages',len(packed),'hits',int(z['hits'].sum()),'ok',flush=True)
            n+=1
    assert n==6
if __name__=='__main__':verify(sys.argv[1])
