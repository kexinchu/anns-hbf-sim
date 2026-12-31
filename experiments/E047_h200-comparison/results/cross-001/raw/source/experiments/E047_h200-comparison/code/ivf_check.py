"""Check archived first-pass addresses and hit counts without instantiating a cost model."""
from ivf_trace import *
raw=Path(sys.argv[1])
scan=BASE/'results/ivf-scan-002/raw'
z=dict(np.load(ARCH/'30m.p350.w256.n1024.npz'))
cold,short=recover(raw,scan,z)
gt=np.load(DATA/'30m.gt.npy')[256:1280,:10]
traffic_bytes=traffic()
print('scan streaming lower constraint',np.mean(traffic_bytes))
for method,w,stop in [('ivf',256,256),('fusion',32,96)]:
    rawz=dict(np.load(ARCH/f'30m.p350.w{w}.n1024.npz'))
    ans=rawz['answers'][:N]; c=rawz['candidates'][:N]
    for k in ['candidates','answers']:np.testing.assert_array_equal(z[k][:N],rawz[k][:N])
    assert (ans[:,:,None]==gt[:,None,:]).any(2).sum()==9758
    assert np.all(rawz['scanned'][:N]==stop)
    assert np.all((ans[:,:,None]==c[:,None,:32]).any(2))
    for b in BATCHES:
        pages=[];payload=[]
        for i in range(0,N,b):
            requests=np.unique(np.concatenate(cold[i:i+b]))
            pages.append(requests)
            seen=set()
            for j in range(stop//w):
                x=set((c[i:i+b,j*w:(j+1)*w].ravel()//4).tolist())
                pages.append(np.asarray(sorted(x-seen)))
                seen|=x
            payload.append(len(set(c[i:i+b,:stop].ravel().tolist()))*1024)
        if b==4:
            with np.load(E46/f'{method}_p350_r0.npz') as old:
                np.testing.assert_array_equal(np.concatenate(pages),old['pages'])
                np.testing.assert_array_equal(np.cumsum([0]+list(map(len,pages))),old['cuts'])
                np.testing.assert_array_equal(payload,old['useful_raw_bytes'])
        print(method,b,len(pages),'rounds',sum(map(len,pages)),'pages',sum(payload),'bytes',flush=True)
records=profile(BASE/'results/ivf-profile-001/raw/gpu.sqlite')
print('native profile NVTX ranges',len(records))
table(raw/'scan-ranges.csv',records)
