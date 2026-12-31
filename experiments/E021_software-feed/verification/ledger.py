"""T057. Rebuild archived E017/E018 tariffs from raw fit, walls, and per-list references."""
from fixed import *
from collections import defaultdict
from statistics import median
R=67./14.56128
def scale(ms,grid):
    # Equivalent occupancy arithmetic, reduced by grid regime.
    gain=1. if grid<25 else min(R,max(1.,R*grid/132))
    return min(ms,max(.001,ms/gain))
def projected():
    t={t['stage']:t for t in rows(guard(E17/'fit.csv')) if t['b']=='64' and t['split']=='0'}
    out=np.load(E17/'projections.npz')['geometric']
    for i in labels:
        rec=d[i,15]
        cur=[]
        for k,j in (('route1',4),('map1',5),('sq1',6),('cq',10),('score',11)):
            f=t[k]
            base=float(f['other_device_ms'])
            proj=float(f['scaled_other_ms'])
            cold=rec*float(f['ns_per_record'])*1.e-6 if k=='score' else 0
            wall=d[i,j]
            ratio=min(1.,wall/(base+cold))
            cur.append(max(wall-base-cold,0.)+proj*ratio)
        hot=min(cold,rec*float(t['hot']['ns_per_record'])*1.e-6)
        logical=1040.*rec*1.e-6
        free=max(logical/4800,256.032*cold*ratio/4800,hot*ratio/R)
        busy=max(free,logical/1800)
        np.testing.assert_allclose(out[i,[0,1,2,3,4,10,13,14]],
            [sum(cur[:3]),0.,sum(cur[3:]),free,busy,logical,*cur[3:]],rtol=1.e-10)
    return out
def verify_pieces():
    src=E18.parents[1]/'gpu-001/raw'
    grouped=defaultdict(list)
    for r in rows(guard(src/'cost.csv')):
        if r['nominal']=='64':
            grouped[int(r['rep']),int(r['lo']),int(r['mib'])].append({k:float(v) for k,v in r.items()})
    actual=np.load(guard(src/'answers.npz'))
    assert int(actual['peak'])<=7*2**30
    ref=np.load(X/'staged/p35.npz')['answers']
    offset=0;seen=set()
    for rep,lo,nom,b,mib,ns,hit in actual['cases']:
        if nom==64:
            key=(rep,lo,mib)
            assert key not in seen and b==64 and len(grouped[key])==ns
            seen.add(key)
            start=rep*1024+lo
            assert np.array_equal(ref[start:start+64],actual['answers'][offset:offset+64])
        offset+=b
    assert set(grouped)==seen and offset==len(actual['answers'])
    p=projected()
    archive=np.load(E18/'pieces.npz')
    for mib in [512,1024,1536,2048]:
        estimates=[]
        for rep,lo in d[labels,:2].astype(int):
            v=grouped[rep,lo,mib]
            base=grouped[rep,lo,4096]
            assert len(base)==1
            def rel(k):return sum(a[k] for a in v)/base[0][k]
            estimates.append([v[0]['prep_ms'],rel('hot_ms'),rel('score_ms'),
                      median(scale(a['list_ms'],a['lists']) for a in v),
                      median(scale(a['merge_ms'],64) for a in v),median(a['release_ms'] for a in v)])
        prep,hot,cold,extra,merge,fence=np.median(estimates,axis=0)
        sub=archive[f'geometric_64_{mib}']
        for i in labels:
            rep,lo=d[i,:2].astype(int)
            v=grouped[rep,lo,mib]
            refs=np.fromfile(E19/f'64_{i}.i32','i4')
            counts=np.add.reduceat(refs,np.arange(0,len(refs),mib*256))
            assert np.array_equal(counts,[x['records'] for x in v])
            n=len(v)
            z=sub[sub[:,0]==i]
            assert n==len(counts)==len(z)
            for j,row in enumerate(z):
                ends=j==n-1
                portion=counts[j]/refs.sum()
                pages=min(len(refs)-j*mib*256,mib*256)
                growth=p[i,3]*max(0,hot-1,cold-1)/n
                free=p[i,3]*portion+growth
                busy=max(free,p[i,4]*portion)
                tail=fence+(p[i,14] if ends else extra+merge)
                np.testing.assert_allclose(row[[1,2,3,5,6,7,8,9,10,11,12,13,14,15,16]],
                    [j,p[i,0]+prep,prep,pages,p[i,13]*pages/len(refs),free,busy,tail,mib*256,
                     counts[j],growth+fence+(0 if ends else extra+merge),0 if ends else extra,
                     0 if ends else merge,fence,growth],rtol=1.e-10)
        print('PASS',mib,'MiB',len(sub),'groups',prep,'ms prep',flush=True)
    print('PASS',len(seen),'B64 result records',len(seen)*64,'ordered answers')
if __name__=='__main__':verify_pieces()
