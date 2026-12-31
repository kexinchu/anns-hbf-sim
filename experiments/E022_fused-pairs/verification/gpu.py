"""Verify T062 outputs independently of fusion, compact queue order, and row sorting."""
from reference import *
from events import oracle
from collections import defaultdict
from itertools import product
cfg=json.loads((E/'configs/grid.json').read_text())
paths=cfg['paths']
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
@lru_cache(maxsize=None)
def cmd(i,path):
    tape=np.memmap(FIX/'pages.i32','<i4','r')
    n=int(d[i,13]);at=int(d[i,20])
    p=tape[at:at+n]
    a=np.ones((n,4),'<i4')
    a[:,1]=np.arange(n)
    a[:,0]=p
    if path=='span':
        b=np.fromfile(guard(OWN/f'{i}.mask.u8'),'u1')
        span=np.zeros(16,np.int32)
        for h in range(1,16):
            where=[j for j in range(4) if h&(1<<j)]
            span[h]=(where[0]<<3)|(where[-1]-where[0]+1)
        a[:,0]=(p<<5)|span[b]
    return [digest(a[:C]),digest(a[C:])]
def verify(name):
    raw=E/'results'/name/'raw'
    r=json.loads((raw.parent/'run.json').read_text())
    rng=np.random.default_rng(int(cfg['seed'])+int('second' in r['command'].split()))
    heads='head' in r['command'].split()
    modes=cfg['variants']+(['head'] if heads else [])
    ref={(int(x['i']),int(x['j'])):x for x in oracle()}
    tiles={(int(x['i']),int(x['j'])):x for x in rows(V/'tiles.csv')}
    def checktiles(i,j,mode,n):
        if mode in ('base','retain','head'):
            assert n==int(tiles[i,j]['head_tiles' if mode=='head' else 'base_tiles']), (i,j,mode,n)
    counts=np.load(X/'directory.npz')['counts']
    assert counts.max()<=cfg['list_capacity']==4096
    ids=ix[:1] if 'smoke' in name else ix
    loops=1 if len(ids)==1 else cfg['repeats']
    a,h=answers()
    expected=list(product(ids,modes,paths))
    checks=rows(guard(raw/'checks.csv'))
    saved=np.load(guard(raw/'answers.npz'))
    assert len(expected)*2==len(checks) and int(saved['peak'])<7*2**30
    archives={}
    for (i,rep,lo,model,wire,hits),x in zip(saved['cases'],saved['answers'],strict=True):
        assert (rep,lo)==tuple(d[i,:2])
        k=rep*1024+lo
        assert h[k:k+64].sum()==hits
        assert np.array_equal(x,a[k:k+64])
        archives[i,modes[model],paths[wire]]=digest(x)
    assert len(saved['answers'])==len(archives)==len(expected) and set(expected)==set(archives)
    seen=set()
    for row in checks:
        i,j=int(row['i']),int(row['j']);mode=row['mode'];path=row['path']
        tag=(i,mode,path,j);assert tag not in seen;seen.add(tag)
        assert row['answer_sha']==archives[i,mode,path] and int(row['hits'])==d[i,16]
        assert int(row['pages'])*4096==int(ref[i,j]['page_bytes'])
        assert row['cmd_sha']==cmd(i,path)[j]
        assert int(row['scored'])==int(ref[i,j]['pairs' if mode in ('head','fused') else 'records'])
        checktiles(i,j,mode,int(row['tiles']))
        for col in ('owners_sha','pairs_sha'):
            assert row[col]==('-' if mode=='base' else ref[i,j][col])
    assert seen==set(product(ids,modes,paths,[0,1]))
    front=rows(guard(raw/'front.csv'));scores=rows(guard(raw/'score.csv'))
    u=v=0
    for i in ids:
        stages=[(t,0,modes) for t in range(-cfg['warmup'],loops)]
        if heads and len(ids)>1:
            stages.extend((t,loops,['base','head']) for t in range(-cfg['warmup'],loops))
        for local,ordinal,choices in stages:
            for order,mode in enumerate(rng.permutation(choices)):
                if local<0: continue
                t=local+ordinal
                for wire in paths[::(-1 if (local+order)%2 else 1)]:
                    row=front[u];u+=1
                    assert (i,t,mode,wire,order)==(int(row['i']),int(row['trial']),row['mode'],row['path'],int(row['order']))
                    assert all(.001<float(row[k])<1000 for k in ['graph_ms','wall_ms'])
                for j in (0,1):
                    x=scores[v];v+=1
                    assert (i,t,mode,wire,j,order)==(int(x['i']),int(x['trial']),x['mode'],x['path'],int(x['j']),int(x['order']))
                    assert all(0<float(x[k])<1000 for k in x if k.endswith('_ms'))
                    n=int(ref[i,j]['pairs' if mode in ('head','fused') else 'records'])
                    assert int(x['records'])==n
                    checktiles(i,j,mode,int(x['tiles']))
                    assert n<=int(x['tiles'])*64<=n+63*int(d[i,14])
                    if j:
                        for k in ('prep_wall_ms','prep_ms'):assert x[k]==scores[v-2][k]
    assert len(front)==u and len(scores)==v
    print('PASS',name,'ordered queries',len(archives)*64,'command checks',len(checks),
          'front / score rows',u,v,'peak GiB',round(float(saved['peak'])/2**30,5),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:verify(name)
