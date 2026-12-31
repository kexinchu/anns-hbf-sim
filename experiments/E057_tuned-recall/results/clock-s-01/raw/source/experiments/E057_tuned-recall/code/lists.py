"""E057 L0 private-list reads. Actual E055 decisions, per-B E050 clocks, serialized rounds."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1])
R46 = Path('experiments/E046_motivation-sg3/results')
R50 = Path('experiments/E050_serial-sharing')
R55 = Path('experiments/E055_recall-h200/results')
SP = Path('build/tier30/spann')
WIDTH = {'rummy':(16,8,4,32,64),'spann':(160,128,144,112,96,64,32,16,256)}
sources = {}
runs = {}


def check(path):
    path = Path(path)
    if str(path) in sources:
        return path
    run = next((p for p in path.parents if p.parent.name=='results'),None)
    recorded = None
    if run is not None:
        if run not in runs:
            record = json.loads((run/'run.json').read_text())
            assert record['status']=='completed'
            runs[run] = record['raw_sha256']
        recorded = runs[run][str(path)]
    # The large E046 physical page streams were fully checked by E055 lists-001.
    if run is not None and run.parent==R46 and path.parent.name=='traces':
        assert recorded == original_inputs[str(path)]
        sources[str(path)] = recorded
    else:
        with path.open('rb') as f:
            sources[str(path)] = hashlib.file_digest(f,'sha256').hexdigest()
        if recorded is not None:
            assert recorded == sources[str(path)]
    return path


def load(path):
    return np.load(check(path))


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


original_inputs = json.loads(check(R55/'lists-001/raw/inputs.json').read_text())
gt = load('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
assert sha(gt)=='e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
assert sha(load('build/laion-ivf/graph-v1/query.npy')[:1024])=='cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'
with check(R50/'analysis/grid.csv').open() as f:
    anchor = {(r['method'],int(r['B'])):Path(r['source']) for r in csv.DictReader(f)
              if r['level']=='L0' and r['method'] in WIDTH}


def calibration(m,b):
    path = anchor[m,b]
    with load(path) as z:
        a = dict(z)
    if m=='spann':
        raw = Path(str(a['parent_file']))
    else:
        raw = path.parents[1]/'calibration/traces'/f'rummy_b{b}.npz'
    with load(raw) as z:
        c = dict(z)
    if m=='spann':
        assert sources[str(raw)] == str(a['parent_sha'])
    else:
        for k in ('cuts','batch','spans','scored_n','list_cuts'):
            np.testing.assert_array_equal(a[k], c[k])
    return a,c


def selection(m,p,route,starts,pages,lengths):
    point = f'{m}_p{p}'
    with load(R55/f'lists-002/raw/{point}.npz') as t:
        src = Path(str(t['evidence_path']))
        if m=='spann':
            if str(t['quality_source'])=='answers':
                with load(SP/f'staged/p{p}.npz') as z:
                    h,active,answers = z['selected_heads'][:1024,:p],z['active'][:1024],z['answers'][:1024]
            else:
                with load(src) as z, load(R55/'lists-003/raw/verified_answers.npz') as v:
                    h,active,answers = z['selected_heads'][:,:p],z['active'],v[src.stem+'_answers']
        else:
            with load(src) as z:
                first = 'selected_lists' in z
                h = z['selected_lists'] if first else route[f'p{p}']
                active = np.ones_like(h,dtype=bool)
                with load(str(z['source']) if first else R46/f'actual-rummy-002/raw/p{p}.npz') as v:
                    answers = v['answers']
        assert h.shape==active.shape==(1024,p) and answers.shape==gt.shape
        assert np.all(np.diff(np.sort(h.astype('i4'),axis=1),axis=1)>0)
        assert np.all(np.diff(np.sort(answers.astype('i8'),axis=1),axis=1)>0)
        assert answers.min()>=0 and answers.max()<30_000_000
        hits = (answers[:,:,None] == gt[:,None,:]).any(1).sum(1)
        np.testing.assert_array_equal(hits,t['hits_q'])
        assert hits.sum()/10240==t['recall']
        if str(t['answer_sha']):
            assert str(t['answer_sha'])==sha(answers)
        # Recreate E055 L1 to verify each query batch before turning sharing off.
        unique = [np.unique(h[i:i+4][active[i:i+4]]) for i in range(0,1024,4)]
        keys = np.concatenate(unique)
        np.testing.assert_array_equal(np.column_stack((starts[keys],pages[keys])),t['spans'])
        np.testing.assert_array_equal(np.bincount(t['batch'],weights=np.diff(t['list_cuts'])),list(map(len,unique)))
        assert lengths[h[active]].sum()==t['scored_n'].sum()
        meta = dict(point=point, method=m, config=str(t['config']), recall=float(t['recall']),
                    answer_sha=sha(answers), level='L0', W=1)
    return h,active,hits,meta


def layout(h,active,starts,pages,lengths,B,sp):
    # Every (query,list) gets a span, even when two logical addresses coincide.
    counts = active.sum(1)
    requested = h[active]
    per_query = np.r_[0,np.cumsum(counts)]
    per_batch = np.r_[per_query[::B], per_query[-1]] if 1024%B else per_query[::B]
    ns = np.diff(per_batch)
    keys = np.concatenate([np.sort(requested[i:j],kind='stable') for i,j in zip(per_batch[:-1],per_batch[1:])])
    spans = np.column_stack((starts[keys],pages[keys])).astype('u4')
    offsets = np.r_[0,np.cumsum(spans[:,1],dtype='i8')]
    assert len(keys)==active.sum() and offsets[-1]==pages[requested].sum() and np.all(spans[:,1]>0)
    if sp:
        lc = per_batch
        batch = np.arange(len(ns),dtype='i4')
        scratch = np.add.reduceat(100+80*((lengths[keys]+63)//64),lc[:-1]).max()
        private = int(4096*np.diff(offsets[lc]).max()+B*(512*4+h.shape[1]*24+10*12+4)+scratch)
    else:
        lc = [0]
        batch = []
        for j,hi in enumerate(per_batch[1:]):
            while lc[-1]<hi:
                nxt = min(hi,offsets.searchsorted(offsets[lc[-1]]+8192,side='right')-1)
                assert nxt>lc[-1]
                lc.append(nxt)
                batch.append(j)
        lc,batch = np.asarray(lc,'i8'),np.asarray(batch,'i4')
        assert np.diff(offsets[lc]).max()<=8192
        n = int(ns.max())
        private = 8192*4096+B*32768*4+n*(16+((B+31)//32)*4)+n*B*80+B*(512*4+80)
    scored = np.add.reduceat(lengths[keys],lc[:-1]).astype('i8')
    assert scored.sum()==lengths[requested].sum()
    assert np.all(np.diff(offsets[lc])>0)
    return dict(spans=spans,cuts=offsets[lc],list_cuts=lc,batch=batch,scored_n=scored,
                private_bytes=private,batch_size=np.diff(np.r_[np.arange(0,1024,B),1024]).astype('i4'))


R = 67/14.56128


def speed(grid):
    return np.clip((R*24/132)*np.minimum(grid,132)/np.minimum(grid,24),1,R)


def scale(elapsed,grid):
    return np.minimum(elapsed,np.maximum(1.,elapsed/speed(grid)))


def stream(cold,hot,work):
    return np.maximum.reduce([np.minimum(cold,hot)/R,cold*250.5/4800,work*1040/4.8e6])


def price_spann(a,c,t):
    # Keep route and query Top10 fixed. Reprice private sort by request
    # count, and list aggregation and vector distance by their own work.
    ws,cold,lg,merge,hot = c['scores'].T
    f = np.minimum(1,ws/(cold+lg+merge))
    work = a['scored_n']
    vec = stream(cold*f,hot*f,work)
    n0 = c['flow'][:,0]
    n = np.diff(t['list_cuts'])
    np.testing.assert_array_equal(n0,np.diff(a['list_cuts']))
    agg = scale(lg*f,n0)
    fixed = a['post_us']-vec-agg
    assert fixed.min()>=-1e-7
    post = fixed + vec*(t['scored_n']/work) + agg*(n/n0)*(speed(n0)/speed(n))
    pre = a['base_pre_us'] + a['planner_us']*(n/n0)
    return pre,post


def merge_price(c,b):
    wall,dev = c['final'].T
    return np.maximum(0,wall-dev)+scale(np.minimum(wall,dev),b)


def price_rummy(a,c,t,p,B,intercepts):
    b,b0 = t['batch'],a['batch']
    first,last = np.r_[True,np.diff(b)!=0],np.r_[np.diff(b)!=0,True]
    first0,last0 = np.r_[True,np.diff(b0)!=0],np.r_[np.diff(b0)!=0,True]
    pfix,mfix = intercepts
    pre = np.zeros(len(b))
    pre[first] = a['pre_us'][first0] + np.maximum(0,a['planner_us'][first0]-pfix)*(p/300-1)
    final = merge_price(c,B)
    scan = a['post_us'].copy()
    scan[last0] -= final
    w,cold,other,hot = c['elapsed'].T
    f = np.minimum(1,w/(cold+other))
    vec = stream(cold*f,hot*f,a['scored_n'])
    assert np.all(scan+1e-7>=vec)
    price = np.bincount(b0,weights=vec)/np.bincount(b0,weights=a['scored_n'])
    overhead = np.bincount(b0,weights=scan-vec)/np.bincount(b0)
    post = price[b]*t['scored_n'] + overhead[b]
    post[last] += final+np.maximum(0,final-mfix)*(p/300-1)
    return pre,post


def generate(m, settings=None):
    sp = m=='spann'
    ref = 35 if sp else 300
    available = {int(p.stem.split('_p')[1]) for p in (R55/'lists-002/raw').glob(m+'_p*.npz')}
    assert len(available)==(23 if sp else 8)
    cal = {b:calibration(m,b) for b in WIDTH[m]}
    route = {}
    if sp:
        with load(SP/'directory.npz') as d:
            starts,lengths,pages = d['offsets'][:-1],d['counts'],np.diff(d['offsets'])
        assert np.array_equal(pages,(lengths*1028+4095)//4096)
    else:
        with load(R46/'rummyroute-001/raw/route.npz') as z:
            route = dict(z)
        starts,lengths = route['starts'],route['lens']
        pages = (lengths+3)//4
        cal[2] = calibration(m,2)
        def fixed(b):
            a,c = cal[b]
            return np.array([a['planner_us'][a['pre_us']>0].mean(),merge_price(c,b).mean()])
        intercepts = 2*fixed(2)-fixed(4)
        assert np.all(intercepts>0)
        print('planning and final merge fixed us',*intercepts,flush=True)
    for p in (settings if settings is not None else [ref]+sorted(available-{ref}, reverse=True)):
        h,active,hits,point = selection(m,p,route,starts,pages,lengths)
        smaller = None
        for B in WIDTH[m]:
            a,c = cal[B]
            t = layout(h,active,starts,pages,lengths,B,sp)
            peak = int(np.diff(t['cuts']).max())
            size = int(a['shared_bytes']) + int(t['private_bytes']) + 32*peak
            invalid = int(size>7*2**30)
            meta = dict(**point,B=B,shared_bytes=a['shared_bytes'],private_bytes=t['private_bytes'],
                        invalid=invalid,max_pages=peak,read_pages=int(t['cuts'][-1]))
            if p==ref:
                for k in ('batch','cuts','list_cuts','spans','scored_n','batch_size','private_bytes'):
                    np.testing.assert_array_equal(t[k],a[k])
                assert point['answer_sha']==str(a['answer_sha'])
                assert invalid==int(a.get('invalid',0))
                np.testing.assert_array_equal(hits,a['hits_q'])
            if not invalid:
                if sp and B==256:
                    # Only capacity is available in the E050 B256 calibration.
                    # Apply the consecutive pair of B128 compute prices per batch.
                    pre,post = (v.reshape(-1,2).sum(1) for v in smaller)
                elif sp:
                    pre,post = price_spann(a,c,t)
                else:
                    pre,post = price_rummy(a,c,t,p,B,intercepts)
                if p==ref:
                    np.testing.assert_allclose(pre,a['pre_us'])
                    np.testing.assert_allclose(np.bincount(t['batch'],weights=post),
                                               np.bincount(a['batch'],weights=a['post_us']))
                    pre,post = a['pre_us'],a['post_us']
                if sp and B==128:
                    smaller = (pre,post)
                assert np.all(pre>=0) and np.all(post+1e-7>=t['scored_n']*1040/4.8e6)
                assert np.all(np.isfinite(pre+post)) and len(pre)==len(t['batch'])==len(post)
                meta.update(t,pre_us=pre,post_us=post,hits_q=hits)
            stem = f"{point['point']}_b{B}"
            print(stem,int(hits.sum()),meta['read_pages'],size,'vram' if invalid else float((pre+post).sum()),flush=True)
            with (OUT/(stem+'.npz')).open('xb') as f:
                np.savez(f,**meta)


if __name__=='__main__':
    for method in ('rummy','spann'):
        generate(method)
    (OUT/'inputs.json').write_text(json.dumps(sources,indent=2)+'\n')
