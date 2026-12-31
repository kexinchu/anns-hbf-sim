"""E055 CPU-only conversion of E046 B4 first-pass decisions to W1 serial H200 list models."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

OUT = Path(sys.argv[1])
E46 = Path('experiments/E046_motivation-sg3/results')
E50 = Path('experiments/E050_serial-sharing/results')
SD = Path('build/tier30/spann')
sources = {}


def read(path):
    path = Path(path)
    if str(path) not in sources:
        with path.open('rb') as f:
            sources[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
    return np.load(path)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


gt = read('build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
assert digest(gt) == 'e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
assert digest(read('build/laion-ivf/graph-v1/query.npy')[:1024]) == 'cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'


def layout(h, active, starts, lengths, pages, sp):
    """L1 ownership. One SPANN batch or greedy unsplit RUMMY groups."""
    spans, batch, groups, scores, scratch = [], [], [], [], []
    for i in range(256):
        sl = slice(i*4, i*4+4)
        ids = h[sl][active[sl]]
        keys, count = np.unique(ids, return_counts=True)
        sizes = pages[keys]
        positions = np.r_[0, np.cumsum(sizes, dtype='i8')]
        k = [0]
        while k[-1] < len(keys):
            j = len(keys) if sp else positions.searchsorted(positions[k[-1]] + 8192, side='right')-1
            assert j > k[-1]
            k.append(j)
        spans.append(np.column_stack((starts[keys], sizes)))
        groups.extend(np.diff(k))
        batch.extend([i]*(len(k)-1))
        scores.extend(np.add.reduceat(lengths[keys]*count, k[:-1]))
        scratch.append(int((100+80*((lengths[ids]+63)//64)).sum()) if sp else len(keys))
    spans = np.concatenate(spans).astype('u4')
    lc = np.r_[0, np.cumsum(groups, dtype='i8')]
    cuts = np.r_[0, np.cumsum(np.add.reduceat(spans[:,1], lc[:-1]), dtype='i8')]
    assert (spans[:,1] > 0).all() and sum(scores) == lengths[h[active]].sum()
    assert sp or np.diff(cuts).max() <= 8192
    return dict(spans=spans, batch=np.asarray(batch,'i4'), cuts=cuts, list_cuts=lc,
                scored_n=np.asarray(scores,'i8')), max(scratch)


def check_pages(z, t):
    for key in ('cuts','batch'):
        np.testing.assert_array_equal(t[key], z[key])
    pages = z['pages']
    span = t['spans']
    offsets = np.r_[0, np.cumsum(span[:,1], dtype='i8')]
    assert len(pages) == offsets[-1] == t['cuts'][-1]
    for i in range(0,len(span),4096):
        v = span[i:i+4096]
        j = i+len(v)
        expected = np.arange(offsets[i],offsets[j]) + np.repeat(v[:,0].astype('i8')-offsets[i:j],v[:,1])
        assert np.array_equal(pages[offsets[i]:offsets[j]],expected)


def speed(grid):
    return np.clip((67/14.56128*24/132)*np.minimum(grid,132)/np.minimum(grid,24),1,67/14.56128)


def price_spann(a, c, t, active):
    # Preserve calibrated fixed host work, routing, directory, query Top10.
    # Scale distance by actual pairs. Per-list aggregation scales by grid waves.
    ws,cold,lg,merge,hot = c['scores'].T
    f = np.minimum(1,ws/(cold+lg+merge))
    work = a['scored_n']
    stream = np.maximum.reduce([np.minimum(cold,hot)*f/(67/14.56128),cold*f*250.5/4800,work*1040/4.8e6])
    n0 = c['flow'][:,0]
    n = active.reshape(256,-1).sum(1)
    agg = np.minimum(lg*f,np.maximum(1.,lg*f/speed(n0)))
    fixed = a['post_us']-stream-agg
    assert fixed.min() >= 0
    post = fixed + stream*(t['scored_n']/work) + agg*(n/n0)*(speed(n0)/speed(n))
    return a['pre_us'], post


def price_rummy(a,c,t):
    # Estimate a fixed host planning intercept and final-merge intercept from
    # archived B1 and B4 300-probe calibration. Use shape, never recall, as input.
    b = t['batch']
    first = np.r_[True,np.diff(b)!=0]
    last = np.r_[np.diff(b)!=0,True]
    b0 = a['batch']
    first0 = np.r_[True,np.diff(b0)!=0]
    last0 = np.r_[np.diff(b0)!=0,True]
    n0 = c['unique_lists'].astype(float)
    n = np.bincount(b, weights=np.diff(t['list_cuts']))
    with read(Path(str(a['parent_file'])).with_name('rummy_b1.npz')) as one:
        x1 = one['unique_lists'].mean()
        h1 = one['pre_host_us'].sum()/1024
        m1 = one['final'][:,0].mean()
    def variable(y,y1):
        intercept = (y1*n0.mean()-y.mean()*x1)/(n0.mean()-x1)
        assert 0 < intercept < y.mean()
        return np.maximum(0.,y-intercept)
    pre = np.zeros(len(b))
    pre[first] = a['pre_us'][first0]+variable(c['pre_host_us'][first0],h1)*(n/n0-1)
    # At B=4 final kernel speedup is unity. Remove final merge before scaling scans.
    merge = c['final'][:,0]
    scan = a['post_us'].copy()
    scan[last0] -= merge
    w,cold,other,hot = c['elapsed'].T
    f = np.minimum(1,w/(cold+other))
    stream = np.maximum.reduce([np.minimum(cold,hot)*f/(67/14.56128),cold*f*250.5/4800,a['scored_n']*1040/4.8e6])
    assert np.all(scan+1e-7>=stream)
    # Redistribute the B4 per-batch scan bills across current rounds by actual
    # scored pairs and per-group overhead. Final partial groups pay overhead too.
    pair_price = np.bincount(b0,weights=stream)/np.bincount(b0,weights=a['scored_n'])
    overhead = np.bincount(b0,weights=scan-stream)/np.bincount(b0)
    post = pair_price[b]*t['scored_n'] + overhead[b]
    post[last] += merge+variable(merge,m1)*(n/n0-1)
    return pre,post


def generate(method):
    sp = method=='spann'
    base = 35 if sp else 300
    anchor = 'list-spann-001' if sp else 'list-base-001'
    with read(E50/anchor/f'raw/traces/{method}_b4_L1.npz') as z:
        a = dict(z)
    parent = str(a['parent_file'])
    with read(parent) as z:
        c = dict(z)
    assert sources[parent] == str(a['parent_sha'])
    if sp:
        with read(SD/'directory.npz') as d, read(SD/'validation/gt_final.npz') as v:
            starts, lengths, heads = d['offsets'][:-1], d['counts'], d['heads']
            pages = np.diff(d['offsets'])
            assert np.array_equal(pages,(lengths*1028+4095)//4096)
            ii = np.searchsorted(v['ids'],gt)
            assert np.array_equal(v['ids'][ii],gt)
            member,resident = v['heads'][ii],v['ids_that_are_heads'][ii]
        paths = {int(x.stem.split('_')[1][1:]):x for run in ['spann-001','spann-supp-001']
                 for x in (E46/run/'raw/traces').glob('spann_p*_r0.npz')}
    else:
        with read(E46/'rummyroute-001/raw/route.npz') as z:
            route = dict(z)
        starts, lengths = route['starts'],route['lens']
        pages = (lengths+3)//4
        paths = {int(k[1:]):E46/(f'ivf-001/raw/traces/rummy_{k}.npz' if int(k[1:]) in (80,160,320,480)
                     else f'rummy-est-001/raw/traces/rummy_{k}_r0.npz') for k in route if k[0]=='p' and k[1:].isdigit()}
    assert len(paths)==(23 if sp else 8)
    for p in [base]+sorted(paths.keys()-{base},reverse=True):
        path = paths[p]
        with read(path) as z:
            if sp:
                staged = SD/f'staged/p{p}.npz'
                with read(staged) if staged.exists() else read(path) as sel:
                    ranks,active = sel['selected_heads'][:1024],sel['active'][:1024]
                    h = ranks[:,:p]
                    direct = (heads[ranks[:,:10]][:,None,:]==gt[:,:,None]).any(2)
                    belongs = (member[:,:,:,None]==h[:,None,None,:].astype('i4')).any(2)
                    matches = direct | ((belongs & active[:,None,:]).any(2) & ~resident)
                    ans = sel['answers'][:1024] if staged.exists() else None
                    if ans is None:
                        assert np.array_equal(matches,z['gt_hits'])
            else:
                original = 'selected_lists' in z
                h = z['selected_lists'] if original else route[f'p{p}']
                active = np.ones_like(h,dtype=bool)
                matches = (h[:,:,None]==route['truth_lists'][:,None,:]).any(1)
                with read(str(z['source']) if original else E46/f'actual-rummy-002/raw/p{p}.npz') as sel:
                    ans = sel['answers']
            assert h.shape==active.shape==(1024,p) and np.all(np.diff(np.sort(h.astype('i4'),axis=1),axis=1)>0)
            if ans is not None:
                assert ans.shape==gt.shape and np.all(np.diff(np.sort(ans,axis=1),axis=1)>0)
                assert np.array_equal(matches,(ans[:,:,None]==gt[:,None,:]).any(1))
            assert matches.mean()==z['recall']
            t,scratch = layout(h,active,starts,lengths,pages,sp)
            check_pages(z,t)
            if sp:
                assert np.array_equal(t['scored_n']*1024,z['scored_bytes'])
            t.update(recall=matches.mean(),hits_q=matches.sum(1),method=method,config=str(z['config']),
                     evidence_path=str(path),quality_source='answers' if ans is not None else 'gt_membership',
                     answer_sha=digest(ans) if ans is not None else '',useful_bytes=z['useful_bytes'].astype('i8'))
        if sp:
            private = 4096*np.diff(t['cuts']).max()+4*(512*4+p*24+10*12+4)+scratch
            pre,post = price_spann(a,c,t,active)
        else:
            private = 8192*4096+4*32768*4+scratch*(20+4*80)+4*(512*4+80)
            pre,post = price_rummy(a,c,t)
        if p==base:
            for k in ('cuts','batch','spans','scored_n','list_cuts','hits_q','answer_sha','useful_bytes'):
                np.testing.assert_array_equal(t[k],a[k])
            assert private==a['private_bytes']
            np.testing.assert_allclose(pre,a['pre_us'])
            np.testing.assert_allclose(np.bincount(t['batch'],weights=post),np.bincount(a['batch'],weights=a['post_us']))
            pre,post = a['pre_us'],a['post_us']
        assert np.all(pre>=0) and np.all(post+1e-7>=t['scored_n']*1040/4.8e6)
        t.update(pre_us=pre,post_us=post,shared_bytes=a['shared_bytes'],private_bytes=private)
        total = int(private+a['shared_bytes']+32*np.diff(t['cuts']).max())
        assert total <= 7<<30
        with (OUT/f'{method}_p{p}.npz').open('xb') as f:
            np.savez(f,**t)
        print(method,p,matches.sum(),t['quality_source'],t['cuts'][-1],len(pre),total,pre.sum(),post.sum(),flush=True)


for m in ('rummy','spann'):
    generate(m)
(OUT/'inputs.json').write_text(json.dumps(sources,indent=2)+'\n')
