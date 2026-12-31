"""Independent workload and application-accounting checks, no benchmark imports."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import importlib.util

import numpy as np

E = Path(__file__).resolve().parents[1]
R = E / 'results'
A = E / 'analysis'
ROOT = E.parents[1]
P46 = E.parent / 'E046_motivation-sg3/results'
P47 = E.parent / 'E047_h200-comparison/results'
P49 = E.parent / 'E049_original-serial'
N = 1024
BUILD = ROOT / 'build'
spec = importlib.util.spec_from_file_location('audit49', P49/'verification/audit.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
read, archived, digest = prior.read, prior.archived, prior.digest
eq = np.testing.assert_array_equal
C = Counter()


def near(a,b):
    np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-11)


def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def indexed(p,*keys):
    data = csvrows(p)
    d = {tuple(r[k] for k in keys):r for r in data}
    assert len(d) == len(data), p
    return d


def check(row, **items):
    for field, value in items.items():
        got = row[field]
        if isinstance(value, (str, bool)):
            same = str(value) == got
        else:
            same = math.isclose(float(got), float(value), rel_tol=1e-10, abs_tol=1e-7)
        assert same, (row.get('label'), field, got, value)


def npz(p):
    archived(p)
    with np.load(p) as data:
        return dict(data)


def inherited(z, k):
    return np.maximum(z[k+'_us'], z[k+'_host_us'] + z[k+'_bytes']/4.8e6)


def plist(h):
    return [int(v) for v in h if v >= 0]


def inputs():
    global parents, truth, ids, paths, sv, sd, rv, cand, cold, base, price
    parents = {(r['method'], int(r['B'])):r for r in csvrows(P49/'analysis/grid.csv')}
    assert len(parents) == 73
    truth = np.load(BUILD/'laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    q = np.load(BUILD/'laion-ivf/graph-v1/query.npy',mmap_mode='r')[:N]
    assert hashlib.sha256(q.tobytes()).hexdigest() == 'cbd05e552a87abbca24c724a1acb84d5595d83b5c4afca688c648d967779f05b'
    assert hashlib.sha256(truth.tobytes()).hexdigest() == 'e5892f7430bd2faeb52c1b38b36b6899739d012e6964efd9117001b354c0ca16'
    stem = str(BUILD/'tier30/graph/test.L77.r3.m2')
    spans = np.fromfile(stem+'.spans','<i8').reshape(-1,2)
    rows = np.fromfile(stem+'.cuts','<i8').reshape(-1,7)
    paths = []
    for lo,hi in spans:
        starts = np.searchsorted(rows[:,0], [lo,hi])
        paths.extend(plist(x) for x in rows[starts[0]:starts[1],3:].T)
    assert len(paths) == N and sum(map(len,paths)) == 90160
    sv = dict(np.load(BUILD/'tier30/spann/staged/p35.npz'))
    sd = dict(np.load(BUILD/'tier30/spann/directory.npz'))
    rv = npz(P46/'rummyroute-001/raw/route.npz')
    iv = dict(np.load(BUILD/'tier-frontier/ivf/30m.p350.w256.n1024.npz'))
    cand = iv['candidates'][:N]
    ids = dict(bang=np.fromfile(stem+'.ids','<u8').reshape(N,10), spann=sv['answers'][:N],
               rummy=npz(P46/'actual-rummy-002/raw/p300.npz')['answers'],
               ivf=iv['answers'][:N], fusion=iv['answers'][:N])
    for m,a in ids.items():
        assert a.shape == (N,10) and all(len(set(v))==10 for v in a)
        hit = sum(len(set(v)&set(u)) for v,u in zip(truth,a))
        assert all(float(r['recall']) == hit/10240 for (m0,b),r in parents.items() if m0 == m)
        print(m, 'frozen hits', hit)
    assert all(set(ans) <= set(nn) for ans,nn in zip(ids['bang'],paths))
    assert all(set(ans) <= set(v[:96]) for ans,v in zip(ids['fusion'],cand))
    short_file = P47/'ivf-scan-002/raw/short.npy'
    archived(short_file)
    short = np.load(short_file)
    raw,hot = 7500000,6500000
    cold = [set((row[row>=hot]//8+raw).tolist()) for row in short]
    missing = {450,471,639,952}
    for i in range(0,N,4):
        k = 3*(i//4)
        union = set(iv['pages'][iv['offsets'][k]:iv['offsets'][k+1]])
        for j in missing.intersection(range(i,i+4)):
            other = set().union(*(cold[t] for t in range(i,i+4) if t!=j))
            definite = set(cand[j,cand[j]>=hot]//8+raw)
            cold[j] = definite | (union - other)
            C['cold upper uncertainty'] += min(len(union),512-(cand[j]<hot).sum())-len(cold[j])
        assert union == set.union(*cold[i:i+4])
    assert C['cold upper uncertainty'] == 84
    cold = [np.array(sorted(p)) for p in cold]
    base = {}
    for runid in ('ivf-trace-001','ivf-edge-002'):
        f = P47/runid/'raw/calibration.csv'
        archived(f)
        for row in csvrows(f):
            base[int(row['B']),row['stage']] = float(row['target_us']),float(row['host_us'])
    price = {}
    plain, prof = defaultdict(list),defaultdict(list)
    f = R/'ivf-plan-001/raw/plain/samples.csv'
    g = R/'ivf-trace-001/raw/ranges.csv'
    archived(f)
    archived(g)
    for row in csvrows(f):
        plain[int(row['B']),row['stage']].append(float(row['wall_us']))
    for row in csvrows(g):
        assert row['names'].startswith('make_keys,') and row['names'].endswith(',bind_keys')
        prof[int(row['b']),row['stage']].append((float(row['other_us']),float(row['scaled_other_us'])))
    assert len(plain)==len(prof)
    for b,s in plain:
        level,stage = s.split('_')
        scenarios = ['L0_'+stage, 'L1_'+stage] if b==1 else [s]
        wall = np.median([v for ss in scenarios for v in plain[b,ss]])
        observed,scaled = np.median([v for ss in scenarios for v in prof[b,ss]],axis=0)
        residual = max(0.,wall-observed)
        price[level,b,stage] = residual+scaled*min(1.,wall/observed),residual
    return set(parents)


@lru_cache(None)
def previous(m,b):
    row = parents[m,b]
    hdr = P47/row['parent_run']/'raw'/f'{m}_b{b}.json'
    archived(hdr)
    h = read(hdr)
    p = ROOT/h['source']
    assert digest(p) == h['source_sha']
    z = npz(p)
    if 'answers' in z:
        eq(z['answers'],ids[m])
    return z


def graph(z,h,old,b,lv):
    root = (ROOT/h['source']).parents[1]
    a = npz(root/'owners'/(h['name']+'.npz'))
    shared = lv == 'L1'
    widths = [min(b,N-j) for j in range(0,N,b)]
    waves = np.array([max(map(len,paths[j:j+b])) for j in range(0,N,b)])
    edges = np.r_[0,waves.cumsum()]
    eq(a['edges'],edges)
    eq(a['width'],widths)
    assert a['events'].shape == (5,2,len(widths))
    assert np.all(a['events']>0) and np.all(a['wall']>0)
    # Charge each launch and each batch reset once, with measured host residual.
    weights = a['events']/a['events'].sum(2,keepdims=True)
    total = np.maximum(a['wall'],a['events'].sum(2))
    costs = weights*total[:,:,None]
    near(costs,a['paid'])
    normal,fence = np.median(costs,axis=0)
    near(fence,z['sync_batch_us'])
    pages,owners,counts = z['pages'],a['owner'],a['counts']
    assert owners.shape == (int(edges[-1]),b)
    peak = 0
    off = 0
    old_cost = inherited(old, 'pre')+inherited(old,'overlap')+inherited(old,'post')
    by_batch = np.bincount(old['batch'],old_cost)
    near(by_batch,z['raw_batch_us'])
    near(normal,np.bincount(z['batch'],z['planner_us']))
    near(by_batch+normal,np.bincount(z['batch'],z['pre_us']+z['post_us']))
    for j,first in enumerate(range(0,N,b)):
        records = paths[first:first+b]
        slots = {}
        useful = set()
        for wave in range(waves[j]):
            w = edges[j]+wave
            active = [(r[wave],i) for i,r in enumerate(records) if len(r)>wave]
            if shared:
                active.sort()
            num = 0
            assert np.count_nonzero(owners[w]!=0xffffffff)==len(active)
            for node,lane in active:
                page,idx = divmod(node,3)
                owner = (0 if shared else lane,page)
                if owner not in slots:
                    slots[owner]=len(slots)
                    assert pages[off]==page
                    off+=1
                    num+=1
                assert owners[w,lane]==3*slots[owner]+idx
                useful.add(node)
            assert counts[w]==num
        peak = max(peak,len(slots))
        assert z['useful_bytes'][j] == 1024*len(useful)
    assert off == h['npages']
    keep = counts>0
    eq(np.diff(z['cuts']),counts[keep])
    eq(z['batch'],np.repeat(np.arange(len(waves)),waves)[keep])
    funded = np.add.reduceat(np.repeat(normal/waves,waves),np.flatnonzero(keep))
    near(funded,z['planner_us'])
    assert np.all(funded>0) and np.all(z['pre_us'] >= funded-1e-7)
    cap = max(32,1<<(b-1).bit_length()) if shared else b
    alloc = cap*256*8+4+len(counts)*(12*b+4)
    assert z['planner_bytes']==alloc
    assert h['private']==801337*b+5+peak*4112+alloc
    C['graph waves'] += len(counts)
    C['graph directory-only waves'] += int((counts==0).sum())
    C['verified graph owners'] += 90160
    return waves,normal,fence


def lists(z,h,old,m,b,lv,direct):
    sp = m=='spann'
    if sp:
        active = sv['active'][:N]
        heads = sv['selected_heads'][:N]
        begin,length = sd['offsets'][:-1],sd['counts']
        npages = (length*1028+4095)//4096
        eq(npages,np.diff(sd['offsets']))
    else:
        heads = rv['p300']
        begin,length = rv['starts'],rv['lens']
        npages = (length+3)//4
    assert str(z['answer_sha']) == hashlib.sha256(ids[m].tobytes()).hexdigest()
    eq(z['hits_q'],(truth[:,:,None]==ids[m][:,None,:]).any(axis=2).sum(1))
    cursor = step = largest = scratch = 0
    for j,first in enumerate(range(0,N,b)):
        group = heads[first:first+b]
        req = group[active[first:first+b]] if sp else group.ravel()
        keys,multiplicity = np.unique(req,return_counts=True)
        if lv=='L0':
            keys = req if direct else np.sort(req)
            multiplicity = np.ones(len(keys),dtype='i8')
        largest = max(largest,len(keys))
        sl = slice(cursor,cursor+len(keys))
        eq(z['spans'][sl,0],begin[keys])
        eq(z['spans'][sl,1],npages[keys])
        used = npages[keys].astype('i8')
        if sp:
            scratch = max(scratch,int(np.sum(100+80*((length[req]+63)//64))))
        else:
            assert z['useful_bytes'][j] == length[np.unique(req)].sum()*1024
        lo = 0
        cumulative = np.r_[0,used.cumsum()]
        score = length[keys]*multiplicity
        while lo<len(keys):
            hi = len(keys) if sp else cumulative.searchsorted(cumulative[lo]+8192,'right')-1
            assert hi>lo and z['list_cuts'][step]==cursor+lo and z['batch'][step]==j
            assert z['scored_n'][step]==score[lo:hi].sum()
            assert z['cuts'][step+1]-z['cuts'][step] == cumulative[hi]-cumulative[lo]
            step+=1
            lo=hi
        cursor+=len(keys)
    assert cursor==len(z['spans'])==z['list_cuts'][-1] and step==len(z['batch'])
    assert z['scored_n'].sum()==(40434371 if sp else 308637084)
    if sp:
        priv = int(np.diff(z['cuts']).max())*4096+b*(2048+35*24+120+4)+scratch
        pair = z['paired_directory_us']
        assert pair.shape==(len(z['batch']),2,14) and (pair>0).all()
        legacy = np.median(pair[:,1,:],axis=1)
        base0 = old['pre_us']-np.minimum(old['pre_host_us'],legacy)
        if direct:
            fresh = np.median(z['paired_direct_us'][:,0,:],axis=1)
            ref = R/'list-spann-001/raw/traces'/(h['name']+'.npz')
            assert archived(ref)==str(z['sorted_reference_sha'])
        else:
            fresh = np.median(pair[:,int(lv=='L1' or b==1),:],axis=1)
        if b==256:
            fresh *= 0
        near(fresh,z['planner_us'])
        near(base0+fresh,z['pre_us'])
        near(inherited(old,'post'),z['post_us'])
    else:
        priv = 2**25 + b*32768*4 + largest*(16+4*math.ceil(b/32)+80*b) + b*(2048+80)
        if h['status'] == 'ready':
            local = lv=='L0' and b>1
            timing = npz((ROOT/h['source']).parents[1]/'calibration/traces'/f'rummy_b{b}.npz') if local else old
            eq(timing['answers'],ids[m])
            eq(timing['spans'],z['spans'])
            raw = sum(inherited(timing,s) for s in ('pre','post','overlap'))
            near(np.bincount(timing['batch'],raw),np.bincount(z['batch'],z['pre_us']+z['post_us']))
            if local:
                near(np.bincount(z['batch'],z['planner_us']),np.minimum(z['raw_planner_us'],timing['pre_us'][timing['pre_us']>0]))
            else:
                assert not np.any(z['planner_us'])
    assert priv==h['private'], (h['name'],priv,h['private'])


def inverse(z,h,old,m,b,lv):
    width,stop = (32,96) if m=='fusion' else (256,256)
    per = 1+stop//width
    eq(z['answers'],ids[m])
    eq(z['batch'],np.repeat(np.arange(h['nb']),per))
    eq(z['post_us'],inherited(old,'post'))
    out = []
    work,plan = [],[]
    peak = 0
    for j,first in enumerate(range(0,N,b)):
        group = cand[first:first+b,:stop]
        n = len(group)
        assert z['useful_bytes'][j] == 1024*len(np.unique(group))
        codes = np.concatenate(cold[first:first+b])
        out.append(codes if lv=='L0' else np.unique(codes))
        seen = set()
        count = 0
        for phase in range(stop//width):
            chunk = group[:,phase*width:(phase+1)*width]//4
            if lv=='L0':
                chunk = chunk+np.arange(n)[:,None]*10000000
            new = set(chunk.ravel().tolist())-seen
            out.append(np.asarray(sorted(new))%10000000)
            seen.update(new)
            count += len(new)
        peak = max(peak,count,len(out[-per]))
        k = min(256,n)
        stages = ['cold']+[f'plan{width}r{r}' for r in range(per-1)]
        for phase,stage in enumerate(stages):
            target,host = price[lv,k,stage]
            amount = max(target*(n//k),host*(n//k)+72*n*(512 if not phase else width)/4.8e6)
            plan.append(amount)
            extra=0.
            if phase==0:
                sb = n if n<=128 else 64
                target,host = base[sb,'short']
                extra = max(target*(n//sb),host*(n//sb)+old['pre_bytes'][j*per]/4.8e6)
            work.append(extra+amount)
    near(z['planner_us'],plan)
    near(z['pre_us'],work)
    eq(np.diff(z['cuts']),[len(p) for p in out])
    eq(z['pages'],np.concatenate(out))
    assert z['landing_pages']==peak
    assert h['private']==int(old['private_bytes'])+(peak-int(old['landing_pages']))*4096+4096*b


def workload(h,direct=False):
    m,b,lv = h['method'],h['B'],h['level']
    name = f'{m}_b{b}_{lv}'
    assert h['name']==name and h['nb']==math.ceil(N/b)
    f=ROOT/h['source']
    assert archived(f)==h['source_sha'] and f.stem==name
    z = npz(f)
    old = previous(m,b)
    assert (z['method'],z['B'],z['level'])==(m,b,lv)
    assert h['recall']==float(z['recall'])==float(parents[m,b]['recall'])
    eq(z['useful_bytes'],old['useful_bytes'])
    assert z['shared_bytes']==h['shared'] and z['private_bytes']==h['private']
    reference = previous('spann',160) if m=='spann' and b==256 else old
    assert int(reference['shared_bytes'])==h['shared']
    if lv=='L1':
        for key in ('batch','cuts','spans' if m in ('spann','rummy') else 'pages'):
            eq(old[key],z[key])
    special = None
    if m=='bang':
        special=graph(z,h,old,b,lv)
    elif m in ('ivf','fusion'):
        inverse(z,h,old,m,b,lv)
    else:
        lists(z,h,old,m,b,lv,direct)
    assert np.min(np.diff(z['cuts']))>0 and z['cuts'][0]==0
    return z,special
