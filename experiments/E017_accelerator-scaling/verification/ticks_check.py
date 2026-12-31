"""Independent CPU audit of E017/ticks-001. No generated files or GPU access.

Only import the two numerical routines under test for synthetic comparisons.
All measured-row checks read the archives directly, including the Python heap
that recovers the actual page intervals for selected critical batches.
"""
from collections import Counter
import csv
import hashlib
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import sys

import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
SRC = E.parent / "E016_batch-flow" / "results"
TICKS = 3_000_000_000
WRITE = 4096
GROUPS = {"geometric": "gpu-001", "boundary": "edge-001"}
METHODS = ("serial", "prefetch", "early")


def eq(a, b, tol=2e-8):
    if not np.allclose(a, b, atol=tol, rtol=1e-11):
        raise AssertionError((np.max(np.abs(np.asarray(a)-b)), repr(a)[:120], repr(b)[:120]))


def integrate(begin, free, busy, intervals):
    """Linear scan over busy and idle intervals, with work in free ms."""
    t, left = begin, free
    for u, v in intervals:
        if v <= t:
            continue
        if t < u:
            if u - t >= left:
                return t + left
            left -= u - t
            t = u
        rate = free / busy
        if left <= (v - t) * rate:
            return t + left / rate
        left -= (v - t) * rate
        t = v
    return t + left


def synthetic():
    sys.path.insert(0, str(E / "code"))
    from landing import exact_end, occupied  # only the units being tested
    rng = np.random.default_rng(170129)
    worst = 0.
    count = area_count = 0
    fake = type("Known", (), {})()
    # Single page, continuous burst, sparse train, interrupted multiple groups.
    examples = [[], [[0]], [[0]*120], [[100_000, 250_000, 500_000]],
                [[0, 0, 0], [98_000, 0, 23_000], [0]*30]]
    for _ in range(120):
        examples.append([rng.choice([0, 0, 0, 1, 4096, 40001, 100000], size=rng.integers(1,81))
                         for _ in range(rng.integers(1,6))])
    for j, groups in enumerate(examples):
        windows, intervals, ledger = [], [], {}
        origin = (0., 1.125, 73.03125)[j % 3]
        u = origin
        for k, gaps in enumerate(groups):
            ticks = np.cumsum(np.asarray(gaps, dtype='i8') + WRITE)
            v = u + ticks[-1]/TICKS
            ledger[k] = ticks
            windows.append((u, v, k, 0, len(ticks), 0))
            intervals.extend((u+(z-WRITE)/TICKS, u+z/TICKS) for z in ticks)
            for z in [-1., 0., ticks[0]-WRITE, ticks[0]-321.25, ticks[-1], ticks[-1]+200.,
                      *rng.uniform(0, ticks[-1], 4)]:
                direct = np.clip(z - ticks + WRITE, 0, WRITE).sum()/TICKS
                eq(occupied(ticks, z/TICKS), direct, 1e-14)
                area_count += 1
            u = v + rng.integers(0, 10001)/TICKS
        fake.get = lambda k, *args: ledger[k]
        starts = [origin-0.001, origin, u, u+0.01]
        if intervals:
            a, b = intervals[0]
            starts.extend((a, (a+b)/2, b, intervals[-1][0], intervals[-1][1]))
            starts.extend(rng.uniform(origin, u, 8))
        for t in starts:
            for free, factor in ((100./TICKS, 1.), (3000./TICKS, 1.8),
                                 (.000017, 2.4), (.00022, 5.), (.1, 1.01)):
                expected = integrate(t, free, free*factor, intervals)
                actual = exact_end(t, free, free*factor, windows, fake)
                worst = max(worst, abs(actual-expected))
                count += 1
    assert worst < 5e-10, worst
    print("synthetic exact_end", count, "occupied", area_count, "max_abs_ms", worst, flush=True)


def heap_landings(pages, first, gap_ticks):
    """Independent three-step heap, including explicit credit-release events."""
    banks = [0]*20000
    links = [0]*16
    fifo = []
    next_id = 0
    m = len(pages)
    out = np.empty(m, 'i8')
    sink = count = 0
    def admit(ts):
        nonlocal next_id
        p = int(pages[next_id])
        bank = p % 20000
        ready = 0 if next_id < first else gap_ticks
        at = max(banks[bank], ts, ready) + 60_000_000
        banks[bank] = at
        heappush(fifo, (at, p % 16))
        next_id += 1
    for _ in range(min(m, 20_000)):
        admit(0)
    while fifo:
        ts, tag = heappop(fifo)
        if tag < 16:
            links[tag] = max(links[tag], ts) + 64_000
            heappush(fifo, (links[tag], 16))
        elif tag == 16:
            sink = max(ts, sink) + WRITE
            out[count] = sink
            count += 1
            if next_id < m:
                heappush(fifo, (sink, 17))
        elif next_id < m:
            admit(ts)
    assert count == m and np.min(np.diff(out)) >= WRITE
    return out


def intervals_for(ticks, base):
    # Merge only immediately consecutive 4096-tick writes.
    cuts = np.flatnonzero(np.diff(ticks) > WRITE)
    lo = ticks[np.r_[0, cuts+1]] - WRITE
    hi = ticks[np.r_[cuts, len(ticks)-1]]
    return zip(base+lo/TICKS, base+hi/TICKS)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive(name):
    folder = E/'results'/name
    meta = json.loads((folder/'run.json').read_text())
    assert meta["status"] == "completed" and meta["exit_code"] == 0
    for path, val in (meta["raw_sha256"] | meta["source_versions"]["sha256"]).items():
        assert digest(ROOT/path) == val, path
    # The two experiments have the same immutable page-file references.
    for group in GROUPS.values():
        raw = SRC/group/'raw'
        assert digest(raw/'trace.npz') == meta['dataset']['sha256'][str((raw/'trace.npz').relative_to(ROOT))]
    data = {}
    with (folder/'raw'/'policies.csv').open() as f:
        for row in csv.DictReader(f):
            key = row["group"], row["mode"], row["method"], int(row["b"]), int(row["w"])
            assert key not in data
            data[key] = {k: v if k in ("group","mode","method","status") else float(v) for k,v in row.items()}
    return data, meta['dataset']['sha256']


def context(group):
    folder = SRC/GROUPS[group]/'raw'
    z = np.load(folder/'trace.npz')
    d = z['data']
    ans = z['answer']
    q = np.concatenate([np.arange(int(row[2]))+int(row[0])*1024+int(row[1]) for row in d])
    ref = np.load(ROOT/'build/tier30/spann/staged/p35.npz')['answers']
    gt = np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280]
    assert np.array_equal(ans, ref[q])
    hits = (ans[:,:,None]==gt[q%1024,None,:]).any(-1).sum(-1)
    eq(np.add.reduceat(hits, np.cumsum(np.r_[0,d[:-1,2]]).astype('i8')),d[:,16])
    base = d[:,18].max() - z['fixed_buffers'].sum()
    nominal = d[:,22] if d.shape[1] > 22 else d[:,2]
    pages = np.memmap(folder/'pages.i32', dtype='<i4', mode='r')
    assert int(d[:,13].sum()) == len(pages)
    raw = E/'results'/'cache-001'/'raw'
    with np.load(raw/(GROUPS[group]+'.npz')) as saved:
        c = np.stack([saved[s+'_ticks'] for s in 'ABC'], axis=1)
    sel = {}
    for b, split in set(zip(nominal.astype(int), d[:,3].astype(int))):
        # Build rows by their unique identifiers instead of relying on sort order.
        lookup = {(int(d[j,0]),int(d[j,1])): j for j in np.flatnonzero((nominal==b)&(d[:,3]==split))}
        ids = np.array([[lookup[r,q] for q in range(0,1024,b)] for r in range(2)])
        assert len(lookup) == ids.size and d[ids,2].sum() == 2048
        assert d[ids,16].sum() == 19470
        sel[b,split] = ids
    return d,base,sel,pages,c


def trace_key(key):
    g,m,h,b,w=key
    return f"{g}_{h}_b{b}_w{w}"


def queue_check(t, w):
    """Reconstruct consecutive GPU segments directly by sorting their starts."""
    n = len(t)
    starts = np.r_[t[:,1],t[:,6]]
    ends = np.r_[t[:,3],t[:,7]]
    order = np.argsort(starts)
    prev = np.empty(2*n)
    prev[order] = np.r_[0.,ends[order[:-1]]]
    eq(prev[:n],t[:,1])
    eq(np.maximum(t[:,5],prev[n:]),t[:,6])
    eq(t[:,6]-prev[n:],t[:,8])
    nb_done = np.searchsorted(t[:,7],t[:,1]+1e-10)
    q = np.arange(n)
    assert np.all(q - nb_done < w)
    waiting = nb_done < q
    assert np.all(t[nb_done[waiting],5] >= t[waiting,1]-1e-10)
    sent = np.searchsorted(t[:,3],t[:,6]+1e-10)
    assert np.all(sent > q)
    assert np.all((t[:,8]<1e-10) | (sent==np.minimum(n,q+w)))


def check_rows(records, f, proj, ctx):
    cutoff = Counter()
    weighted = {}
    bymode = Counter()
    timelines = set()
    for key,r in records.items():
        g,m,h,b,w = key
        d,base,sel,pages,cache = ctx[g]
        ids = sel[b,h=='early']
        a = d[ids]
        peak = int(a[:,:,13].max())
        cap = (base + peak*4096 + (w-1)*(peak*4124 + 30_000_000 + 4*2**20))/2**30
        elapsed = r['run0_ms'] + r['run1_ms']
        qps = 2048000/elapsed
        eq([r[n] for n in ('vram_gib','qps','pages_q','records_q','distinct_q','wire_gbs','useful_gbs','recall','batches')],
           [cap,qps,a[:,:,13].sum()/2048,a[:,:,15].sum()/2048,a[:,:,21].sum()/2048,
            a[:,:,13].sum()*4096/elapsed/1e6,a[:,:,21].sum()*1024/elapsed/1e6,19470/20480,ids.size])
        eq(r['mean_ms'],(r['mean0']+r['mean1'])/2)
        eq(sum(r[x+'_pct'] for x in ('residual','other_gpu','core_free','contention','idle')),100.)
        tag = { (False,False):'ok', (False,True):'mean', (True,False):'memory', (True,True):'memory+mean' }[cap>7, r['mean_ms']>10]
        assert tag == r['status'], (key,tag)
        assert (h=='early' or (w==1)==(h=='serial')) and (m!='delay' or h=='early')
        bymode[g,m] += 1
        if m != 'main':
            continue
        cutoff[g,tag] += 1
        p = proj[g][ids]
        k = trace_key(key)
        timelines.add(k)
        t = f[k]
        assert t.shape == (*ids.shape,12)
        for run in t:
            queue_check(run,w)
        assert np.all(t[:,:,6] >= t[:,:,5]-1e-10)
        assert np.all(t[:,:,1] >= t[:,:,0]-1e-10)
        eq(t[:,:w,0],0.)
        eq(t[:,w:,0],t[:,:-w,7])
        eq(t[:,:,2]-t[:,:,1],p[:,:,0]+(.010 if w>1 else 0.))
        eq(t[:,:,3]-t[:,:,2],p[:,:,1])
        prev = np.column_stack([np.zeros(2), t[:,:-1,5]])
        eq(t[:,:,4],np.maximum(prev,t[:,:,2 if h=='early' else 3]))
        eq(t[:,:,7]-t[:,:,6],p[:,:,13]+t[:,:,10]+p[:,:,14])
        eq(t[:,:,10],p[:,:,3]+t[:,:,9])
        eq(p[:,:,:4].sum()+ids.size*(.010 if w>1 else 0.)+t[:,:,8:10].sum(),elapsed)
        if w==1:
            eq(t[:,:,9],0.)
        observed = t[:,:,5]-t[:,:,4]
        gapt = np.floor(np.maximum(0.,t[:,:,3]-t[:,:,4])*TICKS + .5).astype('i8')
        A,B,C = [cache[ids,i] for i in range(3)]
        use_c = gapt==0
        use_b = (gapt>=A)&(B>0)
        eq(observed[use_c]*TICKS,C[use_c],.003)
        eq(observed[use_b]*TICKS,(B+gapt)[use_b],.003)
        eq(t[:,:,11],np.where(use_b,(A+B)/TICKS,observed))
        dt = t[:,:,7]-t[:,:,0]
        qlat = np.repeat(dt.ravel(),a[:,:,2].astype(int).ravel()).reshape(2,-1)
        weighted[key] = np.quantile(qlat,.99)
        eq([r[x] for x in ('run0_ms','run1_ms','mean0','mean1','mean_ms','p99_ms','exposed_ms','contention_ms','core_ms','media_active_ms')],
           [*t[:,-1,7],*qlat.mean(axis=1),qlat.mean(),np.quantile(dt if g=='geometric' else qlat,.99),
            *(t[:,:,i].mean() for i in (8,9,10,11))])
    assert timelines == set(f.files)-{'columns'} and len(timelines)==158
    for g in GROUPS:
        count = 104 if g=='geometric' else 54
        for group,m in bymode:
            if group==g:
                expected = (48 if g=='geometric' else 27) if m=='delay' else count
                assert bymode[g,m] == expected
    print('rows',len(records),'main status',sorted(cutoff.items()))
    return weighted


def best(rows, g, mode, method):
    valid = [k for k,r in rows.items() if k[:3]==(g,mode,method) and r['status']=='ok' and r['recall']>=.95]
    return max(valid,key=lambda k: rows[k]['qps']) if valid else None


def check_analysis(new, old, q99):
    def read(name):
        with (E/'analysis'/name).open() as f:
            return list(csv.DictReader(f))
    def key(row):
        return row['group'],row['mode'],row['method'],int(row['b']),int(row['w'])
    primary = read('primary.csv')
    by_id = {key(row):row for row in primary}
    assert len(primary) == len(by_id) == len(q99) and set(by_id) == q99.keys()
    for k,line in by_id.items():
        g,_,h,b,w = k
        r = new[k]
        earlier = old[g,'legacy',h,b,w]
        expected = dict(r)
        expected['archive_p99_ms'] = expected.pop('p99_ms')
        expected['query_p99_ms'] = q99[k]
        expected['conservative_qps'] = old[k]['qps']
        expected['write_duty_pct'] = r['wire_gbs']*100/3000
        expected['wire_when_serving'] = r['pages_q']*2048*4096/(r['batches']*r['media_active_ms'])/1e6
        expected['useful_share_pct'] = 25*r['distinct_q']/r['pages_q']
        for field in ('status','qps','mean_ms'):
            expected['e016_'+field] = earlier[field]
        for m in ('oracle','no_media','independent','host_half','device_half','serial_mix','compute_only','mem_only','slow_hbm','delay'):
            src = old if m in ('no_media','independent') else new
            expected[m+'_qps'] = src.get((g,m,h,b,w),{}).get('qps','')
        assert line.keys() == expected.keys()
        for col, value in expected.items():
            if isinstance(value, str):
                assert line[col] == value
            else:
                eq(float(line[col]),value)
    leaders = read('best.csv')
    assert len(leaders)==6 and {key(r) for r in leaders} == {best(new,g,'main',h) for g in GROUPS for h in METHODS}
    assert all(r==by_id[key(r)] for r in leaders)
    checks = read('gates.csv')
    assert len(checks)==4 and len({(r['run'],r['group']) for r in checks})==4
    for r in checks:
        source = {'sweep-001':old, 'ticks-001':new}[r['run']]
        a,b,c = [source[best(source,r['group'],'main',method)]['qps'] for method in METHODS]
        eq([float(r[k]) for k in (*METHODS,'H020_pct','H021_pct')],[a,b,c,100*(b-a)/a,100*(c-b)/b])
        assert r['H020_pass']==str(b/a>=1.10) and r['H021_pass']==str(c/b>=1.05)
    print('analysis confirmed',len(primary),'rows',len(leaders),'leaders',len(checks),'gate rows',flush=True)


def sample_heap(ctx, f, proj, picks):
    nrows = npages = 0
    worst = 0.
    for key in sorted(set(picks)):
        g,_,h,b,w = key
        d,_,sel,pages,cache = ctx[g]
        ids = sel[b,h=='early']
        times = f[trace_key(key)]
        rep,k = np.unravel_index(np.argmax(times[:,:,9]),ids.shape)
        if w==1:
            rep,k = 0,0
        t = times[rep]
        p = proj[g][ids[rep,k]]
        start = t[k,6]+p[13]
        stop = start+t[k,10]
        overlaps = np.flatnonzero((t[:,4]<stop)&(t[:,5]>start))
        # For an isolated serial point, sample its own HBF service too.
        if not len(overlaps):
            overlaps = [k]
        intervals = []
        for j in overlaps:
            z = d[ids[rep,j]]
            off,n,first = map(int,z[[20,13,12]])
            gap = math.floor(max(0.,t[j,3]-t[j,4])*TICKS+.5) if h=='early' else 0
            ticks = heap_landings(pages[off:off+n], first, gap)
            eq(ticks[-1],(t[j,5]-t[j,4])*TICKS,.003)
            intervals.extend(intervals_for(ticks,t[j,4]))
            nrows += 1
            npages += n
        predicted=integrate(start,p[3],p[4],intervals)
        diff=abs(predicted-stop)
        worst=max(worst,diff)
        assert diff < 5e-9, (key, diff)
        print("sample",trace_key(key),"pass",rep,"score",k,"heap rows",list(map(int,overlaps)),
              "predicted extra us",round(1000*(predicted-start-p[3]),6),"abs error ms",diff,flush=True)
    print("independent event replay",nrows,npages,"pages, max score error ms",worst)


def review():
    old, provenance0 = archive('sweep-001')
    new, provenance1 = archive('ticks-001')
    assert provenance0==provenance1
    main = E/'results'/'ticks-001'/'raw'
    prev = E/'results'/'sweep-001'/'raw'
    for n in ('fit.csv','nvtx.csv'):
        assert digest(main/n)==digest(prev/n)
    for n in ('timelines.npz','projections.npz'):
        with np.load(main/n) as one, np.load(prev/n) as two:
            assert one.files==two.files and np.array_equal(one['columns'],two['columns'])
            if n=='projections.npz':
                for group in GROUPS:
                    assert np.array_equal(one[group],two[group])
    ctx = {g: context(g) for g in GROUPS}
    proj = {g:np.load(main/'projections.npz')[g] for g in GROUPS}
    f = np.load(main/'timelines.npz')
    q99 = check_rows(new,f,proj,ctx)
    check_rows(old,np.load(prev/'timelines.npz'),proj,ctx)
    check_analysis(new,old,q99)
    shared = old.keys() & new.keys()
    assert len(shared)==7*158+75
    exact_modes = set(k[1] for k in new)
    assert exact_modes=={'main','oracle','host_half','device_half','compute_only','serial_mix','mem_only','slow_hbm','delay'}
    print('common',len(shared),'all modes status changes',sum(old[k]['status']!=new[k]['status'] for k in shared))
    picks=[]
    for g in GROUPS:
        common=[k for k in shared if k[0]==g and k[1]=='main']
        differences=[100*(new[k]['qps']/old[k]['qps']-1) for k in common]
        print(g,'main status changes',[(k,old[k]['status'],new[k]['status']) for k in sorted(common) if old[k]['status']!=new[k]['status']])
        print('QPS changes pct min,median,max',np.percentile(differences,[0,50,100]),'max P99 weighting gap',max(abs(new[k]['p99_ms']-q99[k]) for k in common))
        for k in common:
            if k[-1]==1:
                eq(new[k]['qps'],old[k]['qps'])
        for m in sorted(exact_modes):
            leaders=[best(new,g,m,h) for h in METHODS]
            print(g,m," / ".join(("-" if k is None else f"{k[-2]}x{k[-1]} {new[k]['qps']:.2f}") for k in leaders))
            if m!='main':continue
            for k in leaders:
                before = best(old,g,m,k[2])
                r = new[k]
                print("leader",k,"old",before,old[before]['qps'],"new",
                      {z:round(r[z],6) for z in ('qps','mean_ms','p99_ms','vram_gib','contention_pct','useful_gbs','wire_gbs')},
                      "weighted99",round(q99[k],6),"prior contention%",old[k]['contention_pct'])
            print(g,'H020 H021 pct',*[100*(new[y]['qps']/new[x]['qps']-1) for x,y in zip(leaders,leaders[1:])])
            picks.extend(leaders)
        picks.append((g,'main','early',32 if g=='geometric' else 44,2))
    sample_heap(ctx,f,proj,picks)
    print('PASS')


if __name__=='__main__':
    synthetic()
    if '--synthetic-only' not in sys.argv:
        review()
