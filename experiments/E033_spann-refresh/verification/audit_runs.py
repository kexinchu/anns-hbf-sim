"""T111 audit of archived event identities, gate timing, batch and service metrics.

Invoke from the repository root. With no arguments the five complete stages are
required. Supplying individual stage IDs checks those stages without a final pass.
"""
import sys
from collections import Counter, defaultdict
from audit import E, V, K, HZ, Path, np, csv, json, baseline, check, checked, rows

RUNS = ('check-001','isolate-001','sweep-002','open-001','refine-001')
SENSE = 60000000
T_US = HZ // 1000
S = range(3301,3309)
SHORT = range(3301,3305)
X = 1000000
EXPECTED = {
   RUNS[0]: [('off',0,0,0,0,64),('cold',0,100000,52600,0,64),('paired',3301,X,1000,0,64)],
   RUNS[1]: [('scope',seed,X,u,0,d) for seed in SHORT for u in (1000,10000) for d in (20000,16)],
   RUNS[2]: [('paired',seed,X,u,0,64) for seed in S for u in (100,1000,10000,52600,57020)] +
            [('sensitivity',seed,x,u,0,64) for seed in SHORT for x in (100000,10000000) for u in (1000,52600)],
   RUNS[3]: [('open',seed,X if seed else 0,u,rate,64) for u in (0,100,1000)
                for rate in (15000,25000,30000,34000) for seed in ((3301,3302) if u else (0,))],
   RUNS[4]: [('refine',seed,X,u,0,64) for seed in S for u in (250,350,500,2000,4000,6000,8000)],
}


def ints(r, fields):
    return tuple(int(r[f]) for f in fields.split())


def key(r):
    return (r['case'],)+ints(r,'seed X us rate die_groups')


def get_tick(ms):
    t = float(ms) * HZ
    assert abs(round(t)-t) < .02
    return round(t)


def verify_run(run, baseline_data, predicted, dataset, pooled):
    print('checking',run)
    pp = E/'results'/run
    meta_run = json.loads((pp/'run.json').read_text())
    assert meta_run['status']=='completed' and meta_run['exit_code']==0
    raw = pp/'raw'
    for src,digest in meta_run['source_versions']['sha256'].items():
        if '/versions/' in src or src.endswith(('clock.cpp','controller.hpp','grid.json')):
            checked(Path(src),digest)
    for src,digest in meta_run['dataset']['sha256'].items():
        if src not in dataset: checked(Path(src),digest)
        assert dataset.setdefault(src,digest)==digest
    for src,digest in meta_run['raw_sha256'].items():
        checked(Path(src),digest)
    timings,io,hist,meta,times = baseline_data
    np.testing.assert_array_equal(np.load(raw/'block_reads.npy'),hist.sum(axis=0))
    w = times[K+'_work']
    tick = lambda ms: np.floor(ms*HZ+.5).astype('i8')
    assert not meta[:,5:7].any()
    fixed = tick(meta[:,4]) + (tick(w[:,0]+w[:,3])+tick(w[:,1])+tick(w[:,2])).reshape(32,2).sum(1)
    per_case = {}
    for kind in ('cases','passes','batches','events'):
        records = defaultdict(list)
        for record in rows(raw/(kind+'.csv')):
            records[key(record)].append(record)
        assert set(records)<=set(EXPECTED[run])
        if kind!='events':assert set(records)==set(EXPECTED[run])
        per_case[kind] = records
    counters=Counter()
    for ident in EXPECTED[run]:
        label,seed,x,us,rate,nd = ident
        c, = per_case['cases'][ident]
        b = per_case['batches'][ident]
        ev = per_case['events'][ident]
        p = per_case['passes'][ident]
        n = 64 if rate else 32
        assert len(p)==(1 if rate else 2) and len(b)==n
        offsets = np.r_[0,np.cumsum([int(r['wall_tick']) for r in p])]
        last_arr,ends,issues,lat,queue,svc,overhead=[],[],[],[],[],[],[]
        for i,r in enumerate(b):
            j = i%32
            rep = 0 if rate else i//16
            check(r,batch=i,source_batch=j,rep=rep,pages=io[j,0],refs=io[j,1])
            lo = offsets[rep]
            arr,admit,issued,done = [get_tick(r[k+'_ms']) for k in ('arrival','admit','first_issue','finish')]
            credit = ends[-2] if (i if rate else i%16)>=2 else lo
            # Nonnegative integer arithmetic for nearest-tick batch arrivals.
            target = (2*i*64*1000*HZ+rate)//(2*rate) if rate else credit
            assert arr==target and admit==max(arr,credit)
            assert admit<=issued<done and (not i or done>ends[-1])
            if label in ('off','cold'):
                assert (admit,issued,done)==tuple(timings[j,[0,2,3]]+lo)
            check(r,queue_ms=(admit-arr)/HZ,service_ms=(done-admit)/HZ,lat_ms=(done-arr)/HZ)
            last_arr.append(arr);ends.append(done);issues.append(issued)
            lat.append(done-arr);queue.append(admit-arr);svc.append(done-admit)
            h = [round(float(r[k])*T_US) for k in ('wait_us','hbm_us')]
            assert min(h)>=0
            overhead.append(h)
        assert ends[-1]==offsets[-1]
        # Independently derived per-block crossing ranks and local page indices.
        evt = [ints(r,'batch idx page block die') for r in ev]
        expected = [(a,b,pid,blk,pid%20000%nd) for a,b,pid,blk in predicted[seed,x,n]]
        assert sorted(evt)==sorted(expected),ident
        prev = defaultdict(int)
        ta = 0
        for r in ev:
            batch,d,t,act,a,z = ints(r,'batch die threshold_tick active start_tick end_tick')
            assert t>=ta and issues[batch]+SENSE<=t<ends[batch]
            assert 0<=act<(19999-d)//nd+1
            assert a>=max(prev[d],t) and a<=max(prev[d],t+SENSE) and z-a==us*T_US
            if t<prev[d]:
                # Another read crossed during the drain. It cannot have
                # started in a previous completed exclusive interval.
                assert t<=prev[d]-us*T_US and a==prev[d]
                counters['extra_crossings_during_drain']+=1
            elif not act:assert t==a
            prev[d]=z
            ta=t
        overhead=np.array(overhead)
        for rep,r in enumerate(p):
            lo = rep*16
            hi = lo+(n if rate else 16)
            slices = np.arange(lo,hi)%32
            assert ends[hi-1]==offsets[rep+1]
            pe = [e for e in ev if lo<=int(e['batch'])<hi]
            remaining = max([0]+[int(e['end_tick'])-offsets[rep+1] for e in ev if int(e['batch'])<hi])
            check(r,rep=rep,reads=io[slices,0].sum(),wire_bytes=io[slices,2].sum(),
                  refreshes=len(pe),max_residual_tick=remaining)
            wall = int(r['wall_tick'])
            assert 0<=float(r['full_ms'])<=wall/HZ and 0<float(r['qd'])<=20000
            idle = wall-fixed[slices].sum()-overhead[lo:hi].sum()
            assert idle>=0 and (rate or idle==0),(ident,rep,idle)
            counters['passes_ending_in_refresh']+=int(remaining>0)
        dur = offsets[-1]/HZ
        values = np.repeat(lat,64)/HZ
        stats = dict(queries=64*n,wall_ms=dur,qps=64000*n/dur,refreshes=len(expected),
                    paused_bank_heads=sum(int(r['paused_bank_heads']) for r in p),
                    mean_ms=values.mean(),p50_ms=np.median(values),p99_ms=np.quantile(values,.99),
                    max_ms=max(values),gt10_pct=np.mean(values>10)*100,wait_us=overhead[:,0].mean()/T_US,
                    hbm_us=overhead[:,1].mean()/T_US,queue_ms=np.mean(queue)/HZ,service_ms=np.mean(svc)/HZ,
                    end_queue_ms=queue[-1]/HZ,final_backlog=sum(t>last_arr[-1] for t in ends))
        check(c,**stats)
        counters.update(cases=1,batches=n,events=len(ev))
        got=(c,b,ev,p)
        assert pooled.setdefault(ident,got)==got
    print('PASS',run,dict(counters))


def combined(pooled):
    groups = defaultdict(list)
    for (label,seed,x,us,rate,nd),data in pooled.items():
        groups[label,x,us,rate,nd].append(data)
    for (label,x,us,rate,nd),parts in sorted(groups.items()):
        count = len(parts)
        t = sum(sum(int(r['wall_tick']) for r in pp) for c,b,e,pp in parts)
        latency = np.repeat([get_tick(r['finish_ms'])-get_tick(r['arrival_ms']) for c,b,e,p in parts for r in b],64)/HZ
        qps = len(latency)*1000*HZ/t
        print(label,x,us,rate,nd,'seeds',count,'qps,mean,p99,>10%',f'{qps:.3f}',
              f'{latency.mean():.6f}',f'{np.percentile(latency,99):.6f}',f'{np.mean(latency>10)*100:.3f}')


if __name__=='__main__':
    p = defaultdict(list)
    with (V/'audit_expected.csv').open() as f:
        for r in csv.DictReader(f):
            p[ints(r,'seed x nb')].append(ints(r,'batch index page block'))
    src=baseline()
    dataset={};pooled={}
    for run in sys.argv[1:] or RUNS:
        verify_run(run,src,p,dataset,pooled)
    combined(pooled)
    if not sys.argv[1:]:
        assert len(pooled)==150
        print('PASS all 151 case rows, including cross-run paired duplicate')
