"""Recompute pass-level E039 metrics from original clocks. No simulator imports."""
from pathlib import Path
import csv, io, json, math, statistics, sys, hashlib, zipfile
from record import E,ROOT,sha,rel
Q=1024
FREQ=3_000_000_000
N=11559448
RUNS=['matrix-001','residual-001','stable-001']

def make_archive(p):
    with zipfile.ZipFile(p,'x',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        def add(f):z.write(f,rel(f))
        for name in RUNS:
            base=E/'results'/name
            m=json.loads((base/'run.json').read_text())
            assert m['status']=='completed' and m['exit_code']==0
            add(base/'run.json')
            for f,h in m['raw_sha256'].items():
                path=ROOT/f
                if path.name in ('fees.csv','groups.csv','stats.json','inputs.json','receipt.json'):
                    assert sha(path)==h
                    add(path)
        for f in [*E.glob('configs/*.md'),*E.glob('gpu/*-001/cost.csv'),*E.glob('gpu/*-001/trials.csv'),
                  *E.glob('gpu/*-001/summary.json'),*E.glob('results/price*/raw/*/parts.csv'),
                  *E.glob('results/score-00[34]/raw/*.csv'),*E.glob('results/score-00[34]/raw/stats.json'),
                  E/'code/report.py',E/'code/record.py']:
            add(f)

def calculate(z):
    results=[]
    for name in RUNS:
        base=E/'results'/name
        m=json.loads(z.read(rel(base/'run.json')))
        def read(f):
            key=rel(base/'raw'/f)
            b=z.read(key)
            if hashlib.sha256(b).hexdigest()!=m['raw_sha256'][key]:raise ValueError(key)
            return b
        def rows(f):
            return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(read(f).decode()))]
        fees=rows('input/fees.csv')
        policy=json.loads(read('inputs.json'))['mode']
        score='score-004' if policy=='stable' else 'score-003'
        validation=json.loads(z.read(rel(E/'results'/score/'raw/stats.json')))
        assert len(fees)==64 and validation['ordered_keys' if 'ordered_keys' in validation else 'checked_keys']==2*Q*10
        models=[(a,tr) for a in ('plane','bank') for tr in (2,3,4)] if name==RUNS[0] else [('plane',2)]
        for a,tr in models:
            for rep in (0,1):
                tag=f'{a}-{tr}-r{rep}/'
                s=json.loads(read(tag+'stats.json'))
                g=rows(tag+'groups.csv')
                assert len(g)==32 and (s['rep'],s['tr_us'],s['strict'])==(rep,tr,int(a=='bank'))
                assert s['drained'] and s['gpu_sq'] and s['pages']==s['delivered']==s['cq_retired']==N
                assert s['senses']+s['cache_hits']==N and s['rx_ticks']==4096*N
                assert s['peak_qd']<=20000 and s['peak_port']<=128 and s['peak_slots']==2
                assert s['link_busy_ps']==21334*N and s['core_busy_ps']==32000*s['senses']
                lat=[];parts={k:0 for k in ('front','wait','cq','base','contention','post')}
                order=sorted(g,key=lambda x:(x['batch'],x['group']))
                visible=0
                for i,row in enumerate(order):
                    b,j=divmod(i,2);bill=fees[32*rep+i]
                    assert (b,j)==(row['batch'],row['group'])==(bill['batch'],bill['group'])
                    assert bill['pages']==row['pages'] and bill['rep']==rep
                    if j==0:assert row['publish']-row['front']==bill['front_ticks']
                    else:lat.append(row['end']-row['admit'])
                    visible=max(visible,row['publish'],order[i-2]['end'] if i>=2 else 0)+bill['publish_ticks']
                    assert visible<=row['first']<=row['last']<row['ready']<=row['start']
                    assert row['core']==row['start']+bill['pre_ticks']
                    penalty=math.floor((1-bill['free_ticks']/bill['busy_ticks'])*row['overlap']+.5)
                    assert row['done']==row['core']+bill['free_ticks']+penalty and row['end']==row['done']+bill['post_ticks']
                    for key,v in [('front',bill['front_ticks']),('wait',row['wait']),('cq',bill['pre_ticks']),
                                  ('base',bill['free_ticks']),('contention',penalty),('post',bill['post_ticks'])]:parts[key]+=v
                ticks=s['wall_ticks']
                assert ticks==sum(parts.values())==g[-1]['end'] and len(lat)==16
                hits=validation['hits'][rep];peak=validation['peak_bytes']
                results.append(dict(policy=policy,arbitration=a,tr_us=tr,rep=rep,wall_ticks=ticks,
                    qps=Q*1000*FREQ/ticks,mean_ms=statistics.mean(lat)/FREQ,p99_ms=max(lat)/FREQ,
                    budget_slack_us=(Q*1000/38000-ticks/FREQ)*1000,hits=hits,score_peak_bytes=peak,
                    payload_GBs=N*4096*FREQ/ticks/1e6,passes=bool(ticks*38000<=Q*1000*FREQ and
                    sum(lat)<=len(lat)*10*FREQ and hits>=9735 and peak<=7*2**30),
                    **{key+'_ms':v/FREQ for key,v in parts.items()}))
    return results

def main(out,archive=None):
    out.mkdir()
    if not archive:
        archive=out/'ledgers.zip'
        make_archive(archive)
    with zipfile.ZipFile(archive) as z:rows=calculate(z)
    with (out/'summary.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    pooled=[]
    for x,y in zip(rows[::2],rows[1::2],strict=True):
        assert all(x[k]==y[k] for k in ('arbitration','tr_us','policy'))
        v=2*Q*1000*FREQ/(x['wall_ticks']+y['wall_ticks'])
        pooled.append(dict(policy=x['policy'],arbitration=x['arbitration'],tr=x['tr_us'],
                           pooled_qps=v,both_pass=x['passes'] and y['passes']))
        print(x['policy'],x['arbitration'],x['tr_us'],*[round(r['qps'],3) for r in (x,y)],round(v,3),
              'mean',*[round(r['mean_ms'],3) for r in (x,y)],'p99',*[round(r['p99_ms'],3) for r in (x,y)])
    (out/'pooled.json').write_text(json.dumps(dict(sha256=sha(archive),cases=pooled),indent=2))
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    main(*map(Path,sys.argv[1:]))
