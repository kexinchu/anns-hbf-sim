"""Recompute window metrics and a dependency-free vector figure from the frozen manifest."""
import csv, json, sys
from pathlib import Path
from matrix import ROOT,E,sha

def write(path, records):
    with path.open('x',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)

def analyze(rid):
    run = E/'results'/rid
    manifest = json.loads((run/'run.json').read_text())
    assert manifest['status']=='completed' and len(manifest['cases'])==30
    for relative,digest in manifest['raw_sha256'].items():
        assert sha(ROOT/relative)==digest, relative
    out = E/'analysis'/rid
    out.mkdir()
    windows, estimates = [], {}
    for arm,tr,rep in manifest['cases']:
        key=f'{arm}-t{tr}'
        d=run/'raw'/f'{key}-r{rep}'
        s=json.loads((d/'stats.json').read_text())
        with (d/'groups.csv').open() as f:
            batches=[int(g['end'])-int(g['admit']) for g in csv.DictReader(f) if int(g['group'])==1]
        assert len(batches)==16 and s['pages']==s['delivered']==s['cq_retired']==11559448
        assert s['drained'] and s['cache_hits']==0 and s['senses']==s['pages']
        assert s['gpu_sq'] and not s['live_bridge'] and s['core_busy_ps']==s['pages']*32000
        ticks=s['wall_ticks']
        w=dict(case=key,rep=rep,wall_ticks=ticks,qps=1024*3e12/ticks,mean_ms=sum(batches)/16/3e9,
               max_ms=max(batches)/3e9,returned_TBps=s['pages']*4096*3/ticks,
               passes_39k=ticks*39000<=1024*3*10**12,passes_38k=ticks*38000<=1024*3*10**12,
               mean_le_10ms=sum(batches)<=16*10*3*10**9,
               stats_sha256=sha(d/'stats.json'),groups_sha256=sha(d/'groups.csv'))
        windows.append(w)
        estimates.setdefault(key,[]).append(w)
    pairs=[]
    for key,(a,b) in sorted(estimates.items()):
        assert [a['rep'],b['rep']]==[0,1]
        ticks=a['wall_ticks']+b['wall_ticks']
        pairs.append(dict(case=key,r0_qps=a['qps'],r1_qps=b['qps'],pooled_qps=2048*3e12/ticks,
            mean_ms=(a['mean_ms']+b['mean_ms'])/2,peak_batch_ms=max(a['max_ms'],b['max_ms']),
            returned_TBps=2*11559448*4096*3/ticks,passes_39k=all(x['passes_39k'] and x['mean_le_10ms'] for x in (a,b)),
            passes_38k=all(x['passes_38k'] and x['mean_le_10ms'] for x in (a,b))))
    assert len(pairs)==15
    write(out/'windows.csv',windows)
    write(out/'summary.csv',pairs)
    draw(out,{p['case']: p['pooled_qps'] for p in pairs})
    for p in pairs:
        print(p['case'],*(round(p[k],4) for k in ('pooled_qps','mean_ms','returned_TBps')))

def draw(out,q):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 454" width="980" height="454">',
         '<title>LAION-30M, E061. Simulated QPS for two 1,024-query passes.</title>',
         '<rect width="980" height="454" fill="white"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#163346">']
    def text(x,y,t,size=15,**kw):
        options=' '.join(f'{k.replace("_","-")}="{v}"' for k,v in kw.items())
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" {options}>{t}</text>')
    text(28,38,'Only the 8-way, 2 µs point clears 39k in the sensitivity grid',24,font_weight=700)
    text(28,67,'LAION-30M  /  B64, W2  /  ordinary list order  /  2 × 1,024 queries  /  pooled simulated QPS',15)
    text(28,117,'Per bank',15,font_weight=700)
    for t in (2,3,4):
        text(180+118*(t-2),117,f'{t} µs',16,text_anchor='middle',font_weight=700)
    for i,p in enumerate((8,4,2,1)):
        y=136+57*i
        text(28,y+31,'1  strict' if p==1 else f'{p} ways',16)
        for j,t in enumerate((2,3,4)):
            x=124+118*j
            v=q[f'p{p}-t{t}']
            color=('#026857' if v>=39000 else '#add2dd' if v>=30000 else '#cde4ec' if v>=20000 else '#e0edf2' if v>=10000 else '#eff5f7')
            svg.append(f'<rect x="{x}" y="{y}" width="112" height="51" fill="{color}"/>')
            text(x+56,y+32,f'{v:,.0f}',18,text_anchor='middle',font_weight=700,fill='white' if v>=39000 else '#163346')
    text(520,117,'Matched 2 µs controls',16,font_weight=700)
    for i,(case,label) in enumerate([('p8','8 ways, release after sense'),('conservative','8 ways, release after Core'),('legacy','E039 replay'),('multi','One multi-plane command per die')]):
        y=136+57*i
        v=q[case+'-t2']
        text(520,y+19,label)
        text(951,y+19,f'{v:,.0f}',16,text_anchor='end',font_weight=700)
        svg.append(f'<rect x="520" y="{y+30}" width="{v/100:.2f}" height="10" fill="{"#026857" if i==0 else "#739baa"}"/>')
    svg.append('<path d="M28 383H951" stroke="#b6cbd4"/>')
    text(28,410,'One way holds the bank until Core returns. With 2, 4 or 8 ways, the next sense can start when sensing ends.',14)
    text(28,434,'Fixed GPU fees and read-only SQ. These estimates exclude background maintenance and hardware calibration.',14)
    svg.append('</g></svg>')
    (out/'sensitivity.svg').write_text('\n'.join(svg)+'\n')
if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions required')
    analyze(sys.argv[1])
