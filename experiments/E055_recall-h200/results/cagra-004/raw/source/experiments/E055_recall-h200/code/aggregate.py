"""Recompute measured point cloud and threshold selections. Never interpolate QPS."""
from record import *
import numpy as np,csv,collections
from replay import checked
R=E/'results'; ref=ROOT/'experiments/E050_serial-sharing/results'
names=['spann','bang','ivf','fusion','rummy','cagra']
labels=['SPANN','BANG','IVF–RaBitQ','FusionANNS stopping','RUMMY-style','CAGRA-style']
def export(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main(out):
    seen=set();pts=[];anchors=[]
    runs=['clock-bang-002','clock-ivf-001']+[f'clock-l{k}-001' for k in range(4)]+['clock-c1-001','clock-c2-001']
    for run in runs:
        for f in sorted((R/run/'raw').glob('*.meta.json')):
            name=f.name.split('.')[0];assert name not in seen;seen.add(name)
            m=json.loads(checked(f).read_text())
            a=m['method']; src=checked(ROOT/m['input']); assert sha(src)==m['input_sha']
            raw=checked(f.with_name(name+'.json')); stats=json.loads(raw.read_text())
            pre=m['app_us'];sq=m['sq_us']+m['cq_us'];reads=m['device_us'];wall=stats['wall']/3e6
            assert abs(wall-pre-sq-reads)<.04 and stats['rx']==4096*m['pages']
            with np.load(src) as x:
                k='hits' if 'hits' in x else 'hits_q' if 'hits_q' in x else 'hit_counts'
                if k in x:assert x[k].sum()==m['hits10']
            assert m['hits10']/10240==m['recall']
            qps=1024e6/wall
            assert abs(qps-m['qps'])<1e-7 and abs(4000/qps-m['mean_ms'])<1e-7
            grid='extra' if name.startswith('bang_pq224') or run=='clock-c2-001' else 'primary'
            pts.append(dict(method=labels[names.index(a)],point=name,grid=grid,setting=m['config'],
                             hits=m['hits10'],recall_at_10_pct=m['recall']*100,qps=qps,mean_ms=m['mean_ms'],
                             p99_ms=m['p99_ms'],batch=4,in_flight=1,queries=1024,peak_gib=m['bytes']/2**30,
                             rounds=m['rounds'],read_pages=m['pages'],pages_per_query=m['pages']/1024,wire_gbps=stats['rx']/wall/1e3,
                             application_us=pre,queue_us=sq,hbf_us=reads,wall_us=wall,
                             qps_app_plus_20pct=1024e6/(wall+pre*.2),qps_app_minus_20pct=1024e6/(wall-pre*.2),
                             source=m['input'],clock=rel(raw)))
            if name in ['bang_pq128_l077','ivf_p350','fusion_p350','rummy_p300','spann_p35']:
                rr={'bang':'bang','ivf':'ivf','fusion':'ivf','rummy':'base','spann':'spann'}[a]
                orig=checked(ref/f'clock-{rr}-001/raw/{a}_b4_L1.json')
                assert orig.read_bytes()==raw.read_bytes()
                anchors.append(dict(point=name,qps=qps,sha256=sha(orig),previous=rel(orig),current=rel(raw)))
    assert collections.Counter(x['method'] for x in pts)==dict(zip(labels,[23,35,9,9,8,32]))
    assert len(anchors)==5 and len(seen)==116
    pts.sort(key=lambda x:(labels.index(x['method']),x['hits'],x['point']))
    export(out/'points.csv',pts);export(out/'anchors.csv',anchors)
    for grid in ['primary','all']:
        best=[]
        for target in (80,85,90,92,95,96,97,98):
            for label in labels:
                pool=[x for x in pts if x['method']==label and x['hits']*100>=target*10240 and (grid=='all' or x['grid']==grid)]
                if not pool:continue
                p=max(pool,key=lambda row:row['qps'])
                best.append(dict(min_recall_pct=target,**p))
        export(out/f'thresholds_{grid}.csv',best)
        at95=[p for p in best if p['min_recall_pct']==95]
        assert len(at95)==6
        if grid=='all':export(out/'at95.csv',at95)
        for p in at95:print(grid,p['method'],p['point'],round(p['recall_at_10_pct'],4),round(p['qps'],3),round(p['mean_ms'],4))
    for label in labels:
        primary={p['hits'] for p in pts if p['grid']=='primary' and p['method']==label}
        assert len(primary)>=3 and max(primary)>=9728
        print(label,'primary distinct',len(primary),'overall',sum(p['method']==label for p in pts))
if __name__=='__main__':main(Path(sys.argv[1]))
