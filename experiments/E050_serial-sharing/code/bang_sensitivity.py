"""Replace only the serial native APP vector. No changes to observed SG3 service."""
from pathlib import Path
import numpy as np
import json,csv,hashlib,sys
from functools import lru_cache

E47=Path('experiments/E047_h200-comparison/results/graph-sensitivity-001/raw')
E50=Path('experiments/E050_serial-sharing/results')
SIZES=(128,256,320,384,448,512,1024)
manifest={}

@lru_cache(None)
def ledger(root):
    f=root.parent/'run.json'
    m=json.loads(f.read_text())
    assert m['status']=='completed'
    manifest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    return m['raw_sha256']

def check(f,root):
    with f.open('rb') as stream:
        actual=hashlib.file_digest(stream,'sha256').hexdigest()
    assert actual==ledger(root)[str(f)]
    manifest[str(f)]=actual
    return f

def save(file,rows):
    with file.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main(out,clock):
    selected={(int(r['B']),int(r['rep'])):int(r['chosen'])
              for r in csv.DictReader(check(E47/'runs.csv',E47).open())}
    runs=[]
    for lvl in ('L0','L1'):
        for b in SIZES:
            key=f'bang_b{b}_{lvl}'
            h=json.loads(check(clock/(key+'.meta.json'),clock).read_text())
            d=json.loads(check(clock/(key+'.json'),clock).read_text())
            assert 0<=d['wall']-d['nominal']-d['live_time']<=2*h['rounds'] and d['nominal']==d['gpu']
            assert h['vram']<=7*2**30 and h['npages']==d['pages']
            trace=Path(h['source'])
            with np.load(check(trace,trace.parents[1])) as z:
                app=z['raw_batch_us'];planner=np.bincount(z['batch'],z['planner_us'])
                useful=z['useful_bytes']
                np.testing.assert_allclose(np.bincount(z['batch'],z['pre_us']+z['post_us']),app+planner)
            original=np.diff(d['batches'],axis=1).ravel()/3e6
            assert np.all(original-app-planner>0) and abs(original.sum()*3e6-d['wall'])<.01
            fixed=original-app
            assert abs(fixed.sum()-h['sq_us']-h['cq_us']-h['planner_us']-d['live_time']/3e6)<4*h['rounds']/3e6
            for rep in range(3):
                old=E47/f'bang_b{b}_r{rep}'/f'bang_b{b}.npz'
                with np.load(check(old,E47)) as v:
                    np.testing.assert_array_equal(v['useful_bytes'],useful)
                    assert v['recall']==h['recall']
                    def stage(tag):
                        return np.maximum(v[tag+'_us'],v[tag+'_host_us']+v[tag+'_bytes']/4.8e6)
                    alt=np.bincount(v['batch'],stage('pre')+stage('overlap')+stage('post'))
                    if lvl=='L1':
                        with np.load(trace) as z:
                            for field in ('pages','cuts','batch'):
                                np.testing.assert_array_equal(v[field],z[field])
                if selected[b,rep]:
                    np.testing.assert_allclose(alt,app,rtol=1e-13)
                duration=fixed+alt
                wall=duration.sum()
                q=np.repeat(duration,b)[:1024]/1000
                row=dict(level=lvl,B=b,rep=rep,primary=selected[b,rep],app_us=alt.sum(),
                    fixed_us=fixed.sum(),qps=1024e6/wall,mean_ms=q.mean(),
                    full_mean_ms=duration[:1024//b].mean()/1000,p99_ms=np.quantile(q,.99,method='higher'),
                    useful_GBs=useful.sum()/wall/1e3,any_pct=d['wire_any_ps']/wall/1e4)
                if selected[b,rep]:
                    assert abs(row['qps']-1024*3e12/d['wall'])<1.e-7
                runs.append(row)
    save(out/'runs.csv',runs)
    winners=[]
    for lvl in ('L0','L1'):
        for scenario in ('main','rep0','rep1','rep2'):
            for policy in ('mean','full_fit'):
                eligible=[r for r in runs if r['level']==lvl and (r['primary'] if scenario=='main' else r['rep']==int(scenario[-1]))
                          and r['mean_ms']<=10 and (policy=='mean' or r['full_mean_ms']<=10)]
                best=max(eligible,key=lambda r:r['qps'])
                winners.append(dict(policy=policy,scenario=scenario,**best))
                print(lvl,scenario,policy,best['B'],*(round(best[k],3) for k in ('qps','mean_ms','full_mean_ms')))
    save(out/'winners.csv',winners)
    (out/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
