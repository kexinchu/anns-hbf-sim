"""Derive per-batch target costs, with no fit to measured service QPS."""
import csv,json,math,sys
from statistics import median
from pathlib import Path
from record import E,ROOT,sha
sys.path.insert(0,str(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224'))
from audit import charge,archived,local,table,ticks,HASHES,old

def main(out,producer="device-001"):
    assert __debug__
    assert producer in ('device-001','stable-001')
    d=E/'gpu'/producer
    manifest=json.loads((d/'summary.json').read_text())
    assert manifest['status']=='completed'
    fingerprints={}
    def verified(path,ref):
        fingerprints[str(path.relative_to(ROOT))]=sha(path)
        assert sha(path)==ref
        return table(path)
    raw=verified(d/'cost.csv',manifest['outputs']['cost.csv'])
    trials=verified(d/'trials.csv',manifest['outputs']['trials.csv'])
    score=E/'results/score-003'
    m=json.loads((score/'run.json').read_text())
    assert m['status']=='completed'
    path=score/'raw/return.csv'
    returns=verified(path,m['raw_sha256'][str(path.relative_to(ROOT))])
    route=charge('host-routegemm-002',['split','b'])
    base={int(r['b']):r for r in table(old('design-l2range-001','batches.csv'))
          if r['key'] in ('plain_w16384_0','plain_w16384_1')}
    original=table(local('fees.csv'))
    def select(rows,**keys):
        data=[r for r in rows if int(r['trial'])>=0 and all(r[k]==str(v) for k,v in keys.items())]
        assert sorted(int(r['trial']) for r in data)==[0,1,2]
        return data
    for mode in ('resident','residual'):
        folder=out/mode;folder.mkdir()
        meta=[];bills=[]
        for idx,f in enumerate(original):
            rep,k,j,n=map(int,(f['rep'],f['batch'],f['group'],f['pages']))
            assert idx==32*rep+2*k+j
            a=select(trials,rep=rep,mode='resident')
            assert all(int(t['scalar_waits'])==int(t['scalar_d2h_bytes'])==0 for t in a)
            submit=median(max(0.,int(t['wall_ns'])/1e6-float(t['cuda_ms'])) for t in a)/16
            group=select(raw,rep=rep,batch=k,group=j,mode='resident')
            assert all(int(t['pages'])==n for t in group)
            def project(key):
                return median(int(t[key+'_ns']) for t in group)/1e6*14.56128/67
            ret=select(returns,rep=rep,batch=k)
            assert all(int(t['bytes'])==5120 for t in ret)
            answer=median(float(t['wall_ms']) for t in ret) if j else 0
            setup=submit+.010
            if mode=='residual':
                setup=float(base[16*rep+k]['admit_ms'])
                answer=int(f['post_ticks'])/3e9
            gemm=route['p'+str(rep),str(k)]
            build=project('front');publish=project('publish')
            drain=project('drain');slot=project('slot')
            bill=dict(f,front_ticks=0 if j else ticks(setup+gemm+build),
                      pre_ticks=ticks(drain+slot),post_ticks=ticks(answer),publish_ticks=ticks(publish))
            bills.append(bill)
            meta.append(dict(rep=rep,batch=k,group=j,pages=n,setup_ms=0 if j else setup,
                gemm_ms=0 if j else gemm,build_ms=build,publish_ms=publish,drain_ms=drain,slot_ms=slot,
                return_ms=answer,original_front_ms=int(f['front_ticks'])/3e9,
                original_cq_ms=int(f['pre_ticks'])/3e9,original_return_ms=int(f['post_ticks'])/3e9))
        for records,name in [(meta,'parts.csv'),(bills,'fees.csv')]:
            with (folder/name).open('x',newline='') as h:
                w=csv.DictWriter(h,fieldnames=records[0],lineterminator='\n')
                w.writeheader();w.writerows(records)
        assert len(bills)==64
    (out/'inputs.json').write_text(json.dumps(dict(local=fingerprints,archive=HASHES,
        method=sha(E/'configs/pricing.md'),audit=sha(ROOT/'docs/research/hbf-gpu-ftl-audit-20261224/audit.py')),indent=2))
    print(producer,'verified',len(bills),'groups per policy')
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
