"""Read-only real-data numerical/output audit; optional fixed-route A CPU run."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from assets import Assets
from engine import Engine
from check_cpu import drive

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu-out',type=Path,required=True);p.add_argument('--cpu-out',type=Path)
    p.add_argument('--root',default='/home/kec23008');p.add_argument('--a-fixed-route',type=int,default=0);a=p.parse_args()
    summary=json.loads((a.gpu_out/'summary.json').read_text());cfg=summary['config'];base=Assets(a.root)
    ids=np.load(a.gpu_out/'answers.npy');dd=np.load(a.gpu_out/'distances.npy');off=cfg['offset']
    q=np.asarray(base.queries[off:off+len(ids)],np.float64)
    true=np.sum((base.raw[ids].astype(np.float64)-q[:,None,:])**2,axis=2)
    assert np.allclose(dd,true,atol=3e-6,rtol=3e-6)
    result=dict(queries=len(ids),final_FP32_vs_direct_FP64_max_absolute_error=float(np.max(np.abs(dd-true))),
        final_distances_pass=True,summary_source_sha256=summary.get('source_sha256'),
        CPU_audit_source_sha256={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ('audit_outputs.py','engine.py','assets.py','check_cpu.py')})
    if a.cpu_out:
        cpu_cfg=json.loads((a.cpu_out/'summary.json').read_text())['config']
        cpu_start=int(cpu_cfg.get('offset',0));lo=off-cpu_start
        if lo<0:raise ValueError('GPU query range precedes CPU reference')
        cpu=np.load(a.cpu_out/'answers.npy')[lo:lo+len(ids)]
        assert len(cpu)==len(ids),'CPU reference does not cover GPU query range'
        result.update(CPU_GPU_ordered_top10_equal=bool(np.array_equal(ids,cpu)),
            CPU_GPU_set_mismatch_queries=int(sum(set(x)!=set(y) for x,y in zip(ids,cpu))))
    if a.a_fixed_route:
        routes=np.load(a.gpu_out/'routes.npy');rows=[]
        for j in range(min(a.a_fixed_route,len(ids))):
            e=Engine(base,'cpu',beam=cfg['beam'],width=cfg['width'],rerank=cfg['rerank'],probes=cfg['probes'])
            e.window_routes=[routes[j]];t=time.perf_counter();res,tr=drive(e,np.asarray(base.queries[off+j]),'A')
            assert np.array_equal(ids[j],res['ids']),(ids[j],res['ids'])
            cdist=np.sum((base.centers.astype(np.float64)-q[j])**2,axis=1)
            nearest=np.argsort(cdist,kind='stable')[:cfg['probes']]
            rows.append(dict(query=off+j,CPU_same_actual_route_ordered_top10_equal=True,CPU_seconds=time.perf_counter()-t,
                graph_route_exact_centroid_top_probes_overlap=len(set(nearest)&set(routes[j]))/len(nearest)))
        result['A_fixed_route_CPU_checks']=rows
    (a.gpu_out/'independent-output-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
