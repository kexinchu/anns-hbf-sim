"""Actual full-index functional quality only; never GPU/model throughput."""
import argparse,json,time
from pathlib import Path
import numpy as np
from assets import Assets
from engine import Engine
from check_cpu import drive

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='/home/kec23008');p.add_argument('--org',choices=list('ABC'),required=True)
    p.add_argument('--offset',type=int,default=0);p.add_argument('--count',type=int,default=512)
    p.add_argument('--beam',type=int,default=768);p.add_argument('--width',type=int,default=4);p.add_argument('--rerank',type=int,default=128)
    p.add_argument('--local-steps',type=int,default=16);p.add_argument('--probes',type=int,default=512);p.add_argument('--router',type=Path)
    p.add_argument('--gt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assets=Assets(a.root,a.router);engine=Engine(assets,'cpu',a.beam,a.width,a.rerank,a.probes,a.local_steps)
    gt=np.load(a.gt,mmap_mode='r');answers=[];distances=[];metrics=[];start=time.perf_counter()
    for qid in range(a.offset,a.offset+a.count):
        t=time.perf_counter();answer,trace=drive(engine,np.asarray(assets.queries[qid]).copy(),a.org)
        answers.append(answer['ids']);distances.append(answer['distances'])
        metrics.append(dict(query=qid,wall_s=time.perf_counter()-t,expanded=answer.get('expanded'),
            reads=len(trace),objects=sum(len(ids) for kind,ids,reason in trace),
            payload_bytes=sum(len(ids)*dict(raw=assets.d*4,codes=assets.codes.shape[1],adj=(assets.degree+1)*4,
                region=assets.codes.shape[1]+(assets.degree+1)*4)[kind] for kind,ids,reason in trace),
            recall=len(set(answer['ids'])&set(gt[qid,:10]))/10))
        engine.phases.clear()  # correctness-only; phase IDs are local to each query
        if len(answers)%32==0 or len(answers)==a.count:
            np.save(a.out/'answers.npy',np.asarray(answers));np.save(a.out/'distances.npy',np.asarray(distances))
            summary=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},completed=len(answers),
                full_corpus=True,actual_gpu_measurement=False,hbf_measurement=False,
                recall_at_10=float(np.mean([m['recall'] for m in metrics])),host_cpu_seconds=time.perf_counter()-start,
                metrics=metrics,scope='CPU functional quality only, not GPU or HBF throughput')
            (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps({k:v for k,v in summary.items() if k not in ('metrics','config')}),flush=True)

if __name__=='__main__':main()
