"""Replay measured GPU plans on EventLab; save one receipt per batch and configuration."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("traces",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--policy",nargs="+",required=True)
    p.add_argument("--batches",type=int,nargs="+",required=True)
    p.add_argument("--sense-us",nargs="+",default=["2.72"])
    p.add_argument("--qd",type=int,nargs="+",default=[8])
    p.add_argument("--scheduler",nargs="+",choices=("fifo","bank","longest"),default=["fifo"])
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    binary=a.binary.resolve()
    executable=hashlib.sha256(binary.read_bytes()).hexdigest()
    batch_ids={}
    jobs=[]
    for b in a.batches:
        for policy in a.policy:
            name=f"{policy}-{b}"
            trace=gzip.decompress((a.traces/(name+".txt.gz")).read_bytes())
            info=json.loads((a.traces/(name+".json")).read_text())
            if info["batch"]!=b or info["policy"]!=policy or info["candidates_sha256"]!=batch_ids.setdefault(b,info["candidates_sha256"]):
                raise ValueError("unpaired trace manifest")
            legacy=policy in ("candidate","grouped")
            for sched in (["direct"] if legacy else ["unique-"+s for s in a.scheduler]):
                for sense in a.sense_us:
                    ps=Decimal(sense)*1_000_000
                    if ps!=int(ps) or not 1<=ps<=1_000_000_000:
                        raise ValueError("invalid HBF sense time")
                    for qd in a.qd:
                        jobs.append((info,trace,int(ps),qd,sched))

    def simulate(job):
        info,trace,sense,qd,sched=job
        _,workers,gate,_,gpu=map(int,trace.splitlines()[0].split())
        if (gpu,gate)!=(info["gpu_only_ps"],info["gate_ps"]):
            raise ValueError("timing mismatch")
        sha=hashlib.sha256(trace).hexdigest()
        # QD is a global upper bound, including when fewer landing frames are active.
        actual_qd=min(qd,workers)
        if not 1<=qd<=64:
            raise ValueError("invalid QD")
        def run(lat):
            args=[str(binary),str(lat),str(actual_qd)]
            if sched!="direct":
                args.append(sched)
            key=f"{executable}-{sha}-{lat}-{actual_qd}-{sched}"
            path=a.cache/key
            if path.is_file():
                return tuple(map(int,path.read_text().split()))
            raw=subprocess.run(args,input=trace,capture_output=True)
            if raw.returncode:
                raise RuntimeError(f"{info['policy']} {info['batch']}: {raw.stderr.decode()}")
            values=tuple(map(int,raw.stdout.split()))
            with tempfile.NamedTemporaryFile(dir=a.cache,delete=False) as f:
                f.write(raw.stdout)
            Path(f.name).replace(path)
            return values
        t,n,pk,r,s=run("instant")
        if (t,n,r,s)!=(gpu,info["fills"],0,0):
            raise ValueError("instant-media control failed")
        t,n,pk,r,s=run(sense)
        if t<gpu or r!=64*n or n!=info["fills"] or not 1<=pk<=actual_qd or not 0<=s<=r:
            raise ValueError("invalid HBF receipt")
        return dict(policy=info["policy"],batch=info["batch"],sense_ps=sense,qd=qd,
                    scheduler=sched,image_pages=info["image_pages"],gate_ps=gate,
                    gpu_only_ps=gpu,fills=n,peak_qd=pk,responses_64B=r,senses=s,e2e_ps=t,
                    candidates_sha256=info["candidates_sha256"])
    with ThreadPoolExecutor(a.jobs) as pool:
        rows=list(pool.map(simulate,jobs))
    with a.output.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} completed HBF replays in {a.output}",flush=True)


if __name__=="__main__":
    main()
