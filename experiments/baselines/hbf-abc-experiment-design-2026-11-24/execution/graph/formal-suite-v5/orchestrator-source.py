"""Parent-coordinated suite; run through ../shared/run_isolated.py on GPU0.

Each subprocess starts a cold model and all-invalid real GPU payload cache.
Source revision and native centroid graph are immutable and reused read-only.
"""
import argparse,json,os,subprocess,sys,time,random,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profiles',action='store_true');p.add_argument('--only',nargs='*',default=[])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).read_bytes();snapshot=a.out/'orchestrator-source.py';snapshot.write_bytes(source);snapshot.chmod(0o444)
    root=Path(__file__).resolve().parent;shared=root.parent/'shared'
    runner=root/'revisions/formal-v5/graph/run.py'
    base=[sys.executable,str(runner),'--offset','4608','--ready','32','--beam','768','--rerank','128',
        '--gt',str(shared/'gt-v3/exact_l2_ids.npy'),'--native-router',str(root/'centroid-cagra-index.bin')]
    specs={'A':['--org','A','--probes','1408','--router-beam','1024','--width','4'],
           'B':['--org','B','--local-steps','16','--width','4'],
           'C':['--org','C','--width','4'],
           'Cw16':['--org','C','--width','16'],
           'Acentroid':['--org','A','--a-router','centroid','--probes','1408','--width','4']}
    jobs=[]
    rng=random.Random(20261124);blocks=[]
    for rep in range(3):
        names=['A','B','C'];rng.shuffle(names);blocks.append(dict(rep=rep,order=names))
        for name in names:jobs.append((f'{name}-rep{rep}',base+specs[name]+['--count','128'],False))
    (a.out/'orchestration.json').write_text(json.dumps(dict(seed=20261124,rep_blocks=blocks,
        orchestrator_sha256=hashlib.sha256(source).hexdigest(),scope='Main A/B/C order shuffled independently within each repetition block; controls and profiles follow.'),indent=2))
    for name in ('Cw16','Acentroid'):jobs.append((name+'-rep0',base+specs[name]+['--count','128'],False))
    # Heavy full event persistence is isolated from every timed repetition.
    for name in ('A','B','C'):jobs.append((name+'-trace32',base+specs[name]+['--count','32','--full-events'],False))
    if a.profiles:
        for name in ('A','B','C','Cw16'):
            profile=a.out/(name+'-profile')
            cmd=['/usr/local/bin/nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
                 '--capture-range=cudaProfilerApi','--capture-range-end=stop','--output',str(profile)]+base+specs[name]+['--count','32']
            jobs.append((name+'-profile',cmd,True))
    rows=[]
    for name,cmd,profile in jobs:
        if a.only and name not in a.only:continue
        cmd=cmd+['--out',str(a.out/name)]
        env=os.environ.copy();env['NVIDIA_TF32_OVERRIDE']='0'
        if profile:env['ANN_CUDA_PROFILE']='1'
        else:env.pop('ANN_CUDA_PROFILE',None)
        launch=dict(name=name,command=cmd,begin_ns=time.time_ns(),source_revision='formal-v5')
        (a.out/(name+'.command.json')).write_text(json.dumps(launch,indent=2))
        with (a.out/(name+'.log')).open('x') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        launch.update(returncode=result.returncode,end_ns=time.time_ns());rows.append(launch)
        (a.out/'jobs.json').write_text(json.dumps(rows,indent=2));print(json.dumps(launch),flush=True)
        if result.returncode:raise SystemExit(result.returncode)
        if profile:
            artifact=a.out/name
            subprocess.run(['/usr/local/bin/nsys','export','--type','sqlite','--output',str(artifact)+'.sqlite',str(artifact)+'.nsys-rep'],check=True)
            subprocess.run([sys.executable,str(shared/'analyze_profile.py'),str(artifact)+'.sqlite',
                '--compute-prefix','GRAPH_COMPUTE:','--out',str(a.out/(name+'-analysis.json'))],check=True)

if __name__=='__main__':main()
