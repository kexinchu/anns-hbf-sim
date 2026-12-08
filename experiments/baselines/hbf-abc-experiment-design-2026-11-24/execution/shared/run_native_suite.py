import json,os,subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
out=p/'native-formal-v1';out.mkdir(exist_ok=False)
base=[sys.executable,str(p/'native_cagra.py'),'--start','4608','--batch','32','--r','64','--itopk','512','--width','4']
jobs=[('L3-128',['--mode','L3','--count','128','--repeats','3']),('P3-128',['--mode','P3','--count','128','--repeats','3']),('P3-quality4096',['--mode','P3','--count','4096','--repeats','1'])]
rows=[]
for name,args in jobs:
    cmd=base+args+['--out',str(out/name)]
    with (out/(name+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    rows.append(dict(name=name,command=cmd,returncode=r.returncode))
    (out/'jobs.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows[-1]),flush=True)
    if r.returncode:raise SystemExit(r.returncode)
nsys='/usr/local/bin/nsys';profile=out/'native-profile'
cmd=[nsys,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output',str(profile)]+base+['--mode','P3','--count','32','--repeats','1','--out',str(out/'profile-endpoint')]
env=os.environ.copy();env['ANN_CUDA_PROFILE']='1'
with (out/'profile.log').open('w') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
rows.append(dict(name='profile',command=cmd,returncode=r.returncode));(out/'jobs.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows[-1]),flush=True)
if r.returncode:raise SystemExit(r.returncode)
subprocess.run([nsys,'export','--type','sqlite','--output',str(profile)+'.sqlite',str(profile)+'.nsys-rep'],check=True)
subprocess.run([sys.executable,str(p/'analyze_profile.py'),str(profile)+'.sqlite','--out',str(out/'profile-analysis.json')],check=True)
