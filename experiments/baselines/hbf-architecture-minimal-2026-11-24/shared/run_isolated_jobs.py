"""Final host-state-matched controls and explicitly artificial rate experiment."""
import json,os,subprocess,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent;root=p.parent
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',OMP_WAIT_POLICY='PASSIVE',LD_LIBRARY_PATH='/home/kec23008/miniconda3/envs/gpu-anns/lib')
python='/home/kec23008/miniconda3/envs/gpu-anns/bin/python'
selected=p/'cagra-candidates-v2/selected.json'
sel=json.loads(selected.read_text());r128=json.loads(selected.read_text());r128['R']=128;r128['selection']='fixed higher-quality robustness control; R128 qualified in the original tune table; not retuned on evaluation queries'
(p/'cagra_quality128.json').write_text(json.dumps(r128,indent=2)+'\n')
(p/'isolated_frozen.json').write_text(json.dumps(dict(selected=sel,refine='fused',changed_from_previous='uniform readonly host prefault plus 128MiB measured-workspace reserve; no change to candidate/quality selection',source_sha256=hashlib.sha256((p/'cagra_endpoint.py').read_bytes()).hexdigest(),gate_sha256=hashlib.sha256((p/'rate_limited_store.py').read_bytes()).hexdigest(),rate_scope='executed artificial serial service on issued chunks; not HBF'),indent=2)+'\n')
base=[python,str(p/'cagra_endpoint.py'),'--index',str(p/'cagra-native-vpq256/index.bin'),'--candidate-root',str(p/'cagra-candidates-v2'),'--refine','fused']
variants=[('trained',selected,'trained',0),('no_device_cache',selected,'none',0),('rate500MBps',selected,'trained',500000000),('qualityR128',p/'cagra_quality128.json','trained',0)]
for name,selection,cache,rate in variants:
    dest=p/('isolated_'+name);cmd=base+['--selected',str(selection),'--out',str(dest),'--start','512','--count','4096','--repeats','3','--cache',cache,'--visible-bytes-per-second',str(rate)]
    print('RUN',name,flush=True)
    with (p/('isolated_'+name+'.log')).open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    summary=json.loads((dest/'summary.json').read_text());assert all(x['quality']['recall']>=.96 for x in summary),'quality failed'
    print(json.dumps(dict(case=name,summary=summary)),flush=True)
profile_env=dict(env,ANN_CUDA_PROFILE='1',NVIDIA_TF32_OVERRIDE='0')
nsys='/usr/local/bin/nsys';common=[nsys,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop']
profile_jobs=[('cagra',base+['--selected',str(selected),'--out',str(p/'isolated_profile_cagra_endpoint'),'--start','512','--count','128','--repeats','1','--cache','trained']),('raw_scan',[python,str(root/'c/raw_bench.py'),'--shared',str(root/'a/shared/pq64'),'--rank',str(root/'c/rank-direct1280.npy'),'--nprobe','1280','--kernel','sgemm','--start','512','--count','128','--batch','128','--repeats','1','--reserve-mib','384','--out',str(p/'isolated_profile_raw_endpoint')])]
for name,cmd in profile_jobs:
    print('PROFILE',name,flush=True)
    with (p/('isolated_profile_'+name+'.log')).open('w') as f:
        rc=subprocess.run(common+['-o',str(p/('isolated_profile_'+name))]+cmd,env=profile_env,stdout=f,stderr=subprocess.STDOUT).returncode
    print(json.dumps(dict(profile=name,returncode=rc,artifact_exists=(p/('isolated_profile_'+name+'.nsys-rep')).exists())),flush=True)
print('VERIFIED_SUITE_DONE',flush=True)
