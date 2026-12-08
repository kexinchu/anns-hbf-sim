"""Remote-only complete asset-generation entry; never execute on a workstation."""
from pathlib import Path
import os,sys,platform,socket,subprocess,json,time,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parent;D=ROOT/'hnsw-layout-generalization/data'
host=socket.gethostname()
if not host.lower().split('.')[0].startswith(('cloudsys','kexin-server')):
    raise RuntimeError('This experiment pipeline is permitted only on cloudsys or kexin-server')
import numpy,faiss,h5py
previous=json.loads((R/'remote_pipeline_status.json').read_text()) if '--resume' in sys.argv and (R/'remote_pipeline_status.json').exists() else {}
if previous:assert previous['host']==host,'only resume prior results generated on this same remote host'
completed={s['script'] for s in previous.get('steps',[]) if s.get('returncode')==0}
status={'host':host,'python':sys.executable,'versions':{'python':platform.python_version(),'numpy':numpy.__version__,'faiss':faiss.__version__,'h5py':h5py.__version__},'seeds':{'database_code_training':20261117,'query_calibration':20261118,'fresh_query_selection':20261118},'pid':os.getpid(),'started_unix':time.time(),'steps':previous.get('steps',[]),'assets_ready':False,'resumed_from_pid':previous.get('pid')}
def save():
    p=R/'remote_pipeline_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
def run(script,args=()):
    if script in completed:
        print('REUSE_REMOTE_COMPLETED',script,flush=True);return
    log=R/f'remote_{Path(script).stem}.log'
    if log.exists():log.rename(log.with_name(log.stem+f'_previous_{int(time.time())}.log'))
    step={'script':script,'source_sha256':hashlib.sha256((R/script).read_bytes()).hexdigest(),'log':str(log),'started_unix':time.time()};status['steps'].append(step)
    with log.open('w') as f:
        proc=subprocess.Popen([sys.executable,str(R/script),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'4'})
        step['pid']=proc.pid;status['active_step']=script;save();print('START',script,proc.pid,flush=True)
        code=proc.wait();step['returncode']=code;step['seconds']=time.time()-step['started_unix'];save()
        if code:raise RuntimeError(f'{script} failed with {code}; inspect {log}')
    print('DONE',script,step['seconds'],flush=True)
try:
    assert (D/'base.npy').stat().st_size==512000128
    run('prepare_codes.py')
    expected={'base.npy':512000128,'sift_hnsw_m16.index':656258362,'sift-128-euclidean.hdf5':525128288,'adjacency.npy':128000128}
    for name,size in expected.items():assert (D/name).stat().st_size==size,(name,'incomplete input')
    import numpy as np,h5py
    if not (D/'train4096_queries.npy').exists():
        ids=np.load(D/'train4096_query_ids.npy')
        with h5py.File(D/'sift-128-euclidean.hdf5','r') as f:queries=np.asarray(f['test'],np.float32)
        np.save(D/'train4096_queries.npy',queries[ids])
    assert (ROOT/'hnsw-layout-generalization/train4096_trace.json').stat().st_size==35718195
    assert (R/'prior_local_fresh_query_ids.npy').exists()
    for step in ['build_traces.py','pq_residual_calibration.py','fit_query_calibration.py','export_gated_exact.py','precompute_scores.py','diagnose_predictors.py','diagnose_gates.py','budget.py']:
        run(step)
    status['assets_ready']=True;status['active_step']=None;status['finished_unix']=time.time()
    status['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')}
    save();print('REMOTE ASSETS READY',host,flush=True)
except BaseException as e:
    status['error']=repr(e);status['finished_unix']=time.time();save();raise
