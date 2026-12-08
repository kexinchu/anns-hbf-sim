from pathlib import Path
import socket,json,csv,hashlib
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'multiquery';I=R/'gpu_measurements/inputs';groups={}
for z in csv.DictReader(open(D/'staging_gpu_times.csv')):
 if int(z['round'])>=4:groups.setdefault((z['cache'],z['kind'],z['batch']),[]).append(z)
result={'scope':'actual GPUkernel compact resident/upper vector gather to perquery32x128float staging; copy and fusedcopy+exact; completebatchdispatch duration, not perquery divided duration','warmup_rounds_excluded_per_case':4,'raw_startup_measurements_retained':True,'read_bytes_per_task':16384,'write_bytes_per_task':16384,'services':{},'diagnostics':{},'mechanism_warning':'Copy kernel usesGPU, not measuredindependentDMA. Scheduling as separatecopyserver overlappingGPU is architectural sensitivity. Fusedcopy+exact requires source input retention until execution and cannot make earlierarrival staging free. Copy completion must gate staging-ready and exact; sharedLRU eviction cannot destroy queued copy input.','source_sha256':hashlib.sha256((R/'staging_gpu_benchmark.cu').read_bytes()).hexdigest()}
for (cache,kind,b),zs in groups.items():
 a=np.array([float(z['event_us']) for z in zs]);h=np.array([float(z['host_wall_us']) for z in zs]);v={'event_mean_us':float(a.mean()),'event_p50_us':float(np.median(a)),'event_p95_us':float(np.quantile(a,.95)),'host_mean_us':float(h.mean()),'payload_read_write_GBps':float(int(b)*32768/a.mean()/1000)};result['diagnostics'].setdefault(cache,{}).setdefault(kind,{})[b]=v
for kind in ['copy','copy_exact']:result['services'][kind]={'duration_us_by_batch':{b:v['event_mean_us'] for b,v in result['diagnostics']['warm'][kind].items()},'p95_us_by_batch':{b:v['event_p95_us'] for b,v in result['diagnostics']['warm'][kind].items()}}
src=np.fromfile(I/'compact_raw16.bin',np.float32).reshape(-1,128);q=np.fromfile(I/'queries.bin',np.float32).reshape(-1,128);stage=np.fromfile(D/'staging_output.bin',np.float32).reshape(32,32,128);dist=np.fromfile(D/'staging_distance.bin',np.float32).reshape(32,32);err=0.;de=0.
for b in range(32):
 slots=((127*32+b)*1009+np.arange(32)*7919)%len(src);truth=src[slots];err=max(err,float(np.max(np.abs(truth-stage[b]))));truthd=((truth-q[(127*32+b)%256])**2).sum(axis=1);de=max(de,float(np.max(np.abs(truthd-dist[b]))))
assert err==0 and de==0,(err,de)
result['parity']={'vectors':1024,'copy_max_abs_error':err,'exact_max_abs_error':de};(D/'staging_gpu_service_profile.json').write_text(json.dumps(result,indent=2));print(result['services']);print('parity',result['parity']);print('SHA256',hashlib.sha256((D/'staging_gpu_service_profile.json').read_bytes()).hexdigest())
