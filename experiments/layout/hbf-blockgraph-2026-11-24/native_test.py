import json,sys,numpy as np
import native as s
sys.path.insert(0,'/home/kec23008/hbf-gemm-sense-2026-11-23')
from model import Bank
s.run(s.q[:8]);rows=[];aa=[]
for lo in range(512,4608,64):
 a,z=s.run(s.q[lo:lo+64],2048,1024,2);z['start']=lo;z['recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,s.gt[lo:lo+64])]))
 pp=np.array(z.pop('pages'),'u4');bank=Bank(512,12.,3e12);io=bank.wait(bank.submit(pp,0));stats=bank.stats();bank.close();z['hbf_model']=dict(banks=512,sense_us=12,bandwidth_Bps=3e12,senses=int(stats[1]),bank_hits=int(stats[2]),service_ms=io,phase_serial_gpu_io_ms=io+z['gpu_compute_ms'],scope='Model only: resident graph and codes; one raw fetch phase')
 z['charged_cpu_bytes']=len(a)*1024*400+40000000;assert z['gpu_bytes']+z['charged_cpu_bytes']<2*1024**3
 np.savez_compressed(s.P/f'trace_native_{lo}.npz',pages=pp);rows.append(z);aa.append(a);(s.P/'test_native.json').write_text(json.dumps(rows));np.save(s.P/'answers_native.npy',np.concatenate(aa));print(lo,z['recall'],z['miss_pages'],flush=True)
print('COMPLETE',flush=True)
