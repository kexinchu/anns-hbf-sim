import socket,time,json,threading,subprocess,os
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
exec((P/'benchmark.py').read_text().split('sources={}')[0])
O=P/'copy_repair';O.mkdir(exist_ok=True)
monitor=[];stop=threading.Event()
def sample():
 while not stop.is_set():
  monitor.append(dict(time=time.time(),output=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],capture_output=True,text=True).stdout));stop.wait(.5)
thread=threading.Thread(target=sample,daemon=True);thread.start()
TOTAL=1953125;hostpages=m.host[:10000000].view('u1').reshape(TOTAL,4096)
copy=cp.RawKernel(r'''extern "C" __global__ void scatter_pages(const unsigned*s,unsigned*d,const unsigned*pages,int n){int p=blockIdx.x;if(p<n)for(int j=threadIdx.x;j<1024;j+=blockDim.x)d[(unsigned long long)pages[p]*1024+j]=s[(unsigned long long)p*1024+j];}''','scatter_pages')
for filename in json.loads((P/'copy_repair_scope.json').read_text())['files']:
 plan=json.loads((P/'traces'/filename).read_text());B=plan['B'];start=plan['start']
 for gi,g in enumerate(plan['groups']):
  pp=np.fromfile(P/f'traces/pages_B{B}_{start}_g{gi}.bin',dtype='u4')
  for ch in g['chunks']:
   pages=pp[ch['begin']:ch['end']];n=len(pages);src=landing[0][:n*4096];src.set(hostpages[pages].reshape(-1));dd=cp.asarray(pages);copy((n,),(256,),(src.view('u4'),m.X.view('u4'),dd,n));cp.cuda.get_current_stream().synchronize();times=[]
   for _ in range(3):
    a=cp.cuda.Event();z=cp.cuda.Event();a.record();copy((n,),(256,),(src.view('u4'),m.X.view('u4'),dd,n));z.record();z.synchronize();times.append(float(cp.cuda.get_elapsed_time(a,z)))
   ch['copy_ms']=float(np.median(times))
 (O/filename).write_text(json.dumps(plan));print('REPAIRED',filename,flush=True)
# Repeat page-planning and persistent landing under the same monitor.
s=(P/'landing_and_plan.py').read_text();s='out=[]'+s.split('out=[]',1)[1];s=s.replace("(P/'plan_landing.json')","(O/'plan_landing.json')");exec(s)
stop.set();thread.join();(O/'gpu_monitor.json').write_text(json.dumps(monitor))
target='GPU-474505f8-4b3d-0ba7-65de-8014425baee0';foreign=[x for x in monitor if any(line.split(',')[0].strip()==target and line.split(',')[1].strip()!=str(os.getpid()) for line in x['output'].splitlines() if ',' in line)]
(O/'audit.json').write_text(json.dumps(dict(pid=os.getpid(),passed=not foreign,foreign=foreign)));assert not foreign
(O/'complete.json').write_text(json.dumps(dict(complete=True)));print('REPAIR COMPLETE',flush=True)
