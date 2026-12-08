import socket,time,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
P=Path(__file__).resolve().parent
assert json.loads((P/'gpu_complete.json').read_text())['complete']
exec((P/'benchmark.py').read_text().split('sources={}')[0])
TOTAL=1953125;hostpages=m.host[:10000000].view('u1').reshape(TOTAL,4096)
copy=cp.RawKernel(r'''extern "C" __global__ void scatter_pages(const unsigned*s,unsigned*d,const unsigned*pages,int n){int p=blockIdx.x;if(p<n)for(int j=threadIdx.x;j<1024;j+=blockDim.x)d[(unsigned long long)pages[p]*1024+j]=s[(unsigned long long)p*1024+j];}''','scatter_pages')
out=[]
for B in [64,128,256,512,1024,2048,4096]:
 cache=np.zeros(TOTAL,bool)
 for start in range(0,4096,B):
  route=np.load(P/f'traces/routes_B{B}_{start}.npy');counts=cp.asarray(np.bincount(route.ravel(),minlength=4096).astype('i4'));plan=json.loads((P/f'traces/plan_B{B}_{start}.json').read_text());stats={}
  for mode in ['cold','persistent']:
   times=[]
   for rep in range(3):
    begin=time.perf_counter_ns();ls=np.flatnonzero(counts.get());seen=cache.copy() if mode=='persistent' else np.zeros(TOTAL,bool);ids=[];dev=[]
    for group in plan['groups']:
     mask=np.zeros(TOTAL,bool)
     for li in ls[(ls>=group['lo'])&(ls<group['hi'])]:
      a=int(m.offsets[li])*800//4096;z=(int(m.offsets[li]+m.sizes[li])*800+4095)//4096;mask[a:z]=True
     pp=np.flatnonzero(mask&~seen).astype('u4');seen|=mask;ids.append(pp);dev.append(cp.asarray(pp))
    cp.cuda.get_current_stream().synchronize();times.append((time.perf_counter_ns()-begin)/1e6)
   stats[mode+'_plan_ms']=float(np.median(times))
   for gi,pp in enumerate(ids):
    expected=np.fromfile(P/f"traces/{'pages' if mode=='cold' else 'new'}_B{B}_{start}_g{gi}.bin",dtype='u4');assert np.array_equal(pp,expected)
  warm=[]
  for gi,pp in enumerate(ids):
   chunks=[]
   for off in range(0,len(pp),65536):
    pages=pp[off:off+65536];n=len(pages);src=landing[0][:n*4096];src.set(hostpages[pages].reshape(-1));dd=cp.asarray(pages);copy((n,),(256,),(src.view('u4'),m.X.view('u4'),dd,n));cp.cuda.get_current_stream().synchronize();times=[]
    for _ in range(3):
     a=cp.cuda.Event();z=cp.cuda.Event();a.record();copy((n,),(256,),(src.view('u4'),m.X.view('u4'),dd,n));z.record();z.synchronize();times.append(float(cp.cuda.get_elapsed_time(a,z)))
    chunks.append(dict(begin=off,end=off+n,copy_ms=float(np.median(times))))
   warm.append(chunks)
  cache=seen;out.append(dict(B=B,start=start,**stats,warm_chunks=warm))
 print('PLAN_WARM',B,flush=True)
(P/'plan_landing.json').write_text(json.dumps(out));print('PLAN AND LANDING COMPLETE',flush=True)
