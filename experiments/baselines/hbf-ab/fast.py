from pathlib import Path
import os,subprocess,time,re,json,statistics
import numpy as np
from gpu_gate import matrix
R=Path('/home/kec23008/hbf-anns-gate1-20261112');O=Path.cwd()
s=(R/'pipeline_ssd.cpp').read_text()
s=s.replace('int sent=0,done=0,active=0;', 'int sent=0,done=0,active=0;')
needle='w.sub[i]=now();iocb* ptr'
assert needle in s
s=s.replace(needle,'static std::mutex pace_mu; static double next_read=0; static double rate_limit=atof(getenv("PAGE_RATE")); if(rate_limit>0){double slot;{std::lock_guard<std::mutex> lock(pace_mu);slot=std::max(now(),next_read);next_read=slot+1./rate_limit;}until(slot);} w.sub[i]=now();iocb* ptr')
s='#include <sys/mman.h>\n'+s
s=s.replace('Cache cache(cachebytes);','int mf=open(argv[6],O_RDONLY); size_t bytes=4096000000ull; char* mem=(char*)mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,mf,0);require(mem!=MAP_FAILED,"mmap");volatile unsigned char acc=0;for(size_t off=0;off<bytes;off+=4096)acc^=mem[off]; Cache cache(cachebytes);')
s=s.replace('if(cache.get(w.pages_id[i],w.pages+i*4096))','if((memcpy(w.pages+i*4096,mem+w.pages_id[i]*4096,4096),true))')
s=s.replace('nvtxRangePush("SearchKernel");','require(isearch(handle,queries.data(),B,R,probes,mode,ids.data(),distances.data())==0,"warmup"); nvtxRangePush("SearchKernel");')
(O/'fast.cpp').write_text(s)
subprocess.run(['g++-12','-O3','-std=c++17','-pthread','-I/usr/local/cuda-12.9/include','fast.cpp','-laio','-ldl','-o','fast'],check=True)
D=Path('/mnt/nvme-pg/gc-anns-kec23008/ordinary-baselines-20261105/data')
q=matrix(D/'test.fbin');x=matrix(D/'train.fbin');gt=matrix(D/'test-gt.bin','<u4')
kth=((x[gt[:,9]].astype(float)-q)**2).sum(1);out=[]
for rep in range(5):
 for cap in [-1]:
  for bits,w in ([(4,32),(7,16)] if rep%2==0 else [(7,16),(4,32)]):
   tag=f'{rep}-{cap}-{bits}'
   cmd=[str(O/'fast'),'rabitq',str(R.parent/'anns-gpu-strong-20261106/libcuvs_bridge.so'),str(R/f'rabitq{bits}.cuvs'),'-',str(D/'test.fbin'),str(D.parent/'exact.f32'),str(w),'128','4','256','0','0','1024','0','128','256',str(O/tag),'-']
   p=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,PAGE_RATE=str(cap),CUDA_VISIBLE_DEVICES='1'),timeout=120)
   if p.returncode:raise RuntimeError(p.stderr)
   ids=matrix(str(O/tag)+'_ids.bin','<i4')
   rec=(((x[ids].astype(float)-q[:,None,:])**2).sum(2)<=kth[:,None]+1e-10).mean()
   v={k:float(a) for k,a in re.findall(r'(\w+)=([\d.]+)',p.stdout.split('GPU_SCAN_RESULT')[-1])}
   v.update(rep=rep,cap=cap,bits=bits,recall=float(rec));out.append(v)
   (O/'fast-results.json').write_text(json.dumps(out,indent=2));print(tag,v['qps'],rec,flush=True)
