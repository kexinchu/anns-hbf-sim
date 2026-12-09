"""C5 pre-registered pointer-chain probe. Never fits a timing parameter.
Default is development. Blind execution requires explicit source lock and free GPU.
"""
import argparse,json,pathlib,hashlib,os,subprocess,random

def source(ilp,policy):
 decl=';'.join(f'unsigned r{j}=((threadIdx.x/32)*{ilp}+{j})*97u%nodes' for j in range(ilp))+';'
 pointers=';'.join(f'const unsigned*p{j}=base+(unsigned long long)r{j}*32+threadIdx.x%32' for j in range(ilp))+';'
 loads=' '.join(f'ld.global.{policy}.u32 %{j}, [%{ilp+j}];' for j in range(ilp))
 asm='asm volatile("'+loads+'":'+','.join(f'"=r"(r{j})' for j in range(ilp))+':'+','.join(f'"l"(p{j})' for j in range(ilp))+':"memory");'
 total='+'.join(f'(unsigned long long)r{j}' for j in range(ilp))
 return r'''
__device__ unsigned long long timer(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
extern "C" __global__ void probe(const unsigned*x,const unsigned*noise,unsigned nodes,unsigned noise_nodes,unsigned long long*trace,unsigned long long*checks){
 extern __shared__ unsigned char pad[];
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12]=sm;trace[blockIdx.x*12+1]=timer();}
 const unsigned*base=x+(unsigned long long)blockIdx.x*nodes*32;
 for(int pass=0;pass<2;pass++){
 '''+decl+r'''
 __syncthreads();unsigned long long t=timer(),c=clock64();
 for(int iter=0;iter<256;iter++){'''+pointers+asm+r'''}
 unsigned long long elapsed=clock64()-c;__syncthreads();
 if(threadIdx.x==0){trace[blockIdx.x*12+2+pass*3]=t;trace[blockIdx.x*12+3+pass*3]=timer();trace[blockIdx.x*12+4+pass*3]=elapsed;}
 checks[((unsigned long long)blockIdx.x*3+pass)*blockDim.x+threadIdx.x]='''+total+r''';
 unsigned long long acc=0;
 if(pass==0){
  for(unsigned k=threadIdx.x;k<noise_nodes*32;k+=blockDim.x){unsigned v;const unsigned*p=noise+(unsigned long long)blockIdx.x*noise_nodes*32+k;
  asm volatile("ld.global.'''+policy+r'''.u32 %0, [%1];":"=r"(v):"l"(p):"memory");acc+=v;}
  checks[((unsigned long long)blockIdx.x*3+2)*blockDim.x+threadIdx.x]=acc;
 }
 __syncthreads();
 }
 if(threadIdx.x==0){unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));trace[blockIdx.x*12+8]=sm;trace[blockIdx.x*12+9]=timer();}
}
'''

def cases(p,sms):
 r=[];q=p['protocol']
 for w in q['outstanding']['warps']:
  for i in q['outstanding']['independent_chains_per_lane']:
   for n in q['outstanding']['nodes']:
    for policy in ['ca','cg']:r.append(dict(kind='outstanding',warps=w,ilp=i,nodes=n,blocks=1,shared=0,noise=0,policy=policy))
 for g in q['contention']['grid_multipliers_of_SM']:
  for sh in q['contention']['dynamic_shared_bytes']:
   for policy in ['ca','cg']:r.append(dict(kind='contention',warps=4,ilp=4,nodes=2048,blocks=g*sms,shared=sh,noise=0,policy=policy))
 for noise in q['interference']['interference_nodes']:
  for policy in ['ca','cg']:r.append(dict(kind='interference',warps=4,ilp=4,nodes=128,blocks=1,shared=0,noise=noise,policy=policy))
 return r

def guard(uuid):
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 others=[v for v in raw.splitlines() if v.split(',')[0].strip()==uuid and int(v.split(',')[1])!=os.getpid()]
 if others:raise RuntimeError('GPU occupied: '+str(others))
 return raw

def main():
 p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);p.add_argument('--out',required=True);p.add_argument('--split',choices=['development','blind'],default='development');p.add_argument('--lock');p.add_argument('--kernels',required=True);p.add_argument('--corrupt',action='store_true');a=p.parse_args()
 path=pathlib.Path(a.protocol);config=json.loads(path.read_text());ph=hashlib.sha256(path.read_bytes()).hexdigest()
 assert ph==path.with_suffix('.sha256').read_text().split()[0]
 sh=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
 kernel_dir=pathlib.Path(a.kernels)
 for i in [1,2,4,8,16]:
  for pol in ['ca','cg']:
   assert (kernel_dir/f'probe-{i}-{pol}.cu').read_text()==source(i,pol),'source/cubin lineage mismatch'
 manifest=json.loads((kernel_dir/'manifest.json').read_text())
 for name,digest in manifest.items():assert hashlib.sha256((kernel_dir/name).read_bytes()).hexdigest()==digest,'kernel artifact modified'
 mh=hashlib.sha256((kernel_dir/'manifest.json').read_bytes()).hexdigest()
 if a.split=='blind':
  assert a.lock,'blind requires pre-observation source/model/SASS lock'
  lock=json.loads(pathlib.Path(a.lock).read_text());assert lock['protocol_sha256']==ph and lock['source_sha256']==sh and lock['kernel_manifest_sha256']==mh and lock['predictions_frozen'] and lock['sass_review_passed']
 uuid=os.environ['CUDA_VISIBLE_DEVICES'];before=guard(uuid)
 import numpy as np
 import cupy as cp
 prop=cp.cuda.runtime.getDeviceProperties(0);sms=prop['multiProcessorCount'];queue=cases(config,sms);random.Random(76231).shuffle(queue)
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
 (out/'run.json').write_text(json.dumps(dict(protocol_sha256=ph,source_sha256=sh,split=a.split,gpu_uuid=uuid,before=before,hardware_accepted=False,complete=False),indent=2))
 kernels={};checks=0
 for seed in config['seeds'][a.split]:
  for ci,case in enumerate(queue):
   guard(uuid);w=case['warps'];ilp=case['ilp'];n=case['nodes'];b=case['blocks'];noise=case['noise'];threads=w*32
   rng=np.random.default_rng(seed+n);perm=rng.permutation(n);nxt=np.empty(n,dtype='uint32');nxt[perm]=np.roll(perm,-1)
   host=np.tile(np.repeat(nxt,32),b);dx=cp.asarray(host);dn=cp.ones(max(1,b*noise*32),dtype='uint32');tr=cp.zeros((b,12),dtype='uint64');sums=cp.empty((b,3,threads),dtype='uint64')
   initial=np.array([((t//32)*ilp+j)*97%n for t in range(threads) for j in range(ilp)],dtype='uint32').reshape(threads,ilp)
   for _ in range(256):initial=nxt[initial]
   expected=initial.sum(axis=1,dtype='uint64');expected_noise=np.array([len(range(t,noise*32,threads)) for t in range(threads)],dtype='uint64')
   key=(ilp,case['policy'])
   if key not in kernels:
    code=source(*key);(out/f'kernel-{ilp}-{case["policy"]}.cu').write_text(code);k=cp.RawModule(path=str(kernel_dir/f'probe-{ilp}-{case["policy"]}.cu.cubin')).get_function('probe');k.max_dynamic_shared_size_bytes=66048;kernels[key]=k
    assert k.attributes['local_size_bytes']==0,'local spill invalidates ILP interpretation'
   k=kernels[key]
   def launch():k((b,),(threads,),(dx,dn,np.uint32(n),np.uint32(noise),tr,sums),shared_mem=case['shared'])
   if a.corrupt:dn.fill(2) if noise else dx.fill(0)
   for _ in range(3):launch()
   cp.cuda.runtime.deviceSynchronize();samples=[]
   for rep in range(9):
    start=cp.cuda.Event();end=cp.cuda.Event();start.record();launch();end.record();end.synchronize()
    actual=sums.get();trace=tr.get();assert np.all(actual[:,:2,:]==expected),'target checksum';assert np.all(actual[:,2,:]==expected_noise),'interference checksum';assert np.all(trace[:,0]==trace[:,8]),'SM migration'
    samples.append(dict(event_ns=cp.cuda.get_elapsed_time(start,end)*1e6,trace=trace.tolist(),checksum_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),expected_checksum_sha256=hashlib.sha256(np.broadcast_to(np.stack([expected,expected,expected_noise]),actual.shape).copy().tobytes()).hexdigest()));checks+=b*threads*3
   guard(uuid)
   with (out/'samples.jsonl').open('a') as f:f.write(json.dumps(dict(seed=seed,case=case,attributes=k.attributes,samples=samples))+'\n')
   del dx,dn,tr,sums;cp.get_default_memory_pool().free_all_blocks()
 (out/'status.json').write_text(json.dumps(dict(complete=True,checksum_checks=checks,hardware_accepted=False,physical_limit_identified=False,after=guard(uuid)),indent=2))
if __name__=='__main__':main()
