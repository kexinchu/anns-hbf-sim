"""SOURCE ONLY synthetic GPU ABI tests; no corpus, application queries or performance claim."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,fcntl,hashlib,json,socket,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--freeze',required=True);args=ap.parse_args();fp=Path(args.freeze);F=json.loads(fp.read_text());fh=sha(fp)
assert F['authorized_test'] is True
assert F['limits']==dict(wall_seconds=600,host_rss_bytes=4*1024**3,cupy_pool_bytes=256*1024**2,cpu_threads=1,gpu_devices=1)
needed={'test_descriptor_consumer_r50k.py','run_descriptor_consumer_r50k.py','device_descriptor_frontend.py','device_descriptor_frontend_r50k.py','sector_raw_consumer.py','sector_raw_consumer_r50k.py','sector_raw_consumer_hierarchical.py','sector_raw_consumer_hierarchical_r50k.py'}
assert needed<=set(F['sources'])
for n,h in F['sources'].items():assert sha(R/n)==h
lock=(R/'native_validation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
D=R/'resident6/descriptor_r50k_synthetic_v1';assert not D.exists();D.mkdir()
import cupy as cp
cp.get_default_memory_pool().set_limit(size=256*1024**2)
from device_descriptor_frontend import DescriptorFrontend as OldFront
from device_descriptor_frontend_r50k import DescriptorFrontend as NewFront,KERNELS
from sector_raw_consumer_hierarchical import HierarchicalSectorConsumer as OldConsumer
from sector_raw_consumer_hierarchical_r50k import HierarchicalSectorConsumer as NewConsumer
props=cp.cuda.runtime.getDeviceProperties(0)
env=dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=props['name'].decode(),device_total_bytes=int(props['totalGlobalMem']))
assert env==F['environment']
start=time.monotonic();rng=np.random.default_rng(20261131);N=317*512;ends=np.arange(1,318,dtype='i4')*512
base=(np.arange(317)//2*17).astype('u4');meta=np.zeros((317,4),'u4');meta[:,0]=512;meta[:,2]=np.arange(317)%2;meta[:,3]=np.arange(317)*512
q=np.arange(128,dtype='u1').astype('f4');rows=[]
def run(k,kind,splitmode,old=False):
 assert time.monotonic()-start<600
 positions=np.sort(rng.choice(N,k,replace=False)).astype('i4')
 if kind=='full':
  if splitmode=='interleaved':raw=np.r_[positions[::2],positions[1::2]];split=len(positions[::2])
  elif splitmode=='zero':raw=positions.copy();split=0
  else:raw=positions.copy();split=k
 else:raw=positions.copy();split=0
 return fixture(k,kind,raw,split,positions,old)
def fixture(k,kind,raw,split,positions,old=False):
 stream=cp.cuda.Stream(non_blocking=True)
 p=SimpleNamespace(stream=stream,max_r=k,meta=cp.asarray(meta),ends=cp.asarray(ends),q=cp.asarray(q),snap=lambda x:None,raw_records=cp.empty((k,132),'u1'),raw_distances=cp.empty(k,'i8'),raw_indices=cp.empty(k,'i4'))
 front=(OldFront if old else NewFront)(p,k,base)
 consumer=(OldConsumer if old else NewConsumer)(p,k)
 # Persistent endpoint memory precedes scratch allocation, as required in real serving.
 assert consumer.ledger()['actual_raw_staging_bytes']==204*k
 assert front.persistent_bytes==81*k+1296 and consumer.storage.nbytes==96
 scratch=max(52*k+4*((2*k+255)//256)+4*(k%2),80*((k+255)//256))
 arena=cp.empty((scratch+3)//4,'f4');state=cp.asarray([0,0,split],dtype='u4');selected=cp.asarray(raw)
 serving=SimpleNamespace(method='custom',k=k,last_kind=kind,output=selected,w=SimpleNamespace(candidates=arena,radix=SimpleNamespace(state=state)))
 front.attach(serving);consumer.attach(serving);front.prepare(np.arange(317));cp.cuda.Device().synchronize();front.run();stream.synchronize()
 assert np.array_equal(cp.asnumpy(selected),raw) and np.array_equal(cp.asnumpy(front.record_positions),positions)
 cell=positions//512;local=positions%512;addresses=(cell%2).astype('u8')*(1<<50)+base[cell].astype('u8')*4096+local.astype('u8')*132
 # Independent reference: enumerate three sector addresses per4B-aligned record.
 ref={}
 for address in map(int,addresses):
  for sector in range(address//64,address//64+3):
   page=sector//64;ref[page]=ref.get(page,0)|(1<<(sector%64))
 npg,nsec,error=map(int,cp.asnumpy(front.counts));assert error==0 and npg==len(ref)
 pages=cp.asnumpy(front.pages[:npg]);masks=cp.asnumpy(front.masks[:npg]);secs=cp.asnumpy(front.sector_addresses[:nsec]);refs=cp.asnumpy(front.record_sector_indices);offs=cp.asnumpy(front.record_byte_offsets)
 assert np.array_equal(pages,np.asarray(list(ref),'u8')) and np.array_equal(masks,np.asarray(list(ref.values()),'u8'))
 assert len(np.unique(secs))==nsec and np.array_equal(secs[refs],(addresses[:,None]//64+np.arange(3,dtype='u8'))*64)
 assert np.array_equal(offs,addresses%64)
 # Fill a synthetic sector store from independent cell byte coordinates, including padding.
 payload=np.zeros((nsec,64),'u1')
 for i,sector0 in enumerate(map(int,secs)):
  shard=sector0>>50;byte=sector0&((1<<50)-1);cellordinal=byte//(17*4096);c=cellordinal*2+shard;within=byte%(17*4096)
  for j in range(64):
   rec,off=divmod(within+j,132)
   if rec>=512:continue
   vid=c*512+rec
   payload[i,j]=(vid>>(8*off))&255 if off<4 else (vid+off-4)%256
 cp.cuda.runtime.memcpyAsync(consumer.payload.data.ptr,payload.ctypes.data,payload.nbytes,cp.cuda.runtime.memcpyHostToDevice,stream.ptr);stream.synchronize()
 coords=(positions[:,None].astype('i8')+np.arange(128))%256;dist=((coords-q.astype('i8'))**2).sum(1);keys=(dist.astype('u8')<<32)|positions.astype('u8');expected=np.sort(keys)[:10]
 for mode in ('single','hierarchical'):
  consumer.run(front,mode);stream.synchronize();assert int(cp.asnumpy(consumer.error)[0])==0
  assert np.array_equal(cp.asnumpy(consumer.keys),keys) and np.array_equal(cp.asnumpy(consumer.top10),expected)
 result=dict(k=k,kind=kind,split=split,old=old,pages=npg,sectors=nsec,complete=True,prearena_bytes=204*k+81*k+1296+96,scratch_bytes=front.scratch_bytes,union_keys=consumer.union_size)
 arrays=[pages,masks,secs,refs,offs,keys,cp.asnumpy(front.record_positions)]
 del consumer,front,serving,p,selected,state,arena,stream;cp.get_default_memory_pool().free_all_blocks()
 return result,arrays
# R20k exact old/new outputs from the same selected positions and fixture.
pos=np.sort(rng.choice(N,20000,replace=False)).astype('i4');raw=np.r_[pos[::2],pos[1::2]]
old,oa=fixture(20000,'full',raw,10000,pos,True);new,na=fixture(20000,'full',raw,10000,pos)
assert all(np.array_equal(a,b) for a,b in zip(oa,na));rows.extend([old,new])
for k in (32768,32769,50000):
 for kind,split in [('full','interleaved'),('full','zero'),('full','all'),('tiled','all')]:row,_=run(k,kind,split);rows.append(row)
# Direct391/512-block total prefix exercises counts beyond the original256-block limit.
for n in (1,256,257,391,512):
 a=np.arange(n,dtype='u4')%5;b=cp.asarray(a);total=cp.empty(1,'u4');KERNELS['block_prefix']((1,),(512,),(b,np.int32(n),total));assert np.array_equal(cp.asnumpy(b),np.r_[0,np.cumsum(a,dtype='u4')[:-1]]) and int(cp.asnumpy(total)[0])==int(a.sum())
for n,h in F['sources'].items():assert sha(R/n)==h
assert sha(fp)==fh
with (D/'complete.json').open('x') as f:json.dump(dict(complete=True,freeze_sha256=fh,rows=rows,old20k_exact=True,prefix_boundaries=[1,256,257,391,512],scope='Synthetic direct ABI/record reconstruction/top10 correctness only. No1B resident producer, public query, performance, issuer or receiver.'),f,indent=2);f.flush();os.fsync(f.fileno())
print('COMPLETE',flush=True)
