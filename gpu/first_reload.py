"""Exactly one target pass after noise, followed by one hot pass. No fitting."""
import argparse,pathlib,json,hashlib,os,random
from resource_probe_v5 import guard
p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);p.add_argument('--kernel',required=True);p.add_argument('--out',required=True);p.add_argument('--corrupt',action='store_true');a=p.parse_args()
uuid=os.environ['CUDA_VISIBLE_DEVICES'];before=guard(uuid)
import numpy as np
import cupy as cp
protocol=pathlib.Path(a.protocol);spec=json.loads(protocol.read_text())['first_reload_protocol'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
source=pathlib.Path(__file__).with_suffix('.cu');h=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(protocol=h(protocol),source=h(source),runner=h(__file__),kernel=h(a.kernel),before=before,gpu_uuid=uuid,fit=False),indent=2))
k=cp.RawModule(path=a.kernel).get_function('reload');assert k.attributes['local_size_bytes']==0
cases=[(s,n,m,pol) for s in spec['seeds'] for n in spec['target_sectors'] for m in spec['noise_sectors'] for pol in spec['policies']];random.Random(61013).shuffle(cases);comparisons=0
for seed,n,m,pol in cases:
 guard(uuid);ids=np.random.default_rng(seed+n).permutation(n).astype('uint32');host=np.repeat(np.arange(1,n+1,dtype='uint32'),8);x=cp.asarray(host);noise=cp.ones(max(1,m*8),dtype='uint32');di=cp.asarray(ids);stamp=cp.empty(9,dtype='uint64');checks=cp.empty(128,dtype='uint64')
 expected=np.asarray([int(sum(int(i)+1 for i in ids[lane::32])) for lane in range(32)],dtype='uint64');expected=np.concatenate([expected,expected,expected,np.array([len(range(lane,m,32)) for lane in range(32)],dtype='uint64')]);digest=hashlib.sha256(expected.tobytes()).hexdigest()
 if a.corrupt:x.fill(0)
 samples=[]
 for rep in range(spec['repeats']):
  k((1,),(32,),(x,noise,di,np.int32(n),np.int32(m),np.int32(pol=='cg'),stamp,checks));cp.cuda.runtime.deviceSynchronize();actual=checks.get();raw=stamp.get().tolist();assert np.array_equal(actual,expected),'first reload checksum';assert raw[6]>0 and raw[7]>0
  samples.append(dict(raw=raw,prime_ns=raw[0]*raw[7]/raw[6],first_reload_ns=raw[2]*raw[7]/raw[6],hot_ns=raw[4]*raw[7]/raw[6],checksum_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),expected_sha256=digest));comparisons+=128
 guard(uuid)
 with (out/'samples.jsonl').open('a') as f:f.write(json.dumps(dict(seed=seed,target_sectors=n,noise_sectors=m,policy=pol,attributes=k.attributes,samples=samples))+'\n')
 del x,noise,di,stamp,checks;cp.get_default_memory_pool().free_all_blocks()
(out/'status.json').write_text(json.dumps(dict(complete=True,cases=len(cases),comparisons=comparisons,physical_capacity=None,hardware_accepted=False,after=guard(uuid)),indent=2));print('PASS',len(cases),comparisons)
