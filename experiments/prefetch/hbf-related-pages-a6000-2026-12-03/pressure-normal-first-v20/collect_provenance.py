from pathlib import Path
import hashlib,json,subprocess
p=Path(__file__).resolve().parent
paths=[*p.glob('*.cu'),*p.glob('*.cuh'),*p.glob('*.h'),*p.glob('*.cpp'),*p.glob('*.py'),*p.glob('*.sh'),*p.glob('*.cfg'),*p.glob('*.md'),p/'libbackend.so',p/'cosim_hbxim',p/'queries.f32',p/'gt.u32',Path('/dev/shm/hbf-batch8-v11-20261204/hbf_device.o'),Path('/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a'),Path('/tmp/anns-cagra-closure-20261202/build/libanns_hbm.a')]
items=[]
for f in paths:
 if f.is_file():
  h=hashlib.sha256()
  with f.open('rb') as r:
   for b in iter(lambda:r.read(1<<20),b''):h.update(b)
  items.append({'path':str(f),'size':f.stat().st_size,'sha256':h.hexdigest()})
commands={}
for args in [['hostname'],['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.total','--format=csv,noheader'],['/usr/local/cuda/bin/nvcc','--version'],['g++','--version']]:
 commands[' '.join(args)]=subprocess.check_output(args,text=True)
(p/'provenance.json').write_text(json.dumps({'files':items,'commands':commands,'parent':'/dev/shm/hbf-fused-notify-v18-20261206','data':'same original 10M T2I graph, record layout, queries and GT; base25M backing first10M used'},indent=2))
old=Path('/dev/shm/hbf-fused-notify-v18-20261206');previous=json.loads((old/'provenance.json').read_text());verified={}
for group in ('datasets','models'):
 verified[group]=[]
 for ref in previous['verified_against_v17'][group]:
  f=Path(ref['path']);h=hashlib.sha256();left=ref['hashed_bytes']
  with f.open('rb') as r:
   while left:
    b=r.read(min(8<<20,left));assert b;h.update(b);left-=len(b)
  assert h.hexdigest()==ref['sha256'] and f.stat().st_size==ref['size'],('changed',f)
  verified[group].append(dict(ref,mtime_ns=f.stat().st_mtime_ns))
for name in ('libbackend.so','backend.cu','backend.h','queries.f32','gt.u32','base_main.cu','kernels.cuh','wave_merge.cuh','policy.cuh','nonblocking.cuh','merge_policy.cfg'):
 assert (p/name).read_bytes()==(old/name).read_bytes(),('changed shared input/kernel',name)
def physical_config(f):
 import re
 s=f.read_text();a=s.split('hbfsim::physical::hbf::HbfConfig hc;')[1].split('hbfsim::physical::hbf::HbfDevice hbf')[0];b=s.split('hbfsim::physical::hbm::HbmConfig mem;')[1].split('hbfsim::physical::hbm::HbmDevice hbmdevice')[0]
 return re.sub(r'\s+','',re.sub(r'//[^\n]*','',a+b))+re.search(r'U sense=\d+',s).group()
assert physical_config(p/'cosim_hbxim.cpp')==physical_config(old/'cosim_hbxim.cpp')
obj=json.loads((p/'provenance.json').read_text());obj['verified_against_v18']=verified;(p/'provenance.json').write_text(json.dumps(obj,indent=2))
(p/'SAME_MODEL_AND_DATA.json').write_text(json.dumps({'model_sources_and_libraries_equal_v18':True,'full_used_vector_prefix_and_graph_hashes_equal_v18':True,'queries_and_GT_equal_v18':True,'physical_configuration_equal_v18':True,'shared_distance_merge_and_navigation_kernels_equal_v18':True},indent=2))
