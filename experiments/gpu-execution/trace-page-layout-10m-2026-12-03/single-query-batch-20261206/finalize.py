from pathlib import Path
import json,hashlib,subprocess,shutil,datetime
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');OLD=Path('/dev/shm/single-query-opt-kec-20261206')
assert json.loads((P/'FINAL_CHECKS.json').read_text())['pass_']
manifest=json.loads((P/'MANIFEST.json').read_text())
for name,h in manifest['hashes'].items():assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h,(name,'changed during execution')
files=[Path('/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a'),Path('/tmp/anns-cagra-closure-20261202/build/libanns_hbm.a'),V/'data/frozen.json',V/'data/graph_bnp.inv',V/'data/train_paths.inv',V/'data/gt_test8.npy',OLD/'cost_warp.txt',OLD/'score.cubin']
for m in ['A','Ac','B','C']:
 for split,qs in [('cal',[0]),('test',[0,1])]:
  for q in qs:files.append(V/'data'/split/f'{m}_w16'/f'{q:04}.bin')
inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
prior=json.loads((OLD/'provenance.json').read_text())
for path,h in inputs.items():
 if path in prior['hashes']:assert h==prior['hashes'][path],('prior input changed',path)
(P/'inputs').mkdir(exist_ok=True)
for p in files:
 if p.suffix=='.bin' and p.name!='inverse.bin':
  dest=P/'inputs'/p.relative_to(V/'data');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
for p in [V/'data/frozen.json',V/'data/gt_test8.npy']:shutil.copy2(p,P/'inputs'/p.name)
prov=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_hashes=inputs,manifest_verified=True,prior_experiment=str(OLD),physical_HBF_calibrated=False,GPU_query_end_to_end_measured=False,stage_costs_measured=True)
for name,args in [('gpu',['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv']),('active_gpu',['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv']),('load',['uptime']),('memory',['free','-b'])]:prov[name]=subprocess.check_output(args,text=True)
(P/'provenance.json').write_text(json.dumps(prov,indent=2))
hashes={}
for p in sorted(P.rglob('*')):
 if p.is_file() and not any(x in p.parts for x in ['cupy','cuda','__pycache__']) and p.name!='SHA256.json':hashes[str(p.relative_to(P))]=hashlib.sha256(p.read_bytes()).hexdigest()
(P/'SHA256.json').write_text(json.dumps(hashes,indent=2));print('Verified and hashed',len(hashes),'files')
