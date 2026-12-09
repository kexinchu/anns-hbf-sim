from pathlib import Path
import json,hashlib,subprocess,shutil,datetime
P=Path(__file__).resolve().parent;V=Path('/dev/shm/trace-page-layout-latency-v2-20261204');OLD=Path('/dev/shm/single-query-batch-kec-20261206')
assert json.loads((P/'INPUT_GATE.json').read_text())['pass_'];assert json.loads((P/'FINAL_CHECKS.json').read_text())['pass_'];s=json.loads((P/'SENSITIVITY_COMPLETE.json').read_text());assert s['pass_']
manifest=json.loads((P/'MANIFEST.json').read_text())
for f,h in manifest['hashes'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,('changed during run',f)
sm=json.loads((P/'SENSITIVITY_MANIFEST.json').read_text());assert hashlib.sha256((P/'lead_optimistic_s0.txt').read_bytes()).hexdigest()==sm['lead_sha256']
for r in s['test']:
 d=P/'sensitivity'/f"test_{r['method']}_q{r['query']}_g{r['goal']}";c=json.loads((d/'PASS.json').read_text());old=json.loads((OLD/'events'/f"test_{r['method']}_q{r['query']}_s0_g8/PASS.json").read_text())
 for k in ['pages','scores']:assert c['query'][k]==old['query'][k]
 assert c['summary']['reserved_HBM_bytes']==old['summary']['reserved_HBM_bytes']
pa=json.loads((P/'profile_analysis.json').read_text());assert len(pa['samples'])==1024 and min(x['observer_overhead_ns'] for x in pa['samples'])>0
files=[V/'data/frozen.json',V/'data/graph_bnp.inv',V/'data/train_paths.inv',V/'data/gt_test8.npy',Path('/tmp/anns-cagra-closure-20261202/build/eventlab/libhbf_eventlab.a'),Path('/tmp/anns-cagra-closure-20261202/build/libanns_hbm.a')]
for m in ['A','Ac','B','C']:
 for subset,qs in [('cal',[0]),('test',[0,1])]:
  for q in qs:files.append(V/'data'/subset/f'{m}_w16'/f'{q:04}.bin')
hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files};prior=json.loads((OLD/'provenance.json').read_text())['input_hashes']
for f,h in hashes.items():
 if f in prior:assert h==prior[f],('input changed',f)
for f in files:
 if f.suffix in ['.bin','.npy','.json'] and f.name not in ['graph_bnp.inv','train_paths.inv']:
  target=P/'inputs'/f.relative_to(V/'data');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
prov=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=hashes,manifest_verified=True,physical_HBF_calibrated=False,GPU_query_end_to_end_measured=False,GPU_stage_costs_measured=True,completion_timeline_scope='relative measurement and one-sided optimistic alignment sensitivity; not fully calibrated absolute CTA completion')
for name,args in [('gpu',['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv']),('active_gpu',['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv']),('load',['uptime']),('memory',['free','-b'])]:prov[name]=subprocess.check_output(args,text=True)
(P/'provenance.json').write_text(json.dumps(prov,indent=2))
allhash={str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(P.rglob('*')) if f.is_file() and not any(part in ['cupy','cuda','__pycache__'] for part in f.parts) and f.name!='SHA256.json'}
(P/'SHA256.json').write_text(json.dumps(allhash,indent=2));print('Verified and hashed',len(allhash),'files')
