#!/usr/bin/env python3
"""Serial native matrix with executable/data fingerprints checked before/after."""
import argparse,fcntl,hashlib,json,math,random,socket,subprocess,sys,time
from pathlib import Path
from runtime_fingerprints import collect_assets,fingerprint_assets,verify_case

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--matrix',type=Path,required=True);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.root=a.root.resolve()
spec=json.loads(a.matrix.read_text());assert not a.output.exists();a.output.mkdir(parents=True)
assert socket.gethostname()=='cloudsys01.engr.uconn.edu';assert spec['split'] in ['tune','test','profile']
cases=spec['cases'];assert len({c['id'] for c in cases})==len(cases)
if spec.get('shuffle_seed') is not None:random.Random(spec['shuffle_seed']).shuffle(cases)
selection=None;fps={};keys={};cache={}
if spec['split'] in ['test','profile']:
 sp=Path(spec['selection_manifest_file']);assert sha(sp)==spec['selection_manifest_sha256']
 selection=json.loads(sp.read_text());assert sha(__file__)==selection['runner_sha256'];fps=selection['runtime_fingerprints']
print(json.dumps({'event':'fingerprint_validation_begin','cases':len(cases)}),flush=True)
with (a.root/'measurement.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for c in cases:
  if selection:
   key=c['fingerprint_key'];assert key in fps
   if c['family']=='anchor':assert c.get('budget_mib')==256
   else:assert c.get('budget_mib')==selection['selected'][c['features']['selected_key']]['measurement_budget_mib']
   if key not in keys.values():verify_case(a.root,c,spec['split'],fps[key],full_sha=True,sha_cache=cache)
  else:
   key=hashlib.sha256(json.dumps([c['family'],c['adapter'],c['args'],spec['split']]).encode()).hexdigest()
   if key not in fps:fps[key]=fingerprint_assets(collect_assets(a.root,c,spec['split']),cache)
  keys[c['id']]=key
manifest=dict(host=socket.gethostname(),matrix_sha256=sha(a.matrix),script_sha256=sha(__file__),spec=spec,started_ns=time.time_ns(),runtime_fingerprints=fps,fingerprint_scope='Full content checked once per matrix; metadata plus small-file content checked before/after each native case under cooperative lock. Native monitor reacquires lock for execution. This is reproducibility validation, not hostile-race protection.')
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'event':'fingerprint_validation_complete','unique_cases':len(set(keys.values()))}),flush=True)
allrows=[]
for number,c in enumerate(cases):
 out=a.output/c['id'];adapter=a.root/c['adapter'];fp=fps[keys[c['id']]]
 with (a.root/'measurement.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);verify_case(a.root,c,spec['split'],fp)
 cmd=[sys.executable,str(adapter),'--root',str(a.root),'--output',str(out),'--split',spec['split'],'--cpus','32-39','--budget-mib',str(c.get('budget_mib',512)),*c['args']]
 started=time.monotonic_ns();log=a.output/(c['id']+'.adapter.log')
 with log.open('wb') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 row=dict(id=c['id'],family=c['family'],command=cmd,adapter_sha256=sha(adapter),exit_code=rc,elapsed_seconds=(time.monotonic_ns()-started)/1e9,case=c,summary=None,fingerprint_key=keys[c['id']])
 fingerprint_error=False
 try:
  with (a.root/'measurement.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);verify_case(a.root,c,spec['split'],fp)
  row['asset_verification_pass']=True
 except Exception as error:
  row['asset_verification_pass']=False;row['fingerprint_error']=repr(error);fingerprint_error=True
 try:
  s=json.loads((out/'summary.json').read_text());r=json.loads((out/'run.json').read_text());assert r['exit_code']==0 and not r['timed_out']
  assert s['queries']=={'tune':256,'test':1024,'profile':32}[spec['split']]
  assert math.isfinite(s['qps']) and s['qps']>0 and 0<=s['recall_at_10']<=1
  peak=r['gnu_time_peak_rss_kib'];assert peak is not None;assert row['asset_verification_pass']
  row.update(summary=s,peak_rss_kib=peak,eligible_256_mib=peak<=256*1024,eligible_512_mib=peak<=512*1024)
 except Exception as error:row['validation_error']=repr(error)
 allrows.append(row)
 with (a.output/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 valid=sum(x['exit_code']==0 and x['summary'] is not None and 'validation_error' not in x for x in allrows)
 (a.output/'progress.json').write_text(json.dumps(dict(completed=len(allrows),total=len(cases),valid=valid,last=c['id']),indent=2)+'\n')
 s=row.get('summary') or {};print(json.dumps(dict(number=number+1,total=len(cases),id=c['id'],exit=rc,recall=s.get('recall_at_10'),qps=s.get('qps'),peak_mib=row.get('peak_rss_kib',0)/1024,error=row.get('validation_error'))),flush=True)
 if fingerprint_error:raise RuntimeError('Frozen assets changed; stopped before next case')
(a.output/'complete.json').write_text(json.dumps(dict(complete=True,cases=len(allrows),successful=valid,finished_ns=time.time_ns()),indent=2)+'\n')
