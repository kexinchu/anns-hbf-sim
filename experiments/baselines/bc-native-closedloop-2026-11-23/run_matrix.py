#!/usr/bin/env python3
"""Execute a frozen, serial matrix of native adapters; preserve all failures.

Each adapter acquires the same device lock through monitor_native.py. This
coordinator does not infer success from exit0 alone: it requires case summary,
complete query count and measured resource data. It does not choose on test.
"""
import argparse,hashlib,json,os,random,socket,subprocess,sys,time
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--matrix',type=Path,required=True);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
spec=json.loads(a.matrix.read_text());assert not a.output.exists();a.output.mkdir(parents=True)
assert socket.gethostname()=='cloudsys01.engr.uconn.edu'
assert spec['split'] in ['tune','test','profile']
if spec['split']=='test':assert spec.get('selection_manifest_sha256'),'Test requires frozen tuning selection'
cases=spec['cases'];assert len({c['id'] for c in cases})==len(cases)
if spec.get('shuffle_seed') is not None:random.Random(spec['shuffle_seed']).shuffle(cases)
manifest={'host':socket.gethostname(),'matrix_sha256':sha(a.matrix),'script_sha256':sha(__file__),'spec':spec,'started_ns':time.time_ns()}
(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
allrows=[]
for number,c in enumerate(cases):
 out=a.output/c['id'];adapter=a.root/c['adapter']
 cmd=[sys.executable,str(adapter),'--root',str(a.root),'--output',str(out),'--split',spec['split'],'--cpus','32-39','--budget-mib',str(c.get('budget_mib',512)),*c['args']]
 started=time.monotonic_ns()
 log=a.output/(c['id']+'.adapter.log')
 with log.open('wb') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 row={'id':c['id'],'family':c['family'],'command':cmd,'adapter_sha256':sha(adapter),'exit_code':rc,'elapsed_seconds':(time.monotonic_ns()-started)/1e9,'case':c,'summary':None}
 try:
  s=json.loads((out/'summary.json').read_text());r=json.loads((out/'run.json').read_text())
  assert r['exit_code']==0 and not r['timed_out']
  assert s['queries']=={'tune':256,'test':1024,'profile':32}[spec['split']]
  assert s['qps']>0 and 0<=s['recall_at_10']<=1
  peak=r['gnu_time_peak_rss_kib'];assert peak is not None
  row.update(summary=s,peak_rss_kib=peak,eligible_256_mib=peak<=256*1024,eligible_512_mib=peak<=512*1024)
 except Exception as error:row['validation_error']=repr(error)
 allrows.append(row)
 with (a.output/'rows.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 (a.output/'progress.json').write_text(json.dumps({'completed':len(allrows),'total':len(cases),'valid':sum(x['exit_code']==0 and x['summary'] is not None and 'validation_error' not in x for x in allrows),'last':c['id']},indent=2)+'\n')
 s=row.get('summary') or {}
 print(json.dumps({'number':number+1,'total':len(cases),'id':c['id'],'exit':rc,'recall':s.get('recall_at_10'),'qps':s.get('qps'),'peak_mib':row.get('peak_rss_kib',0)/1024,'error':row.get('validation_error')}),flush=True)
(a.output/'complete.json').write_text(json.dumps({'complete':True,'cases':len(allrows),'successful':sum(x['exit_code']==0 and x['summary'] is not None and 'validation_error' not in x for x in allrows),'finished_ns':time.time_ns()},indent=2)+'\n')
