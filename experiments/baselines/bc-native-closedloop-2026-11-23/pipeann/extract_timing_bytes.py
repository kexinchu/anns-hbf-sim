#!/usr/bin/env python3
"""Offline fixed-layout PipeANN timing-arm byte extraction; never runs search."""
import argparse,hashlib,json,math,re
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
def need(ok,msg):
 if not ok:raise ValueError(msg)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
need(not a.output.exists(),'choose fresh output')
cfg=json.loads((a.run/'configuration.json').read_text());run=json.loads((a.run/'run.json').read_text())
need(cfg['binary_sha256']=='01ad8817c44a99132a17dd543706d85df940cd78ab25b35d9811f38858e31bfb','requires audited frozen timing CQE-guard binary')
need(cfg['kind']=='timing' and cfg['mode'] in [0,2],'requires mode0/2 timing arm')
need(run['exit_code']==0 and not run['timed_out'],'invalid/incomplete process')
log=(a.run/'stderr.log').read_text()
need('Data dim: 128 Range: 64 Range dense: 64 Range ood: 0' in log,'fixed128D/R64 graph not confirmed')
need('Normal node len (without dense nbrs): 772 Max node len (with dense nbrs): 772 Nnodes per sector: 5' in log,'fixed packed layout not confirmed')
need(re.search(r'IO size \(normal\): 4096 IO size \(dense\): 4096(?:\s|$)',log),'4096-byte request layout not confirmed')
f=a.run/f"native.L{cfg['L']}.jsonl";mp=f.with_suffix('.meta.json');meta=json.loads(mp.read_text());rs=[json.loads(l) for l in f.read_text().splitlines()]
need(meta['core_counters_enabled'] is False and meta['mode']==cfg['mode'],'timing metadata mismatch')
need(len(rs)==meta['queries'] and [r['query_row'] for r in rs]==list(range(len(rs))),'incomplete query rows')
out=[]
for r in rs:
 n=r['native_ios'];need(isinstance(n,(int,float)) and math.isfinite(n) and n>=0 and n==int(n),'invalid native sector/request count')
 need(len(r['ids'])==10 and len(set(r['ids']))==10,'invalid query results')
 out.append({'query_row':r['query_row'],'native_ios':n,'issued_request_count':int(n),'submitted_bytes_from_own_timing_counter':int(n)*4096,'successful_completed_bytes_from_own_timing_counter':int(n)*4096})
z={'schema':'pipeann-fixed-sift-timing-bytes-v1','queries':len(out),'mode':cfg['mode'],'binary_sha256':cfg['binary_sha256'],'inputs':{x.name:sha(x) for x in [f,mp,a.run/'configuration.json',a.run/'run.json',a.run/'stderr.log']},'total_requests':sum(x['issued_request_count'] for x in out),'total_bytes':sum(x['submitted_bytes_from_own_timing_counter'] for x in out),'scope':'Own timing-run native_ios only. Audited read-only 128D/R64 772B packed-node layout,5nodes/sector,4096B reads. Includes issued but unexpanded prefetch and repeated page reads; excludes setup/warmup. CQE guard and full drain establish successful completions. Not NAND/HBF traffic or device time; do not generalize to cached/other builds or layouts. Instrumented-arm byte counts are never substituted.'}
a.output.mkdir(parents=True);(a.output/'per_query.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out));(a.output/'summary.json').write_text(json.dumps(z,indent=2)+'\n');print(json.dumps(z,indent=2))
