"""Existing validation description: fixed cold full-page model. CPU only."""
import os,socket
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import json,hashlib,time
import concurrent.futures as cf
import numpy as np
from legacy_simulate import simulate
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');D=ROOT/'resident8/native_validation_custom_v1';O=D/'hbf_descriptive';MODEL=ROOT/'legacy_simulate.py'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def task(item):
 row,model_sha=item;assert digest(MODEL)==model_sha;qi=row['qid'];z=np.load(D/f'q{qi:04d}.npz');assert int(z['query_id'])==qi;addresses=z['raw_addresses'];assert len(addresses)==row['actual_R'];page=addresses//4096;cross=addresses%4096+132>4096;pages=np.unique(np.r_[page,page[cross]+1]);assert len(pages)==row['raw_pages'];bank=np.bincount(pages%256,minlength=256);channel=np.bincount(pages%16,minlength=16);bank_lb=float(bank.max())*2.72;channel_lb=float(channel.max())*4096/24000.;lb=max(bank_lb,channel_lb)
 result=simulate([{int(p):4096 for p in pages}],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32);assert result['senses']==len(pages) and result['bytes']==len(pages)*4096 and np.isclose(result['lb_us'],lb,atol=1e-8,rtol=0)
 return dict(qid=qi,plan_kind=row['plan']['kind'],tile=row['plan']['tile'],routed_candidates=row['routed_vectors'],raw_candidates=row['actual_R'],pages=len(pages),full_bytes=len(pages)*4096,max_bank_pages=int(bank.max()),max_channel_pages=int(channel.max()),bank_resource_lb_us=bank_lb,channel_resource_lb_us=channel_lb,resource_lb_us=lb,service_us=result['service_us'],service_minus_resource_lb_us=result['service_us']-lb)
def summarize(rows,totals):
 keys=['routed_candidates','raw_candidates','pages','max_bank_pages','max_channel_pages','bank_resource_lb_us','channel_resource_lb_us','resource_lb_us','service_us','service_minus_resource_lb_us'];out=dict(queries=len(rows),query_fraction=len(rows)/totals['queries'],stats={})
 for k in keys:
  a=np.array([r[k] for r in rows],dtype='f8');out['stats'][k]=dict(mean=float(a.mean()),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),sum=float(a.sum()))
 out['shares_of_all_queries']={k:out['stats'][k]['sum']/totals[k] for k in ['routed_candidates','raw_candidates','pages','service_us','resource_lb_us']};return out
if __name__=='__main__':
 t0=time.monotonic();summary=json.loads((D/'summary.json').read_text());audit=json.loads((D/'independent_complete_audit.json').read_text());assert summary['complete'] and audit['complete'] and summary['queries']==audit['queries']==2000;rows=[json.loads(x) for x in (D/'rows.jsonl').read_text().splitlines()];assert [r['qid'] for r in rows]==list(range(2000));O.mkdir(exist_ok=True);assert not (O/'per_query.jsonl').exists() and not (O/'summary.json').exists()
 model_sha=digest(MODEL);config=dict(scope='Existing native same2000 validation descriptive baseline; all candidates ready, cold singlequery full4096 pages; no oracle, E2E, parameter search or GPU timing',model_sha256=model_sha,source_sha256=digest(__file__),native_summary_sha256=digest(D/'summary.json'),native_rows_sha256=digest(D/'rows.jsonl'),native_audit_sha256=digest(D/'independent_complete_audit.json'),parameters=dict(banks=256,channels=16,tr_us=2.72,channel_bytes_per_us=24000,slots=2,full=True,outstanding_per_channel=32),workers=4,fraction_definition='Sum of isolated perquery service values over this fixed query sample; not queueing, overlapped E2E, or population latency attribution')
 (O/'config.json').write_text(json.dumps(config,indent=2));result=[]
 with cf.ProcessPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(task,(r,model_sha)) for r in rows]
  with (O/'per_query.jsonl').open('x') as f:
   for future in cf.as_completed(futures):
    r=future.result();result.append(r);f.write(json.dumps(r)+'\n');f.flush()
    if len(result)%100==0:print(json.dumps(dict(completed=len(result),elapsed_s=time.monotonic()-t0)),flush=True)
 result.sort(key=lambda r:r['qid']);assert [r['qid'] for r in result]==list(range(2000));assert digest(MODEL)==model_sha;totals={'queries':len(result),**{k:sum(r[k] for r in result) for k in ['routed_candidates','raw_candidates','pages','service_us','resource_lb_us']}}
 output=dict(complete=True,config=config,elapsed_s=time.monotonic()-t0,all=summarize(result,totals),strata={key:summarize([r for r in result if r['plan_kind']==key],totals) for key in ['full','tiled']},per_query_sha256=digest(O/'per_query.jsonl'))
 tmp=O/'summary.json.tmp';tmp.write_text(json.dumps(output,indent=2));tmp.replace(O/'summary.json');print('COMPLETE',json.dumps(output),flush=True)
