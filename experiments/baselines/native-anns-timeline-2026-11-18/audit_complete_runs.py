"""Independent read-only artifact audit. Execute on kexin-server only."""
import argparse,hashlib,json,socket,struct
from pathlib import Path
assert socket.gethostname()=='kexin-server'
ap=argparse.ArgumentParser();ap.add_argument('--prefix',required=True);args=ap.parse_args()
root=Path(__file__).resolve().parent
summary=json.loads((root/(args.prefix+'_summary.json')).read_text());assert summary['complete']
plan=json.loads((root/(args.prefix+'_plan.json')).read_text())
assert len(summary['results'])==len(plan['cases'])
reference=None;out=[]
keys=['arrival_ns','admit_ns','producer_start_ns','route_done_ns','candidate_ready_ns','candidate_export_done_ns','descriptor_done_ns','io_submit_ns','io_thread_start_ns','io_return_ns','gather_done_ns','consumer_enqueue_ns','consumer_start_ns','consumer_gpu_done_ns','done_ns']
gtfile=open('/data/bigann1b-gate/gt.bin','rb')
for compact in summary['results']:
 tag=compact['tag'];p=root/tag/'results.json';r=json.loads(p.read_text());m=json.loads((root/tag/'manifest.json').read_text())
 assert r['complete'] and len(r['rows'])==r['requests']==r['window']['total']
 assert len({x['rid'] for x in r['rows']})==r['requests']
 assert all(x['success'] for x in r['rows'])
 assert m['args']['verify']==0 or m['run_phase']=='correctness'
 assert m['cache_cap_bytes']==m['args']['cache_mb']*1024**2
 assert m['io_worker_buffer_cap_bytes']==m['args']['workers']*256*4096
 max_gap_ns=0;hits=0;identity={}
 for x in r['rows']:
  assert all(x[a]<=x[b] for a,b in zip(keys,keys[1:])),(tag,x['rid'],'nonmonotonic')
  ids=x['output_ids'];assert len(ids)==10 and len(set(ids))==10 and all(0<=v<1000000000 for v in ids)
  ds=x['output_distances'];assert list(zip(ds,ids))==sorted(zip(ds,ids))
  gtfile.seek(8+x['qid']*400);gt=set(struct.unpack('<10I',gtfile.read(40)))
  hit=sum(i in gt for i in ids);assert hit==x['hits'];hits+=hit
  identity[x['qid']]=(x['candidate_position_sha256'],x['page_key_sha256'],ids,ds)
 assert abs(hits/(10*r['requests'])-r['recall_at10'])<1e-12
 assert sum(x['io_stats']['read_bytes'] for x in r['rows'])==r['io']['read_bytes']
 nwin=sum(r['window']['start_ns']<=x['done_ns']<r['window']['end_ns'] for x in r['rows'])
 assert nwin==r['completed_in_window']
 assert abs(nwin/((r['window']['end_ns']-r['window']['start_ns'])/1e9)-r['window_qps'])<1e-9
 if m['run_phase'] in ('screen','trace','refine'):
  if reference is None:reference=identity
  assert identity==reference,'same-codec runtime changed query outputs/demands'
 out.append(dict(tag=tag,result_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((root/tag/'manifest.json').read_bytes()).hexdigest(),
  qps=r['window_qps'],p99_ms=r['latency_ms']['p99'],mean_latency_ms=r['latency_ms']['mean'],recall=r['recall_at10'],fraction_ge09=r['fraction_recall_ge_09'],
  stage_mean_ms={k:v['mean_ms'] for k,v in r['stages'].items()},cuda_mean_ms=r['cuda_mean_ms'],config=m['args'],io=r['io']))
result=dict(complete=True,host=socket.gethostname(),prefix=args.prefix,cases=len(out),all_checks_pass=True,rows=out,
 scope='Independent artifact recomputation, not another native search execution. Screen/trace same-codec output and demand identity checked. No quality qualification inferred from completion alone.')
(root/(args.prefix+'_independent_audit.json')).write_text(json.dumps(result,indent=2))
for x in out:print(x['tag'],round(x['qps'],3),round(x['p99_ms'],3),round(x['stage_mean_ms']['io'],3),x['recall'])
print('AUDIT COMPLETE',len(out))
