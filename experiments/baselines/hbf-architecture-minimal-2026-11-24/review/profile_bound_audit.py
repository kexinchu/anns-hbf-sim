from pathlib import Path
import sqlite3,json,hashlib
import numpy as np
P=Path(__file__).resolve().parents[1];reference=json.loads((P/'c/isolated_profile_union_and_byte_bound.json').read_text());out={'scope':'CPU-only independent integer segment integration, target process, NVTX range clipping','profiles':{},'bound':[]}
for name in ('cagra','raw_scan'):
 ref=reference['profiles'][name];f=P/'shared'/f'isolated_profile_{name}.sqlite';assert hashlib.sha256(f.read_bytes()).hexdigest()==ref['sqlite_sha256'];db=sqlite3.connect(f'file:{f}?mode=ro',uri=True);db.row_factory=sqlite3.Row
 strings=dict(db.execute('select id,value from StringIds'));label='ANN_TIMED' if name=='cagra' else 'C_QUERY_WINDOW';nv=[x for x in db.execute('select * from NVTX_EVENTS where end is not null') if (x['text'] or strings.get(x['textId']))==label];assert len(nv)==1;n=nv[0];lo,hi=n['start'],n['end'];pid=n['globalTid']&~((1<<24)-1);assert pid==ref['global_pid'];intervals={};devices=set();tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
 for kind,t in [('kernel','CUPTI_ACTIVITY_KIND_KERNEL'),('memcpy','CUPTI_ACTIVITY_KIND_MEMCPY'),('memset','CUPTI_ACTIVITY_KIND_MEMSET')]:
  rr=list(db.execute(f'select * from {t} where globalPid=? and start<? and end>?',(pid,hi,lo))) if t in tables else [];devices.update(r['deviceId'] for r in rr);intervals[kind]=[(max(lo,r['start']),min(hi,r['end'])) for r in rr]
 assert len(devices)==1
 points=np.array(sorted({lo,hi,*[v for rr in intervals.values() for pair in rr for v in pair]}),dtype=np.int64);dt=np.diff(points);masks={}
 for kind,rr in intervals.items():
  delta=np.zeros(len(points),np.int64)
  for a,b in rr:delta[np.searchsorted(points,a)]+=1;delta[np.searchsorted(points,b)]-=1
  count=delta.cumsum();assert count[-1]==0 and count.min()>=0;masks[kind]=count[:-1]>0
 k,m,s=[masks[x] for x in ['kernel','memcpy','memset']];values={'window_ns':hi-lo,'kernel_union_ns':int(dt[k].sum()),'memcpy_union_ns':int(dt[m].sum()),'memset_union_ns':int(dt[s].sum()),'kernel_memcpy_overlap_ns':int(dt[k&m].sum()),'target_activity_union_ns':int(dt[k|m|s].sum())}
 assert all(v==ref['stats'][x] for x,v in values.items());out['profiles'][name]=values
 G=np.load(P/'shared/exact_l2_ids.npy');a=np.load(P/'shared'/('isolated_profile_cagra_endpoint/rep0.ids.npy' if name=='cagra' else 'isolated_profile_raw_endpoint/answers.npy'));assert a.shape==(128,10);out['profiles'][name]['answer_recall']=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(a,G[512:640])]))
rows=list(map(json.loads,(P/'c/evidence/direct4096-sgemm-formal-v1/timeline.jsonl').read_text().splitlines()))
for rep in range(3):
 rr=[r for r in rows if r['rep']==rep];assert len(rr)==32;minimum=sum(max(0,r['requested_pages']-(8*1024**3//4096))*4096 for r in rr);actual=sum(r['transferred_bytes'] for r in rr);red=1-minimum/actual;ref=reference['full_drain_lower_bound']['summary'][rep];assert minimum==ref['minimum_delivery_bytes'] and actual==ref['actual_delivery_bytes'] and abs(red-ref['max_byte_reduction_fraction_under_fixed_policy'])<1e-12
 out['bound'].append({'rep':rep,'minimum_delivery_bytes':minimum,'actual_delivery_bytes':actual,'max_fixed_policy_byte_reduction':red,'minimum_bytes_per_query':minimum/4096,'minimum_delivery_Bps_at11900QPS':minimum/4096*11900})
out['bound_scope']='Fixed complete raw-page drain for each closed 128-query window; optimistic free initial oracle cache up to whole8GiB every window, ignoring all metadata/workspace. A delivery-byte necessary condition, not sense/bank demand or time/speedup bound.'
(P/'review/profile_bound_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
