#!/usr/bin/env python3
import argparse,json,csv,statistics,itertools,collections
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
rows=json.loads((a.phase/'rows.json').read_text());groups=collections.defaultdict(list)
for r in rows:
 for label in r['config']['labels']:groups[label].append(r)
values={}
for label,rs in groups.items():
 rs.sort(key=lambda r:r['config']['block']);assert len(rs)==5 and all(r['returncode']==0 for r in rs)
 bs=[]
 for r in rs:
  s=r['summary'];d=a.phase/r['name']
  if 'host_miss_bytes_mean' in s:b=s['host_miss_bytes_mean']
  elif 'physical_requested_bytes_mean' in s:b=s['physical_requested_bytes_mean']
  elif list(d.glob('native.L*.jsonl')):
   pp=next(d.glob('native.L*.jsonl'));rr=[json.loads(x) for x in pp.read_text().splitlines()];b=4096*statistics.mean(x['native_ios'] for x in rr)
  elif list(d.glob('results_*_wrapper.csv')):
   rr=list(csv.DictReader(next(d.glob('results_*_wrapper.csv')).open()));b=4096*statistics.mean(float(x['n_ios']) for x in rr)
  else:b=None
  bs.append(b)
 values[label]=dict(qps=[r['summary']['qps'] for r in rs],recall=[r['summary']['recall_at_10'] for r in rs],rss_kib=[r['run']['gnu_time_peak_rss_kib'] for r in rs],bytes_per_query=bs,args=rs[0]['config']['args'],qualified=all(r['run']['measured_budget_pass'] and r['summary']['recall_at_10']>=.99 for r in rs))
 v=values[label];v.update(qps_median=statistics.median(v['qps']),recall_min=min(v['recall']),rss_mib=max(v['rss_kib'])/1024,bytes_median=statistics.median(bs) if all(b is not None for b in bs) else None)
anchors=[b/a for a,b in zip(values['anchor-pre']['qps'],values['anchor-post']['qps'])]
def quantile(xs,q):
 xs=sorted(xs);v=q*(len(xs)-1);i=int(v);return xs[i]+(v-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
pairs=[]
labels=[x for x in values if not x.startswith('anchor')]
for left,right in itertools.combinations(labels,2):
 x,y=values[left],values[right];sample=[statistics.median(x['qps'][i] for i in ix)/statistics.median(y['qps'][i] for i in ix) for ix in itertools.product(range(5),repeat=5)]
 lo,hi=quantile(sample,.025),quantile(sample,.975)
 pairs.append(dict(left=left,right=right,ratio=x['qps_median']/y['qps_median'],ci95=[lo,hi],passes10=lo>1.10 and x['qualified'] and y['qualified'] and all(abs(v-1)<=.15 for v in anchors)))
result=dict(phase=str(a.phase),values=values,pairs=pairs,anchors_post_pre=anchors,scope='Same-phase paired five-block exploratory statistics; no familywise correction, no HBF inference.')
a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(pairs,indent=2))
