#!/usr/bin/env python3
import argparse,json,csv,itertools,statistics,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists();a.out.mkdir()
rows=json.loads((a.root/'confirmation/rows.json').read_text());selection=json.loads((a.root/'selection.json').read_text());summary={};unavailable=[]
def percentile(xs,q):
 xs=sorted(xs);v=(len(xs)-1)*q;i=int(v);return xs[i]+(v-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
def byte_count(row):
 s=row['summary'];d=a.root/'confirmation'/row['name']
 if 'host_miss_bytes_mean' in s:return s['host_miss_bytes_mean'],'new native miss counter'
 if 'physical_requested_bytes_mean' in s:return s['physical_requested_bytes_mean'],'native completed reader misses'
 pipe=list(d.glob('native.L*.jsonl'))
 if pipe:
  rr=[json.loads(l) for l in pipe[0].read_text().splitlines()];return 4096*statistics.mean(r['native_ios'] for r in rr),'frozen Pipe fixed4KiB certified layout'
 wrapper=list(d.glob('results_*_wrapper.csv'))
 if wrapper:
  rr=list(csv.DictReader(wrapper[0].open()));return 4096*statistics.mean(float(r['n_ios']) for r in rr),'frozen AiSAQ full-inline fixed4KiB certified layout'
 return None,'not available'
for choice in selection['choices']:
 rr=sorted([x for x in rows if any(l in x['config'].get('labels',[]) for l in choice['labels'])],key=lambda r:r['config']['block'])
 assert len(rr)==5
 if any(r['returncode']!=0 for r in rr):
  unavailable.append(dict(labels=choice['labels'],returncodes=[r['returncode'] for r in rr],cases=[r['name'] for r in rr]));continue
 valid=all(r['summary']['recall_at_10']>=.99 and r['run']['measured_budget_pass'] for r in rr)
 value=dict(labels=choice['labels'],args=choice['args'],qualified=valid,
   qps=[r['summary']['qps'] for r in rr],recall=[r['summary']['recall_at_10'] for r in rr],
   peak_rss_kib=[r['run']['gnu_time_peak_rss_kib'] for r in rr],
   host_bytes_per_query=[byte_count(r)[0] for r in rr],byte_provenance=byte_count(rr[0])[1],
   wrapper_p99_us=[r['summary']['p99_wrapper_us'] for r in rr],cases=[r['name'] for r in rr])
 value.update(qps_median=statistics.median(value['qps']),bytes_median=statistics.median(value['host_bytes_per_query']),recall_min=min(value['recall']),peak_rss_mib=max(value['peak_rss_kib'])/1024)
 for l in choice['labels']:summary[l]=value
anchors=[]
for b in range(1,6):
 pre=next(r for r in rows if r['name']==f'b{b}-anchor-pre');post=next(r for r in rows if r['name']==f'b{b}-anchor-post')
 ratio=post['summary']['qps']/pre['summary']['qps'];anchors.append(dict(block=b,post_pre=ratio,flag=abs(ratio-1)>.15))
def compare(left,right):
 x=summary[left];y=summary[right];ratios=[]
 for ix in itertools.product(range(5),repeat=5):ratios.append(statistics.median(x['qps'][i] for i in ix)/statistics.median(y['qps'][i] for i in ix))
 low,high=percentile(ratios,.025),percentile(ratios,.975)
 return dict(left=left,right=right,ratio=x['qps_median']/y['qps_median'],ci95=[low,high],qualified=x['qualified'] and y['qualified'],passes_10pct=low>1.10 and x['qualified'] and y['qualified'] and not any(a['flag'] for a in anchors))
pairs=[('starling-joint','starling-page'),('octopus-joint','octopus-page'),('new-build-original-pipe-config','original-pipe'),
 ('matched-cache-fifo','matched-nocache-fifo'),('matched-nocache-ooo','matched-nocache-fifo'),('matched-cache-ooo','matched-cache-fifo'),('matched-cache-ooo','matched-nocache-fifo'),
 ('pipe-cache-ooo','original-pipe'),('pipe-cache-ooo','original-starling'),('pipe-cache-ooo','original-aisaq'),('pipe-nocache-ooo','original-pipe')]
comparisons=[compare(x,y) for x,y in pairs if x in summary and y in summary]
result=dict(scope='Real native CPU/NVMe closed-loop search. Same eight-core affinity and512MiB RSS ceiling; query worker count tuned8/16/32. No HBF or GPU measurements. CI is exploratory paired five-block bootstrap, no familywise adjustment. Wrapper P99 excludes admission queue.',choices=summary,unavailable=unavailable,comparisons=comparisons,anchors=anchors,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows_sha256=hashlib.sha256((a.root/'confirmation/rows.json').read_bytes()).hexdigest())
(a.out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
with (a.out/'table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['label','qualified','qps_median','recall_min','rss_mib','host_bytes_per_query','workers','width'])
 for label,v in summary.items():
  args=v['args'];w.writerow([label,v['qualified'],v['qps_median'],v['recall_min'],v['peak_rss_mib'],v['bytes_median'],args[args.index('--threads')+1],args[args.index('--width')+1]])
print(json.dumps(comparisons,indent=2))
