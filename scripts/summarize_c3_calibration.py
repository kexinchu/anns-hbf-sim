"""Post-verdict reporting only: no fitting or parameter updates."""
import pathlib,json,statistics,sys
r=pathlib.Path(sys.argv[1]);micro=json.loads((r/'micro-validation.json').read_text());records=json.loads((r/'records.json').read_text());groups=[]
for w in [1,2,4,8]:
 for treatment in ['same_row','warm_scatter','evicted_scatter']:
  xs=[v['error'] for v in micro if v['warps']==w and v['treatment']==treatment];xs.sort()
  # Linear quantile, identical definition to numpy default; report only, no gate adaptation.
  i=.95*(len(xs)-1);lo=int(i);p95=xs[lo]+(i-lo)*(xs[min(lo+1,len(xs)-1)]-xs[lo])
  groups.append(dict(warps=w,treatment=treatment,n=len(xs),median=statistics.median(xs),p95=p95))
ann=[]
for b in [16,32,64,128,256]:
 xs=[v for v in records if v['beam']==b and v['split']=='validation'];ann.append(dict(beam=b,n=len(xs),predicted_payload_ns=statistics.mean(v['payload_ns'] for v in xs),observed_payload_ns=statistics.mean(v['observed_payload_ns'] for v in xs),predicted_total_ns=statistics.mean(v['predicted_ns'] for v in xs),observed_total_ns=statistics.mean(v['observed_ns'] for v in xs)))
result=dict(scope='post-verdict attribution; not calibration',micro_groups=groups,ann_groups=ann)
(r/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(ann,indent=2))
