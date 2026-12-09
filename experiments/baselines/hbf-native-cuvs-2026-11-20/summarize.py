from pathlib import Path
import json,csv,statistics as st,math
p=Path('/home/kec23008/hbf-native-cuvs-2026-11-20')
n=json.loads((p/'native_results.json').read_text())[3:]
g=json.loads((p/'grouped_results.json').read_text())
out={'native':dict(wall_ms=st.mean(r['wall_ms'] for r in n),search_ms=st.mean(r['search_ms'] for r in n),recall=sorted(set(r['recall'] for r in n)),agreement=sorted(set(r['set_agreement'] for r in n)),rmm_peak=max(r['rmm_peak'] for r in n),cupy_reserved=max(r['cupy_reserved'] for r in n))}
for name in ['cached_custom','cuvs_whole_list']:
 rr=[r for r in g if r['name']==name]
 out[name]=dict(wall_ms=st.mean(r['wall_ms'] for r in rr),stages_ms={k:st.mean(r['stages_ms'][k] for r in rr) for k in rr[0]['stages_ms']},live_bytes=sorted(set(r['gpu_live_bytes'] for r in rr)),recall=sorted(set(r['recall'] for r in rr)),agreement=sorted(set(r['set_agreement'] for r in rr)))
a={r['rep']:r['wall_ms'] for r in g if r['name']=='cached_custom'};b={r['rep']:r['wall_ms'] for r in g if r['name']=='cuvs_whole_list'}
d=[a[k]-b[k] for k in a];mean=st.mean(d);half=2.201*st.stdev(d)/math.sqrt(len(d));out['paired_selector_saving']=dict(mean_ms=mean,ci95_ms=[mean-half,mean+half])
if (p/'native_raw.csv').exists():
 rows=list(csv.DictReader((p/'native_raw.csv').open()));units=rows[0];rows=[r for r in rows if r.get('ID','').isdigit()]
 keys=['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','smsp__sass_thread_inst_executed_op_ffma_pred_on.sum','sm__throughput.avg.pct_of_peak_sustained_elapsed','dram__throughput.avg.pct_of_peak_sustained_elapsed']
 out['native_profile']=[dict(kernel=r['Kernel Name'],**{k:float(r[k].replace(',','')) for k in keys if r.get(k)}) for r in rows]
 out['native_profile_units']={k:units.get(k) for k in keys}
(p/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
