import json,numpy as np
from pathlib import Path
a=json.load(open('result.json'));h=json.load(open('hbf_model.json'))
out=[]
for s in a['summary']:
 B=s['batch'];n=s['format'];quality=next(v for v in a['quality'] if v['batch']==B and v['format']==n)
 for scenario in ['fixed_fp32_pages','repacked_format_pages']:
  record=800 if scenario=='fixed_fp32_pages' else {'fp32':800,'bf16':400,'fp8':200}[n]
  for tr in (2.72,20.):
   hh=[v for v in h['rows'] if v['batch']==B and v['record_bytes']==record and v['tr_us']==tr]
   H=float(np.mean([v['service_us'] for v in hh]));S=float(np.mean([v['senses'] for v in hh]))
   out.append(dict(**s,quality=quality,scenario=scenario,tr_us=tr,hbf_us=H,senses=S,
       serial_conditional_us=s['e2e_host_payload_us']+H,
       ideal_stage_overlap_lower_bound_us=max(s['producer_us'],H,s['rerank_wall_us']),
       dominant_serial_stage=max([('producer',s['producer_us']),('hbf_model',H),('rerank',s['rerank_wall_us'])],key=lambda x:x[1])[0]))
Path('joined.json').write_text(json.dumps(out,indent=2))
print(json.dumps({'quality':a['quality'],'measured':a['summary'],'hbf_examples':[v for v in out if v['format']=='fp8']},indent=2))
