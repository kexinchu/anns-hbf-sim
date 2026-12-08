import json
from pathlib import Path
from statistics import median
r=Path(__file__).resolve().parent
data=json.loads((r/'run20.log').read_text().splitlines()[-1])
assert len(data['rows'])==48
summary=[]
for bits in [8]:
 a=[x for x in data['rows'] if x['bits']==bits and x['tau']=='anchor']
 f=[x for x in data['rows'] if x['bits']==bits and x['tau']=='final']
 assert all(x['qid']==y['qid'] and x['mixed']>=y['mixed'] for x,y in zip(a,f))
 # Optimistic bound permits future threshold even before winners are fetched.
 # With frozen anchors mandatory and fixed bounds, every survivor of the final
 # threshold needs raw verification, unless filtered after reading a suffix.
 s=lambda key,v:sum(i[key] for i in v)
 summary.append(dict(bits=bits,queries=len(a),resident_GiB=(data['shape'][0]*(bits*512//8+32)+2**30)/2**30,
  resident_suffix_GiB=(data['shape'][0]*((bits+8)*512//8+32)+2**30)/2**30,
  all_suffix_resident_mean=sum(x['refine']-x['groups'] for x in a)/len(a),
  query_mean=s('query',a)/len(a),mixed_mean=s('mixed',a)/len(a),
  mixed_final_lower_mean=s('mixed',f)/len(f),same_threshold_gain=1-s('mixed',a)/s('query',a),
  optimistic_gain_upper=1-s('mixed',f)/s('query',a),
  versus_best_fixed_upper=1-s('mixed',f)/min(s('direct',a),s('refine',a)),both_strict=sum(x['prefer_ref']>0 and x['prefer_direct']>0 for x in a),
  strict_ref=s('prefer_ref',a),strict_direct=s('prefer_direct',a),ties=s('ties',a),
  max_gain_upper=max(1-y['mixed']/x['query'] for x,y in zip(a,f)),
  double_occupied_groups=sum(x['direct']-x['anchors']-x['groups'] for x in a),
  adaptive_path_gain_upper=sum(x['direct']-x['anchors']-x['groups'] for x in a)/(sum(x['direct']-x['anchors']-x['groups'] for x in a)+s('mixed',f)),
  query_prefers_ref=sum(x['refine']<x['direct'] for x in a)))
(r/'results20.json').write_text(json.dumps(dict(summary=summary,details=data),indent=2))
print(json.dumps(summary,indent=2))
