import json,numpy as np
from native_benchmark import Inputs,R
data=Inputs('validation');results={}
for model in ['pq4','pq8','pq16','pca4','pca8','pca16','pq4c','pq8c','pq16c','pq4t','pq8t','pq16t']:
 p=R/f'native_neon_validation_{model}.npz'
 if not p.exists():continue
 out=np.load(p)['parent_ids'];ref=np.load(R/f'validation_{model}_scores.npz');bad=[];set_bad=0
 for w in range(data.nw):
  ids=np.r_[data.kids[data.koff[w]:data.koff[w+1]],data.fids[data.foff[w]:data.foff[w+1]]]
  scores=np.r_[ref['queue_scores'][ref['queue_offsets'][w]:ref['queue_offsets'][w+1]],ref['frontier_scores'][ref['frontier_offsets'][w]:ref['frontier_offsets'][w+1]]]
  expected=ids[np.lexsort((ids,scores))][:4];native=out[w,:len(expected)]
  if not np.array_equal(expected,native):
   bad.append(w);set_bad+=set(expected)!=set(native)
 results[model]={'waves':data.nw,'top4_order_mismatches':len(bad),'top4_set_mismatches':set_bad,'mismatch_wave_indices':bad}
 print(model,results[model],flush=True)
(R/'native_neon_score_validation.json').write_text(json.dumps(results,indent=2))
