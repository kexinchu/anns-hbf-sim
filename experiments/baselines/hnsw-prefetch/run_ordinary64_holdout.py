from run_causal import *
assert (R/'causal_frozen_selection.json').exists()
q=load('holdout');out={'scope':'predeclared matched-budget supplementary ordinary k8 b64, no retuning','results':{}}
for layout,(p,b) in layouts().items():
 out['results'][layout]=evaluate(q,p,b,dict(policy='ordinary',candidate_k=8,budget=64))
 save('ordinary64_holdout.json',out)
 print(layout,out['results'][layout]['summary'],flush=True)
