"""Conditional predecessor coverage under independent seven-donor choices."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
train=json.loads((S/'train4096_io_trace.json').read_text())
test=json.loads((S/'test_io_trace.json').read_text())
counts=Counter(v for q in test for w in q for v in w)
train_counts=Counter(v for q in train for w in q for v in w)
eligible=np.array(sorted(v for v,c in counts.items() if c>=2 and train_counts[v]>=4))
rng=np.random.default_rng(73)
sample=set(map(int,rng.choice(eligible,size=min(1024,len(eligible)),replace=False)))
frequent=set(v for v,c in counts.items() if c>=8)
wanted=sample|frequent
def context_refs(traces):
    arrays=[];refs=defaultdict(list)
    for qi,q in enumerate(traces):
        flat=np.array([v for w in q for v in w],dtype=np.int32)
        arrays.append(flat)
        start=0
        for wave in q:
            for v in wave:
                if v in wanted:refs[v].append((qi,start))
            start+=len(wave)
    return arrays,refs
tra, trr=context_refs(train);tea,ter=context_refs(test)
def masks(v,arrays,refs):
    result=defaultdict(int)
    for i,(qi,end) in enumerate(refs[v]):
        bit=1<<i
        for donor in arrays[qi][:end]:result[int(donor)]|=bit
    return result
def greedy(patterns,k=7):
    covered=0;chosen=[]
    for _ in range(k):
        if not patterns:break
        best=max(patterns,key=lambda v:((patterns[v]&~covered).bit_count(),patterns[v].bit_count(),-v))
        gain=patterns[best]&~covered
        if not gain:break
        chosen.append(best);covered|=patterns[best]
    return chosen,covered
rows=[];exact=[]
for idx,v in enumerate(sorted(wanted)):
    test_masks=masks(v,tea,ter)
    if v in sample:
        train_masks=masks(v,tra,trr)
        donors,hit=greedy(train_masks)
        thit=0
        for donor in donors:thit|=test_masks.get(donor,0)
        test_best,optimistic=greedy(test_masks)
        restricted={d:m for d,m in test_masks.items() if d in train_masks}
        _, restricted_covered=greedy(restricted)
        evidence=0
        for mask in restricted.values():evidence|=mask
        popular=sorted(train_masks,key=lambda d:(-train_masks[d].bit_count(),d))[:7]
        popular_hit=0
        for donor in popular:popular_hit|=test_masks.get(donor,0)
        rows.append(dict(vector=v,train_contexts=len(trr[v]),test_contexts=len(ter[v]),train_covered=hit.bit_count(),test_covered=thit.bit_count(),test_fitted_covered=optimistic.bit_count(),test_pair_evidence_covered=evidence.bit_count(),test_fitted_train_supported_covered=restricted_covered.bit_count(),train_frequency_test_covered=popular_hit.bit_count(),donors=donors))
    if v in frequent:
        chosen,covered=greedy(test_masks)
        nonempty=(0 if not test_masks else 0)
        for mask in test_masks.values():nonempty|=mask
        need_exact=(covered!=nonempty)
        optimum=covered.bit_count()
        min_donors=len(chosen)
        if need_exact:
            patterns=sorted(set(test_masks.values()))
            # Maximize covered contexts with <=7 independent donor selections.
            m=len(patterns);n=len(ter[v])
            mat=np.zeros((n+1,m+n))
            for j,mask in enumerate(patterns):
                for i in range(n):mat[i,j]=-bool(mask&(1<<i))
            for i in range(n):mat[i,m+i]=1
            mat[-1,:m]=1
            objective=np.r_[np.zeros(m),-np.ones(n)]
            sol=milp(objective,integrality=np.ones(m+n),bounds=Bounds(0,1),
                     constraints=LinearConstraint(mat,-np.inf,np.r_[np.zeros(n),7]),
                     options={'time_limit':10})
            assert sol.success,sol.message
            optimum=round(-sol.fun)
        exact.append(dict(vector=v,contexts=len(ter[v]),nonempty_contexts=nonempty.bit_count(),max_covered_seven=optimum,greedy_donors=min_donors,solved=need_exact))
    if idx%200==0: print(idx,flush=True)
# Frontier event coverage, using logical occurrences but physical HBF demand only.
seen_train=set(train_counts)
coverage=Counter()
page=np.load(S/'layouts/gorder4096_strict.npy')//8
for q in test:
    seenpages=set()
    for w in q:
        if not w:continue
        p={int(page[v]) for v in w}
        covered=all(v in seen_train for v in w)
        misses=bool(p-seenpages)
        coverage['waves']+=1;coverage['all_vertices_seen']+=covered
        coverage['seen_but_compulsory']+=covered and misses
        seenpages.update(p)
parents={}
def root(x):
    parents.setdefault(x,x)
    while parents[x]!=x:
        parents[x]=parents[parents[x]];x=parents[x]
    return x
for row in rows:
    for donor in row['donors']:
        parents[root(donor)]=root(row['vector'])
components=Counter(root(v) for v in parents)
incompatible=sum(components[root(r['vector'])]>8 for r in rows)
out={'independent_donor_partition_conflicts':dict(components=len(components),oversized_components=sum(n>8 for n in components.values()),maximum_component_size=max(components.values()),sampled_targets_in_oversized_components=incompatible),
     'sample_scope' :'1024 uniform sampled vectors with >=2 test and >=4 train contexts; each target independently chooses up to7 precursor donors; mutual page partition and buffer constraints relaxed',
     'sample_rows':rows,'frequent_exact':exact,'frontier_training_coverage':dict(coverage)}
out['summary']={
 'sample_vectors':len(rows),
 'train_contexts':sum(r['train_contexts'] for r in rows),
 'train_contexts_covered':sum(r['train_covered'] for r in rows),
 'test_contexts':sum(r['test_contexts'] for r in rows),
 'test_contexts_covered_by_train_donors':sum(r['test_covered'] for r in rows),
 'test_contexts_covered_by_test_donors':sum(r['test_fitted_covered'] for r in rows),
 'test_contexts_with_any_train_supported_predecessor':sum(r['test_pair_evidence_covered'] for r in rows),
 'test_contexts_covered_by_train_supported_test_fitted_donors':sum(r['test_fitted_train_supported_covered'] for r in rows),
 'test_contexts_covered_by_train_frequency_donors':sum(r['train_frequency_test_covered'] for r in rows),
 'frequent_vectors':len(exact),
 'frequent_with_positive_seven_slot_conflict':sum(r['max_covered_seven']<r['nonempty_contexts'] for r in exact),
 'frequent_uncoverable_contexts':sum(r['nonempty_contexts']-r['max_covered_seven'] for r in exact),
 'frequent_milps':sum(r['solved'] for r in exact)}
(R/'context_conflicts.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out['summary'],indent=2));print(coverage)
