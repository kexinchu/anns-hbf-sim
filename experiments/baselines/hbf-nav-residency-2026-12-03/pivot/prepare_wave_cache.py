"""Train disjoint adjacency sets against real 32-query synchronous miss waves.

This is a fixed-training-path objective, not HBF latency or GPU evidence.
All numerical execution is guarded to the authorized remote hosts.
"""
import socket
assert socket.gethostname().split('.')[0] in ('cloudsys01','cloudsys02','kexin-server'), 'Remote execution only'
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

class Waves:
    def __init__(self, flat, qids, lengths, pages, n_nodes, context_size, first_chargeable_step=1):
        assert first_chargeable_step in (0,1)
        self.first_chargeable_step=first_chargeable_step
        self.n=n_nodes; self.nq=len(lengths); self.context=context_size
        assert self.nq % context_size == 0
        self.ncontexts=self.nq//context_size; self.maxlen=int(lengths.max())
        assert np.all(lengths>0) and lengths.sum()==len(flat)
        assert np.array_equal(qids,np.repeat(np.arange(self.nq),lengths))
        assert np.all((flat>=0)&(flat<n_nodes))
        assert len(np.unique(pages))==len(pages) and np.all((pages>=0)&(pages<n_nodes))
        self.pages=np.asarray(pages,dtype=np.int32); self.page_mask=np.zeros(n_nodes,bool);self.page_mask[pages]=True
        starts=np.r_[0,np.cumsum(lengths[:-1],dtype=np.int64)]
        step=np.arange(len(flat),dtype=np.int64)-np.repeat(starts,lengths)
        eligible=step>=first_chargeable_step  # Pivot translated first node is an external request.
        self.total_step_ge1=int(eligible.sum())
        eligible &= ~self.page_mask[flat]
        self.nodes=np.asarray(flat[eligible],dtype=np.int32)
        self.qids=np.asarray(qids[eligible],dtype=np.int32)
        self.wave=np.asarray((qids[eligible]//context_size)*self.maxlen+step[eligible],dtype=np.int32)
        self.slots=self.ncontexts*self.maxlen
        self.freq=np.bincount(self.nodes,minlength=n_nodes)

    def evaluate(self, ids, details=False):
        ids=np.asarray(ids,dtype=np.int32)
        assert np.all((ids>=0)&(ids<self.n)) and len(np.unique(ids))==len(ids)
        assert not np.any(self.page_mask[ids]), 'Page and adjacency sets must be disjoint'
        cached=np.zeros(self.n,bool);cached[ids]=True
        missing=~cached[self.nodes]
        counts=np.bincount(self.wave[missing],minlength=self.slots)
        metrics=dict(nonempty_external_waves=int(np.count_nonzero(counts)),
            external_node_occurrences=int(missing.sum()),
            mean_misses_per_query=float(missing.sum()/self.nq))
        if details:
            metrics['per_context_external_waves']=np.count_nonzero(counts.reshape(self.ncontexts,self.maxlen),axis=1).tolist()
        return metrics,counts

    def fill(self, ordered, k, fallback):
        assert 0<=k<=self.n-len(self.pages)
        selected=self.page_mask.copy();result=[]
        for src in [ordered,fallback]:
            for lo in range(0,len(src),1000000):
                block=np.asarray(src[lo:lo+1000000],dtype=np.int32)
                block=block[~selected[block]][:k-len(result)]
                result.extend(block.tolist());selected[block]=True
                if len(result)==k:return np.asarray(result,dtype=np.uint32)
        for lo in range(0,self.n,1000000):
            block=np.arange(lo,min(self.n,lo+1000000),dtype=np.int32)
            block=block[~selected[block]][:k-len(result)]
            result.extend(block.tolist());selected[block]=True
            if len(result)==k:return np.asarray(result,dtype=np.uint32)
        raise AssertionError('Insufficient disjoint node capacity')

    def rank_scores(self, score, hotpos, k, fallback):
        ids=np.flatnonzero(score>0)
        ordered=ids[np.lexsort((ids,hotpos[ids],-self.freq[ids],-score[ids]))]
        return self.fill(ordered,k,fallback)

    def complete_small_waves(self,k,hotpos,fallback):
        # CSR of unique residual node IDs in each real wave, after removing fixed page hits.
        if not len(self.nodes):return self.fill([],k,fallback)
        order=np.lexsort((self.nodes,self.wave));ww=self.wave[order];nn=self.nodes[order]
        unique=np.r_[True,(ww[1:]!=ww[:-1])|(nn[1:]!=nn[:-1])]
        ww=ww[unique];nn=nn[unique]
        sizes=np.bincount(ww,minlength=self.slots);offsets=np.r_[0,np.cumsum(sizes)]
        freqsum=np.bincount(ww,weights=self.freq[nn],minlength=self.slots)
        active=np.flatnonzero(sizes)
        ordered=active[np.lexsort((active,-freqsum[active]/sizes[active],sizes[active]))]
        selected=np.zeros(self.n,bool);chosen=[]
        for w in ordered:
            nodes=nn[offsets[w]:offsets[w+1]];missing=nodes[~selected[nodes]]
            if len(missing)<=k-len(chosen):
                chosen.extend(missing.tolist());selected[missing]=True
            if len(chosen)==k:break
        # Saturated observed paths are filled deterministically; padding is not a claimed gain.
        return self.fill(np.asarray(chosen,dtype=np.int32),k,fallback)

def train(problem,hot,pagerank,k,iterations):
    # Match requested baseline exactly: source frequency-with-onehop-ties, minus page prefix.
    baseline=problem.fill(hot,k,pagerank)
    hotpos=np.full(problem.n,problem.n,dtype=np.int32)
    hotpos[hot]=np.arange(len(hot),dtype=np.int32)
    best=baseline.copy();initial,_=problem.evaluate(best);best_metric=initial
    history=[]
    def consider(label,ids):
        nonlocal best,best_metric
        metric,counts=problem.evaluate(ids)
        history.append(dict(candidate=label,**metric,same_as_baseline=bool(np.array_equal(np.sort(ids),np.sort(baseline)))))
        key=lambda x:(x['nonempty_external_waves'],x['external_node_occurrences'])
        if key(metric)<key(best_metric):best=ids.copy();best_metric=metric
        return counts
    consider('residual_hot_initial',baseline)
    if k and initial['nonempty_external_waves']:
        candidate=problem.complete_small_waves(k,hotpos,pagerank)
        consider('complete_small_residual_waves_then_frequency_fill',candidate)
        current=best.copy();seen=set()
        for it in range(iterations):
            fingerprint=hashlib.sha256(np.sort(current).astype('<u4').tobytes()).hexdigest()
            if fingerprint in seen:break
            seen.add(fingerprint)
            _,counts=problem.evaluate(current)
            weights=1.0/np.maximum(counts,1)
            # Include already cached occurrences, retaining credit for completed waves.
            score=np.bincount(problem.nodes,weights=weights[problem.wave],minlength=problem.n)
            current=problem.rank_scores(score,hotpos,k,pagerank)
            consider(f'inverse_current_missing_count_iteration_{it}',current)
    # Independent, exact additive objective for the single-query uniform-cost negative control.
    ids=np.flatnonzero(problem.freq)
    mean_rank=ids[np.lexsort((ids,hotpos[ids],-problem.freq[ids]))]
    mean_opt=problem.fill(mean_rank,k,pagerank)
    mean_metric,_=problem.evaluate(mean_opt)
    optimum=int(len(problem.nodes)-problem.freq[mean_opt].sum())
    assert mean_metric['external_node_occurrences']==optimum
    assert best_metric['external_node_occurrences']>=optimum
    assert best_metric['nonempty_external_waves']<=initial['nonempty_external_waves']
    return baseline,best,dict(history=history,negative_control=dict(
        definition=f'Fixed paths, uniform per-occurrence miss cost, step>={problem.first_chargeable_step}, same fixed page prefix and K disjoint adjacency nodes',
        exact_minimum_external_occurrences=optimum,
        residual_source_hot_external_occurrences=initial['external_node_occurrences'],
        source_hot_is_mean_optimal=initial['external_node_occurrences']==optimum,
        selected_critical_external_occurrences=best_metric['external_node_occurrences'],
        selected_does_not_beat_exact_frequency_optimum=True,
        note='Source hot counts include step0; if an uncharged entry is outside P it can differ from the exact step>=1 optimum.'),
        training_saturated=initial['nonempty_external_waves']==0,
        same_set_as_baseline=bool(np.array_equal(np.sort(best),np.sort(baseline))))

def self_test():
    paths=[[0,1,2],[0,3,4],[0,2,5],[0,4,5]]
    lengths=np.array([len(x) for x in paths]);flat=np.array(sum(paths,[]));qid=np.repeat(np.arange(4),lengths)
    p=Waves(flat,qid,lengths,np.array([1]),7,2)
    hot=np.array([2,4,5,3,1,0,6],dtype=np.uint32)
    assert p.evaluate([2])[0]['nonempty_external_waves']==4
    assert p.evaluate([3])[0]['nonempty_external_waves']==3
    assert p.evaluate([2])[0]['external_node_occurrences']==5
    assert p.evaluate([3])[0]['external_node_occurrences']==6
    baseline,critical,meta=train(p,hot,hot,1,4)
    assert meta['negative_control']['exact_minimum_external_occurrences']==5
    assert p.evaluate(critical)[0]['nonempty_external_waves']<=4
    assert not np.any(np.isin(critical,p.pages)) and len(critical)==1
    # Two alternating misses form TWO synchronous external waves, not max(1,1)=one.
    a=Waves(flat[:6],qid[:6],lengths[:2],np.array([],dtype=int),7,2)
    assert a.evaluate([1,4])[0]['nonempty_external_waves']==2
    assert a.evaluate([1,4])[0]['external_node_occurrences']==2
    pivot=Waves(flat[:6],qid[:6],lengths[:2],np.array([],dtype=int),7,2,first_chargeable_step=0)
    assert pivot.evaluate([1,4])[0]['nonempty_external_waves']==3
    assert pivot.evaluate([1,4])[0]['external_node_occurrences']==4
    assert pivot.evaluate([0,1,4])[0]['nonempty_external_waves']==2
    try:p.evaluate([1])
    except AssertionError:pass
    else:raise AssertionError('Overlap must fail')
    z=Waves(flat,qid,lengths,np.arange(1,6),7,2)
    b,c,m=train(z,hot,hot,1,2)
    assert m['training_saturated'] and np.array_equal(b,c)
    print(json.dumps(dict(passed=True,tests=['real_wave_not_max_chain','step0_excluded','pivot_step0_charged','fixed_page_hits',
        'strict_disjointness','exact_mean_negative_control','baseline_retained','saturation_no_invented_gain']),indent=2))

def main():
    root=Path('/home/kec23008/hbf-nav-residency-2026-12-03/rankings')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paths',type=Path,default=root/'train_paths.npz')
    ap.add_argument('--source-manifest',type=Path,default=root/'manifest.json')
    ap.add_argument('--page-ranking',type=Path,default=root/'frequency_onehop.u32')
    ap.add_argument('--hot-ranking',type=Path,default=root/'frequency_tie_onehop.u32')
    ap.add_argument('--page-count',type=int);ap.add_argument('--adj-capacity',type=int)
    ap.add_argument('--out',type=Path);ap.add_argument('--context-size',type=int,default=32,choices=[32])
    ap.add_argument('--iterations',type=int,default=8);ap.add_argument('--node-count',type=int,default=10004480)
    ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:self_test();return
    if a.page_count is None or a.adj_capacity is None or a.out is None:ap.error('--page-count, --adj-capacity, --out are required')
    if min(a.page_count,a.adj_capacity,a.iterations)<0:ap.error('counts and iterations must be nonnegative')
    t=time.perf_counter();source=json.loads(a.source_manifest.read_text())
    assert source['train_rows']==[0,4096] and source['validation_rows']==[4096,4608] and source['test_rows']==[4608,8704]
    assert source['artifact_status'].startswith('corrected_')
    assert source.get('paths_include_initial_entry') is True, 'Explicit normalized step0 provenance is required'
    chargeable=source.get('initial_entry_chargeable',False)
    assert isinstance(chargeable,bool)
    assert source.get('source_step0_provenance'), 'Record how request traces and expanded traces represent the starter'
    assert source['files'][a.page_ranking.name]==sha(a.page_ranking), 'Page ranking no longer matches frozen training manifest'
    data=np.load(a.paths,allow_pickle=False);flat=data['ids'];qids=data['query_ids'];lengths=data['lengths']
    assert len(lengths)==4096 and qids.min()==0 and qids.max()==4095
    starts=np.r_[0,np.cumsum(lengths[:-1],dtype=np.int64)]
    if chargeable:
        assert source['training_entry_kind']=='pivot_per_query'
        entry_file=Path(source['entry_ids_path'])
        assert sha(entry_file)==source['entry_ids_sha256']
        entries=np.load(entry_file,allow_pickle=False)
        assert entries.shape==(4096,) and np.array_equal(flat[starts],entries)
    else:
        assert isinstance(source.get('training_entry_node'),int)
        assert np.all(flat[starts]==source['training_entry_node'])
    pagerank=np.fromfile(a.page_ranking,dtype='<u4');hot=np.fromfile(a.hot_ranking,dtype='<u4')
    assert len(np.unique(pagerank))==len(pagerank) and np.all(pagerank<a.node_count)
    assert len(np.unique(hot))==len(hot) and np.all(hot<a.node_count)
    assert a.page_count<=len(pagerank) and a.adj_capacity<=a.node_count-a.page_count
    # Independently bind the source baseline rank to these exact training paths and page-rank ties.
    allfreq=np.bincount(flat,minlength=a.node_count);pos=np.full(a.node_count,a.node_count,dtype=np.int32)
    pos[pagerank]=np.arange(len(pagerank),dtype=np.int32);positive=np.flatnonzero(allfreq)
    expected=positive[np.lexsort((positive,pos[positive],-allfreq[positive]))]
    assert np.array_equal(hot,expected), 'Hot ranking is not frequency/onehop-tie ranking of these training paths'
    pages=pagerank[:a.page_count].copy();problem=Waves(flat,qids,lengths,pages,a.node_count,a.context_size,first_chargeable_step=0 if chargeable else 1)
    baseline,critical,meta=train(problem,hot,pagerank,a.adj_capacity,a.iterations)
    assert len(baseline)==len(critical)==a.adj_capacity
    a.out.mkdir(parents=True,exist_ok=False)
    # Both membership sets use the same ascending-ID placement, isolating membership from slot order.
    pages.astype('<u4').tofile(a.out/'page_prefix.u32')
    np.sort(baseline).astype('<u4').tofile(a.out/'residual_hot.u32')
    np.sort(critical).astype('<u4').tofile(a.out/'critical_waves.u32')
    metrics={name:problem.evaluate(ids,details=True)[0] for name,ids in [('baseline',baseline),('critical',critical)]}
    meta.update(complete=True,host=socket.gethostname(),numerical_execution='CPU only; no CUDA imports or execution',
        objective=f'sum of nonempty external-request waves in fixed training paths; context32, step>={problem.first_chargeable_step}; cache hits still advance one original step',
        limitation='Exact wave count for recorded paths/groups, not bank latency, sense count, queueing, GPU time, or end-to-end prediction',
        grouping='Original source query order, consecutive 32-query contexts; no regrouping using test information',
        split=dict(training=[0,4096],calibration=[4096,4608],test=[4608,8704]),
        source_query_identity=source['query_identity_rule'],
        training_entry_node=source.get('training_entry_node'),initial_entry_chargeable=chargeable,first_chargeable_step=problem.first_chargeable_step,source_step0_provenance=source['source_step0_provenance'],
        page_count=a.page_count,adjacency_capacity=a.adj_capacity,strictly_disjoint=True,
        page_id_semantics='cache keys equal original node IDs; actual full-record index page is node_id+1 (page0 is header); not packed-raw page IDs',
        exact_capacity_only=True,output_order='ascending node ID in both adjacency sets; do not reuse prefixes for another K or P',
        context_size=a.context_size,iterations_requested=a.iterations,node_count=a.node_count,
        metrics=metrics,seconds=time.perf_counter()-t,
        source_inputs={str(f.resolve()):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in
            [a.paths,a.source_manifest,a.page_ranking,a.hot_ranking]},
        script_sha256=sha(__file__),output_files={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in a.out.glob('*.u32')})
    (a.out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(dict(out=str(a.out),page_count=a.page_count,adjacency_capacity=a.adj_capacity,metrics=metrics,
        same_set_as_baseline=meta['same_set_as_baseline'],negative_control=meta['negative_control']),indent=2),flush=True)

if __name__=='__main__':main()
