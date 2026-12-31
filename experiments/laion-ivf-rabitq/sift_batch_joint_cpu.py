"""Independent CPU replication of the shared-probe proxy using local TexMex SIFT1M."""
import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from batch_joint_probes import CEILING, FIXED, PREFIX, choose, costs, fit_gains, predict_gains, route, summarize

BATCH = 32
THREADS = 6
SEED = 41029
POLICIES = ('independent', 'passive', 'single_sponsor', 'joint')
TRAIN_ROWS = 4096
TEST_ROWS = 4096


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def vectors(path, dtype):
    header = np.fromfile(path, dtype='<i4', count=1).item()
    buf = np.memmap(path, dtype='<i4', mode='r').reshape(-1, header + 1)
    assert (buf[:, 0] == header).all()
    return np.ascontiguousarray(buf[:, 1:].view(dtype))


def coarse_geometry(base, learning):
    kmeans = faiss.Kmeans(128, 1024, niter=15, seed=SEED, gpu=False)
    kmeans.train(learning)
    centers = np.ascontiguousarray(kmeans.centroids, dtype='float32')
    labels = np.empty(len(base), dtype='int32')
    coarse = faiss.IndexFlatL2(128)
    coarse.add(centers)
    for begin in range(0,len(base),8192):
        labels[begin:begin+8192] = coarse.search(base[begin:begin+8192],1)[1].ravel()
    sizes = np.bincount(labels, minlength=1024)
    assert sizes.min() > 0 and sizes.sum() == len(base)
    return centers, labels, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    faiss.omp_set_num_threads(THREADS)
    paths = {p: args.source / f'sift_{p}.{ext}' for p, ext in
             [('learn','fvecs'), ('base','fvecs'), ('query','fvecs'), ('groundtruth','ivecs')]}
    base = vectors(paths['base'], '<f4')
    learning = vectors(paths['learn'], '<f4')
    queries = vectors(paths['query'], '<f4')
    assert (base.shape, learning.shape, queries.shape) == ((1_000_000,128),(100_000,128),(10_000,128))
    centers, labels, sizes = coarse_geometry(base, learning)
    fingerprints = lambda arr: {hashlib.sha256(row.tobytes()).digest() for row in arr}
    training, test = queries[:TRAIN_ROWS], queries[-TEST_ROWS:]
    assert not (fingerprints(training) & fingerprints(test))
    # Only the training slice of the official truth participates in fitting.
    gt_map = np.memmap(paths['groundtruth'],dtype='<i4',mode='r').reshape(10000,101)
    assert (gt_map[:,0]==100).all()
    train_cells, gaps = route(training, np.eye(128,dtype='float32'), centers)
    target = (train_cells[:,:,None] == labels[gt_map[:TRAIN_ROWS,1:11]][:,None,:]).sum(2)
    model = fit_gains(gaps, target)
    cells, test_gaps = route(test,np.eye(128,dtype='float32'), centers)
    gains = predict_gains(model, test_gaps)
    decisions, open_stats = [], {p: [0,0] for p in POLICIES}
    for i in range(0,len(test),BATCH):
        b_cells, b_gain = cells[i:i+BATCH], gains[i:i+BATCH]
        fixed = np.broadcast_to(np.arange(CEILING) < FIXED, b_cells.shape)
        budget = costs(fixed,b_cells,sizes)[2]
        plans = {'fixed':fixed}
        for p in POLICIES:
            plans[p], opened, joint = choose(p,b_cells,b_gain,sizes,budget)
            open_stats[p][0] += opened
            open_stats[p][1] += joint
        decisions.append(plans)
    truth = gt_map[-TEST_ROWS:,1:11]
    hits = (cells[:,:,None] == labels[truth][:,None,:]).sum(2)
    rec = {p:[] for p in ('fixed',*POLICIES)}
    for b, plans in enumerate(decisions):
        rows = slice(b*BATCH,(b+1)*BATCH)
        for p,plan in plans.items():
            recovered=(hits[rows]*plan).sum(1)
            loaded,scored,bill=costs(plan,cells[rows],sizes)
            rec[p].append([recovered.mean()/10,(recovered==10).mean(),loaded/BATCH,scored/BATCH,bill/BATCH])
    rng=np.random.default_rng(SEED)
    boot=rng.integers(len(decisions),size=(4000,len(decisions)))
    metrics=summarize(rec,boot)
    paired={}
    for a,b in [('independent','fixed'),('single_sponsor','independent'),('joint','single_sponsor'),('joint','independent')]:
        d=np.asarray(rec[a])-rec[b]
        margin=np.quantile(d[boot].mean(1),[.025,.975],axis=0)
        paired[a+'-'+b]=dict(coverage_delta=d[:,0].mean(),coverage_delta_ci95=margin[:,0].tolist(),cost_delta=d[:,-1].mean())
    # Integer-valued SIFT descriptors yield exact squared L2 distances. Check
    # the ten returned official distances against exhaustive search, allowing tied IDs.
    exact=faiss.IndexFlatL2(128)
    exact.add(base)
    check_ids=np.linspace(0,len(test)-1,16,dtype=int)
    dists, exact_ids=exact.search(test[check_ids],10)
    true_d=((base[truth[check_ids]]-test[check_ids,None,:])**2).sum(2)
    np.testing.assert_array_equal(dists,true_d)
    report=dict(corpus='TexMex SIFT1M, standard Euclidean queries and 100-NN ground truth',source=str(args.source),
                hashes={k:digest(p) for k,p in paths.items()},faiss=faiss.__version__,cpu_threads=THREADS,seed=SEED,
                rows=len(base),dim=128,coarse_lists=1024,kmeans_training='separate standard 100,000-vector learn.fvecs, 15 Lloyd iterations',
                centroids_sha256=hashlib.sha256(centers.tobytes()).hexdigest(),
                labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),min_list=int(sizes.min()),max_list=int(sizes.max()),
                train_query_range=[0,TRAIN_ROWS],test_query_range=[len(queries)-TEST_ROWS,len(queries)],ranges='half-open, no train/test query fingerprint overlap',
                batches=len(decisions),batch=BATCH,baseline_nprobe=FIXED,prefix=PREFIX,ceiling=CEILING,query_order='original',
                objective='loaded_rows + 0.25 * scored_rows, fixed nprobe=10 per-batch budget with physical list dedup',
                exact_truth_check=dict(sample_rows=(check_ids+len(queries)-TEST_ROWS).tolist(),all_top10_distances_exact=True),
                metrics=metrics,paired=paired,open_stats=open_stats,open_stats_fields=['new_cells','collectively_funded'],
                batch_records=rec, caveat='Coarse Top-10 coverage, including all selected-list vectors. Standard ID ties follow the original truth file. Proxy values only; no GPU or wall-clock claim.')
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(paired,indent=2))
    print({p:(round(v['top10_coverage'],6),round(v['cost'],2)) for p,v in metrics.items()})

if __name__=='__main__': main()
