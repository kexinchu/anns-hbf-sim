"""Cross over an exogenous paid IVF list vs a matched placebo for the same target query."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/laion-ivf-rabitq"))
from batch_joint_probes import fit_gains, predict_gains, route
from batch_shared_probes import read_geometry

SEED = 739051
TILE = 32
FIT = "graph-v1"
TEST = "data"


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_pairs(cells, sizes, strict):
    rng = np.random.default_rng(SEED)
    result = []
    tiles = ((sizes + TILE-1)//TILE) * TILE
    for q, choices in enumerate(cells):
        possible = []
        for a in range(6, 16):
            for b in range(a+1, 40):
                na, nb = sizes[choices[[a,b]]]
                if tiles[choices[a]] != tiles[choices[b]] or 100*max(na,nb) > 102*min(na,nb):
                    continue
                if strict and na != nb:
                    continue
                possible.append((a,b))
        for i in rng.permutation(len(possible)):
            a,b = possible[i]
            cb = choices[b]
            matched = (tiles == tiles[cb]) & (100*np.maximum(sizes,sizes[cb]) <= 102*np.minimum(sizes,sizes[cb]))
            if strict:
                matched &= sizes == sizes[cb]
            matched[choices] = False
            candidates = np.flatnonzero(matched)
            if len(candidates):
                c = int(rng.choice(candidates))
                result.append((q, a, b, int(choices[a]), int(cb), c, int(tiles[cb])))
                break
    return np.asarray(result)


def policies(pairs, estimates, rank_gain, strict, sizes):
    q,a,b,ca,cb,cc,pad = pairs.T
    # All plans give each target one list. A and B are real whole lists. In
    # the first world the donor loads and scores C; in the second it does B.
    # C lies outside the target's 40-list candidate horizon.
    independent = np.ones(len(q), dtype=bool)
    no_a = ~independent
    # Within each identical load size, select exactly half of trials to fund
    # the extra cold A when B is warm. Fix ties with a common random key.
    rng = np.random.default_rng(SEED+1)
    ties = rng.random(len(q))
    groups = sizes[ca] if strict else pad
    def fund(priority):
        selected = np.zeros(len(q), dtype=bool)
        for n in np.unique(groups):
            ids = np.flatnonzero(groups == n)
            order = np.lexsort((ties[ids], -priority[ids]))
            selected[ids[order[:len(ids)//2]]] = True
        return selected
    rank = fund(b.astype(float))
    rank_learned = fund(rank_gain[a] - rank_gain[b])
    gap = fund(estimates[q,a] - estimates[q,b])
    lottery = fund(rng.random(len(q)))
    states = {
        "independent_A": (independent, independent),
        "independent_learned_gain": (estimates[q,a] >= estimates[q,b], estimates[q,a] >= estimates[q,b]),
        # Direct gain / marginal cost (one opening row plus 0.25 per score)
        # without a forced swap quota. Both possible target lists have equal
        # charged length. Its aggregate spending is reported separately.
        "unrationed_gain_per_price": (estimates[q,a] >= estimates[q,b],
                                       .25*estimates[q,a] >= 1.25*estimates[q,b]),
        "always_join": (independent, no_a),
        "blind_rank_gap": (gap, gap),
        "paired_funding_lottery": (independent, lottery),
        "fixed_rank": (independent, rank),
        "rank_only_gain": (independent, rank_learned),
        "rank_gap_gain": (independent, gap),
    }
    observed = rng.random(len(q)) < .5
    return states, observed


def summarize(pairs, plans, observed, hits, prefix, sizes, strict):
    q,a,b,ca,cb,cc,pad = pairs.T
    s_a,s_b,s_c = sizes[ca],sizes[cb],sizes[cc]
    # The strict sample uses actual row counts throughout (no padding).
    charged = s_a if strict else pad
    h_a,h_b = hits[q,a],hits[q,b]
    summary, observations = {}, {}
    for name,(sham_a, paid_a) in plans.items():
        worlds = []
        payment = []
        unpadded_payment = []
        for use_a, donor_b in [(sham_a,False),(paid_a,True)]:
            h = np.where(use_a,h_a,h_b)
            real_q = np.where(use_a,s_a,s_b)
            donor = s_b if donor_b else s_c
            needs_load = use_a if donor_b else np.ones(len(q),dtype=bool)
            loaded = charged * (1+needs_load.astype(int))
            scored = charged * 2   # donor + target, one complete list each
            real_load = donor + needs_load * real_q
            real_scores = donor + real_q
            bill = loaded + .25*scored
            unpadded = real_load + .25*real_scores
            worlds.append(h)
            payment.append(bill)
            unpadded_payment.append(unpadded)
        sham, paid = worlds
        observations[name] = np.asarray(worlds)
        summary[name] = dict(
            target_extra_hits_sham=int(sham.sum()),target_extra_hits_paid=int(paid.sum()),
            target_extra_hits_both=int(sham.sum()+paid.sum()),
            recovered_in_both_including_prefix=int(2*prefix[q].sum()+sham.sum()+paid.sum()),
            total_charged_rows=dict(load=int(np.sum(payment)-.25*4*charged.sum()),score=int(4*charged.sum())),
            paired_total_proxy=float(np.sum(payment)),
            paired_total_unpadded_proxy=float(np.sum(unpadded_payment)),
            sham_to_paid_changed=int(np.count_nonzero(sham_a != paid_a)),
            paid_chose_a=int(paid_a.sum()),paid_chose_b=int((~paid_a).sum()),
            better_in_paid=int((paid>sham).sum()),worse_in_paid=int((paid<sham).sum()),
            randomized_single_world_hits=int(np.where(observed,paid,sham).sum()))
    controls = ("blind_rank_gap","paired_funding_lottery","fixed_rank","rank_only_gain","rank_gap_gain")
    assert len({summary[m]["paired_total_proxy"] for m in controls}) == 1
    assert len({summary[m]["total_charged_rows"]["score"] for m in plans}) == 1
    if strict:
        assert all(summary[m]["paired_total_proxy"] == summary[m]["paired_total_unpadded_proxy"] for m in plans)
    rng = np.random.default_rng(SEED+2)
    batch = q//32
    size = np.bincount(batch, minlength=32)
    boot = rng.integers(32,size=(4000,32))
    differences = {}
    for control in plans:
        if control == "rank_gap_gain":
            continue
        delta = observations["rank_gap_gain"] - observations[control]
        all_hits = delta.sum(axis=0)
        cluster_total = np.bincount(batch,weights=all_hits,minlength=32)
        draws = 100*cluster_total[boot].sum(axis=1)/(20*size[boot].sum(axis=1))
        differences[control] = dict(delta_hits_both=int(all_hits.sum()),
            top10_coverage_delta_pp=100*all_hits.sum()/(20*len(q)),
            paired_original_order_batch_bootstrap_ci95_pp=np.quantile(draws,[.025,.975]).tolist(),
            net_better_targets=int((all_hits>0).sum()),net_worse_targets=int((all_hits<0).sum()))
    traces = [dict(q=int(q[i]),a_rank=int(a[i]+1),b_rank=int(b[i]+1),a=int(ca[i]),b=int(cb[i]),c=int(cc[i]),
                   real_size=[int(s_a[i]),int(s_b[i]),int(s_c[i])],charged=int(charged[i]),
                   hits=[int(h_a[i]),int(h_b[i])],prefix_hits=int(prefix[q[i]]),
                   assigned_paid=bool(observed[i]),
                   choice_A={m:[bool(x[i]),bool(y[i])] for m,(x,y) in plans.items()})
              for i in range(len(q))]
    return dict(queries=len(q),trials_including_both_states=2*len(q),assignment_observed_paid=int(observed.sum()),
                eligible_truth_hit_A=int(h_a.sum()),eligible_truth_hit_B=int(h_b.sum()),prefix_hits=int(prefix[q].sum()),
                distinct_covered_queries_in_either_list=int(np.count_nonzero(h_a+h_b)),
                mean_real_A_B_length_difference=float(abs(s_a-s_b).mean()),unconditional_fraction_recoverable_in_either=float(np.maximum(h_a,h_b).mean()/10),
                costs="Only marginal donor+target; the identical six-prefix, routing and planner are excluded. Score one real list per participant per world.",
                metrics=summary,paired_rank_gap_minus_control=differences,per_target=traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path); parser.add_argument("out",type=Path)
    args = parser.parse_args()
    sizes,r,centers,labels = read_geometry(args.archive)
    paths = {t:args.archive/t/"query.npy" for t in (FIT,TEST)}
    fit_q, test_q = np.load(paths[FIT]),np.load(paths[TEST])
    assert (len(fit_q),len(test_q))==(4096,1024)
    assert not {x.tobytes() for x in fit_q} & {x.tobytes() for x in test_q}
    fc,fg=route(fit_q,r,centers)
    tc,tg=route(test_q,r,centers)
    fit_truth=np.load(args.archive/FIT/"truth.npy")
    target=(fc[:,:,None]==labels[fit_truth][:,None,:]).sum(axis=2)
    estimates=predict_gains(fit_gains(fg,target),tg)
    rank_gain=target.mean(axis=0)
    frozen={}
    for strict in (False,True):
        pairs=make_pairs(tc,sizes,strict)
        states,observed=policies(pairs,estimates,rank_gain,strict,sizes)
        frozen[strict]=(pairs,states,observed)
    truth=np.load(args.archive/TEST/"truth.npy")
    hits=(tc[:,:,None]==labels[truth][:,None,:]).sum(axis=2)
    report=dict(seed=SEED,corpus="LAION 1M 512D, 1024 IVF lists",fit=4096,eval=1024,
        data_hash={str(p.relative_to(args.archive)):fingerprint(p) for p in
                    [*paths.values(),args.archive/FIT/"truth.npy",args.archive/TEST/"truth.npy",args.archive/"layout-v1/slot-by-id.npy"]},
        design="Each eligible target has one random A rank 7-16 with a farther B at rank <=40 and a size-matched placebo C outside top 40. A and B both lie outside the common prefix of six. Donor loads+scores B or C in a paired crossover. Exactly one whole target list is scored. Treated and placebo full counterfactuals precede an independent fair coin for observed state. All held-out choices frozen before loading truth.",
        rationing="In paid state each controlled policy may fund A for floor(n/2) opportunities per exact charge stratum. Each sham state always costs one new load, regardless of A/B. Independent-A always scores A. Blind_rank_gap commits once to A/B in both states using the same paid-world half as rank_gap_gain. Fixed-rank funds largest B rank first. Rank-only gain learns mean gains per rank. Rank+gap learns training-only 8 gap bins/rank. Original 32-query blocks bootstrap paired frozen decisions, conditional on global quotas; unpadded cost also shown.",
        limitations="Previously examined holdout. C and B donor selections are controlled potential outcomes, not natural arrival/semantic workloads. First policy experiment uses 32-row charged tiles with <=2% real list size mismatch. Secondary exact-sized trial requires an additional equal-sized placebo; its eligible population differs. No latency, scores or cache behavior measured. Top10 coverage from original archived ground truth and universal corpus ID-to-list mapping equals per-list exact recovery.")
    for strict,v in frozen.items():
        report["exact_equal_rows" if strict else "matched_32row_tiles"]=summarize(*v,hits,hits[:,:6].sum(axis=1),sizes,strict)
    args.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
    for k in ["matched_32row_tiles","exact_equal_rows"]:
        block=report[k]; print(k,block["queries"])
        print([(m,d["target_extra_hits_both"],d["sham_to_paid_changed"],d["paired_total_proxy"]) for m,d in block["metrics"].items()])
        print(block["paired_rank_gap_minus_control"]["rank_only_gain"])

if __name__=="__main__":
    main()
