"""Clairvoyant policy constrained to the pages already exposed by each real GPU wave."""
import numpy as np
from oracle import BANKS, select_pages


def select_visible_stages(required,visible,budgets):
    """Return [pages per wave], optimum residual sense depth, and visibility diagnostics.

    Each stage has an independent, nontransferable issuance budget. Pages visible in a
    prior stage may be held for later issuance. Final-demand membership is known only to
    this comparator. Its primary depth optimum is exact; its transfer tie break is a
    feasible selection, not a proof of transfer optimality under the stage constraints.
    """
    nstage=len(visible)
    budget=np.asarray(budgets,dtype="i8")
    if nstage==0 or budget.shape!=(nstage,) or np.any(budget<0):
        raise ValueError("invalid stage budgets")
    need=np.unique(np.asarray(required,dtype="i4"))
    page_stage={}
    for stage, wave in enumerate(visible):
        for p in np.intersect1d(need,wave):
            page_stage.setdefault(int(p),stage)
    suffix_capacity=np.cumsum(budget[::-1])[::-1]
    bank,counts=np.unique(need%BANKS,return_counts=True)
    by_bank={}
    for p,t in page_stage.items():
        by_bank.setdefault(p%BANKS,[]).append((t,p))
    for available in by_bank.values():
        available.sort()
    selected=[]
    for depth in range(int(counts.max(initial=0))+1):
        mandatory=[]
        for b, count in zip(bank[counts>depth],counts[counts>depth]):
            available=by_bank.get(int(b),())
            floor=int(count)-depth
            if len(available)<floor:
                break
            mandatory.extend(available[:floor])
        else:
            starts=np.bincount([t for t,_ in mandatory],minlength=nstage)
            suffix=np.cumsum(starts[::-1])[::-1]
            if np.all(suffix<=suffix_capacity):
                selected=[p for _,p in mandatory]
                break
    remaining=np.setdiff1d(need,selected)
    eligible=np.setdiff1d(np.fromiter(page_stage,dtype="i4"),selected)
    # Allocate remaining opportunities in transfer-aware bank order, admitting a
    # page only while a matching to its own-or-later issue slots remains possible.
    order=select_pages(remaining,len(eligible),eligible)
    for p in order:
        if len(selected)>=suffix_capacity[0]:
            break
        t=page_stage[int(p)]
        if (suffix[:t+1]<suffix_capacity[:t+1]).all():
            selected.append(int(p))
            suffix[:t+1]+=1
    by_stage=[[] for _ in visible]
    for p in selected:
        by_stage[page_stage[p]].append(p)
    queue=[]; sent=[]
    for s, available in enumerate(by_stage):
        queue.extend(available)
        k=min(len(queue),int(budget[s]))
        sent.append(np.array(queue[:k],dtype="i4"))
        del queue[:k]
    assert not queue
    return sent,depth,dict(visible_useful=len(page_stage),issued=len(selected))


def saturate_stages(required,visible,budgets,selections):
    """Spend every wave's recorded credits on distinct, already-visible physical pages."""
    need=set(map(int,required))
    observed=set()
    used=set()
    output=[]
    for wave,cap,planned in zip(visible,budgets,selections,strict=True):
        observed.update(map(int,wave))
        pages=[int(p) for p in planned if int(p) not in used]
        used.update(pages)
        # Prefer genuinely dead filler. If a later selected useful page is issued
        # early, its original later slot is free and filled when that wave arrives.
        alive=observed-used
        missing=int(cap)-len(pages)
        if missing:
            filler=sorted(alive,key=lambda p:(p in need,p))[:missing]
            if len(filler)!=missing:
                raise ValueError("wave credits exceed live distinct pages")
            used.update(filler)
            pages.extend(filler)
        output.append(np.array(pages,"i4"))
    return output
