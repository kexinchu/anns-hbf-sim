"""Read-only verification of complete list coverage and answer membership."""
import argparse
from pathlib import Path
import json

import numpy as np

from history import HERE, ROOT, E, sha, rows


def verify(source):
    def item(run,name,archive=E):
        p=source/archive/run/'raw'/name
        meta=json.loads((p.parent.parent/'run.json').read_text())
        assert meta['status']=='completed' and meta['exit_code']==0
        assert sha(p)==meta['raw_sha256'][str(p.relative_to(source))]
        return p
    layout=np.load(item('design-layout-001','ranges.npz'))
    loc=layout['start_slot'].ravel()
    size=layout['count'].ravel()
    n=len(layout['heads'])
    assert len(loc)==2*n and n==111727
    image=np.memmap(item('design-layout-001','rows.i32'),'<i4','r')
    rank=np.load(item('host-routegemm-002','ranks.npz'))
    lists=np.load(item('host-front-001','segments.npz'))
    keys=np.load(item('host-rangescore-001','answers.npz'))
    whole=np.load(item('guard-001','answers.npz','experiments/E038_tile-consumption/results'))
    original=rows(item('design-l2range-001','summary.csv'))
    per_batch=json.loads((HERE.parent/'results/input-001/raw/batches.json').read_text())
    assert len(image)==37500000 and int(size.sum())+n==37000303
    head_slot=int(layout["head_start"])
    assert np.array_equal(image[head_slot:head_slot+n],layout["heads"])
    assert int(np.sum(image<0))==499697
    totals=[]
    for rep in range(2):
        ordered=hits=nonempty=empty=pairs=seed_only=0
        for k in range(16):
            b=16*rep+k
            current=per_batch[b]
            heads=rank['p'+str(rep)][64*k:64*(k+1)]
            # Primary and replica namespaces are distinct in the archived layout.
            all_ids=np.concatenate([heads[:,:93],heads[:,:38]+n],axis=1)
            assert all_ids.shape==(64,131) and (np.diff(np.sort(all_ids),axis=1)>0).all()
            chosen=np.unique(all_ids)
            valid=chosen[size[chosen]>0]
            nonempty+=len(valid)
            empty+=len(chosen)-len(valid)
            index=lists[f'plain_{b}']
            assert np.array_equal(np.sort(index[:,2]),valid)
            assert np.array_equal(4*index[:,0],loc[index[:,2]])
            assert np.array_equal(index[:,1],(size[index[:,2]]+3)//4)
            assert int(size[valid].sum())==current['active_rows']
            count=int(size[all_ids].sum())
            assert count==current['pairs']
            pairs+=count
            answer=keys[f'plain{b:02}']
            assert np.array_equal(whole[f'whole_{b:02}'],answer)
            ordered+=answer.size
            initial=rank['p'+str(rep)+'_seed'][64*k:64*(k+1)]
            for row,query,seed in zip(all_ids,answer,initial,strict=True):
                ids=np.concatenate([image[loc[h]:loc[h]+size[h]] for h in row if size[h]])
                from_list=np.isin(query.astype('u4'),ids,kind='sort')
                assert np.all(ids>=0) and np.all(from_list | np.isin(query,seed))
                seed_only+=int((~from_list).sum())
                hits+=len(query)
        assert pairs==49491635
        assert ordered==hits==10240
        totals.append(dict(rep=rep,seed_only=seed_only,pairs=pairs,selected_nonempty_B64_lists=nonempty,selected_empty_B64_lists=empty,
                           verified_returned_candidates=hits,verified_whole_answer_keys=ordered))
    reserved=4*2**30+2*256*2**20+640*2**20+300000000+2*111727*512*4+3*111727*16
    max_desc=max(row['tiles'] for row in per_batch)
    assert all(float(r['envelope_GiB'])==reserved/2**30 and int(float(r['peak_page_credit']))==1048576
               for r in original if r['key'] in ['plain_w16384_0','plain_w16384_1'])
    assert reserved+2*64*max_desc<7*2**30
    return dict(passes=totals,estimated_original_envelope_GiB=reserved/2**30,
                max_descriptors_B64=max_desc,with_two_more_descriptor_arrays_GiB=(reserved+2*64*max_desc)/2**30,
                new_GPU_memory_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT)
    a=p.parse_args()
    assert __debug__
    print(json.dumps(verify(a.source),indent=2))
