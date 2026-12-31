"""Independently recompute 30M Recall@10 and page counts from retained decisions and IDs."""
import csv
import sys
from pathlib import Path
import numpy as np

def validate(root,dir_name):
    directory=np.load(root/"directory.npz")
    offsets=directory["offsets"]
    member=np.load(root/"validation/gt_final.npz")
    head_ids=directory["heads"]
    gt=np.load("build/laion-ivf/scale/data/30m.gt.npy")[256:1280]
    pos=np.searchsorted(member["ids"],gt)
    np.testing.assert_array_equal(member["ids"][pos],gt)
    owners=member["heads"][pos]
    resident=member["ids_that_are_heads"][pos]
    output=root/dir_name
    report=[]
    for row in csv.DictReader((output/"frontier.csv").open()):
        p=int(row['setting'].split('=')[1])
        raw=np.load(output/f"p{p}.npz")
        data=raw['data']
        ans=raw['answers'].reshape(-1,4,10)
        ranks=raw['selected_heads'].reshape(len(ans),4,-1)
        active=raw['active'].reshape(len(ans),4,p)
        eligible_count=matched_count=0
        postings=raw['page_lists']
        boundary=raw['offsets']
        assert (ans>=0).all() and (ans<30000000).all()
        assert (np.diff(np.sort(ans,axis=2),axis=2)!=0).all()
        for i,r in enumerate(data):
            rep=int(r[0]); lo=int(r[1]); assert lo==i*4 % 1024 and rep==i//256
            matched=(ans[i,:,:,None]==gt[lo:lo+4,None,:]).any(1)
            hits=matched.sum()
            probes=np.where(active[i],ranks[i,:,:p].astype("i4"),-2)
            covered=(owners[lo:lo+4,:,:,None]==probes[:,None,None,:]).any((2,3))
            covered &= ~resident[lo:lo+4]
            covered |= (gt[lo:lo+4,:,None]==head_ids[ranks[i,:,:10]][:,None,:]).any(2)
            assert (covered|~matched).all()
            eligible_count+=covered.sum()
            matched_count+=hits
            assert hits==r[2]
            selected=postings[boundary[i]:boundary[i+1]]
            assert (np.diff(selected.astype('i8'))>0).all()
            assert (offsets[selected+1]-offsets[selected]).sum()==r[6]
            assert int(r[7])==int(len(selected)>0)
        duration=data[:,3:6].sum(1)
        assert np.isclose(1000*len(ans)*4/duration.sum(),float(row['qps']))
        assert np.isclose(data[:,2].sum()/(len(ans)*40),float(row['recall']))
        np.testing.assert_allclose([duration.mean(), np.percentile(duration,99),
            data[:,5].mean(), data[:,6].mean()/4, data[:,7].mean()],
            [float(row[key]) for key in ('mean_ms','p99_ms','wait_ms','pages_q','rounds')])
        assert float(row["peak_gib"])<=7
        report.append((p,len(ans)*4,int(eligible_count-matched_count)))
    print("Validated complete answers, timing, per-batch demand and memory:",report)


if __name__=="__main__":
    validate(Path("build/tier30/spann"),sys.argv[1] if len(sys.argv)>1 else ".")
