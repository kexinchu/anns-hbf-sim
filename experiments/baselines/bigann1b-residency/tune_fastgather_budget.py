"""Candidate-budget tuning on the frozen first 2000 queries only."""
import fastgather_quality as f
import numpy as np
import time
for budget in (50000,60000):
    output=f.s.root/f'fastgather-tune-317-{budget}.npz'
    if output.exists():
        continue
    predictions=np.empty((2000,10),dtype='u4')
    elapsed=[]; pages=[]; hits=[]
    for i in range(2000):
        start=time.monotonic()
        predictions[i],page_count=f.search(i,budget)
        elapsed.append(time.monotonic()-start)
        pages.append(page_count)
        hits.append(int(np.isin(predictions[i],f.s.gt[i,:10]).sum()))
        if i%200==199:
            print(budget,i+1,np.mean(hits)/10,flush=True)
    np.savez(output,predictions=predictions,hits=hits,service_s=elapsed,pages=pages,budget=budget)
