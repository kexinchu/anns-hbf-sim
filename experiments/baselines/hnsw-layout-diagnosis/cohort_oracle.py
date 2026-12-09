"""Hold greedy oracle fixed and vary number of queries sharing its page partition."""
from pathlib import Path
import json,subprocess,tempfile
import numpy as np
R=Path(__file__).resolve().parent
S=R.parent/'hnsw-layout-generalization'
test=json.loads((S/'test_io_trace.json').read_text())
rng=np.random.default_rng(31)
chosen=rng.choice(len(test),256,replace=False)
subset=[test[i] for i in chosen]
def run(cohort,folder):
    ids=sorted({v for q in cohort for w in q for v in w})
    mapping={v:i for i,v in enumerate(ids)}
    # Plenty of untouched filler ensures no group split or replication.
    n=min(1_000_000,8*len(ids))
    rows=[]
    for q in cohort:
        qrow=[]
        for w in q:qrow.append([mapping[v] for v in w])
        rows.append(qrow)
    values=[len(rows)]
    for q in rows:
        values.append(len(q))
        for w in q:values.extend([len(w),*w])
    binary=folder/'input.bin';output=folder/'pages.bin'
    np.asarray(values,dtype='<i4').tofile(binary)
    subprocess.run([str(S/'oracle_native'),str(binary),str(output),str(n),'8'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    pages=np.fromfile(output,dtype='<i4')
    paid=waves=cold=outputs=0
    for q in rows:
        prior=set()
        for w in q:
            if not w:continue
            demand=set(map(int,pages[w]));new=demand-prior
            paid+=bool(new);waves+=1;cold+=len(new);outputs+=len(demand)
            prior.update(demand)
    return paid,waves,cold,outputs
result={}
with tempfile.TemporaryDirectory(dir=R) as name:
    folder=Path(name)
    for size in [1,4,16,64,256]:
        totals=np.zeros(4,dtype=np.int64)
        for lo in range(0,len(subset),size):
            totals+=run(subset[lo:lo+size],folder)
        result[size]=dict(zip(['paid_waves','waves','cold_pages','page_outputs'],map(int,totals)))
        result[size]['queries']=len(subset)
        print(size,result[size],flush=True)
(R/'cohort_oracle.json').write_text(json.dumps(dict(scope='same greedy complete-frontier objective fitted on fixed256-test-query subset; each cohort shares one layout, infinite page retention; grouping changes allowable specialization; all-query layout global optimum is not proven',test_query_positions=chosen.tolist(),results=result),indent=2))
