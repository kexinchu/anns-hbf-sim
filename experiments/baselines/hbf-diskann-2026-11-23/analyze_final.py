import struct,json,csv,statistics
from pathlib import Path
from collections import OrderedDict
import numpy as np
root=Path('.')
seed=np.fromfile('cache_seed.u32',dtype='<u4')
capacity=len(seed)
rows=[]
for B in [64,128,256,512,1024,2048,4096]:
    cache=OrderedDict((int(x),None) for x in seed)
    batches=[];current=None
    with open(f'final_trace_B{B}.pages','rb') as f:
        while h:=f.read(16):
            t,ctx,n=struct.unpack('<QiI',h)
            if n==0xffffffff:
                q=struct.unpack('<I',f.read(4))[0]
                current={'queries':q,'requests':0,'coalesced':0,'cold':0,'waves':0,'cold_waves':0,'tau1_us':0.,'tau5_us':0.,'tau10_us':0.}
                batches.append(current);continue
            ids=np.frombuffer(f.read(4*n),dtype='<u4')
            assert current is not None and ctx==0
            unique=set(map(int,ids));miss=0
            for x in unique:
                if x in cache:cache.move_to_end(x)
                else:
                    miss+=1;cache[x]=None
                    if len(cache)>capacity:cache.popitem(last=False)
            current['requests']+=n;current['coalesced']+=len(unique);current['cold']+=miss;current['waves']+=1
            if miss:
                current['cold_waves']+=1
                for tau in [1,5,10]:current[f'tau{tau}_us']+=max(tau,miss*4096/3e6)
    assert len(batches)==4096//B and sum(x['queries'] for x in batches)==4096
    timings=list(csv.DictReader(open(f'final_B{B}.timing.csv')))
    wall=statistics.mean(float(x['wall_ms']) for x in timings if int(x['rep'])>=0)
    row={'B':B,'queue4096_wall_ms':wall,'mean_batch_wall_ms':wall/len(batches),'pages_requested_total':sum(x['requests'] for x in batches),'coalesced_pages_total':sum(x['coalesced'] for x in batches),'cold_pages_total':sum(x['cold'] for x in batches),'mean_waves':statistics.mean(x['waves'] for x in batches),'mean_cold_waves':statistics.mean(x['cold_waves'] for x in batches)}
    row['all_cold_bandwidth_ms_per_batch']=row['coalesced_pages_total']*4096/3e9/len(batches)
    row['cache_bandwidth_ms_per_batch']=row['cold_pages_total']*4096/3e9/len(batches)
    for tau in [1,5,10]:row[f'cache_service_tau{tau}_ms_per_batch']=statistics.mean(x[f'tau{tau}_us'] for x in batches)/1000
    rows.append(row)
    Path(f'cache_batches_B{B}.json').write_text(json.dumps(batches,indent=2))
    print(row,flush=True)
Path('graph_summary.json').write_text(json.dumps({'cache':{'packed_node_bytes':2308,'capacity_nodes':capacity,'payload_budget_bytes':int(7.5*2**30),'metadata_budget_bytes':128*2**20,'staging_budget_bytes':128*2**20,'reserve_bytes':256*2**20,'policy':'BFS seed independent of queries; bounded LRU, reset seed per B; wave dedup; immediate insert optimistic','implemented_gpu_cache':False},'rows':rows},indent=2))
with open('graph_summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
