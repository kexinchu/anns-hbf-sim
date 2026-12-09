# Real dynamic graph search with on-demand page staging; no forced FP32 trace paths.
from pathlib import Path
import sys
_reference=Path(__file__).resolve().parent/'reference'
sys.path.insert(0,str(_reference))
_saved_file=__file__;__file__=str(_reference/'probe.py')
exec((_reference/'probe.py').read_text().split("if '--profile' in sys.argv:")[0])
__file__=_saved_file
import heapq,time,hashlib
P=Path(__file__).resolve().parent
(P/'fixtures').mkdir(exist_ok=True)
G=np.memmap(m['graph'],'u4',mode='r',shape=(10000000,64));queries=np.load(R/'followup/queries.npy');gt=np.load(V/'data/gt_test8.npy');results=[]
# Same 64 MiB active page budget for each precision, original three-node 4 KiB pages.
x32=cp.empty((16384,1024),'f4');x16=cp.empty((16384,2048),'f2')
for mode in ['A','Ac','B','C']:
 z=np.load(R/('layout_train_paths.npz' if mode=='C' else 'layout_graph_bnp.npz'));perm=z['perm'];inv=z['inv']
 for qi in range(8):
  t=read_trace(V/'data/test'/(mode+'_w16')/f'{qi:04}.bin');q=queries[4096+f['test_qids'][qi]].astype('f4');q32=cp.asarray(q);q16=cp.asarray(q.astype('f2'));b=np.zeros((208,16),'f2');b[:200,:]=q[:,None];bg=cp.asarray(b)
  for kind in ['fp16']:
   guard();cache={};discovered=set();expanded=set();loaded={};front=[];best=[];requests=[];paths=[];start=time.perf_counter_ns();batchsizes=[]
   def fetch(parents,required):
    required=sorted(set(required));fresh=[]
    for v in required:
     p=int(inv[v])//3
     if p not in loaded:loaded[p]=len(loaded);fresh.append(p)
    assert len(loaded)<=16384
    requests.append(dict(epoch=len(requests),issued_us=(time.perf_counter_ns()-start)/1000,pages=len(fresh)))
    if fresh:
     nodeids=np.concatenate([perm[p*3:p*3+3] for p in fresh]);vals=X[nodeids];dtype='f4' if kind=='fp32' else 'f2';stride=1024 if kind=='fp32' else 2048;slot=264 if kind=='fp32' else 528
     host=np.zeros((len(fresh),stride),dtype)
     for lane in range(3):host[:,lane*slot:lane*slot+200]=vals[lane::3]
     buf=x32 if kind=='fp32' else x16;offset=loaded[fresh[0]];buf[offset:offset+len(fresh)].set(host)
    nav=[v for v in required if v not in discovered];computed=[]
    if mode=='Ac':computed=[int(v) for p in sorted(fresh) for v in perm[p*3:p*3+3] if int(v) not in cache]
    if mode in ['B','C']:
     ns=set(nav);nav += [int(v) for p in sorted(fresh) for v in perm[p*3:p*3+3] if int(v) not in discovered and int(v) not in ns]
    computed=list(dict.fromkeys(computed+[v for v in nav if v not in cache]));groups={}
    for v in computed:groups.setdefault(int(inv[v])//3,[]).append(v)
    pp=list(groups)
    for j in range(0,len(pp),32):
     vi=[v for p in pp[j:j+32] for v in groups[p]];ids=np.array([loaded[int(inv[v])//3]*3+int(inv[v])%3 for v in vi],dtype='u4');fs=calls(ids);fs[kind]();scores=cp.asnumpy(out[:len(ids)]);cache.update(zip(vi,map(float,scores)));batchsizes.append(len(ids))
    for v in nav:
     discovered.add(v);pair=(-cache[v],v)
     if len(best)<t['L'] or pair<best[-1]:best.append(pair);best.sort();del best[t['L']:];heapq.heappush(front,pair)
    paths.append(dict(parents=list(parents),nav=sorted(nav),tasks=sorted(groups),fresh=sorted(fresh),best=[v for _,v in best]))
   cp.cuda.nvtx.RangePush(f'{mode}_q{qi}_{kind}');fetch([],list(range(0,m['N'],m['N']//4)))
   while front:
    parents=[]
    while len(parents)<16 and front:
     if len(best)==t['L'] and front[0]>best[-1]:front.clear();break
     _,v=heapq.heappop(front)
     if v not in expanded:expanded.add(v);parents.append(v)
    if not parents:break
    fetch(parents,[int(v) for p in parents for v in G[p] if int(v)<m['N'] and int(v) not in discovered])
   cp.cuda.runtime.deviceSynchronize();cp.cuda.nvtx.RangePop();wall=(time.perf_counter_ns()-start)/1000;ans=[v for _,v in best[:10]]
   row=dict(mode=mode,qi=qi,kernel=kind,L=t['L'],answers=ans,recall=len(set(ans)&set(map(int,gt[qi])))/10,pages=len(loaded),scores=len(cache),rounds=len(requests),host_staging_wall_us=wall,requests=requests,batchsizes=batchsizes,path_hash=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),fp32_trace_answer_match=ans==list(map(int,t['answers'])))
   
   pages=sorted(loaded);payload=np.zeros((len(pages),1024),'u4')
   for j,pid in enumerate(pages):
    vv=perm[pid*3:min(m['N'],pid*3+3)]
    payload[j,1016:1019]=0xffffffff
    for k,v in enumerate(vv):
     payload[j,k*264:k*264+200]=X[v].view('u4');payload[j,k*264+200:k*264+264]=G[v];payload[j,1016+k]=v
   tag=f'{mode}_{qi}';np.save(P/'fixtures'/(tag+'_payload.npy'),payload);np.save(P/'fixtures'/(tag+'_pages.npy'),np.array(pages,'u4'));np.save(P/'fixtures'/(tag+'_query.npy'),q)
   (P/'fixtures'/(tag+'_ref.json')).write_text(json.dumps(dict(**row,N=m['N'],paths=paths,groundtruth=list(map(int,gt[qi]))),indent=2))
   results.append(row);(P/'search_results.json').write_text(json.dumps(results,indent=2));print(mode,qi,kind,row['recall'],row['pages'],flush=True)
guard()
