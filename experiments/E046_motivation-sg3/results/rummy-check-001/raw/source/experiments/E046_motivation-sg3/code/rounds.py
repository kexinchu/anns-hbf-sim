from build import *
import concurrent.futures
import numpy as np
out=Path(sys.argv[1])
big,exe=build(out,True)
sink=int(sys.argv[2])
num=10
groups={};todo=[];sources={};seen=set()
for name in sys.argv[3:]:
    root=E/'results'/name
    assert json.loads((root/'run.json').read_text())['status']=='completed'
    for key,info in json.loads((root/'raw/sq.json').read_text()).items():
        f=Path(key)
        if sink==4096 and not f.stem.startswith('spann_p035_'):continue
        assert sha(f)==info['trace_sha'] and sha(Path(info['cmd']))==info['sq_sha']
        sources[key]=info
        with np.load(f) as z:
            bat,cuts,pages=z['batch'],z['cuts'],z['pages']
            assert len(cuts)==len(bat)+1 and cuts[-1]==len(pages) and (np.diff(bat)>=0).all()
            assert np.array_equal(np.unique(bat),np.arange(256))
            r=np.searchsorted(bat,np.arange(257))
            groups[key]=[]
            for i,j in zip(r,r[1:]):
                a,b=cuts[i],cuts[j]
                sizes=np.diff(cuts[i:j+1])
                tag=hashlib.sha256(pages[a:b].tobytes()+sizes.astype('<i8').tobytes()+int(i).to_bytes(8,'little')).hexdigest()
                groups[key].append(tag)
                if tag in seen:continue
                seen.add(tag)
                todo.append((int(b-a),tag,' '.join([info['cmd'],str(i),str(a),str(j-i),*map(str,sizes)])+'\n'))
(out/'index.json').write_text(json.dumps(dict(groups=groups,sources=sources,sink=sink)))
print('unique batches',len(todo),'pages',sum(t[0] for t in todo),flush=True)
# Greedy balanced shards. Batch identity includes exact cuts and initial GPU epoch.
bins=[[] for _ in range(num)];loads=[0]*num
for n,t,line in sorted(todo,reverse=True):
    i=loads.index(min(loads));bins[i].append((t,line));loads[i]+=n
def shard(i):
    groups=sorted(bins[i],key=lambda x:x[1])
    (out/f'order{i}.txt').write_text(''.join(t+'\n' for t,l in groups))
    if not groups:return
    job=''.join(l for t,l in groups).encode()
    cmd=[str(exe),str(out/f'time{i}.txt'),str(sink)]
    subprocess.run(cmd,input=job,check=True)
    print('drained',i,loads[i],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=num) as pool:list(pool.map(shard, range(num)))
