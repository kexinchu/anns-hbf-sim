"""Real dispatch, distance, list and Top-10 on a full frozen payload fixture."""
import sys,json,csv,os
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import cupy as cp
E=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(E.parent/'E016_batch-flow/code'))
from bench import Bench,CFG,FRONTIER,answers,active,ranks,P,mem,sync,truth
out=Path(sys.argv[1])
refs,perms=[E/'results'/x/'raw' for x in sys.argv[2:4]]
groups=json.loads((refs/'summary.json').read_text())['groups']
cfg=json.loads((E/'configs/grid.json').read_text())
smoke='smoke' in sys.argv
rng=np.random.default_rng(cfg['seed'])
CFG['batch']=[16,48,64]
gpu=Bench()
src='\n'.join(p.read_text() for p in (FRONTIER/'spann30_query.cu',
 E.parent/'E008_gpu-single-copy/code/layout.cu',E.parent/'E018_streaming-slots/code/stream.cu',E/'code/dispatch.cu'))
mod=cp.RawModule(code=src,options=('-std=c++17',))
stamp,compact,scan,tile,reduce_list,merge,release=[mod.get_function(k) for k in
 'stamp compact_ready tile_scan indirect_top list_top update_top release_slot'.split()]
hot=cp.RawModule(code=src.replace('packed + layout_byte_offset(p, slot)',
 'packed + (layout_byte_offset(p, slot)&((1ull<<20)-1))'),options=('-std=c++17',)).get_function('indirect_top')
sorted_cpu=gpu.pp.copy()
for a,z in zip(gpu.off,gpu.off[1:]):sorted_cpu[a:z].sort()
pos=cp.asarray(sorted_cpu)
del sorted_cpu
maxlists=64*P
mark=cp.zeros(7500000,'i4')
buf=cp.empty(max(r['records'] for g in groups.values() for r in g['batches']),'i4')
mm=cp.empty((maxlists,4),'i4');seg=cp.empty(maxlists,'i4');total=cp.empty(1,'i4')
tmp=cp.empty((100000,10),'u8');lists=cp.empty((maxlists,10),'u8')
state=cp.empty((2,64,10),'u8');flag=cp.zeros(1,'i4')
events=[cp.cuda.Event() for _ in range(9)]
epoch=0;peak=0;cases=[];results=[]
print('CUDA',cp.cuda.runtime.runtimeGetVersion(),'cupy',cp.__version__,'preallocated',mem(),flush=True)
rows={(int(n),r['rep'],r['lo']):r for n,g in groups.items() for r in g['batches']}
audit='audit' in sys.argv
if audit:
    from exact import differences,prepare_both
    original,cal=[E/'results'/x/'raw' for x in sys.argv[5:7]]
    selected_sizes,selected=differences(out,rows,perms,original,cal,refs)
def test(nominal,rep,lo):
    global epoch,peak
    r=rows[nominal,rep,lo];b=r['b'];i=r['i']
    row,pages,ref,_,_=gpu.run(lo,b,rep,0)
    order=np.fromfile(perms/f'{nominal}_{i}.i32','i4')
    counts=np.fromfile(refs/f'{nominal}_{i}.i32','i4')
    assert len(pages)==len(order)==len(counts)==r['n']==row[13]
    cq=cp.asarray(np.column_stack((pages[order],order)).astype('i4'))
    sl=slice(rep*1024+lo,rep*1024+lo+b)
    assert np.array_equal(ref,answers[sl])
    rank=ranks[sl];mask=active[sl];h=rank[mask];nl=len(h)
    owner=np.broadcast_to(np.arange(b,dtype='i4')[:,None],mask.shape)[mask]
    ends=cp.asarray(np.cumsum(mask.sum(1),dtype='i4'))
    top=(gpu.dist[:b,:10].get().copy().view('u4').astype('u8')<<32)|gpu.s.ids[rank[:,:10]]
    seed=cp.asarray(np.ascontiguousarray(top,dtype='u8'))
    m=cp.asarray(np.column_stack((np.zeros(nl,'i4'),gpu.s.counts[h],owner,gpu.off[h])).astype('i4'))
    pe=cp.asarray(np.cumsum(gpu.s.counts[h],dtype='i4'))
    def evaluate(mib,warm=False):
        global epoch
        g=mib*256;ns=(len(order)+g-1)//g
        seen=np.zeros(nl,'i8')
        for j in range(ns):
            epoch+=1;part=cq[j*g:(j+1)*g];npag=len(part)
            args=(part,np.int32(npag),np.int32(epoch),mark,gpu.slot)
            gather=(m,pe,pos,mark,np.int32(epoch),buf,mm)
            prefix=(mm,np.int32(nl),seg,total)
            distance=(gpu.landed,gpu.query,mm,seg,np.int32(nl),tmp,buf,gpu.inv,gpu.slot)
            update=(lists,ends,seed if not j else state[(j-1)%2],state[j%2])
            gpu.cold.fill(17);sync()
            t=perf_counter_ns()
            events[0].record()
            stamp(((npag+255)//256,),(256,),args);events[1].record()
            compact((nl,),(256,),gather);events[2].record()
            scan((1,),(256,),prefix);events[3].record()
            tiles=int(total.get()[0])
            wall=(perf_counter_ns()-t)/1e6
            assert 0<tiles<=len(tmp)
            grid=(tiles,)
            events[4].record()
            tile(grid,(256,),distance);events[5].record()
            reduce_list((nl,),(128,),(tmp,seg,lists));events[6].record()
            merge((b,),(128,),update);events[7].record()
            release((1,),(1,),(flag,np.int32(j+1)));events[8].record()
            events[8].synchronize()
            stamp_ms,pack_ms,prefix_ms,_,score_ms,list_ms,merge_ms,release_ms=[cp.cuda.get_elapsed_time(a,z) for a,z in zip(events,events[1:])]
            events[0].record();hot(grid,(256,),distance);events[1].record();events[1].synchronize()
            hot_ms=cp.cuda.get_elapsed_time(*events[:2])
            c=mm[:nl,1].get();seen+=c
            assert c.sum()==counts[order[j*g:(j+1)*g]].sum() and ((c+63)//64).sum()==tiles
            if not warm:writer.writerow([nominal,b,rep,lo,i,mib,j,ns,npag,int(c.sum()),tiles,wall,stamp_ms,pack_ms,prefix_ms,score_ms,list_ms,merge_ms,release_ms,hot_ms])
        got=state[(ns-1)%2,:b].get().astype('i4')
        assert flag.get()[0]==ns and np.array_equal(seen,gpu.s.counts[h]) and np.array_equal(got,ref)
        if not warm:
            hits=int((got[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum())
            assert hits==r['hits']
            results.append(got);cases.append([nominal,b,rep,lo,i,mib,ns,hits])
    if not cases:evaluate(1024,True)
    if audit:evaluate(selected_sizes[nominal])
    else:
        for mib in rng.permutation([4096,*cfg['grain_MiB']]):evaluate(int(mib))
    peak=max(peak,mem())
carry=[{},{}]
with (out/'dispatch.csv').open('x') as log:
    writer=csv.writer(log)
    writer.writerow('B b rep lo row mib j chunks pages records tiles wall_ms stamp_ms pack_ms scan_ms score_ms list_ms merge_ms release_ms hot_ms'.split())
    for base in range(0,64 if smoke else 1024,64):
        if audit:
            if not any(lo<base+64 and lo+n>base for n,rep,lo in selected):continue
            prepare_both(gpu,base,ranks,active)
            gpu.images.update(carry[0])
            carry[0]={k:v for k,v in gpu.images.items() if k>=base}
            for n,rep,lo in sorted(selected):
                if base<min(lo+n,1024)<=base+64:test(n,rep,lo)
            print('dynamic',base,'groups',len(cases),'peak',peak,flush=True)
            log.flush()
            continue
        for rep in range(1 if smoke else 2):
            gpu.prepare(base,rep);gpu.images.update(carry[rep])
            carry[rep]={k:v for k,v in gpu.images.items() if k>=base}
            for n in rng.permutation([48,64]):
                for lo in range(0,1024,n):
                    if base<min(1024,lo+n)<=base+64:test(int(n),rep,lo)
            log.flush()
            print('block',base,rep,'groups',len(cases),'peak',peak,flush=True)
np.savez_compressed(out/'answers.npz',cases=cases,answers=np.concatenate(results),peak=peak)
os.close(gpu.fd)
print('ordered GPU outputs verified',sum(int(x[1]) for x in cases),flush=True)
import gc
sync()
del gpu
gc.collect()
cp.get_default_memory_pool().free_all_blocks()
cp.get_default_pinned_memory_pool().free_all_blocks()
