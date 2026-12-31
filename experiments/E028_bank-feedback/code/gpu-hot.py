"""E028. 1 MiB vector working set, same posting and survivor workloads as gpu-001."""
import gpu
from gpu import (sys,csv,np,cp,src,empty,I,cap,L,seed,part,slot,keep,query,en,ptr,
                 cold,masks,ev,elapsed,live_ends,tmp,filtered,
                 compact,landed,counts,sync,kernels,rng,mem,off,modes,batches,cfg,
                 os,fd,out,E)
# Keep the same active rows and source list offsets. Only address generation for
# FP16 operands changes. Hot bound results are observable in bit 1. Bit 0 holds
# the real prior cold decision so atomics are issued for exactly those same rows.
def alter(code,old,new):
    assert code.count(old)==1,old
    return code.replace(old,new)
warm_src=alter(src,'layout_byte_offset(p, slot) - size_t(m.x)*4096',
               'layout_byte_offset(p, slot) & ((1ull<<20)-1)')
warm_src=alter(warm_src,'size_t(slot[p>>2]-m.x)*2048','size_t(slot[p>>2]&255)*2048')
warm_src=alter(warm_src,'decode(data+size_t(s)*2048','decode(data+size_t(s&255)*2048')
warm_src=alter(warm_src,'keep[which*4096+k]=live;\n            if(live)atomicOr',
               '''unsigned real=keep[which*4096+k]&1u;
            keep[which*4096+k]=real|(unsigned(live)<<1);
            if(real)atomicOr''')
hotmod=cp.RawModule(code=warm_src,options=('-std=c++17',))
hot={name:hotmod.get_function(name) for name in ('test_prefix','indirect_top','decoded_top')}
warm=empty(1<<20,'u1')
ref=E/'results/gpu-001/raw'
with (ref/'timing.csv').open() as f:
    rows={(int(x['batch']),int(x['seg']),int(x['P'])):x for x in csv.DictReader(f)}
assert len(rows)==len(batches)*2*len(modes)
ma={P:np.memmap(ref/f'p{P}.u8','u1','r') for P in modes[1:]}
def run(b,images,writer):
    n,refpages,base=gpu.setup(b,'old',images)
    nt=counts.get()
    valid=np.flatnonzero((base[:4096,None]&(1<<np.arange(4)))!=0)[:1024]
    assert len(valid)==1024
    warm[:]=landed.reshape(-1,1024)[cp.asarray(valid)].ravel()
    assert cp.isfinite(warm.view('f2')).all().item()
    order=rng.permutation(modes).tolist()
    nb=0
    for P in order:
        if nb or P:
            for count,buf in ((n,landed),(256,warm)):
                kernels['repack']((int(count),),(128,),(buf,I(nb),I(P//64)))
        nb=P//64
        for j in range(2):
            a=j*cap;z=min(n,a+cap)
            nt0=int(nt[j])
            if nb:
                # Reproduce full, true compaction, then reuse its output for
                # every hot pass. No synthetic or future data enters the trace.
                tiles,_=gpu.feedback(j,nb,nt0)
                card=int(filtered[:,1].sum().item())
                m,ends,p=filtered,live_ends,compact
            else:
                tiles=nt0
                card=int(part[j,:,1].sum().item())
                m,ends,p=part[j],en[j],gpu.pos
            assert tiles==int(rows[b,j,P]['tiles']) and card==int(rows[b,j,P]['refs'])
            args=(warm,query,m,ends,I(L),tmp,p,gpu.inv,slot)
            for trial in range(-cfg['warmups'],cfg['repeats']):
                if nb:
                    cold.fill(23);sync();ev[0].record()
                    masks[a:a+cap].fill(0)
                    hot['test_prefix']((nt0,),(256,),(warm,part[j],en[j],I(L),gpu.pos,slot,query,seed,I(nb),keep,masks[a:a+cap]))
                    ev[1].record()
                cold.fill(19);sync();ev[2].record()
                if nb:hot['decoded_top']((tiles,),(256,),(*args,I(nb)))
                else:hot['indirect_top']((tiles,),(256,),args)
                ev[3].record();ev[3].synchronize()
                if trial>=0:
                    writer.writerow([b,j,P,trial,elapsed(0,1)*1000 if nb else 0.,
                                     elapsed(2,3)*1000,tiles,card])
            if nb:
                assert np.array_equal(masks[a:z].get(),ma[P][gpu.cuts[b]+a:gpu.cuts[b]+z])
    print('batch',b,'peak',mem(),'checked',2*len(modes),'segments',flush=True)
with (out/'hot.csv').open('x',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('batch seg P trial bound_us distance_us tiles refs'.split())
    for ib in reversed(range(16)):
        group=[ib,ib+16]
        images=gpu.fixture(group)
        for b in group:
            run(b,images,writer)
            f.flush()
        del images
sync();os.close(fd)
print('verified hot workload',len(batches),len(modes),'all page masks and segment counts',flush=True)
