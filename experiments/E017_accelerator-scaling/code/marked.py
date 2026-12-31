from bench import *
badge=''
def push(tag):
    cp.cuda.nvtx.RangePush(badge+'.'+tag)
def pop():
    cp.cuda.nvtx.RangePop()
class Profile(Bench):
    def __init__(self):
        super().__init__()
        path=HERE.parents[1]/'E008_gpu-single-copy/code/layout.cu'
        src=(FRONTIER/'spann30_query.cu').read_text()+'\n'+path.read_text()
        old='packed + layout_byte_offset(p, slot)'
        assert src.count(old)>=1
        src=src.replace(old,'packed + (layout_byte_offset(p, slot) & ((1ull<<20)-1))')
        self.hot_top=cp.RawModule(code=src,options=('-std=c++17',)).get_function('indirect_top')
    def run(self,lo,b,rep,split):
        idx=slice(rep*1024+lo,rep*1024+lo+b)
        rank=ranks[idx]
        mask=active[idx]
        h=rank[mask]
        counts=self.s.counts[h]
        owner=np.broadcast_to(np.arange(b,dtype='i4')[:,None],mask.shape)[mask]
        ends=np.cumsum((counts+63)//64,dtype='i4')
        perq=np.cumsum(mask.sum(1),dtype='i4')
        self.query[:b].set(q[lo:lo+b])
        self.s.head_score((5,b),(256,),(self.s.hvec,self.query,cp.asarray(rank),np.int32(P),self.dist))
        top=(self.dist[:b,:10].get().copy().view('u4').astype('u8')<<32)|self.s.ids[rank[:,:10]]
        self.epoch+=1
        epoch=np.int32(self.epoch)
        parts=2 if split else 1
        half=b//parts
        chunks=[0,int(perq[half-1]),len(h)]
        gm=cp.empty((len(h),4),'i4')
        times=np.zeros((2,3))
        routes=[]
        # Real CAGRA calls supply the cost. Use a group's frozen heads only
        # after routing that group, keeping identical ordered Top-10.
        for j in range(parts):
            a,z=chunks[j:j+2]
            push(f'route{j+1}')
            r=self.route(lo+j*half,half)
            pop(); push(f'map{j+1}')
            t0=tick()
            meta=np.empty((z-a,4),'i4')
            meta[:,0]=0
            meta[:,1],meta[:,2],meta[:,3]=counts[a:z],owner[a:z],self.off[h[a:z]]
            dest=gm[a:z]
            dest.set(meta)
            bits=self.bits[j]
            bits.fill(0)
            self.mark_pages((z-a,),(256,),(dest,self.pos,bits))
            if j: self.novel((916,),(256,),(bits,self.bits[0]))
            sums=self.sums[j]
            self.count_words((916,),(256,),(bits,self.local,sums))
            self.scan_blocks((1,),(1024,),(sums,))
            if j: self.advance((1,),(1024,),(sums,self.sums[0,916:]))
            self.emit_pages((916,),(256,),(bits,self.local,sums,self.pages,self.slot))
            size=sums[916:]
            grid=(min(int(counts[a:z].sum()),len(self.pages))+255)//256
            sync()
            pop(); push(f'sq{j+1}')
            t1=tick()
            if j: self.suffix_sq((grid,),(256,),(self.pages,size,self.sums[0,916:],self.sq,epoch))
            else: self.make_sq((grid,),(256,),(self.pages,size,self.sq,np.int32(0),self.sq,epoch))
            self.ring_doorbell((1,),(1,),(size,np.int32(0),self.bell[j],epoch))
            sync()
            times[j]=r['route_ms'],(t1-t0)*1e-6,(tick()-t1)*1e-6
            pop()
            routes.append(r)
        num=self.bell[:parts].get()
        n=int(num[-1,2])
        first=int(num[0,2])
        assert n<=len(self.pages) and n>=first>0 and np.all(num[:,0]==epoch)
        pages=self.pages[:n].get()
        # Source correct FP16 payload without charging disk or PCIe time.
        self.written.fill(0)
        for group in range(lo//8*8,lo+b,8):
            keys,dest,host=self.images[group]
            if self.loaded!=group:
                self.pinned[:len(host)]=host
                self.device[:len(host)].set(self.pinned[:len(host)])
                sync()
                self.loaded=group
            hs=h[((owner+lo)>=group)&((owner+lo)<group+8)]
            source_meta=np.column_stack((dest[np.searchsorted(keys,hs)],self.s.counts[hs],np.zeros(len(hs),'i4'),self.off[hs])).astype('i4')
            self.stage_payload((len(hs),),(256,),(self.device,cp.asarray(source_meta),self.pos,self.slot,self.landed,self.written))
        self.cold.fill(self.epoch%251)
        grid=(min(int(counts.sum()),len(self.pages))+255)//256
        sync()
        t0=tick()
        push('cq')
        self.ack.fill(0)
        self.complete_sq((grid,),(256,),(self.sq,self.bell[parts-1],self.cq))
        self.consume_cq((grid,),(256,),(self.cq,self.bell[parts-1],self.ack,epoch))
        ack=self.ack.get()
        t1=tick()
        pop(); push('score')
        ge,gq,gk=cp.asarray(ends),cp.asarray(perq),cp.asarray(top)
        t=int(ends[-1])
        best=cp.empty((len(h),10),'u8')
        partial=cp.empty((t,10),'u8')
        self.indirect_top((t,),(256,),(self.landed,self.query,gm,ge,np.int32(len(h)),partial,self.pos,self.inv,self.slot))
        self.s.list_top((len(h),),(128,),(partial,ge,best))
        self.s.batch_top((b,),(128,),(best,gq,gk,self.result))
        ans=self.result[:b].get()
        t2=tick()
        pop()
        push('hot')
        self.hot_top((t,),(256,),(self.landed,self.query,gm,ge,np.int32(len(h)),partial,self.pos,self.inv,self.slot))
        sync()
        pop()
        peak=mem()
        assert int(ack[0])==n and np.array_equal(ans,answers[idx]),(lo,b,rep,split,ack,n)
        assert np.all(np.diff(pages[:first])>0) and np.all(np.diff(pages[first:])>0)
        cmd=self.sq[:n].get()
        assert (cmd[:,0]==pages).all() and (cmd[:,1]==np.arange(n)).all() and (cmd[:,2]==1).all() and (cmd[:,3]==epoch).all()
        got=np.concatenate([r['rank'] for r in routes])
        ma=np.concatenate([r['active'] for r in routes])
        diff=sum(not np.array_equal(np.sort(a[m]),np.sort(g[l])) for a,m,g,l in zip(rank,mask,got,ma))
        hits=(ans[:,:,None]==truth[lo:lo+b,None,:]).any(-1).sum()
        return [rep,lo,b,split,*times.ravel(),(t1-t0)*1e-6,(t2-t1)*1e-6,first,n,len(h),int(counts.sum()),hits,diff,peak,self.epoch],pages,ans,got,ma

