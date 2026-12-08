"""Ordinary page-incidence adapter; no corpus loader or fit entry point.

All numerical use, including tests, is restricted to the authorized remote hosts.
Original adapter implementation; greedy ordering/cost mirrors baseline/bank_one_layout.py.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import math
import operator
import socket
import numpy as np

def guard():
    if not socket.gethostname().startswith(('cloudsys01','kexin-server')):
        raise RuntimeError('remote execution only')

def integer(value):
    try:return operator.index(value)
    except TypeError as exc:raise ValueError('integer required; no truncation') from exc

def check_cost_bound(max_row_pages,incidences,touched):
    """Python-int bound before any NumPy int64 cost multiplication."""
    max_row_pages,incidences,touched=map(integer,(max_row_pages,incidences,touched))
    if min(max_row_pages,incidences,touched)<0:raise ValueError('negative cost bound input')
    bound=(max_row_pages*1024+incidences)*1000000+touched
    if bound>=10**15:raise ValueError('legacy cost sentinel range exceeded')
    return bound

class Slots:
    @classmethod
    def from_file_bytes(cls,sizes):
        sizes=tuple(map(integer,sizes))
        if len(sizes)!=2 or any(x<0 or x%4096 for x in sizes):raise ValueError('complete-page files required')
        return cls(tuple(x//4096 for x in sizes))
    def __init__(self,lengths):
        guard()
        lengths=tuple(map(integer,lengths))
        if len(lengths)!=2 or any(x<0 for x in lengths):raise ValueError('two nonnegative page lengths')
        self.lengths=lengths;self.total=sum(self.lengths)
        if not 0<self.total<=2**32:raise ValueError('uint32 destination domain')
    def encode(self,file,page):
        file=integer(file);page=integer(page)
        if file not in (0,1) or not 0<=page<self.lengths[file]:raise ValueError('slot range')
        return page+(self.lengths[0] if file else 0)
    def decode(self,slot):
        slot=integer(slot)
        if not 0<=slot<self.total:raise ValueError('slot range')
        return (0,slot) if slot<self.lengths[0] else (1,slot-self.lengths[0])
    def bank(self,slot):return self.decode(slot)[1]%256
    def byte_key(self,slot,offset=0):
        offset=integer(offset)
        if not 0<=offset<4096:raise ValueError('page offset')
        f,p=self.decode(slot);return (f<<50)+p*4096+offset
    def segments(self,key,length=132):
        key=integer(key);length=integer(length)
        if key<0 or length<=0:raise ValueError('record interval')
        f=key>>50;byte=key&((1<<50)-1)
        if f not in (0,1) or byte+length>self.lengths[f]*4096:raise ValueError('record extent')
        result=[]
        while length:
            p,o=divmod(byte,4096);n=min(length,4096-o)
            result.append((self.encode(f,p),o,n));byte+=n;length-=n
        return result

def ordered_pages(slots,addresses):
    guard();seen=set();out=[]
    for address in addresses:
        for p,_,_ in slots.segments(address):
            if p not in seen:seen.add(p);out.append(p)
    return np.asarray(out,dtype=np.uint32)

def csr_from_addresses(slots,queries):
    guard();rows=[np.sort(ordered_pages(slots,q)) for q in queries]
    offsets=np.zeros(len(rows)+1,dtype=np.uint64)
    for q,row in enumerate(rows):offsets[q+1]=offsets[q]+len(row)
    return offsets,np.concatenate(rows) if rows else np.empty(0,dtype=np.uint32)

def csr_from_page_keys(slots,offsets,page_keys):
    """Bridge B's first-appearance u64 page keys; return sorted fit CSR and ordered slots.

    Original page masks remain aligned with ordered_slots, never with sorted_fit_pages.
    """
    guard();off=np.asarray(offsets);keys=np.asarray(page_keys)
    if off.ndim!=1 or not len(off) or keys.ndim!=1 or not np.issubdtype(off.dtype,np.integer) or not np.issubdtype(keys.dtype,np.integer):raise ValueError('page-key CSR types')
    if off[0]!=0 or off[-1]!=len(keys) or np.any(off[1:]<off[:-1]) or np.any(keys<0):raise ValueError('page-key CSR bounds')
    keys=keys.astype(np.uint64,copy=False);files=keys>>38;local=keys&((1<<38)-1)
    if np.any(files>1) or np.any(local[files==0]>=slots.lengths[0]) or np.any(local[files==1]>=slots.lengths[1]):raise ValueError('namespaced page range')
    ordered=(local+np.where(files==1,slots.lengths[0],0).astype(np.uint64)).astype(np.uint32)
    fit=ordered.copy()
    for q in range(len(off)-1):
        lo,hi=int(off[q]),int(off[q+1]);fit[lo:hi].sort()
        if hi-lo>1 and np.any(fit[lo+1:hi]<=fit[lo:hi-1]):raise ValueError('duplicate first-appearance page')
    validate_csr(slots,off,fit)
    return off.astype(np.uint64,copy=True),fit,ordered

def validate_csr(slots,offsets,pages):
    guard();off=np.asarray(offsets);pg=np.asarray(pages)
    if off.ndim!=1 or not len(off) or off[0]!=0 or off[-1]!=len(pg) or pg.ndim!=1:raise ValueError('CSR shape')
    if not np.issubdtype(off.dtype,np.integer) or not np.issubdtype(pg.dtype,np.integer):raise ValueError('CSR integer dtype')
    if np.any(off[1:]<off[:-1]) or np.any(pg<0) or np.any(pg>=slots.total):raise ValueError('CSR range')
    for q in range(len(off)-1):
        row=pg[int(off[q]):int(off[q+1])]
        if np.any(row[1:]<=row[:-1]):raise ValueError('CSR rows sorted unique required')

def check_permutation(slots,directory):
    guard();d=np.asarray(directory)
    if d.shape!=(slots.total,) or not np.issubdtype(d.dtype,np.integer) or np.any(d<0) or np.any(d>=slots.total):raise ValueError('directory range')
    if not np.array_equal(np.sort(d.astype(np.uint64)),np.arange(slots.total,dtype=np.uint64)):raise ValueError('directory bijection')

def greedy(slots,offsets,pages):
    """Same memberships, priority, cost, bank ties and touched quotas as legacy."""
    validate_csr(slots,offsets,pages);members={}
    for q in range(len(offsets)-1):
        for p in pages[int(offsets[q]):int(offsets[q+1])]:members.setdefault(int(p),[]).append(q)
    touched=sorted(members) # dense file0/file1 order equals original namespace order
    max_row_pages=max((int(offsets[q+1])-int(offsets[q]) for q in range(len(offsets)-1)),default=0)
    check_cost_bound(max_row_pages,len(pages),len(touched))
    destinations=[[] for _ in range(256)]
    for p in touched:destinations[slots.bank(p)].append(p)
    limits=np.array(list(map(len,destinations)),dtype=np.int64);assigned=np.zeros(256,dtype=np.int64)
    load=np.zeros((len(offsets)-1,256),dtype=np.int64);directory=np.arange(slots.total,dtype=np.uint32)
    for p in sorted(members,key=lambda x:(-len(members[x]),x)):
        qs=members[p];local=load[qs]
        cost=(local.max(0)*1024+local.sum(0))*1000000+assigned
        # Preserve legacy sentinel semantics, reject domains where it could win illegally.
        if np.any(cost>=10**15):raise ValueError('legacy cost sentinel range exceeded')
        cost[assigned>=limits]=10**15;b=int(np.argmin(cost))
        if assigned[b]>=limits[b]:raise AssertionError('quota')
        directory[p]=destinations[b][int(assigned[b])];assigned[b]+=1;load[qs,b]+=1
    check_permutation(slots,directory)
    if not np.array_equal(assigned,limits):raise AssertionError('quotas')
    return directory,dict(touched_pages=len(touched),bank_quotas=limits.tolist(),assigned=assigned.tolist())

def compact_candidates(slots):
    guard();identity=dict(family='affine',a=(1,1),b=(0,0),name='identity')
    candidates=[identity]
    for b in (1,64,128):candidates.append(dict(family='affine',a=(1,1),b=(0,b),name='shift1_'+str(b)))
    for a in ((1,3),(1,17),(3,17),(17,3)):candidates.append(dict(family='affine',a=a,b=(0,0),name='stride_'+str(a)))
    for k in range(4):
        for phase in (0,128):candidates.append(dict(family='xor',k=k,phase=phase,name='xor_'+str(k)+'_'+str(phase)))
    valid=[];rejected=[]
    for c in candidates:
        if c['family']=='affine' and any(L and math.gcd(a,L)!=1 for a,L in zip(c['a'],slots.lengths)):rejected.append(c)
        else:valid.append(c)
    return valid,rejected

def compact_slot(slots,slot,c):
    f,p=slots.decode(slot);L=slots.lengths[f]
    if c['family']=='affine':
        a,b=integer(c['a'][f]),integer(c['b'][f])
        if math.gcd(a,L)!=1:raise ValueError('noncoprime affine')
        dest=(a*p+b)%L # Python integers avoid uint32 multiplication overflow.
    elif c['family']=='xor':
        k,phase=integer(c['k']),integer(c['phase'])
        if k not in (0,1,2,3) or phase not in (0,128):raise ValueError('xor parameters')
        if p>=L//256*256:dest=p
        else:
            r,b=divmod(p,256);low=r&255;high=(r>>8)&255
            h=(0,low,high,low^high)[k]^(phase if f else 0);dest=256*r+(b^h)
    else:raise ValueError('family')
    return slots.encode(f,dest)

def compact_chunk(slots,start,end,c):
    """Bounded vectorized mapping for complete-domain hashing; no record map."""
    guard()
    start,end=integer(start),integer(end)
    if not 0<=start<=end<=slots.total:raise ValueError('chunk range')
    result=np.empty(end-start,dtype=np.uint32)
    for f in (0,1):
        base=slots.lengths[0] if f else 0;L=slots.lengths[f];lo=max(start,base);hi=min(end,base+L)
        if lo>=hi:continue
        p=np.arange(lo-base,hi-base,dtype=np.uint64)
        if c['family']=='affine':
            a,b=map(integer,(c['a'][f],c['b'][f]))
            if a<0 or b<0 or math.gcd(a,L)!=1 or a*(L-1)+b>=2**64:raise ValueError('affine wide arithmetic')
            mapped=(a*p+b)%L
        elif c['family']=='xor':
            k,phase=integer(c['k']),integer(c['phase'])
            if k not in (0,1,2,3) or phase not in (0,128):raise ValueError('xor parameters')
            r=p//256;low=r&255;high=(r>>8)&255;h=(np.zeros_like(r),low,high,low^high)[k]^(phase if f else 0)
            mapped=np.where(p<L//256*256,256*r+((p%256)^h),p)
        else:raise ValueError('family')
        result[lo-start:hi-start]=mapped+base
    return result

def score(slots,offsets,pages,mapper):
    validate_csr(slots,offsets,pages);total=0
    for q in range(len(offsets)-1):
        row=pages[int(offsets[q]):int(offsets[q+1])]
        if not len(row):continue
        banks=np.bincount([slots.bank(mapper(int(p))) for p in row],minlength=256)
        channels=np.zeros(16,dtype=np.int64)
        for b,n in enumerate(banks):channels[b%16]+=n
        total+=max(16320*int(banks.max())+1024,16320+1024*int(channels.max()))
    return int(total)

def choose_compact(slots,offsets,training_pages):
    """Training-only API. Caller binds training provenance; no evaluation argument."""
    valid,rejected=compact_candidates(slots);rows=[];best=None;bestscore=None;seen={}
    # Fingerprint complete finite mapping, not just observed training pages.
    import hashlib
    for c in valid:
        h=hashlib.sha256()
        for start in range(0,slots.total,65536):h.update(compact_chunk(slots,start,min(start+65536,slots.total),c).astype('<u4',copy=False).tobytes())
        digest=h.hexdigest();duplicate=seen.get(digest)
        if duplicate is not None:rows.append(dict(candidate=c,duplicate_of=duplicate));continue
        seen[digest]=c['name'];value=score(slots,offsets,training_pages,lambda p:compact_slot(slots,p,c));rows.append(dict(candidate=c,score_ticks=value,mapping_sha256=digest))
        if best is None or value<bestscore:best=c;bestscore=value
    return best,dict(candidates=rows,rejected=rejected,selected_score_ticks=bestscore)

def mapped_segments(slots,key,directory):
    guard();return [(slots.byte_key(integer(directory[p]),offset),length) for p,offset,length in slots.segments(key)]
