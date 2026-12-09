"""Remote synthetic adapter tests, including actual legacy CLI parity. No corpus IO."""
import argparse,json,pathlib,subprocess,sys
import numpy as np
import bank_page_incidence as b
def run(out,legacy):
    b.guard();out.mkdir(parents=True,exist_ok=False)
    s=b.Slots((257,259));assert s.encode(1,0)==257 and s.bank(257)==0
    for p in range(s.total):assert s.encode(*s.decode(p))==p
    addresses=[[4090,4090,(1<<50)+4090],[0,(1<<50)+256*4096]]
    off,pg=b.csr_from_addresses(s,addresses);assert pg[:int(off[1])].tolist()==[0,1,257,258]
    assert b.ordered_pages(s,[(1<<50)+4090,4090]).tolist()==[257,258,0,1]
    bridge_off,bridge_fit,bridge_order=b.csr_from_page_keys(s,np.array([0,4],dtype=np.uint64),np.array([(1<<38),(1<<38)+1,0,1],dtype=np.uint64))
    assert bridge_order.tolist()==[257,258,0,1] and bridge_fit.tolist()==[0,1,257,258]
    d,report=b.greedy(s,off,pg);b.check_permutation(s,d);touched=set(map(int,pg))
    assert all(int(d[p])==p for p in range(s.total) if p not in touched)
    assert report['bank_quotas']==report['assigned']
    # Explicit cross-file permutation; full-page bytes move, crossing assembly stays exact.
    d=np.arange(s.total,dtype=np.uint32);d[0],d[258]=d[258],d[0];d[1],d[257]=d[257],d[1]
    payload=[bytes(((p+j)%251 for j in range(4096))) for p in range(s.total)]
    physical=[None]*s.total
    for p,dest in enumerate(d):physical[int(dest)]=payload[p]
    for key in (4090,(1<<50)+4090):
        expected=b''.join(payload[p][o:o+n] for p,o,n in s.segments(key));actual=[]
        for addr,n in b.mapped_segments(s,key,d):
            f=addr>>50;x=addr&((1<<50)-1);p,o=divmod(x,4096);actual.append(physical[s.encode(f,p)][o:o+n])
        assert b''.join(actual)==expected and len(expected)==132
    # All declared compact cases are exact capacity-preserving permutations, with self-inverse XOR.
    for length in (1,255,256,257,513,65793):
        ss=b.Slots((length,257));cs,_=b.compact_candidates(ss)
        for c in cs:
            mapped=np.array([b.compact_slot(ss,p,c) for p in range(ss.total)],dtype=np.uint32);b.check_permutation(ss,mapped)
            assert np.array_equal(mapped,b.compact_chunk(ss,0,ss.total,c))
            if c['family']=='xor':
                assert all(b.compact_slot(ss,int(mapped[p]),c)==p for p in range(ss.total))
                for f,L in enumerate(ss.lengths):
                    assert all(int(mapped[ss.encode(f,p)])==ss.encode(f,p) for p in range(L//256*256,L))
    x=dict(family='xor',k=1,phase=0);assert s.bank(b.compact_slot(s,0,x))==0
    ss=b.Slots((768,1));assert ss.bank(b.compact_slot(ss,256,x))==1
    ss=b.Slots((65792,257));assert ss.bank(b.compact_slot(ss,65536,dict(family='xor',k=2,phase=0)))==1
    assert ss.bank(b.compact_slot(ss,ss.encode(1,0),dict(family='xor',k=0,phase=128)))==128
    assert ss.bank(b.compact_slot(ss,256,x))%16==1
    assert b.Slots((0,1)).decode(0)==(1,0)
    huge=b.Slots((2**32-1,1));assert huge.encode(1,0)==2**32-1
    assert b.compact_slot(huge,2**32-2,dict(family='affine',a=(2,1),b=(128,0)))<huge.total
    for action in (lambda:b.Slots((2**32,1)),lambda:b.Slots.from_file_bytes((4096,4097)),lambda:s.encode(1,259),lambda:b.validate_csr(s,np.array([0,2]),np.array([1,1])),lambda:b.compact_slot(b.Slots((6,1)),1,dict(family='affine',a=(3,1),b=(0,0)))):
        try:action()
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    # Public integer APIs must reject floats, including integral-looking floats.
    for action in (lambda:b.Slots((257.0,259)),lambda:b.Slots.from_file_bytes((4096.0,4096)),
                   lambda:s.encode(0.5,0),lambda:s.encode(0,1.5),lambda:s.decode(1.5),
                   lambda:s.byte_key(0,0.5),lambda:s.segments(4090.5),lambda:s.segments(4090,132.5),
                   lambda:b.compact_slot(s,0,dict(family='affine',a=(1.5,1),b=(0,0))),
                   lambda:b.compact_slot(s,0,dict(family='affine',a=(1,1),b=(0.5,0))),
                   lambda:b.compact_slot(s,0,dict(family='xor',k=1.0,phase=0)),
                   lambda:b.compact_slot(s,0,dict(family='xor',k=1,phase=0.5)),
                   lambda:b.compact_chunk(s,0.5,2,dict(family='xor',k=0,phase=0)),
                   lambda:b.mapped_segments(s,0,np.full(s.total,0.5)),
                   lambda:b.check_cost_bound(1.5,2,1)):
        try:action()
        except ValueError:pass
        else:raise AssertionError('fractional/inexact integer accepted')
    assert b.check_cost_bound(0,999999999,0)<10**15
    for args in ((0,1000000000,0),(2**63,1,1),(1,2**63,1)):
        try:b.check_cost_bound(*args)
        except ValueError:pass
        else:raise AssertionError('unsafe int64 cost admitted')
    # Exact destination parity with the untouched legacy executable on a one-file 5-record fixture.
    layout=np.repeat(np.arange(520,dtype=np.int32),5);rng=np.random.default_rng(3819)
    ids=np.stack([rng.choice(len(layout),80,replace=False) for _ in range(32)]).astype(np.int32)
    np.save(out/'layout.npy',layout);np.savez(out/'train.npz',ids=ids)
    proc=subprocess.run([sys.executable,str(legacy),'--layout',str(out/'layout.npy'),'--train',str(out/'train.npz'),'--output',str(out/'legacy.npy')],capture_output=True,text=True)
    (out/'legacy.log').write_text(proc.stdout+proc.stderr);assert proc.returncode==0,proc.stderr
    rows=[np.unique(layout[row]).astype(np.uint32) for row in ids];offs=np.r_[0,np.cumsum([len(r) for r in rows])].astype(np.uint64);pages=np.concatenate(rows)
    ss=b.Slots((520,0));actual,_=b.greedy(ss,offs,pages);assert np.array_equal(actual[layout],np.load(out/'legacy.npy'))
    chosen,stats=b.choose_compact(ss,offs,pages);assert chosen is not None
    # Independent per-query Python sets/counts reproduce training RLB score.
    expected=0
    for row in rows:
        loads=[0]*256;channels=[0]*16
        for p in set(map(int,row)):
            bank=ss.decode(int(actual[p]))[1]%256;loads[bank]+=1;channels[bank%16]+=1
        expected+=max(16320*max(loads)+1024,16320+1024*max(channels))
    assert b.score(ss,offs,pages,lambda p:int(actual[p]))==expected
    result=dict(complete=True,legacy_exact_map_parity=True,two_file_crossing_payload=True,compact_permutations=True,scope='remote synthetic only; no 1B fitting')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--legacy',type=pathlib.Path,required=True);a=p.parse_args();run(a.output,a.legacy)
