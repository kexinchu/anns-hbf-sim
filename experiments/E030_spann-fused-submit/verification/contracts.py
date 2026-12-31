"""Independent CPU model of ordered page/range descriptors and the landing inverse."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'experiments/E025_shared-page/results/gpu-001/raw'


def original(positions):
    # One page bitmap, followed by a second traversal for each page's row union.
    words = {}
    for x in positions:
        p = x//4
        w, bit = divmod(p,32)
        words[w] = words.get(w,0) | 1 << bit
    pages = [32*w+i for w in sorted(words) for i in range(32) if words[w] & (1 << i)]
    slots = {p:i for i,p in enumerate(pages)}
    masks = [0]*len(pages)
    for x in positions:
        masks[slots[x//4]] |= 1 << (x%4)
    return pages,masks,slots


def fused(positions):
    # One bit per physical row; each nibble answers both page presence and its row mask.
    words = {}
    for x in positions:
        w,bit = divmod(x,32)
        words[w] = words.get(w,0) | 1 << bit
    return expand(words)


def expand(words):
    pages, masks, slots = [], [], {}
    for w, bits in sorted(words.items()):
        for nibble in range(8):
            mask = (bits >> (nibble*4)) & 15
            if mask:
                p = w*8+nibble
                slots[p] = len(pages)
                pages.append(p)
                masks.append(mask)
    return pages,masks,slots


def from_posting_index(lists, selected):
    # Group the original physical locations within each posting, then combine the
    # precomputed words only for the chosen postings; a posting can repeat in a batch.
    index=[]
    for rows in lists:
        masks={}
        for p in rows:
            word,bit=divmod(p,32)
            masks[word]=masks.get(word,0)|(1<<bit)
        index.append(masks)
    words={}
    for head in selected:
        for w,mask in index[head].items():
            words[w]=words.get(w,0)|mask
    return expand(words)


def check(positions):
    positions = list(map(int,positions))
    assert all(0<=x<30_000_000 for x in positions)
    a,b = original(positions),fused(positions)
    assert a==b
    postings=[positions[::2],positions[1::2],[],[17,203]]
    assert from_posting_index(postings,[1,2,0,1])==b
    pages,masks,slots = b
    assert pages == sorted(set(x//4 for x in positions))
    for epoch in (1,319):
        for i,(p,mask) in enumerate(zip(pages,masks)):
            first = (mask & -mask).bit_length()-1
            width = mask.bit_length()-first
            encoded = (p<<5)|(first<<3)|width
            assert 0 <= encoded < 2**31 and slots[p]==i
            assert encoded>>5==p and ((encoded>>3)&3)==first and (encoded&7)==width
            assert 1 <= width <= 4 and first+width<=4 and epoch>0
    # Each original reference, including repeated references, still addresses the same row.
    for x in positions:
        landing = slots[x//4]*4096+(x%4)*1024
        assert pages[landing//4096]*4+(landing%4096)//1024==x
    return pages,masks


def validate_index_encoder():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
    from word_index import encode
    # Empty and repeated starts on both sides of a 512-record lookup bucket.
    rng=np.random.default_rng(71)
    lengths=np.array([0,511,0,1,0,0,1,0,1030,0,17,0],dtype='i4')
    offsets=np.r_[0,np.cumsum(lengths)].astype('i4')
    positions=rng.integers(0,3000,size=int(offsets[-1]),dtype='i4')
    positions[::17]=29_999_999
    for chunk in (1,2,7,512):
        entries,packed,buckets=encode(positions,offsets,lists_per_chunk=chunk)
        for h,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
            original=set(map(int,positions[lo:hi]))
            actual=set()
            for word,mask in entries[packed[h]:packed[h+1]]:
                actual.update(32*int(word)+i for i in range(32) if int(mask)&(1<<i))
            assert actual==original
            if hi>lo:
                head=buckets[lo//512]
                while offsets[head+1]<=lo:
                    head+=1
                assert head==h
    return len(lengths)


def old_anchors():
    sources = [
        ('experiments/E021_software-feed/results/confirm-001/raw/grid.csv',
         ['paired_full_2048_2_2_0_0','graph_full_2048_2_2_0_0']),
        ('experiments/E022_fused-pairs/results/parallel-001/raw/grid.csv',
         ['confirm-001_parallel_cold_span','main-001_parallel_cold_span'])]
    results={}
    for path,keys in sources:
        with (ROOT/path).open() as src:
            records={r['key']:r for r in csv.DictReader(src)}
        for key in keys:
            r=records[key]
            qps=64e6/float(r['wall_us'])
            useful=float(r['useful_MB_q'])*qps/1000
            active=float(r['active_pct'])/100
            assert abs(qps/float(r['qps'])-1)<1e-8 and abs(useful/float(r['useful_gbs'])-1)<1e-7
            results[key] = dict(qps=qps, useful_GBs=useful, active_pct=100*active, active_useful_GBs=useful/active)
    return results


def main():
    index_lists=validate_index_encoder()
    check([])
    check([29_999_999,0,0,3,3,31,32,127,128,1023,1024,8191,8192,2**21,2**21+3])
    for m in range(1,16):
        check([1024+i for i in range(4) if (m>>i)&1]*3)
    rng=np.random.default_rng(30100)
    check(rng.integers(0,100_000,8192))
    with np.load(OLD/'trace.npz') as old:
        cuts = old['cuts'].astype(int)
        modes = old['modes'].tolist()
        keys = old['keys'][:,modes.index('base')].transpose(1,0,2,3).reshape(3,2048,10)
    with np.load(ROOT/'experiments/E023_page-prune/verification/oracle.npz') as ref:
        for k,scores in zip(('seed','first','final'),keys):
            np.testing.assert_array_equal(scores,ref[k])
    truth=np.load(ROOT/'build/laion-ivf/scale/data/30m.gt.npy')[256:1280,:10]
    answers=keys[-1].astype('i4').reshape(2,1024,10)
    hits=(answers[:,:,:,None]==truth[None,:,None,:]).any(3).sum((1,2)).tolist()
    assert hits == [9735,9735]
    pages=np.memmap(OLD/'old.pages.i32',dtype='<i4',mode='r')
    masks=np.memmap(OLD/'masks.u8',dtype='u1',mode='r').reshape(len(modes),-1)[modes.index('base')]
    # Small samples from every real batch, with original row unions. Introduce repeated
    # references to exercise union invariance; sampled inputs are not the full posting multiset.
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        index=np.linspace(lo,hi-1,512,dtype=int)
        rows=[4*int(p)+bit for p,m in zip(pages[index],masks[index]) for bit in range(4) if (m>>bit)&1]
        sample = rows + rows[::11]
        rng.shuffle(sample)
        sorted_pages,restored=check(sample)
        np.testing.assert_array_equal(sorted_pages,pages[index])
        np.testing.assert_array_equal(restored,masks[index])
    print(json.dumps(dict(anchors=old_anchors(),archived_batches_checked=len(cuts)-1,
                          checked_encoder_lists=index_lists, ordered_keys=keys.size,per_pass_hits=hits,sampled_pages=512*(len(cuts)-1)),indent=2))


if __name__=='__main__':
    main()
