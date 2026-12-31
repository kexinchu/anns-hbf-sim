"""Exercise the GPU request producer and byte-level endpoint contract under page reuse."""
import cupy as cp
import numpy as np

from pages import PageQueue


def check(ids, rows, cutoff, queue, epoch, span):
    ids_gpu=cp.asarray(ids)
    queue.submit(ids_gpu,epoch)
    active=ids>=cutoff
    pages,inv=np.unique(ids[active]//rows,return_inverse=True)
    masks=np.zeros(len(pages),np.int32)
    np.bitwise_or.at(masks,inv,1<<(ids[active]%rows))
    want=np.zeros(len(ids),np.int32)
    want[active]=inv*rows+ids[active]%rows
    n=len(pages)
    phys=(100+pages).astype("i4")
    np.testing.assert_array_equal(queue.bell.get(),[n,epoch])
    np.testing.assert_array_equal(queue.slot.get(),want)
    np.testing.assert_array_equal(queue.desc[:n].get(),
        np.column_stack((phys,np.arange(n),masks,np.full(n,epoch))))
    # Unrequested slots and rows must retain a poison value, including rows
    # outside a span, while holes inside a first-to-last transfer are returned.
    backing=np.random.default_rng(319).integers(0,255,(n,4096),dtype=np.uint8)
    stage=cp.full((len(ids),4096),255,"u1")
    queue.fetch(cp.asarray(phys),cp.asarray(backing),stage,epoch,span=span)
    np.testing.assert_array_equal(queue.completed[:n].get(),np.full(n,epoch))
    assert queue.status.item()==0
    dst=stage.get()
    for slot,mask in enumerate(map(int,masks)):
        width=4096//rows
        start=((mask & -mask).bit_length()-1)*width if span else 0
        end=mask.bit_length()*width if span else 4096
        np.testing.assert_array_equal(dst[slot,start:end],backing[slot,start:end])
        assert (dst[slot,:start]==255).all() and (dst[slot,end:]==255).all()
    assert (dst[n:]==255).all()
    return stage,phys,backing


def main():
    rng=np.random.default_rng(77)
    cases=0
    for size in (1,31,33,257,1024,2048):
        for rows,cutoff in ((4,0),(8,24)):
            q=PageQueue(size,rows,cutoff,100,corpus_rows=100_000)
            ids=rng.integers(0,1000,size=size,dtype='i8')
            if size>=4: ids[:4]=[cutoff,cutoff+rows-1,cutoff,cutoff+1]
            for epoch,span in ((1,False),(2,True)):
                check(ids,rows,cutoff,q,epoch,span)
                cases+=1
            check(np.full(size,cutoff,dtype='i4'),rows,cutoff,q,3,True)
            if cutoff: check(np.zeros(size,dtype='i4'),rows,cutoff,q,4,False)
    q=PageQueue(3,4,0,100,corpus_rows=64)
    stage,keys,payload=check(np.array([1,3,4],'i4'),4,0,q,8,True)
    q.fetch(cp.asarray(keys),cp.asarray(payload),stage,7)
    assert q.status.item()==2
    q.submit(cp.asarray([1,3,4],dtype='i4'),9)
    q.fetch(cp.asarray(keys[:-1]),cp.asarray(payload[:-1]),stage,9)
    assert q.status.item()==3
    for value in (-1,64,2**33):
        q.submit(cp.asarray([1,value,4],dtype='i8'),10)
        assert q.status.item()==1 and q.bell.get().tolist()==[0,10]
    print(f"PASS {cases} mixed page plans plus same-page, all-resident, short, full and poisoned span returns; rejected stale epoch, missing page and invalid IDs.")


if __name__=="__main__":
    main()
