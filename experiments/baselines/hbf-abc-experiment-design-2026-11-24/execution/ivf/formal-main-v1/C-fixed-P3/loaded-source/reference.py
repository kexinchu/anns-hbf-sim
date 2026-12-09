"""Independent CPU reference used on real received payload; not timed GPU evidence."""
import numpy as np
def adc(q,center,book,codes):
 M,sub,_=book.shape;res=(q-center).reshape(M,sub);lut=np.square(res[:,:,None]-book,dtype=np.float64).sum(1);return lut[np.arange(M)[:,None],codes].sum(0)
def top(ids,scores,k):
 order=np.lexsort((ids,scores))[:k];return ids[order],scores[order]
def refine(q,raw,ids,k=10):
 scores=np.square(raw.astype('f8')-q.astype('f8')).sum(1);return top(ids,scores,k)
def adaptive_continue(previous,current,probes,min_probes,max_probes,stable_rounds,required_stable):
 stable=previous is not None and np.array_equal(np.sort(previous),np.sort(current));next_stable=stable_rounds+1 if stable else 0
 return probes<max_probes and (probes<min_probes or next_stable<required_stable),next_stable
