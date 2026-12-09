from pathlib import Path
p=Path(__file__).resolve().parent/'pq8bit_quality_pilot.py';s=p.read_text().replace('import numpy as np,faiss,json,time,hashlib,socket','import numpy as np,faiss,json,time,hashlib,socket,mmap')
s=s.replace('qids=np.array','base=np.memmap(B/\'base.bin\',\'u1\',\'r\',offset=8,shape=(10**9,128));base._mmap.madvise(mmap.MADV_RANDOM)\nqids=np.array')
s=s.replace(' def recall(ix):'," gtvec=base[gt[qi,:10]].astype('i4');threshold=int(((gtvec-query.astype('i4'))**2).sum(1).max())\n def distance_recall(ix):return min(10,int(np.count_nonzero(exact[ix]<=threshold)))/10\n def recall(ix):")
s=s.replace('row=dict(qid=qi','row=dict(distance_threshold_models={key:{str(k):distance_recall(top(s,k)) for k in (2000,5000,10000,20000)} for key,s in scores.items()},distance_threshold=threshold,qid=qi')
p.write_text(s)
