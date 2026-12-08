from pathlib import Path
p=Path(__file__).resolve().parent/'hierarchical_pq_pilot.py';s=p.read_text();a=s.index(' for c in np.unique(cell):');b=s.index(" print('TRAIN_PARENT_MATCH'",a)
s=s[:a]+''' from concurrent.futures import ThreadPoolExecutor
 order=np.argsort(cell,kind='stable');sorted_cells=cell[order];unique,begin,number=np.unique(sorted_cells,return_index=True,return_counts=True)
 def lookup_group(item):
  c,start,num=item;c=int(c);wanted=order[int(start):int(start+num)];rr=records(c);loc=np.searchsorted(rr['id'],sample[wanted].astype(np.uint32));ok=loc<len(rr);ok[ok]&=rr['id'][loc[ok]]==sample[wanted][ok];ix=wanted[ok];return ix,np.array(codes4[c%2][int(starts[c%2][c//2])+loc[ok]],copy=True)
 with ThreadPoolExecutor(max_workers=8) as pool:
  for progress,(ix,codes) in enumerate(pool.map(lookup_group,zip(unique,begin,number))):
   pc[ix]=codes;found[ix]=True
   if progress%4096==0:print('PARENT_GROUPS',progress,len(unique),int(found.sum()),flush=True)
''' + s[b:];p.write_text(s)
