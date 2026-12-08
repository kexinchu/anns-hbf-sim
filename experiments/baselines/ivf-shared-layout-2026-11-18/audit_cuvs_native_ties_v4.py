import socket
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np,json,hashlib
from legacy_simulate import simulate
R=Path('resident6');D=R/'cuvs_native_ties_v4';B=Path('/data/bigann1b-gate');m=np.load(B/'imi-layout.npz');cnt,offset=m['counts'],m['offsets'];raw=[np.memmap(p,'u1','r') for p in [B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')]];dt=np.dtype([('id','<u4'),('v','u1',128)]);queries=np.memmap(B/'query.bin','u1','r',offset=8,shape=(2000,128));gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(2000,100));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));routes=np.load(R/'validation2000_routes.npz');out={};cache={}
files=sorted(D.glob('q*_r*_rep*.npz'));assert len(files)==12
for path in files:
 z=np.load(path);qi=int(z['query_id']);assert qi in (111,1793);cells=z['cells'];ends=z['ends'];assert np.array_equal(cells,routes['probes'][qi]);assert np.array_equal(ends,np.r_[0,np.cumsum(cnt[cells])]);entry={}
 for mode in ['native','repaired']:
  pos=z[mode+'_positions'].astype('i8');width=len(pos);assert width in (20000,50000) and len(np.unique(pos))==width and pos.min()>=0 and pos.max()<ends[-1];j=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[j];c=cells[j];address=(c%2).astype('i8')*(1<<50)+offset[c].astype('i8')*4096+local*132;assert np.array_equal(address,z[mode+'_raw_addresses']);key=(qi,width);ordered=np.sort(pos)
  if key in cache and np.array_equal(cache[key][0],ordered):result=cache[key][1]
  else:
   ids=np.empty(width,'u4');ex=np.empty(width,'i4');q=queries[qi].astype('i4')
   for jj in np.unique(j):
    mask=j==jj;cell=int(cells[jj]);off=int(offset[cell])*4096;rec=raw[cell%2][off:off+int(cnt[cell])*132].view(dt)[local[mask]];ids[mask]=rec['id'];ex[mask]=np.square(rec['v'].astype('i4')-q).sum(1)
   best=np.lexsort((ids,ex))[:10];threshold=int(np.square(base[gt[qi,9]].astype('i4')-q).sum());masks={}
   for a in map(int,address):
    left=132
    while left:
     pg,off=divmod(a,4096);take=min(left,4096-off);mask=((1<<((off+take+63)//64))-1)^((1<<(off//64))-1);masks[pg]=masks.get(pg,0)|mask;a+=take;left-=take
   req={p:x.bit_count()*64 for p,x in masks.items()};result=dict(strict_recall=float(np.isin(ids[best],gt[qi,:10]).mean()),distance_recall=float((ex[best]<=threshold).mean()),raw_pages=len(req),sector_bytes=sum(req.values()),hbf_full2_72=simulate([req],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32)['service_us']);cache[key]=(ordered.copy(),result)
  entry[mode]=dict(positions_sorted_i64_sha256=hashlib.sha256(ordered.astype('<i8').tobytes()).hexdigest(),**result)
 entry['native_repaired_sets_identical']=bool(np.array_equal(np.sort(z['native_positions']),np.sort(z['repaired_positions'])));out[path.stem]=entry
report=dict(scope='Existing2query diagnostic actual cuVS native/repaired sets,3repeats; integerL2+originalID; exact equal sorted sets reuse independent raw calculation, no quality qualification',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=out);(D/'independent_raw_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
