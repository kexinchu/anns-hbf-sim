"""CPU-only diagnostic of actual q434 cuVS/reference sets, not qualification."""
import os,socket
os.environ['OPENBLAS_NUM_THREADS']='1'
assert socket.gethostname()=='kexin-server'
from pathlib import Path
import numpy as np,json,hashlib
from legacy_simulate import simulate
ROOT=Path('/home/kexin/ivf-shared-layout-2026-11-18');B=Path('/data/bigann1b-gate');qi=434;M=ROOT/'resident8/ordinary_entrypoint_performance_membership.json';membership=json.loads(M.read_text());assert qi in membership['uniform_query_ids'];m=np.load(B/'imi-layout.npz');counts,offsets=m['counts'],m['offsets'];starts=[np.r_[0,np.cumsum(counts[d::2])] for d in [0,1]];centers=np.load(B/'imi-centers.npz')['centers'];routes=np.load(ROOT/'resident6/validation2000_routes.npz');query=np.memmap(B/'query.bin','u1','r',offset=8,shape=(2000,128))[qi].astype('f4');gt=np.memmap(B/'gt.bin','<u4','r',offset=8,shape=(2000,100));base=np.memmap(B/'base.bin','u1','r',offset=8,shape=(1000000000,128));raw=[np.memmap(p,'u1','r') for p in [B/'imi-runs/cells.bin',Path('/home/kexin/bigann1b-imi-runs/cells.bin')]];dtype=np.dtype([('id','<u4'),('v','u1',128)]);report={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for bits,width in [(6,50000),(8,20000)]:
 actualdir=ROOT/f'resident{bits}'/(f'ordinary_serving_sample64_6_cuvs_v1' if bits==6 else 'ordinary_serving_sample64_8_cuvs_repair8_16_v2');reference=ROOT/'resident6/ordinary_serving_sample64_6_custom_v1/q434_pass0.npz' if bits==6 else Path(membership['references']['434']['npz_path']);actual=actualdir/'q434_pass0.npz';a=np.load(actual);r=np.load(reference);cells=a['cells'];ends=a['ends'];assert int(a['query_id'])==qi and np.array_equal(cells,routes['probes'][qi]) and np.array_equal(ends,np.r_[0,np.cumsum(counts[cells])]);assert np.array_equal(cells,r['cells']) and np.array_equal(ends,r['ends']);n=int(ends[-1]);got=a['positions'];expected=r['positions'];assert len(got)==len(expected)==width and len(np.unique(got))==width and got.min()>=0 and got.max()<n
 bookpath=ROOT/'resident6/pq8x6_centroids_canonical.npy' if bits==6 else ROOT/'resident6/pq8bit/centroids_canonical.npy';book=np.load(bookpath);paths=[ROOT/f'resident{bits}'/f'full_pq8x{bits}_file{d}.bin' for d in [0,1]];codes=[np.memmap(p,'u1','r').reshape(-1,bits) for p in paths];scores=np.empty(n,'f4')
 for j,c0 in enumerate(cells):
  c=int(c0);num=int(counts[c]);begin=int(starts[c%2][c//2]);packed=codes[c%2][begin:begin+num];residual=(query-np.r_[centers[0,c//1024],centers[1,c%1024]]).reshape(8,16);table=np.zeros((8,1<<bits),'f4')
  for dim in range(16):delta=book[:,:,dim]-residual[:,dim,None];table+=delta*delta
  score=np.zeros(num,'f4')
  for sub in range(8):
   bit=sub*bits;byte=bit//8;shift=bit%8;label=packed[:,byte].astype('u2')>>shift
   if shift+bits>8:label|=packed[:,byte+1].astype('u2')<<(8-shift)
   score+=table[sub,label&((1<<bits)-1)]
  scores[ends[j]:ends[j+1]]=score
 assert np.isfinite(scores).all();lex=np.sort(np.lexsort((np.arange(n),scores))[:width]);assert np.array_equal(np.sort(expected),lex),'Reference not literalCPU exact tie ordering'
 threshold=float(np.partition(scores,width-1)[width-1]);below=np.flatnonzero(scores<threshold);missing_below=np.setdiff1d(below,got);above=got[scores[got]>threshold];removed=np.setdiff1d(expected,got);added=np.setdiff1d(got,expected);legitimate=bool(not len(missing_below) and not len(above) and np.all(scores[removed]==threshold) and np.all(scores[added]==threshold));metrics={}
 for name,pos in [('actual_cuvs',got),('exact_reference',expected)]:
  group=np.searchsorted(ends,pos,side='right')-1;local=pos-ends[group];ids=np.empty(len(pos),'u4');ex=np.empty(len(pos),'i4');c=cells[group];addresses=(c%2).astype('i8')*(1<<50)+offsets[c].astype('i8')*4096+local*132
  for j in np.unique(group):
   mask=group==j;cell=int(cells[j]);off=int(offsets[cell])*4096;rec=raw[cell%2][off:off+int(counts[cell])*132].view(dtype)[local[mask]];ids[mask]=rec['id'];ex[mask]=np.square(rec['v'].astype('i4')-query.astype('i4')).sum(1)
  assert len(np.unique(ids))==len(ids) and np.all(ids<1000000000);top=np.lexsort((ids,ex))[:10];gtthreshold=int(np.square(base[gt[qi,9]].astype('i4')-query.astype('i4')).sum());pg=addresses//4096;cross=addresses%4096+132>4096;pages=np.unique(np.r_[pg,pg[cross]+1]);cost=simulate([{int(p):4096 for p in pages}],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=True,outstanding=32);metrics[name]=dict(strict_recall=float(np.isin(ids[top],gt[qi,:10]).mean()),distance_recall=float((ex[top]<=gtthreshold).mean()),raw_pages=len(pages),hbf_service_us=cost['service_us'],resource_lb_us=cost['lb_us'],top10_ids_sha256=hashlib.sha256(ids[top].tobytes()).hexdigest(),selected_ids_unique=True);np.savez_compressed(actualdir/f'q434_{name}_independent_raw_top10.npz',ids=ids[top],distances=ex[top],raw_addresses=addresses)
 report[str(bits)]=dict(qid=qi,R=width,N=n,actual_npz_sha256=sha(actual),reference_npz_sha256=sha(reference),literal_cpu_scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),native_lut_semantics='16 sequential FP32 squared differences with FMA disabled, then8 sequential FP32 ADC adds; CPU mirror, no new GPU score capture',exact_reference_matches_literal_cpu=True,threshold=threshold,strictly_below_count=len(below),boundary_tie_population=int(np.count_nonzero(scores==threshold)),selected_boundary_needed=width-len(below),removed_count=len(removed),added_count=len(added),missing_strictly_below_count=len(missing_below),selected_above_threshold_count=len(above),legitimate_arbitrary_boundary_tie=legitimate,metrics=metrics)
out=dict(scope='Existing q434 diagnostic only; actual saved stopped-run outputs; classify candidate-policy difference, no complete64/cuVS population quality claim',source_sha256=sha(__file__),rows=report);(ROOT/'resident8/q434_cuvs_independent_boundary_raw_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
