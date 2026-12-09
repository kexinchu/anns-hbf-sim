"""Existing two validation queries only: preserve cuVS's native ADC boundary ties."""
import ast,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=ROOT/'cuvs_select_control.py';tree=ast.parse(source.read_text());nodes=[]
for node in tree.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='parser' for t in node.targets):break
 nodes.append(node)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'))
D=ROOT/'resident6/cuvs_native_ties_v4';D.mkdir(exist_ok=True);assert not (D/'summary.json').exists();B=Path('/data/bigann1b-gate');layout=np.load(B/'imi-layout.npz');routes=np.load(ROOT/'resident6/validation2000_routes.npz');rows=[]
for qi in [1793,111]:
 host=np.load(ROOT/f'resident6/cuvs_control_scores_q{qi}.npy');cells=routes['probes'][np.flatnonzero(routes['query_ids']==qi)[0]];ends=np.r_[0,np.cumsum(layout['counts'][cells])];assert len(host)==ends[-1]
 for k in [20000,50000]:
  expected=np.sort(np.lexsort((np.arange(len(host)),host))[:k]).astype('i4');s=cp.cuda.Stream(non_blocking=True);x=cp.asarray(host);control=Control(x,k,s);cp.cuda.Device().synchronize();assert np.array_equal(cp.asnumpy(x),host);repeats=[]
  for rep in range(3):
   with s:control.run()
   s.synchronize();native=np.sort(cp.asnumpy(control.indices).astype('i4'));fixed=np.sort(cp.asnumpy(control.repair.out));assert len(np.unique(native))==k,(qi,k,rep,'native_nonunique');assert np.array_equal(fixed,expected),(qi,k,rep,'repair_mismatch',len(np.setdiff1d(expected,fixed)))
   host_threshold=float(host[expected].max());removed=np.setdiff1d(expected,native);added=np.setdiff1d(native,expected);assert np.all(host[removed]==host_threshold) and np.all(host[added]==host_threshold)
   arrays=dict(query_id=qi,cells=cells,ends=ends,native_positions=native,repaired_positions=expected)
   for label,pos in [('native',native),('repaired',expected)]:
    j=np.searchsorted(ends,pos,side='right')-1;c=cells[j].astype('i8');arrays[label+'_raw_addresses']=(c%2)*(1<<50)+layout['offsets'][c].astype('i8')*4096+(pos.astype('i8')-ends[j])*132
   path=D/f'q{qi}_r{k}_rep{rep}.npz';np.savez_compressed(path,**arrays);repeats.append(dict(repeat=rep,trace=str(path),native_positions_sha256=hashlib.sha256(native.tobytes()).hexdigest(),boundary_replacements=len(removed),boundary_ties_total=int(np.count_nonzero(host==host_threshold)),threshold=host_threshold))
  rows.append(dict(qid=qi,k=k,n=len(host),native_score_sha256=hashlib.sha256(host.tobytes()).hexdigest(),repaired_positions_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),native_repeats_identical=len({r['native_positions_sha256'] for r in repeats})==1,repeats=repeats));control.close();del control,x;gc.collect();cp.get_default_memory_pool().free_all_blocks()
result=dict(scope='Native cuVS arbitrary ADC tie candidates vs frozen low-position-tie contract on existing2validationqueries only; not quality qualification; final exact raw distance/originalID tie contract unchanged; no freshconfirmation/nativefullcorpusrun',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=rows)
(D/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
