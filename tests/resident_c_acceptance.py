"""Held-out resident-C audit. Timing fit != GDDR6/HBM calibration.
Fits only first 16 frozen query indices; evaluates last 48 without refitting.
Reuses actual OnlineHbm on exact logical adjacency/vector ranges.
"""
import argparse,pathlib,json,subprocess,numpy as np,hashlib,time
ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--server',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
root=pathlib.Path(a.input);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=False)
protocol=json.loads((root/'protocol.json').read_text());qids=protocol['qids'];assert len(qids)==64
train=set(protocol['calibration_indices']);valid=set(protocol['validation_indices']);assert train==set(range(16)) and valid==set(range(16,64)) and not(train&valid)
beams=protocol['custom_beams'];observations={False:{},True:{}}
for beam in beams:
 for qi in sorted(train):
  d=json.loads((root/f'B-{beam}-{qids[qi]}.json').read_text())
  for op in d['ops']:observations[op['adj']].setdefault(op['n'],[]).append(op['gpu_ns'])
model={adj:{n:float(np.median(xs)) for n,xs in table.items()} for adj,table in observations.items()}
model_file={'model':'empirical captured GPU interval by operation type and cardinality; includes GDDR6 and event overhead','fit_query_ids':[qids[i] for i in sorted(train)],'validation_query_ids':[qids[i] for i in sorted(valid)],'table':{str(adj):table for adj,table in model.items()},'unseen_cardinality':'linear interpolation with endpoint clamping','memory':'unchanged OnlineHbm defaults, 1GiB, refresh disabled; NOT A6000 GDDR6','host_control':'absent, end-to-end acceptance forbidden','gate':protocol['c_gate']}
(out/'frozen-model.json').write_text(json.dumps(model_file,indent=2));model_hash=hashlib.sha256((out/'frozen-model.json').read_bytes()).hexdigest()
def predict(op):
 table=model[op['adj']];ns=sorted(table);return int(np.ceil(np.interp(op['n'],ns,[table[n] for n in ns])*1000))
records=[];operation_log=(out/'operation-times.jsonl').open('w')
start_wall=time.perf_counter()
for beam in beams:
 p=subprocess.Popen([a.server],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(out/f'server-{beam}.stderr').open('w'),text=True)
 assert p.stdout.readline().strip()=='READY resident-c-hbm-assumption-v1';previous=0;sequence=0
 for qi,qid in enumerate(qids):
  d=json.loads((root/f'B-{beam}-{qid}.json').read_text());query_start=previous;gpu_model=0;gpu_actual=0;memory_exposed=0;logical=0;physical=0
  for op in d['ops']:
   n=op['n'];assert n==len(op['ids']) and all(0<=i<1000000 for i in op['ids'])
   stride=128 if op['adj'] else 512;offset=512000000 if op['adj'] else 0;addresses=[offset+i*stride for i in op['ids']];duration=predict(op)
   p.stdin.write(' '.join(map(str,[duration,stride,n]+addresses))+'\n');p.stdin.flush();r=p.stdout.readline().split();assert r and r[0]=='DONE'
   seq,beg,mem,end,bursts,bytes_=map(int,r[1:]);sequence+=1
   assert seq==sequence and beg==previous+1 and mem>beg and end==max(mem,beg+duration)
   assert bytes_==n*stride and bursts>0
   operation_log.write(json.dumps({'beam':beam,'query_id':qid,'split':'fit' if qi in train else 'validation','n':n,'adj':op['adj'],'start_ps':beg,'memory_end_ps':mem,'predicted_gpu_ps':duration,'end_ps':end,'observed_gpu_ns':op['gpu_ns'],'logical_bytes':n*stride,'physical_bytes':bytes_})+'\n')
   previous=end;gpu_model+=duration;gpu_actual+=op['gpu_ns']*1000;memory_exposed+=end-(beg+duration);logical+=n*stride;physical+=bytes_
  predicted=previous-query_start
  records.append({'beam':beam,'query_id':qid,'split':'fit' if qi in train else 'validation','predicted_device_ps':predicted,'observed_device_ps':gpu_actual,'gpu_only_prediction_ps':gpu_model+len(d['ops']),'memory_exposed_ps':memory_exposed,'logical_bytes':logical,'physical_bytes':physical,'ops':len(d['ops']),'relative_error':abs(predicted-gpu_actual)/gpu_actual})
 p.stdin.write('QUIT\n');p.stdin.close();assert p.wait(timeout=30)==0
operation_log.close();rows=[r for r in records if r['split']=='validation'];groups=[]
for beam in beams:
 xs=[r for r in rows if r['beam']==beam];errors=[r['relative_error'] for r in xs];median=float(np.median(errors));p95=float(np.quantile(errors,.95))
 groups.append({'beam':beam,'validation_queries':len(xs),'median_relative_error':median,'p95_relative_error':p95,'numerical_gate_pass':median<=.10 and p95<=.20,'memory_exposed_fraction':sum(r['memory_exposed_ps'] for r in xs)/sum(r['predicted_device_ps'] for r in xs)})
verdict={'overall_accepted':False,'functional_causal_byte_checks':True,'device_curve_numerical_gate_pass':all(g['numerical_gate_pass'] for g in groups),'groups':groups,'blockers':['HBM model is not the A6000 GDDR6 memory system','CPU graph control and metadata/result transfers are absent from C','GPU fitted envelope already includes GDDR6 memory and event overhead; max overlap can mask memory model error','logical row accesses do not reconstruct warp issue/dependency or GPU cache behavior'],'model_sha256':model_hash,'simulator_wall_seconds':time.perf_counter()-start_wall,'wall_is_hardware_latency':False}
(out/'records.json').write_text(json.dumps(records,indent=2));(out/'verdict.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))
