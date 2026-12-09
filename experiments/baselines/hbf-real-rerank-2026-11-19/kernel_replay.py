import os
os.environ['REUSE_PAYLOAD']='1'
exec(open('run.py').read().split('# Offline gathered payloads')[0])
rows=[]
for B in (1,32,128):
 dq=cp.asarray(q[:B]);ds=cp.empty((B,K),cp.float32)
 for name in ['fp32','bf16','fp8']:
  a=cp.asarray(np.load(name+'.npy',mmap_mode='r')[:B]);ker=mod.get_function('dot_'+name)
  def launch():ker(((K+255)//256,B),(256,),(a,dq,ds,K,D,tab))
  launch();cp.cuda.runtime.deviceSynchronize()
  stream=cp.cuda.Stream(non_blocking=True)
  with stream:
   stream.begin_capture()
   for _ in range(100):launch()
   graph=stream.end_capture()
  graph.launch(stream);stream.synchronize();times=[]
  for _ in range(5):
   st,en=cp.cuda.Event(),cp.cuda.Event();st.record(stream);graph.launch(stream);en.record(stream);en.synchronize()
   times.append(cp.cuda.get_elapsed_time(st,en)*1000/100)
  rows.append(dict(batch=B,format=name,mean_dot_us=float(np.mean(times)),round_us=times))
Path('kernel_replay.json').write_text(json.dumps({'scope':'Device-resident first real batch, graph of 100 repeated dot launches, 5 event repetitions, excludes H2D/topk; not full workflow timing or cold memory proof','rows':rows},indent=2));print(rows)
