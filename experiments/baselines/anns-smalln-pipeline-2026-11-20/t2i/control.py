from pathlib import Path
exec(Path(__file__).with_name('bench_control.py').read_text())
oldlibs=libs;newlibs=[]
for name in ('libcutlass_smalln_once.so','libcutlass_smalln_resources_once.so'):
 z=C.CDLL(str(ROOT/name));z.launch.argtypes=[C.c_int,C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.select_launch.argtypes=[C.c_int,C.c_int,C.POINTER(A),C.c_void_p];z.pack_launch.argtypes=[C.c_void_p]*6+[C.c_int,C.c_void_p];newlibs.append(z)
B=1024;spec=frozen()['1024']['cut_sep'];rows=[]
def one(variant,parts,streams,lo):
 global libs,CONTROL_PREP_ALL
 libs=oldlibs if variant=='original' else newlibs;CONTROL_PREP_ALL=variant=='once_prepare_all'
 return cut_endpoint(q[lo:lo+B],spec,parts,streams,'query' if parts==1 else 'list')
if args.phase!='profile':
 snapshot('before')
 for variant in ('original','once_interleave','once_prepare_all'):
  for parts,streams in ((1,1),(2,1),(2,2)):one(variant,parts,streams,0)
 for rep in range(3):
  for lo in (0,1024):
   ref=np.load(f'/dev/shm/kec23008-anns-distance-shapes-20261119/t2i/answers_b1024_{lo}_scan128_r0.npy')
   jobs=[(v,p,s) for v in ('original','once_interleave','once_prepare_all') for p,s in ((1,1),(2,1),(2,2))];jobs=jobs[rep:]+jobs[:rep]
   for variant,parts,streams in jobs:
    aa,rt0,r=one(variant,parts,streams,lo);same(aa,ref,('control',variant,lo,parts,streams));r.update(variant=variant,lo=lo,repeat=rep);rows.append(r);np.save(ROOT/f'answers_control_{variant}_{lo}_{parts}_{streams}_{rep}.npy',aa);save('control.json',dict(rows=rows,complete=False));print('CONTROL',variant,parts,streams,lo,rep,r['wall_ms'],flush=True)
 snapshot('after');save('control.json',dict(rows=rows,complete=True));print('CONTROL_COMPLETE',flush=True)
else:
 variant=args.method
 for _ in range(2):one(variant,2,2,0)
 cp.cuda.runtime.deviceSynchronize();sys.path.insert(0,str(ROOT.parent/'activity'));from activity import Activity
 path=ROOT/f'activity_control_{variant}_b1024_list_p2_s2.jsonl';cap=Activity(path);cap.start()
 try:
  PROFILE_CAPTURE=cap;aa,rt0,r=one(variant,2,2,0);cp.cuda.runtime.deviceSynchronize();PROFILE_CAPTURE=None
 finally:cp.cuda.runtime.deviceSynchronize();cap.stop()
 same(aa,np.load('/dev/shm/kec23008-anns-distance-shapes-20261119/t2i/answers_b1024_0_scan128_r0.npy'),'controlprofile');save(path.stem+'_endpoint.json',r);print('CONTROL_PROFILE_COMPLETE',flush=True)
