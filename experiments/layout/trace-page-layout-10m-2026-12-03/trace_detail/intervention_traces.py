from pathlib import Path
p=Path(__file__).resolve().parent
exec(compile((p/'run_details.py').read_text().split('allout=[]')[0],str(p/'run_details.py'),'exec'))
for qi,node,L,w in [(3376,2027250,80,16),(3376,5030832,80,16),(1336,2787543,80,16),(1336,2787543,80,4),(3,5817468,80,16)]:
 a,s=run(qi,'train_paths',L,w,D/f'q{qi}_skip{node}_L{L}_w{w}.trace',node)
 print(qi,node,s.tolist(),len(set(a)&set(gt[qi]))/10,flush=True)
