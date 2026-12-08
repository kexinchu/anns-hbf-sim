from bench_fusion import *
rng=np.random.default_rng(1234);B=2048
sizes=np.zeros(4096,np.int64);counts=np.zeros(4096,np.int32)
sizes[:6]=[1,9,127,128,129,257];counts[:6]=[1,3,17,33,65,67]
off=np.r_[0,np.cumsum(sizes)];qp=np.r_[0,np.cumsum(counts,dtype=np.int64)];sp=np.r_[0,np.cumsum(counts*sizes)]
tasks=np.r_[0,np.cumsum(((counts+63)//64)*((sizes+127)//128))]
pairs=np.zeros((4096,B),np.int32);pd=[0];nr=0
for l in range(6):
 for r in range(counts[l]):pairs[l,r]=nr;nr+=1;pd.append(pd[-1]+int((sizes[l]+127)//128))
hx=rng.random((int(off[-1]),200),dtype=np.float32);hq=rng.random((int(qp[-1]),200),dtype=np.float32)
hq[::2]*=-1  # Exercise negative scores as well as positive scores.
xx=cp.asarray(hx);qq=cp.asarray(hq);ids=cp.arange(len(hx),dtype=cp.int64)
S0,O0,T0,P0,Q0,V0,C0,PA0,M0,N0=[cp.asarray(z) for z in [sizes,off,tasks,np.array(pd,np.int64),qp,sp,counts,pairs,counts,sizes.astype(np.int32)]]
scores=cp.empty(int(sp[-1]),cp.float32);vals=cp.full(pd[-1]*10,np.nan,cp.float32);out=cp.full(pd[-1]*10,-999,cp.int64)
a=A(*[ptr(z) for z in [xx,qq,scores,vals,out,S0,O0,ids,T0,P0,Q0,V0,C0,PA0,M0,N0]],B)
check(base.launch(1,0,int(tasks[-1]),C.byref(a),cp.cuda.get_current_stream().ptr));refscore=scores.get()
result=[]
for name,lib in fused.items():
 for repeat in range(3):
  vals.fill(np.nan);out.fill(-999);check(lib.launch(1,1,int(tasks[-1]),C.byref(a),cp.cuda.get_current_stream().ptr));v=vals.get();ix=out.get()
  for l in range(6):
   for r in range(counts[l]):
    pair=pairs[l,r]
    for j,start in enumerate(range(0,sizes[l],128)):
     length=min(128,int(sizes[l])-start);k=min(10,length);dest=(pd[pair]+j)*10
     score=refscore[sp[l]+r*sizes[l]+start:sp[l]+r*sizes[l]+start+length]
     assert np.array_equal(np.sort(v[dest:dest+10])[-k:],np.sort(score)[-k:]),(name,l,r,j)
     valid=ix[dest:dest+10]>=0;gotids=ix[dest:dest+10][valid]
     assert len(gotids)==k and len(set(gotids))==k
     assert np.all((gotids>=off[l]+start)&(gotids<off[l]+start+length))
     assert np.array_equal(v[dest:dest+10][valid],score[gotids-off[l]-start])
  result.append(dict(name=name,repeat=repeat,passed=True))
(DEST/'tile_checks.json').write_text(json.dumps(dict(shapes=list(zip(counts[:6].tolist(),sizes[:6].tolist())),rows=result),indent=2));print('TILE_CHECKS_PASSED',flush=True)
