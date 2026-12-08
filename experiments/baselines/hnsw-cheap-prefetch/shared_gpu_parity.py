from pathlib import Path
import socket,json
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'multiquery';I=R/'gpu_measurements/inputs';q=np.fromfile(I/'queries.bin',np.float32).reshape(-1,128);qo=np.fromfile(I/'qoff.bin',np.int32);ids=np.fromfile(I/'ids.bin',np.int32).reshape(-1,40);qn=np.fromfile(I/'qn.bin',np.int32);ct=np.fromfile(I/'counts.bin',np.int32);codes=np.fromfile(I/'codes_pq8.bin',np.uint8).reshape(-1,8);raw=np.memmap(I/'arrival_raw.bin',np.float32,'r').reshape(-1,32,128);cent=np.fromfile(I/'centroids_pq8.bin',np.float32).reshape(8,256,16);energy=np.fromfile(I/'residual_energy_pq8.bin',np.float32).reshape(8,256);coef=np.fromfile(I/'query_calibration_pq8.bin',np.float32);out={}
for tag in ['actual','max32']:
 native=np.fromfile(D/f'shared_{tag}_out.bin',np.int32).reshape(32,2);ne=np.fromfile(D/f'shared_{tag}_exact.bin',np.float32).reshape(32,32);lut=np.fromfile(D/f'shared_{tag}_lut.bin',np.float32).reshape(-1,8,256);bad=0;maxexact=0.;maxlut=0.
 for b in range(32):
  qi=(127*32+b)%len(q);w=qo[qi]+1+127%(qo[qi+1]-qo[qi]-1);n=ct[w]-qn[w];cand=(w*1009+np.arange(32)*7919)%1000000 if tag=='max32' else ids[w,qn[w]:ct[w]];score=np.zeros(len(cand),np.float32)
  for j in range(8):score+=lut[qi,j,codes[cand,j]]
  expected=np.full(2,-1,np.int32);order=np.argsort(score,kind='stable')[:2];expected[:len(order)]=cand[order];bad+=not np.array_equal(expected,native[b])
  nn=32 if tag=='max32' else n;truth=((raw[w,:nn]-q[qi])**2).sum(axis=1);maxexact=max(maxexact,float(np.max(np.abs(truth-ne[b,:nn]),initial=0)))
  truthlut=coef[0]*((cent-q[qi].reshape(8,1,16))**2).sum(axis=2)+coef[1]*energy+coef[2]/8;maxlut=max(maxlut,float(np.max(np.abs(truthlut-lut[qi]))))
 out[tag]={'checked_queries':32,'score_top2_mismatches':int(bad),'max_exact_abs_error':maxexact,'max_lut_abs_error':maxlut};assert bad==0 and maxexact==0 and maxlut<.1,out[tag]
(D/'shared_gpu_parity.json').write_text(json.dumps(out,indent=2));print(out)
