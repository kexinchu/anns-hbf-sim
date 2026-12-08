from pathlib import Path
import numpy as np,json,gzip
R=Path(__file__).resolve().parent;I=R/'gpu_measurements/inputs';D=R/'gpu_measurements/compact_warp';ids=np.fromfile(I/'ids.bin',np.int32).reshape(-1,40);qn=np.fromfile(I/'qn.bin',np.int32);counts=np.fromfile(I/'counts.bin',np.int32);rank=np.fromfile(I/'rank.bin',np.int32);upper=np.fromfile(I/'upper_slots.bin',np.int32);fs=[v for q in json.load(gzip.open(R/'validation_exact_frontier.json.gz')) for v in q['frontier_scores']];out={}
for mib in [0,8,16,32]:
 slots=np.fromfile(I/f'compact_slots{mib}.bin',np.int32);pred=np.fromfile(D/f'gpu_predictions_compact{mib}.bin',np.int32).reshape(-1,4);bad=[]
 for w in range(len(qn)):
  fi=ids[w,qn[w]:counts[w]];eligible=(upper[fi]>=0)|(slots[rank[fi]//8]>=0);valid=np.flatnonzero(eligible);expected=int(fi[valid[np.argmin(np.asarray(fs[w])[valid])]]) if len(valid) else -1
  if expected!=pred[w,0]:bad.append(w)
 out[str(mib)]={'mismatch':len(bad),'indices':bad}
(D/'parity.json').write_text(json.dumps(out,indent=2));print(out)
