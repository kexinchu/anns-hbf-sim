from pathlib import Path
exec(Path(__file__).with_name('bench.py').read_text().split("if args.phase in ('smoke','tune'):")[0])
raw=cp.RawKernel(r'''extern "C" __global__ void ref(const float*q,const float*x,const long long*off,const long long*qp,const long long*sp,const int*ns,float*out,long long total){long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=total)return;int lo=0,hi=4096;while(lo+1<hi){int mid=(lo+hi)/2;if(sp[mid]<=i)lo=mid;else hi=mid;}long long j=i-sp[lo];int r=j/ns[lo],c=j%ns[lo];float z=0;for(int k=0;k<200;k++)z=fmaf(q[(qp[lo]+r)*200+k],x[(off[lo]+c)*200+k],z);out[i]=z;}''','ref')
records=[]
for cfg in (0,1,2):
 dq,rt,cd,ready=route(validation[:128]);p=prepare(dq,rt,ready,[cfg,False,1024,0],workers[0]);p.submit();p.done.synchronize()
 counts=p.keep[4];qp=p.keep[8];sp=p.keep[9];qg=p.keep[10];scores=p.keep[11];ns=p.keep[7]
 ref=cp.empty_like(scores);raw(((scores.size+255)//256,),(256,),(qg,X,O,qp,sp,ns,ref,scores.size));cp.cuda.Stream.null.synchronize()
 diff=cp.abs(scores-ref);tol=2e-5+2e-5*cp.abs(ref)
 rec=dict(config=cfg,shape=configs[cfg],score_count=scores.size,max_abs=float(cp.max(diff).get()),bad_count=int(cp.sum(diff>tol).get()),nonfinite=int(cp.sum(~cp.isfinite(scores)).get()),pool_live_bytes=cp.get_default_memory_pool().used_bytes());records.append(rec);print(rec,flush=True)
 assert rec['bad_count']==0 and rec['nonfinite']==0
 del p,ref,scores,diff,tol,qg,qp,sp,ns,counts
save('score_audit.json',dict(reference='Full real B128 validation scores, independent sequential 200-FMA FP32 kernel. tolerance 2e-5+2e-5*abs(reference). Not timing.',rows=records))
