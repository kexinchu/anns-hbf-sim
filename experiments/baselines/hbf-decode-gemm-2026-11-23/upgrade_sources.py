from pathlib import Path
P=Path(__file__).resolve().parent
for name in ['decoded_gemm.cu','decoded_select.cu']:
 s=(P/name).read_text().replace('a.pairs[l*a.B+','a.pairs[a.pd[l]+')
 if name=='decoded_gemm.cu':
  s=s.replace('const int* ms,const LL* qp,int B)','const LL* po,const LL* qp,int B,int P)').replace('ms[l]*224','count[l]*224').replace('pairs[l*B+r]/512','pairs[po[l]+r]/P')
  s=s.replace('const int*m,const LL*qp,int B,void*st','const LL*po,const LL*qp,int B,int P,void*st').replace('(q,qg,c,p,m,qp,B);','(q,qg,c,p,po,qp,B,P);')
 (P/name).write_text(s)
s=(P/'decoded_gemm.cu').read_text();template=(P.parent/'hbf-cutlass-2026-11-19/cutlass_tensor_topk.cu').read_text();start=template.index(' using Def=');end=template.index('template<int BN> __device__')
a=s.index(' using Def=');b=s.index('template<int BN> __device__');s=s[:a]+template[start:end]+s[b:];s=s.replace('mma(28,','mma(14,')
a=s.index(' using IC=');b=s.index('\ntemplate<int BN> __global__ void select_global',a)
s=s[:a]+''' using IC=typename Mma::Operator::IteratorC;
 IC ic(typename IC::TensorRef(shared.score,cutlass::layout::RowMajor(BN)),lane);ic.add_tile_offset({w%(BM/WM),w/(BM/WM)});ic.store(accum);__syncthreads();
 for(int i=tid;i<BM*BN;i+=C::Threads){int r=i/BN,c=i%BN;if(mb+r<a.ms[l]&&nb+c<a.ns[l]){LL idx=a.base+a.off[l]+nb+c;int qi=a.pairs[a.pd[l]+mb+r]/a.probes;a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=-(a.factors[2*idx]+a.cd[(LL)qi*4096+l]+a.factors[2*idx+1]*shared.score[i]);}}
}
'''+s[b:]
# Avoid invalid SIMT-style occupancy launch bounds for Tensor Core tile.
s=s.replace('__launch_bounds__((Config<BM,BN,WM,WN>::Threads),((Config<BM,BN,WM,WN>::Threads==256)?2:4)) ','')
(P/'decoded_tensor.cu').write_text(s)
f=P/'build.py';s=f.read_text().replace("['decoded_gemm','decoded_select','selection_api']","['decoded_gemm','decoded_tensor','decoded_select','selection_api']");f.write_text(s)
f=P/'decode_kernels.cu';s=f.read_text().replace('int B,int P){int i=','int B,int P,const long long* po){int i=').replace('pairs[l*B+r]=i','pairs[po[l]+r]=i');s+='\nextern "C" __global__ void hist(const int* routes,int* count,int B,int P){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<B*P)atomicAdd(count+routes[i],1);}\n';f.write_text(s)
f=P/'decoded.py';s=f.read_text().replace("arg.add_argument('--profile',action='store_true');","arg.add_argument('--profile',action='store_true');arg.add_argument('--tensor',action='store_true');").replace("assert a.probe==512,'pack kernel frozen512';",'')
s=s.replace("str(P/'libdecoded_gemm.so')","str(P/('libdecoded_tensor.so' if a.tensor else 'libdecoded_gemm.so'))").replace("+[C.c_int,C.c_void_p]\nsel=", "+[C.c_int,C.c_int,C.c_void_p]\nsel=")
s=s.replace("group=mod.get_function('group');","group=mod.get_function('group');hist=mod.get_function('hist');")
s=s.replace('pairs=cp.empty((4096,B),cp.int32);group(((B*a.probe+255)//256,),(256,),(routes,counts,pairs,np.int32(B),np.int32(a.probe)));','pairs=cp.empty(B*a.probe,cp.int32);hist(((B*a.probe+255)//256,),(256,),(routes,counts,np.int32(B),np.int32(a.probe)));po=cp.empty(4097,cp.int64);po[0]=0;cp.cumsum(counts.astype(cp.int64),out=po[1:]);counts.fill(0);group(((B*a.probe+255)//256,),(256,),(routes,counts,pairs,np.int32(B),np.int32(a.probe),po));')
s=s.replace('ptr(pairs),ptr(ms),ptr(qp),B,','ptr(pairs),ptr(po),ptr(qp),B,a.probe,').replace('ids,tasks,None,qp,sp','ids,tasks,po,qp,sp').replace('pairs[l,0].get()','pairs[int(po[l].get())].get()')
s=s.replace("stem=f'b{a.bits}_B{a.batch}_g{a.group}_cfg{a.cfg}'", "stem=f'b{a.bits}_B{a.batch}_g{a.group}_p{a.probe}_cfg{a.cfg}'+('_tensor' if a.tensor else '_simt')")
s=s.replace('cfg=a.cfg);rows.append', 'cfg=a.cfg,probe=a.probe,tensor=a.tensor);rows.append')
f.write_text(s)
