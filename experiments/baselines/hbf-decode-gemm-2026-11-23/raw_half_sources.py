from pathlib import Path
P=Path(__file__).resolve().parent
s=(P.parent/'hbf-cutlass-2026-11-19/cutlass_tensor_topk.cu').read_text().replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <cuda_fp16.h>')
s=s.replace('DefaultGemm<float,cutlass::layout::RowMajor,4,float,cutlass::layout::ColumnMajor,4,','DefaultGemm<cutlass::half_t,cutlass::layout::RowMajor,8,cutlass::half_t,cutlass::layout::ColumnMajor,8,').replace('GemmShape<BM,BN,16>','GemmShape<BM,BN,32>').replace('GemmShape<WM,WN,16>','GemmShape<WM,WN,32>').replace('GemmShape<16,8,8>','GemmShape<16,8,16>').replace('OpMultiplyAddFastF32','OpMultiplyAdd')
s=s.replace('const_cast<float*>(a.q)','reinterpret_cast<cutlass::half_t*>(const_cast<float*>(a.q))').replace('const_cast<float*>(a.x)','reinterpret_cast<cutlass::half_t*>(const_cast<float*>(a.x))').replace('mma(13,','mma(7,')
old='qg[qp[l]*200+i]=r<count[l]?q[(LL)(pairs[l*B+r]/256)*200+i%200]:0;';assert old in s;s=s.replace(old,'reinterpret_cast<__half*>(qg)[qp[l]*200+i]=__float2half(r<count[l]?q[(LL)(pairs[l*B+r]/256)*200+i%200]:0);')
a=s.index('extern "C" int launch(');b=s.index('extern "C" int select_launch',a);s=s[:a]+'''extern "C" int launch(int cfg,int mode,int nt,Args* a,void* stream){return launch_impl<64,128,32,64>(mode,nt,*a,(cudaStream_t)stream);}
'''+s[b:]
(P/'raw_half.cu').write_text(s)
s=(P/'build.py').read_text().replace("['decoded_gemm','decoded_tensor','decoded_select','selection_api']","['raw_half']").replace("'build_commands.json'","'build_rawhalf_commands.json'");(P/'build_rawhalf.py').write_text(s)
s=(P/'raw_current.py').read_text().replace('ap.add_argument("--tensor",action="store_true");','ap.add_argument("--tensor",action="store_true");ap.add_argument("--half",action="store_true");')
s=s.replace("('tensor' if args.tensor else 'simt')", "('half' if args.half else ('tensor' if args.tensor else 'simt'))")
s=s.replace("m.cl=m.bind('/home/kec23008/hbf-cutlass-2026-11-19/libcutlass_tensor_topk.so' if args.tensor else '/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so')", "m.cl=m.bind(str(P/'libraw_half.so') if args.half else ('/home/kec23008/hbf-cutlass-2026-11-19/libcutlass_tensor_topk.so' if args.tensor else '/home/kec23008/hbf-gemm-issue-2026-11-20/libcache.so'))")
s=s.replace('if not args.tensor:m.cl.set_carveout', 'if not args.tensor and not args.half:m.cl.set_carveout')
s=s.replace('m.bounds=[', "if args.half:\n hp=m.cp.cuda.alloc_pinned_memory(m.host.size*2);hh=m.np.frombuffer(hp,m.np.float16,count=m.host.size).reshape(m.host.shape)\n for lo in range(0,len(hh),131072):hh[lo:lo+131072]=m.host[lo:lo+131072]\n m.host=hh;m.pinned=hp;sys.modules['experiment'].host=hh;sys.modules['experiment'].pinned=hp;gc.collect()\nm.bounds=[")
s=s.replace('224,','224,')
s=s.replace('m.stage=m.cp.empty((max(b-a for a,b in m.bounds)+512,200),m.cp.float32)', 'm.stage=m.cp.empty((max(b-a for a,b in m.bounds)+512,200),m.cp.float16 if args.half else m.cp.float32)')
s=s.replace("a=s.index(' ms=cp.where')", "if args.half:s=s.replace('qg=cp.empty((int(qp[-1].get()),200),cp.float32)','qg=cp.empty((int(qp[-1].get()),200),cp.float16)')\na=s.index(' ms=cp.where')")
s=s.replace("s=s[:a]+loop+s[b:]", "if args.half:loop=loop.replace('(hi-lo)*800','(hi-lo)*400')\ns=s[:a]+loop+s[b:]")
s=s.replace('assert agree==1.,agree', 'assert (agree==1. or args.half),agree')
s=s.replace("r.update(batch=B,rep=rep,offset=lo)", "r.update(batch=B,rep=rep,offset=lo,half=args.half,tensor=args.tensor,recall=float(m.np.mean([len(set(x)&set(y))/10 for x,y in zip(ans,gt[lo:lo+B])])),pid=os.getpid())")
(P/'raw_current.py').write_text(s)
