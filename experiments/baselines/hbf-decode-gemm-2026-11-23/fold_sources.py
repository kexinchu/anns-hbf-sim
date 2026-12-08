from pathlib import Path
P=Path(__file__).resolve().parent
s=(P/'decoded_half.cu').read_text().replace('224','256').replace('mma(7,','mma(8,')
old='{LL idx=a.base+a.off[l]+nb+c;int qi=a.pairs[a.pd[l]+mb+r]/a.probes;a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=-(a.factors[2*idx]+a.cd[(LL)qi*4096+l]+a.factors[2*idx+1]*shared.score[i]);}';assert old in s;s=s.replace(old,'a.scores[a.sp[l]+(LL)(mb+r)*a.ns[l]+nb+c]=shared.score[i];')
a=s.index('extern "C" __global__ void pack_queries');b=s.index('template<int BM,int BN,int WM,int WN> int launch_impl',a)
s=s[:a]+'''extern "C" __global__ void pack_queries(const float* q,float* qg,const int* count,const int* pairs,const LL* po,const LL* qp,int B,int P){int l=blockIdx.x;for(int i=threadIdx.x;i<count[l]*256;i+=256){int r=i/256,d=i%256;reinterpret_cast<__half*>(qg)[qp[l]*256+i]=__float2half(d<224?q[(LL)(pairs[po[l]+r]/P)*224+d]:(d==224?1.f:0.f));}}
'''+s[b:]
(P/'decoded_fold.cu').write_text(s)
s=(P/'build_half.py').read_text().replace("['decoded_half']","['decoded_fold']").replace('build_half_commands','build_fold_commands');(P/'build_fold.py').write_text(s)
k='''
extern "C" __global__ void decode_fold(const unsigned* shortc,const unsigned char* exc,__half* dst,long long start,int n,int exbits,const float* factors,const float* centers,const float* norms,const unsigned short* clusters,long long globalstart){int v=blockIdx.x,d=threadIdx.x;if(v>=n)return;long long gv=globalstart+v,iv=start+v;int l=clusters[gv];float value=0;if(d<224){unsigned hi=(shortc[iv*7+d/32]>>(31-d%32))&1u;int pos=d*exbits,bo=pos/8,sh=pos%8,bytes=224*exbits/8;unsigned x=(unsigned)exc[iv*bytes+bo]<<8;if(sh+exbits>8)x|=exc[iv*bytes+bo+1];x=(x>>(16-sh-exbits))&((1u<<exbits)-1);float code=(float)((hi<<exbits)|x)-((1<<(exbits+1))-1)*.5f;value=2*centers[l*224+d]-factors[2*gv+1]*code;}else if(d==224)value=-(factors[2*gv]+norms[l]);dst[(long long)v*256+d]=__float2half(value);}
'''
f=P/'decode_kernels.cu';f.write_text(f.read_text()+k)
f=P/'decoded.py';s=f.read_text().replace("arg.add_argument('--half',action='store_true');", "arg.add_argument('--half',action='store_true');arg.add_argument('--fold',action='store_true');")
s=s.replace("a=arg.parse_args();", "a=arg.parse_args();a.half=a.half or a.fold;DD=256 if a.fold else 224;")
s=s.replace("'libdecoded_half.so' if a.half else", "'libdecoded_fold.so' if a.fold else ('libdecoded_half.so' if a.half else").replace("else 'libdecoded_gemm.so')))", "else 'libdecoded_gemm.so'))))")
s=s.replace("dot=mod.get_function('dot')", "dot=mod.get_function('dot');fold_decode=mod.get_function('decode_fold');clusters=cp.asarray(np.repeat(np.arange(4096,dtype=np.uint16),sizes)) if a.fold else None")
s=s.replace('stage=cp.empty((97,224),', 'stage=cp.empty((97,DD),')
a=s.index('lo=0;count=97;');b=s.index("(P/f'decode_check",a)
s=s[:a]+'''lo=0;count=97
if a.fold:fold_decode((count,),(256,),(short,long,stage,np.int64(0),np.int32(count),np.int32(ex),factor,centers,cnorm,clusters,np.int64(0)))
else:decode(((count*224+255)//256,),(256,),(short,long,stage,np.int64(lo),np.int32(count),np.int32(ex)))
actual=stage[:count].get();expected=np.zeros_like(actual)
for v in range(count):
 l=int(np.searchsorted(offsets,v,side='right')-1)
 for j in range(224):
  bit=int(hshort[v,j//32])>>(31-j%32)&1;pos=j*ex;b=pos//8;shift=pos%8;x=int(hlong[v,b])<<8
  if shift+ex>8:x|=int(hlong[v,b+1])
  x=x>>(16-shift-ex)&((1<<ex)-1);code=np.float32((bit<<ex)+x-((1<<(ex+1))-1)*.5)
  expected[v,j]=np.float32(2*cent[l,j]-hfactor[v,1]*code) if a.fold else code
 if a.fold:expected[v,224]=-(hfactor[v,0]+cnorm.get()[l])
if a.fold:assert np.max(np.abs(expected.astype(np.float32)-actual.astype(np.float32)))<.002
else:assert np.array_equal(expected,actual)
'''+s[b:]
s=s.replace('dimensions=224,exact_match=True', 'dimensions=DD,exact_match=bool(np.array_equal(expected,actual))')
s=s.replace('(hi-lo+512)*224+int(hc[g:end].sum())*224', '(hi-lo+512)*DD+int(hc[g:end].sum())*DD').replace('dsize=(hi-lo+512)*224//','dsize=(hi-lo+512)*DD//').replace('qsize=rows*224//','qsize=rows*DD//').replace('.reshape(-1,224);qg=', '.reshape(-1,DD);qg=').replace('.reshape(rows,224);scores=', '.reshape(rows,DD);scores=')
old="  decode((((hi-lo)*224+255)//256,),(256,),(short,long,stage,np.int64(0 if a.stream_codes else lo),np.int32(hi-lo),np.int32(ex)));mark('decode')"
assert old in s
s=s.replace(old,"  if a.fold:fold_decode((hi-lo,),(256,),(short,long,stage,np.int64(0 if a.stream_codes else lo),np.int32(hi-lo),np.int32(ex),factor,centers,cnorm,clusters,np.int64(lo)))\n  else:decode((((hi-lo)*224+255)//256,),(256,),(short,long,stage,np.int64(0 if a.stream_codes else lo),np.int32(hi-lo),np.int32(ex)))\n  mark('decode')")
s=s.replace("gpu=scores[int(sp[l].get()):", "cpu=codes@np.r_[fq,1.,np.zeros(31)] if a.fold else cpu;gpu=scores[int(sp[l].get()):")
# Previous CPU expression must not dot a 256-dim vector with 224-dim query first.
s=s.replace('(codes@fq));cpu=', '(codes[:,:224]@fq));cpu=')
s=s.replace("(hi-lo)*224*(2 if a.half else 4)", "(hi-lo)*DD*(2 if a.half else 4)")
s=s.replace("('_half' if a.half else", "('_fold' if a.fold else ('_half' if a.half else").replace("else '_simt'))+", "else '_simt')))+")
s=s.replace('half=a.half,stream_codes=', 'half=a.half,fold=a.fold,stream_codes=')
f.write_text(s)
