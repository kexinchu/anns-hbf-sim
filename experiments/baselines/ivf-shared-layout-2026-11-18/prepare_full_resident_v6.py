from pathlib import Path
p=Path(__file__).resolve().parent;s=(p/'gpu_full_resident_v5.py').read_text();a=s.index('extern "C" __global__ void build_meta');b=s.index("\n'''",a)
s=s[:a]+'''extern "C" __global__ void build_meta(const long long*cells,const long long*globalmeta,long long*meta,int*prefix){__shared__ int count[512],blocks[512];int r=threadIdx.x,n=0;if(r<317){long long c=cells[r];n=globalmeta[c*3];meta[r*4]=n;meta[r*4+1]=globalmeta[c*3+1];meta[r*4+2]=globalmeta[c*3+2];}count[r]=n;blocks[r]=(n+255)/256;__syncthreads();for(int step=1;step<512;step*=2){int a=r>=step?count[r-step]:0,b=r>=step?blocks[r-step]:0;__syncthreads();count[r]+=a;blocks[r]+=b;__syncthreads();}if(r<317){meta[r*4+3]=count[r]-n;prefix[r]=blocks[r];}}''' + s[b:]
s=s.replace('build_meta((1,),(1,),','build_meta((1,),(512,),')
s=s.replace(' cpu_top=np.lexsort', ''' cellidx=np.searchsorted(ends,got,side='right')-1;selectedcells=cells[cellidx];rawaddresses=(selectedcells%2).astype('i8')*(1<<50)+offsets[selectedcells].astype('i8')*4096+(got-ends[cellidx])*132
 np.savez_compressed(O/('full_native_v6_'+str(a.bits)+'b_r'+str(a.width)+'_q'+str(qi)+'.npz'),positions=got,raw_addresses=rawaddresses,cells=cells,ends=ends,query_id=qi)
 cpu_top=np.lexsort''')
s=s.replace('gpu_full_resident_v5_','gpu_full_resident_v6_').replace('V5 ownedFAISSPQobject','V6 parallelcellprefix, ownedFAISSPQobject')
(p/'gpu_full_resident_v6.py').write_text(s)
