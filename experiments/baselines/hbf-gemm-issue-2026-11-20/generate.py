from pathlib import Path
s=Path('baseline.cu').read_text()
s=s.replace('using LL=long long;', '''#ifndef KB
#define KB 8
#endif
#ifndef TRANSPOSE_X
#define TRANSPOSE_X 0
#endif
#ifndef TRANSPOSE_Q
#define TRANSPOSE_Q 0
#endif
using LA=typename std::conditional<TRANSPOSE_Q,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>::type;
using LB=typename std::conditional<TRANSPOSE_X,cutlass::layout::RowMajor,cutlass::layout::ColumnMajor>::type;
using LL=long long;''')
s=s.replace('float,cutlass::layout::RowMajor,1,float,cutlass::layout::ColumnMajor,1','float,LA,1,float,LB,1').replace('GemmShape<BM,BN,8>','GemmShape<BM,BN,KB>').replace('GemmShape<WM,WN,8>','GemmShape<WM,WN,KB>')
s=s.replace('cutlass::layout::RowMajor(200)','LA(TRANSPOSE_Q?a.ms[l]:200)').replace('cutlass::layout::ColumnMajor(200)','LB(TRANSPOSE_X?a.ns[l]:200)').replace('mma(25,accum','mma((200+KB-1)/KB,accum')
s=s.replace('qg[qp[l]*200+i]=','qg[qp[l]*200+(TRANSPOSE_Q?(i%200)*ms[l]+r:i)]=')
Path('pipeline.cu').write_text(s)
