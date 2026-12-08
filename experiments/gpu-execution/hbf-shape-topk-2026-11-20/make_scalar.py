from pathlib import Path
s=Path('selection.cu').read_text()
start=s.index('template<int MODE> __global__ void cached_select')
end=s.index('template<int THREADS>',start)
head=s[start:s.index(' unsigned v[32],mx[4];int mi[4];',start)]
code=[head]
for j in range(32):code.append(f' unsigned v{j}=key(nb+lane+{j*32}<a.sizes[l]?a.scores[a.sp[l]+(LL)qr*a.ns[l]+nb+lane+{j*32}]:-CUDART_INF_F);')
for g in range(4):
 code.append(f' unsigned m{g}=v{g*8};int i{g}={g*8};')
 for j in range(g*8+1,g*8+8):code.append(f' if(v{j}>m{g}){{m{g}=v{j};i{g}={j};}}')
code.append('int pair=a.pairs[l*a.B+qr];LL dest=(a.pd[pair]+nb/1024)*10;for(int k=0;k<10;k++){unsigned best=m0;int bi=i0*32+lane;')
for g in range(1,4):code.append(f'if(m{g}>best){{best=m{g};bi=i{g}*32+lane;}}')
code.append('unsigned all=__reduce_max_sync(0xffffffff,best);int winner=__reduce_min_sync(0xffffffff,best==all?bi:2147483647);if(lane==0){a.vals[dest+k]=value(all);a.out[dest+k]=nb+winner<a.sizes[l]?a.ids[a.off[l]+nb+winner]:-1;} if(k<9 && lane==winner%32){int jwin=winner/32;')
for g in range(4):
 code.append(f'if(jwin/8=={g}){{')
 for j in range(g*8,g*8+8):code.append(f'if(jwin=={j})v{j}=0;')
 code.append(f'm{g}=v{g*8};i{g}={g*8};')
 for j in range(g*8+1,g*8+8):code.append(f'if(v{j}>m{g}){{m{g}=v{j};i{g}={j};}}')
 code.append('}')
code.append('}}}\n')
s=s[:start]+'\n'.join(code)+s[end:]
Path('selection_scalar.cu').write_text(s)
