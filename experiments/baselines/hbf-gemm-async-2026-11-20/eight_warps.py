from pathlib import Path
s=Path('async.cu').read_text()
s=s.replace('__launch_bounds__(128,4)','__launch_bounds__(256,2)').replace('constexpr int BM=64,BN=128,WM=32,WN=64','constexpr int BM=64,BN=128,WM=16,WN=64')
s=s.replace('for(int j=0;j<4;j++)','for(int j=0;j<2;j++)',1).replace('for(int j=0;j<8;j++)','for(int j=0;j<4;j++)',1).replace('row+j*16','row+j*32')
s=s.replace('wa.add_tile_offset({w%2,0});wb.add_tile_offset({0,w/2})','wa.add_tile_offset({w%4,0});wb.add_tile_offset({0,w/4})').replace('<<<nt,128,sizeof(Shared),st>>>','<<<nt,256,sizeof(Shared),st>>>')
Path('eight_warps.cu').write_text(s)
Path('eight_warps3.cu').write_text(s.replace('__launch_bounds__(256,2)','__launch_bounds__(256,3)'))
