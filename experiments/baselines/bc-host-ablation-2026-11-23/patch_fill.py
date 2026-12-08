#!/usr/bin/env python3
from pathlib import Path
import sys
r=Path(sys.argv[1]);p=r/'include/bc_host.h';s=p.read_text();assert '  int early_promote = 0;' in s
s=s.replace('  int early_promote = 0;','  int early_promote = 0;\n  bool fill_window=false;')
s=s.replace('    if(early_promote<0', '    fill_window=std::getenv("BC_FILL_WINDOW") && std::string(std::getenv("BC_FILL_WINDOW"))=="1";\n    if(early_promote<0');p.write_text(s)
p=r/'src/search/pipe_search_common.h';s=p.read_text();assert s.count('        send_best_read_req(1);')==1
s=s.replace('        send_best_read_req(1);','        send_best_read_req(bc_host::cache.fill_window ? cur_beam_width-on_flight_ios.size() : 1);');p.write_text(s)
print('Added ordinary host window refill control; no other changes.')
