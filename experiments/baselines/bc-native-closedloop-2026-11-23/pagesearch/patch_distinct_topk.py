#!/usr/bin/env python3
"""Native page search must emit distinct IDs even across equal-distance ties."""
import difflib,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'distinct';out.mkdir(exist_ok=True)
old='if(i > 0 && full_retset[i].id == full_retset[i-1].id){'
new='if (!bc_emitted_ids.insert(full_retset[i].id).second) {'
for method in ['starling','octopus']:
 p=root/method/'src/page_search.cpp';before=p.read_text();assert before.count(old)==3,(method,before.count(old))
 (out/f'{method}-page_search.cpp.pre-distinct').write_text(before)
 s='#include <unordered_set>\n'+before
 s=s.replace('    _u64 t = 0;','    std::unordered_set<_u64> bc_emitted_ids;\n    bc_emitted_ids.reserve(k_search);\n    _u64 t = 0;')
 s=s.replace(old,new);p.write_text(s)
 (out/f'{method}-distinct-topk.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='a/src/page_search.cpp',tofile='b/src/page_search.cpp')))
