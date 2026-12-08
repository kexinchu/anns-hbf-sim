"""Cleanup-only edit to preserve this experiment's native memory graph."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/disk_utils.cpp'
s=p.read_text();old='    std::remove(mem_index_path.c_str());'
assert s.count(old)==1
s='#include <cstdlib>\n'+s.replace(old,'    if (std::getenv("BC_KEEP_GRAPH") == nullptr) std::remove(mem_index_path.c_str());')
p.write_text(s)
