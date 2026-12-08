from pathlib import Path
p=Path('gustann/src/impl/hyd_search_v2.cuh')
s=p.read_text();backup=p.with_suffix('.cuh.pristine')
if backup.exists():s=backup.read_text()
else:backup.write_text(s)
old='if (!flag && id > mv && ((tmp_id & 0x80000000u) == 0))'
assert s.count(old)==1
s=s.replace(old,'if (i < sz && !flag && id > mv && ((tmp_id & 0x80000000u) == 0))')
old='if (id >= ef_search)'
assert s.count(old)==1
s=s.replace(old,'if (id >= min(sz - count, ef_search))')
p.write_text(s)
