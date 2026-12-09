import sqlite3,json
from pathlib import Path
c=sqlite3.connect('full_scan.sqlite')
tables={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
print(sorted(tables))
for t in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER','CUPTI_ACTIVITY_KIND_MEMCPY','NVTX_EVENTS']:
 if t in tables:print(t,c.execute('pragma table_info('+t+')').fetchall())
