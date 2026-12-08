import sqlite3,json,statistics as s
c=sqlite3.connect('retrieval_b2048.sqlite');names=[x[0] for x in c.execute('select name from sqlite_master where type="table"')];print(names)
for n in names:
 if any(k in n for k in ['KERNEL','MEMCPY','RUNTIME','NVTX','SAMPLE','CALLCHAIN']):
  print(n,c.execute('select count(*) from '+n).fetchone(),c.execute('pragma table_info('+n+')').fetchall());print(c.execute('select * from '+n+' limit 1').fetchall())
d=json.load(open('measurements.json'));print('wall',[(k,s.mean(x['wall_ms'] for x in d['rows'] if x['kind']==k)) for k in sorted({x['kind'] for x in d['rows']})])
