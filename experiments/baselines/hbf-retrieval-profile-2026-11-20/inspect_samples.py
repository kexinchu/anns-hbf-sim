import sqlite3
c=sqlite3.connect('retrieval_b2048.sqlite');c.row_factory=sqlite3.Row
for t in ['COMPOSITE_EVENTS','SCHED_EVENTS','OSRT_API','StringIds']:
 print(t,[dict(r) for r in c.execute('pragma table_info('+t+')')]);print([dict(r) for r in c.execute('select * from '+t+' limit 2')])
print('nvtx',[dict(r) for r in c.execute('select start,end,text,globalTid from NVTX_EVENTS where end is not null limit 14')])
print('chain',[dict(r) for r in c.execute('select c.stackDepth,s.value,m.value as module from SAMPLING_CALLCHAINS c join StringIds s on c.symbol=s.id join StringIds m on c.module=m.id where c.id=1 order by stackDepth')])
