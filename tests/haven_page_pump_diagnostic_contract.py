import copy,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
from haven_page_pump_diagnostic import diagnose
rows=[]
def event(t,kind,j,**kw):rows.append(dict(t=t,event=kind,job=j,**kw))
for j in [0,1]:event(0,'ingress',j)
event(0,'submit',0,id=1,page=0);event(0,'submit',0,id=2,page=2)
event(10,'page_done',0,id=1,page=0);event(10,'frame_release',0,page=0)
event(10,'submit',0,id=3,page=4);event(10,'submit',1,id=4,page=6)
for j,i,p in [(0,2,2),(0,3,4),(1,4,6)]:event(20,'page_done',j,id=i,page=p);event(20,'frame_release',j,page=p)
jobs=[[0,64,128],[192]]
r=diagnose(rows,jobs,128,1,4)
assert r['interval_ps']==dict(no_queued_page=10,qd_full=0,head_frames_full=10)
assert r['head_block_with_later_eligible_ps']==10 and r['pending_page_time_ps']==50 and r['average_pending_pages']=='5/2'
# Distinguish a genuinely full QD from FIFO frame blocking.
rr=[dict(t=0,event='ingress',job=j) for j in range(3)]
rr.extend([dict(t=0,event='submit',job=j,id=j+1,page=2*j) for j in range(2)])
rr.extend([dict(t=10,event='page_done',job=0,id=1,page=0),dict(t=10,event='frame_release',job=0,page=0),dict(t=10,event='submit',job=2,id=3,page=4)])
for j in [1,2]:rr.extend([dict(t=20,event='page_done',job=j,id=j+1,page=2*j),dict(t=20,event='frame_release',job=j,page=2*j)])
full=diagnose(rr,[[0],[64],[128]],128,1,2)
assert full['interval_ps']==dict(no_queued_page=10,qd_full=10,head_frames_full=0)
assert full['head_block_with_later_eligible_ps']==0 and full['pending_page_time_ps']==40
negative=0
for change in ['idle','duplicate','missing','premature','order']:
 bad=copy.deepcopy(rows)
 if change=='idle':next(x for x in bad if x['event']=='submit' and x['id']==4)['t']=11
 elif change=='duplicate':bad.insert(2,copy.deepcopy(bad[2]))
 elif change=='missing':bad.pop(-1)
 elif change=='premature':bad.insert(3,dict(t=0,event='frame_release',job=0,page=0))
 else:bad[0]['t']=1
 try:diagnose(bad,jobs,128,1,4)
 except (AssertionError,KeyError):negative+=1
 else:raise AssertionError('invalid decomposition accepted')
print(f'PASS: hand-derived FIFO blocking and occupancy; {negative} negative traces')
