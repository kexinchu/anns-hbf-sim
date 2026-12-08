from pathlib import Path
import json,statistics as st,csv,sqlite3,random
P=Path(__file__).resolve().parent
for suffix in ['', '_full']:
 f=P/('timing'+suffix+'.json')
 if not f.exists():continue
 r=json.loads(f.read_text());g=json.loads((P/('gates'+suffix+'.json')).read_text());assert len(g)==64 and len(r)==448
 out=[]
 for mode in ['A','Ac','B','C']:
  pair={}
  for kind in ['simt','tensor']:
   qs=[]
   for qi in range(8):
    z=[x for x in r if x['tag']==f'{mode}_{qi}' and x['kernel']==kind];assert len(z)==7
    q={k:st.median(x[k] for x in z) for k in ['resident_us','device_including_reset_us','host_response_us']}
    q.update(qi=qi,recall=z[0]['recall'],pages=z[0]['pages'],scores=z[0]['scores'],rounds=z[0]['rounds'],next_request_us=st.median(x['requests'][1]['first_read_us'] for x in z))
    q['requests']=[dict(round=i,publish_us=st.median(x['requests'][i]['publish_us'] for x in z),first_read_us=None if z[0]['requests'][i]['first_read_us'] is None else st.median(x['requests'][i]['first_read_us'] for x in z)) for i in range(z[0]['rounds'])]
    qs.append(q)
   pair[kind]=qs;out.append(dict(mode=mode,kernel=kind,mean_of_query_medians={k:st.mean(q[k] for q in qs) for k in ['resident_us','device_including_reset_us','host_response_us','next_request_us','recall','pages','scores','rounds']},queries=qs))
  for a,b in zip(pair['simt'],pair['tensor']):assert a['recall']==b['recall'] and a['pages']==b['pages'] and a['scores']==b['scores']
 (P/('analysis'+suffix+'.json')).write_text(json.dumps(out,indent=2))
 print(suffix or 'fixture')
 for x in out:print(x['mode'],x['kernel'],{k:round(v,3) for k,v in x['mean_of_query_medians'].items()})
# Nsys: enumerate CPU runtime calls inside each kernel; only final query waiting is expected.
for suffix in ['', '_full']:
 f=P/('resident_timeline'+suffix+'.sqlite')
 if not f.exists():continue
 db=sqlite3.connect(f);rows=[]
 for a,b in db.execute("select k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where s.value='resident'"):
  apis=db.execute('select s.value,r.start,r.end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start>? and r.start<?',(a,b)).fetchall()
  rows.append(dict(start=a,end=b,resident_us=(b-a)/1000,cpu_runtime_calls_started_inside_kernel=apis))
 (P/('timeline_audit'+suffix+'.json')).write_text(json.dumps(rows,indent=2));print('timeline',suffix,rows)
