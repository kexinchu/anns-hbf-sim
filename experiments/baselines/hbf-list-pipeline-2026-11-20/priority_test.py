import runpy
globals().update(runpy.run_path('/home/kec23008/hbf-list-pipeline-2026-11-20/experiment.py',run_name='pipeline_driver'))
config=json.loads((DEST/'freeze.json').read_text())['choice'];configure(config)
rr=[]
for g in [2,4,8,16,32]:
 for _ in range(2):one('overlap_high',g)
 for rep in range(3):
  ans,r=one('overlap_high',g);r.update(requested_groups=g,repeat=rep);rr.append(r)
 print('HIGH',g,np.mean([r['wall_ms'] for r in rr[-3:]]),flush=True)
(DEST/'priority_tuning.json').write_text(json.dumps(rr,indent=2))
g=min([2,4,8,16,32],key=lambda g:np.mean([r['wall_ms'] for r in rr if r['requested_groups']==g]))
# Separate formal paired test, preserving default-priority results.
rows=[]
for rep in range(12):
 jobs=['monolithic','serial','overlap_high']
 for name in jobs if rep%2==0 else jobs[::-1]:
  ans,r=one(name,g);r.update(repeat=rep,config=config,requested_groups=g);rows.append(r);np.save(DEST/('priority_answers_'+name+'.npy'),ans)
 (DEST/'priority_results.json').write_text(json.dumps(rows,indent=2))
 print('PAIRED_HIGH',rep,[(r['name'],r['wall_ms']) for r in rows[-3:]],flush=True)
(DEST/'priority_chosen.json').write_text(json.dumps(dict(config=config,groups=g,priority_high=True),indent=2))
