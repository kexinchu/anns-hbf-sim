"""Actual CPU ANNS online-HBM path, explicit opt-in refresh, no timing fit."""
import json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import verify
verify.CONCURRENT=True
exe,bank,out=sys.argv[1],sys.argv[2],pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
results=[]
for i,args in enumerate([['100000','10000','2','10000'],['100000','10000','1','4000000'],['100000','10000','2','10000','wire_writeback']]):
 pair=[]
 for mode in ('off','all-bank','same-bank'):
  env=dict(os.environ,ANNS_HBM_REFRESH=mode)
  r=subprocess.run([exe,*args],env=env,capture_output=True,text=True,timeout=60)
  (out/f'{i}-{mode}.jsonl').write_text(r.stdout);(out/f'{i}-{mode}.stderr').write_text(r.stderr)
  assert r.returncode==0,r.stderr
  rows=[json.loads(x) for x in r.stdout.splitlines()];verify.validate(rows,int(args[2]))
  model=[x for x in rows if 'hbm_refresh' in x]
  if mode!='off':
   assert len(model)==1 and model[0]['hbm_refresh']==mode and model[0]['refresh_count']>0 and model[0]['performance_ready'] is False
   assert (model[0]['trefi_ns'],model[0]['trfc_ns'],model[0]['trfcsb_ns'])==(3900,350,160)
  else:assert not model
  pair.append(rows)
 for enabled in pair[1:]:
  assert [x for x in pair[0] if 'result_q' in x]==[x for x in enabled if 'result_q' in x]
  assert pair[0][-1]==enabled[-1]  # status, byte totals, slot accounting
 results.append(dict(case=i,refresh_counts={next(x['hbm_refresh'] for x in rows if 'hbm_refresh' in x):next(x['refresh_count'] for x in rows if 'hbm_refresh' in x) for rows in pair[1:]},same_topk_and_accounting=True))
# Reject unknown mode and unsupported synthetic bank backend, not silent fallback.
for binary,mode in ((exe,'typo'),(bank,'all-bank'),(bank,'same-bank')):
 r=subprocess.run([binary],env=dict(os.environ,ANNS_HBM_REFRESH=mode),capture_output=True,text=True,timeout=60)
 assert r.returncode!=0 and ('ANNS_HBM_REFRESH' in r.stderr or 'does not implement HBM refresh' in r.stderr)
 assert '"status":"PASS"' not in r.stdout
 (out/('negative-'+mode+'.txt')).write_text(r.stderr)
(out/'verdict.json').write_text(json.dumps(dict(cases=results,negative_cases=3,hardware_calibrated=False,paper_curve_reproduced=False,performance_ready=False),indent=2)+'\n')
print('PASS three off/all-bank/same-bank ANNS triples; independent lifecycle/top-k/accounting; three configuration negatives')
