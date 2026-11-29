"""Fault-inject real full-path cache access delay and egress payload accounting."""
import pathlib,subprocess,sys,shutil,json
root=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
overlay=build/'eventlab-overlay';source=(overlay/'src/runtime/device_driver.cpp').read_text();results=[]
for name,old,new in [('zero_cache_access','after(events_.now(),config_.media_timing.cache_access)','after(events_.now(),Tick{0})'),('metadata_for_payload','slot=egress_.reserve(ch);','slot=egress_.reserve_metadata(ch);')]:
 assert source.count(old)==1
 p=out/name;p.mkdir();(p/'device_driver.cpp').write_text(source.replace(old,new));shutil.copyfile(build/'eventlab/libhbf_eventlab.a',p/'lib.a')
 for i,cmd in enumerate([['c++','-std=c++20','-O2','-DHBF_DEVICE_INDEX_ORACLE=1','-I'+str(overlay/'include'),'-I'+str(overlay/'src/runtime'),'-c',str(p/'device_driver.cpp'),'-o',str(p/'device_driver.cpp.o')],['ar','r',str(p/'lib.a'),str(p/'device_driver.cpp.o')],['c++','-std=c++20','-O2','-I'+str(overlay/'include'),str(root/'src/cache_egress_probe.cpp'),str(p/'lib.a'),'-o',str(p/'probe')]]):
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(p/f'build-{i}.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 r=subprocess.run([sys.executable,str(root/'tests/cache_egress_contract.py'),str(p/'probe'),str(p/'run')],capture_output=True,text=True,timeout=60)
 (p/'rejection.txt').write_text(r.stdout+r.stderr);assert r.returncode!=0 and 'AssertionError' in r.stderr,r.stderr
 # Require execution itself to have drained; detect wrong successful traces.
 rows=[json.loads(l) for l in (p/'run/stdout.jsonl').read_text().splitlines()]
 assert sum(x['kind']=='done' for x in rows)==4 and not (p/'run/stderr.txt').read_bytes()
 results.append({'mutation':name,'four_cases_executed':True,'rejected_by_independent_ledger':True})
(out/'verdict.json').write_text(json.dumps(results,indent=2)+'\n');print(results)
