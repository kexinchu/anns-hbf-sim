"""Compile real cache faults; the independently declared lease sequence must fail."""
import pathlib,subprocess,sys,shutil,json
root=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
overlay=build/'eventlab-overlay';source=(overlay/'src/runtime/bank_cache.cpp').read_text()
mutants=[('replace_pinned','if(s.filling || s.references) continue;','if(s.filling) continue;'),
 ('release_count_early','if(--get(it->second.slot).references==0)','if(get(it->second.slot).references-- > 0)'),
 ('ignore_generation','if(s.generation!=f.generation) throw std::logic_error("stale Cache slot generation");','/* deliberately omit generation validation */')]
reasons={'replace_pinned':'stale Cache slot generation','release_count_early':'lease ownership or data-preservation mismatch','ignore_generation':'Cache fill completed twice'}
results=[]
for name,old,new in mutants:
 assert old in source
 p=out/name;p.mkdir();(p/'bank_cache.cpp').write_text(source.replace(old,new));shutil.copyfile(build/'eventlab/libhbf_eventlab.a',p/'lib.a')
 for i,cmd in enumerate([['c++','-std=c++20','-O2','-I'+str(overlay/'include'),'-c',str(p/'bank_cache.cpp'),'-o',str(p/'bank_cache.cpp.o')],['ar','r',str(p/'lib.a'),str(p/'bank_cache.cpp.o')],['c++','-std=c++20','-O2','-I'+str(overlay/'include'),str(root/'src/cache_lease_probe.cpp'),str(p/'lib.a'),'-o',str(p/'probe')]]):
  r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);(p/f'build-{i}.txt').write_text(r.stdout+r.stderr);assert r.returncode==0,r.stderr
 r=subprocess.run([sys.executable,str(root/'tests/cache_lease_contract.py'),str(p/'probe'),str(p/'run')],capture_output=True,text=True,timeout=30)
 (p/'rejection.txt').write_text(r.stdout+r.stderr);assert r.returncode!=0 and 'AssertionError' in r.stderr,r.stderr
 assert reasons[name] in r.stderr,r.stderr
 results.append({'mutation':name,'rejected':True,'detector':'independent_expected_state' if name=='release_count_early' else 'production_guard','diagnostic':reasons[name]})
(out/'verdict.json').write_text(json.dumps(results,indent=2)+'\n');print(results)
