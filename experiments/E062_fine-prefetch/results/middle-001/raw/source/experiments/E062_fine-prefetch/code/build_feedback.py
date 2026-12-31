"""Build an isolated, causal feedback variant from the actual main driver snapshot."""
import subprocess,sys
from common import *
out=Path(sys.argv[1]);oldbuild=E/'results/build-001'
src=pinned(oldbuild,'driver.cpp')
s=src.read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('|| mode=="water"),"parameters"','|| mode=="water" || mode=="load50" || mode=="load80"),"parameters"')
replace('    U lastsend=0,lastack=0,frontier=0,cap=0,peak_unscored=0;', '''    U lastsend=0,lastack=0,frontier=0,cap=0,peak_unscored=0;
    U previous_write=0,previous_core=0;''')
replace('        else if(kind=="pre")grant(mode=="water" && !ready?high:low);','''        else if(kind=="pre"){
            if(mode=="load50" || mode=="load80"){
                U threshold=mode=="load50"?50:80;
                bool heavy=previous_core && 100*previous_write>=threshold*previous_core;
                grant(ready && heavy?low:high);
            }else grant(mode=="water" && !ready?high:low);
        }''')
replace('U done=now,overlap=busy()-base;leave();','U done=now,overlap=busy()-base;previous_write=overlap;previous_core=done-core;leave();')
cpp=out/'driver.cpp';cpp.write_text(s);exe=out/'replay'
cmd=json.loads(pinned(oldbuild,'build.json').read_text())['cmd']
cmd[cmd.index(str(src))]=str(cpp);cmd[-1]=str(exe)
subprocess.run(cmd,check=True)
put(out/'build.json',dict(cmd=cmd,hashes={str(f):sha(f) for f in (cpp,src,exe)}))
