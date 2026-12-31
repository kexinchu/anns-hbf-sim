"""An admitted batch can prepare even if its predecessor has a score-ready group."""
import json, sys, subprocess
from pathlib import Path
from replay import build,case,sha,E,ROOT

def main():
    out=Path(sys.argv[1])
    big=Path('/data/anns-hbf-e053-'+out.parent.name)
    big.mkdir()
    old=build(out,big)
    info=json.loads((out/'build.json').read_text())
    src=(out/'clock.cpp').read_text()
    test='if(ready.empty() && published<std::min(finished+2,nb))'
    assert src.count(test)==1
    path=out/'admit.cpp'
    path.write_text(src.replace(test,'if(published<std::min(finished+2,nb))'))
    exe=big/'admit'
    cmd=[str(path) if x==str(out/'clock.cpp') else str(exe) if x==str(old) else x for x in info['cmd']]
    subprocess.run(cmd,check=True)
    (out/'admit-build.json').write_text(json.dumps(dict(cmd=cmd,hashes={str(f):sha(f) for f in [path,exe]}),indent=2))
    # The two original-cut controls already give the front immediate priority.
    proof={}
    import csv
    for c in ('fp32','gemm'):
        for r in (0,1):
            src=E/f'results/base-002/raw/{c}/r{r}/groups.csv'
            with src.open() as f:g=list(csv.DictReader(f))
            assert len(g)==32 and g[0]['front']==g[0]['admit']=='0' and g[2]['front']==g[0]['publish']
            assert all(x['front']==x['admit'] for x in g[4:])
            proof[str(src.relative_to(ROOT))]=sha(src)
    (out/'unchanged.json').write_text(json.dumps(proof,indent=2))
    for spec in sys.argv[2:]:case(out,big,exe,spec)
if __name__=='__main__':main()
