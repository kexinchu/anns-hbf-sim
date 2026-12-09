"""Fetch immutable upstream revisions. No modifications to upstream source."""
import pathlib, subprocess, json
root=pathlib.Path(__file__).resolve().parent
pins=json.loads((root/'pins.json').read_text())
for name,record in pins.items():
    dst=root/'vendor'/name
    if not dst.exists():
        dst.mkdir(parents=True)
        subprocess.run(['git','init',str(dst)],check=True)
        subprocess.run(['git','-C',str(dst),'fetch','--depth','1',record['url'],record['commit']],check=True)
        subprocess.run(['git','-C',str(dst),'checkout','--detach','FETCH_HEAD'],check=True)
    sha=subprocess.check_output(['git','-C',str(dst),'rev-parse','HEAD'],text=True).strip()
    assert sha==record['commit'],(name,'revision mismatch')
    assert not subprocess.check_output(['git','-C',str(dst),'status','--porcelain'],text=True).strip(),(name,'upstream dirty')
    print(name,sha)
