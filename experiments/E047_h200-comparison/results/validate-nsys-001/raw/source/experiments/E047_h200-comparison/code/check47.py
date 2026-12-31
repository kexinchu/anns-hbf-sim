"""Reference validation for full queries or a specified number of initial rounds."""
from record import *
import concurrent.futures as cf
out=Path(sys.argv[1])
exe=E/'results'/sys.argv[2]/'raw/replay'
def run(spec):
    rid,label,*prefix=spec.split(':')
    stem,w=label.split('_w')
    raw=E/'results'/rid/'raw'
    h=json.loads((raw/(stem+'.json')).read_text());src=raw/(stem+'.txt')
    assert sha(src)==h['table_sha'] and sha(ROOT/h['sq_file'])==h['packed']
    if prefix:
        rows=src.read_text().splitlines()[:int(prefix[0])]
        src=out/(label+'.txt');src.write_text('\n'.join(rows)+'\n')
        assert int(rows[-1].split()[1])+1>=int(w)
        v=subprocess.check_output([exe,src,h['sq_file'],w,'fast'])
    else:v=(raw/(label+'.json')).read_bytes()
    full=subprocess.check_output([exe,src,h['sq_file'],w,'full'])
    (out/(label+'.fast.json')).write_bytes(v)
    (out/(label+'.full.json')).write_bytes(full)
    print(spec,len(json.loads(full)['batches']),json.loads(full)['pages'],'byte-identical',v==full,flush=True)
    return v==full
with cf.ThreadPoolExecutor(10) as pool: assert all(list(pool.map(run,sys.argv[3:])))
