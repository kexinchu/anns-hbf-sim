"""Calibrate the full batches of the B160 boundary probe, T171."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.insert(0,'experiments/E047_h200-comparison/code')
from graph_native import DATA, GRAPH, sha, np

def main(raw,build):
    sys.path.insert(0,'experiments/E046_motivation-sg3/code')
    from collect_bang import write_fixture, IMAGE
    exe=build/'src/bang'
    record=json.loads((build.parent/'run.json').read_text())
    assert record['status']=='completed' and record['raw_sha256'][str(exe)]==sha(exe)
    query=GRAPH/'test.queries'
    q=np.load(DATA/'graph-v1/query.npy',mmap_mode='r')[:1024]
    assert query.read_bytes()==np.asarray(q.shape,'<u4').tobytes()+q.tobytes()
    paths=[exe,query,GRAPH/'laion_disk_metadata.bin',GRAPH/'laion_pq_pivots.bin',
           Path('experiments/E046_motivation-sg3/code/collect_bang.py')]
    grids=((160,),(160,),(160,))
    manifest=dict(source_sha256={str(p):sha(p) for p in paths}, grid=grids, omp=2,
                  native_omp_fetch_threads=4,libraries=subprocess.check_output(['ldd',exe],text=True))
    for p in [IMAGE,GRAPH/'laion_pq_compressed.bin']:
        manifest[str(p)]=dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
    (raw/'inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='e052-bang-') as tmp:
        fixture=Path(tmp)/'graph.fixture'
        write_fixture(fixture)
        for rep,grid in enumerate(grids):
            cases=raw/f'repeat{rep}'
            cases.mkdir()
            for b in grid:
                env=dict(os.environ,BANG_HBF_IMAGE=str(IMAGE),BANG_HBF_FIXTURE_CACHE=str(fixture),
                         BANG_BATCH=str(b),OMP_NUM_THREADS='2')
                for mode,n in [(2,1024//b*b),(1,b)]:
                    stem=cases/f'b{b}.m{mode}'
                    with Path(str(stem)+'.log').open('x') as log:
                        subprocess.run([exe,GRAPH/'laion',query,stem,'77',str(n),str(mode)],
                                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    assert Path(str(stem)+'.ids').stat().st_size==n*10*8
                    print('native completed',rep,b,mode,n,flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
