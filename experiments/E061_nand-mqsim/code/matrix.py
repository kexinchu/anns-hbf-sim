"""Run the frozen E039 list_gemm matrix. Run IDs are single-use, including failures."""
import concurrent.futures, datetime, fcntl, hashlib, json, os, platform, re, shlex, shutil, subprocess, sys
from pathlib import Path

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[1]
LOCK = Path('/tmp/anns-hbf-e031-cpu.lock')
ORIGINAL = ROOT/'experiments/E039_gpu-ftl-sg3/results/order-clock-001/raw/list_gemm'
SQ = '83d1dc615d840f392de0bd18a8db08a2803270f4c93ab0947d469b863fbf49e0'
FEES = 'c96e2125ea89bd6a7068a40f7af8e539a676fa1ae6dfb210657af9d49f4cf78d'
N = 6

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def rel(p):
    return str(p.relative_to(ROOT))

def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)

def play(raw, case):
    arm, t, rep = case
    path = raw/f'{arm}-t{t}-r{rep}'
    path.mkdir()
    lanes = int(arm[1:]) if arm.startswith('p') else 8
    cmd = [str(raw/'anns_sg3_replay')]
    if arm != 'legacy':
        mode = {'multi':'multiplane','conservative':'conservative'}.get(arm,'independent')
        cmd += ['--nand',mode,'--limits',str(lanes),'1000','4096','1000']
    cmd += ['--gpu-sq',str(raw/'input'),str(rep),str(t),str(int(lanes==1)),str(path)]
    receipt = dict(command=cmd, started=now())
    print(receipt['started'], 'start', path.name, flush=True)
    with (path/'console.log').open('x') as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    receipt.update(returncode=r.returncode, finished=now(),
                   outputs={str(p):sha(p) for p in sorted(path.iterdir()) if p.is_file()})
    dump(path/'receipt.json',receipt)
    if r.returncode:
        raise RuntimeError(f'{path.name} failed, see console.log')
    stats = json.loads((path/'stats.json').read_text())
    if not (stats['drained'] and stats['pages']==stats['delivered']==stats['cq_retired']==11559448
            and stats['prefix']==0 and stats['tr_us']==t and stats['rep']==rep
            and (stats['nand_drained'] if arm!='legacy' else stats['wall_ticks']==[77832340276,77862574700][rep])):
        raise RuntimeError(f'incomplete or incomparable {path.name}')
    print(now(), 'done', path.name, stats['wall_ticks'], 1024*3e12/stats['wall_ticks'], flush=True)

def main(rid, build, inputs):
    if not re.fullmatch('matrix-[0-9]+',rid) or ROOT!=Path.cwd():
        raise ValueError('use a fresh matrix-NNN from project root')
    build = Path(build).resolve()
    run = E/'results'/rid
    run.mkdir()
    raw = run/'raw'
    raw.mkdir()
    meta = dict(run_id=rid,experiment_id='E061',status='pending',created_at=now(),exit_code=1,
        command=shlex.join([sys.executable,'-B',*sys.argv]),working_directory=str(ROOT),
        environment=dict(lock=str(LOCK),resource='cpu',workers=N,threads_per_process=1,
            platform=platform.platform(),python=platform.python_version(),
            cpu=next(s for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))),
        dataset=dict(name='LAION 30M, E039 order-gpu-001 list_gemm',queries=1024,passes=2,sq_origin=str(inputs)),
        source_versions=dict(git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            pins=json.loads(Path('pins.json').read_text()),sha256={}),
        config_paths=[rel(E/'configs/protocol.md')],raw_paths=[])
    dump(run/'run.json',meta)
    with LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        meta.update(status='running',started_at=now())
        dump(run/'run.json',meta)
        try:
            subprocess.run([sys.executable,'bootstrap.py'],check=True)
            files = [*Path('src').glob('sg3*'),*Path('src').glob('gpu_ftl*.hpp'),
                *Path('src').glob('mqsim_nand.*'),Path('src/nand_read.hpp'),Path('src/anns_sg3_replay.cpp'),
                Path('cmake/MQSim.cmake'),Path('CMakeLists.txt'),Path('pins.json'),Path('bootstrap.py'),
                *Path('scripts').glob('*overlay.py'),Path('scripts/prepare_eventlab.py'),
                Path('tests/nand_read.py'),Path(__file__),E/'configs/protocol.md']
            for p in files:
                dst = raw/'source'/rel(p.resolve())
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(p,dst)
                meta['source_versions']['sha256'][rel(p.resolve())] = sha(dst)
            with (raw/'build.log').open('x') as log:
                for cmd in [['cmake','-S','.','-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DBUILD_TESTING=ON'],
                            ['cmake','--build',str(build),'--target','anns_sg3_replay','-j4'],
                            ['ctest','--test-dir',str(build),'--no-tests=error','--output-on-failure','-R','^nand_read$']]:
                    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            shutil.copy2(build/'anns_sg3_replay',raw)
            shutil.copyfile(build/'CMakeCache.txt',raw/'build-cache.txt')
            (raw/'input').mkdir()
            for p,expected in [(ORIGINAL/'fees.csv',FEES),*((Path(inputs)/f'commands{rep}.bin',SQ) for rep in (0,1))]:
                target = raw/'input'/p.name
                shutil.copyfile(p,target)
                if sha(target)!=expected:
                    raise RuntimeError(f'input mismatch {p}')
            for p,digest in meta['source_versions']['sha256'].items():
                if sha(ROOT/p)!=digest:
                    raise RuntimeError(f'source changed during build {p}')
            cases = [(arm,t,r) for arm,t in [('multi',2),('p8',2),('legacy',2),('conservative',2),
                    *((f'p{p}',t) for p in (4,2,1,8) for t in (2,3,4) if (p,t)!=(8,2))] for r in (0,1)]
            meta['cases'] = cases
            dump(run/'run.json',meta)
            with concurrent.futures.ThreadPoolExecutor(N) as pool:
                list(pool.map(lambda c: play(raw,c),cases))
            meta.update(status='completed',exit_code=0)
        except BaseException as ex:
            meta.update(status='failed',notes=repr(ex))
            raise
        finally:
            paths = sorted(p for p in raw.rglob('*') if p.is_file())
            meta.update(finished_at=now(),raw_paths=[rel(p) for p in paths if p.stat().st_size],
                        raw_sha256={rel(p):sha(p) for p in paths})
            dump(run/'run.json',meta)

if __name__=='__main__':
    main(*sys.argv[1:])
