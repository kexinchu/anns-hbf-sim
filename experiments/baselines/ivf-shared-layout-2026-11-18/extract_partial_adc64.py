"""Remote-only exploratory extraction. Requires a reviewed, authorized freeze."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse, fcntl, hashlib, json, socket, struct, subprocess, time
from pathlib import Path

ROOT = Path('/home/kexin/ivf-shared-layout-2026-11-18')
BASE = Path('/data/bigann1b-gate')
RES = ROOT/'resident6'

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(8*1024**2): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())

def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY); os.fsync(fd); os.close(fd)

def stat(path):
    s = path.stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns,
                inode=s.st_ino, device=s.st_dev)

def main():
    assert socket.gethostname() == 'kexin-server'
    a = argparse.ArgumentParser(); a.add_argument('--freeze', required=True)
    fpath = Path(a.parse_args().freeze); F = read(fpath); freeze_sha = sha_file(fpath)
    assert F['authorized'] is True
    required = {'extract_partial_adc64.py', 'run_partial_adc64.py', 'partial_adc_fixed6.py',
                'adaptive_native_producer.py', 'bounded_select.py', 'tiled_select.py', 'radix_select.py'}
    assert required <= set(F['source_sha256'])
    assert F['policy'] == dict(depths=[4,6,8], r_values=[20000,50000,100000],
        subsets={'4':[0,1,4,5], '6':[0,1,2,4,5,6], '8':list(range(8))},
        bits=6, rmax=100000, arena='global_317_cell_bound_full_only', passes=3,
        cache_policy='256MiB_buffer_write_before_each_call_not_proven_DRAM_cold')
    def verify():
        assert sha_file(fpath) == freeze_sha
        for n,h in F['source_sha256'].items(): assert sha_file(ROOT/n) == h
        for n,h in F['input_sha256'].items(): assert sha_file(Path(n)) == h
        for n,h in F['reference_sha256'].items(): assert sha_file(Path(n)) == h
    verify()
    lock = (ROOT/'native_validation.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).decode().strip()
    D = RES/'partial_adc64_v1'; assert not D.exists(); D.mkdir()
    import numpy as np
    def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    opath = RES/'ordinary_serving_sample64_6_custom_v1/results.json'
    ppath = RES/'native_training1917_v1/parity.json'
    rpath = RES/'validation2000_routes.npz'
    apath = RES/'full6_complete_audit.json'
    bpath = RES/'pq8x6_centroids_canonical.npy'
    required_inputs = {str(x) for x in (opath,ppath,rpath,apath,bpath,
        BASE/'imi-layout.npz',BASE/'imi-centers.npz')}
    assert required_inputs <= set(F['input_sha256'])
    old = read(opath); parity = read(ppath); audit = read(apath)
    assert old['complete'] and parity['complete'] and audit['exact_parity'] and audit['immutable_sources_pass']
    qids = old['config']['qids']; assert len(qids) == len(set(qids)) == 64
    assert qids == F['query_ids']
    refs = {r['qid']:r for r in parity['rows']}
    layout = np.load(BASE/'imi-layout.npz'); counts = layout['counts']
    starts = [np.r_[0,np.cumsum(counts[d::2])] for d in (0,1)]
    centers = np.load(BASE/'imi-centers.npz')['centers']; book = np.load(bpath).reshape(8,64,16)
    assert sha(book) == 'bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83'
    routes = np.load(rpath); assert np.array_equal(routes['query_ids'],np.arange(2000))
    cases = {}; old_positions = {}
    with (BASE/'query.bin').open('rb') as f:
        assert struct.unpack('<II',f.read(8)) == (10000,128)
        for qi in qids:
            f.seek(8+128*qi); q = np.frombuffer(f.read(128),'u1').astype('f4')
            cells = routes['probes'][qi].astype('i8'); ends = np.r_[0,np.cumsum(counts[cells])]
            assert ends[-1] >= 100000
            for rep in range(3):
                path = opath.parent/f'q{qi}_pass{rep}.npz'
                assert sha_file(path) == F['reference_sha256'][str(path)]
                z = np.load(path); assert np.array_equal(cells,z['cells']) and np.array_equal(ends,z['ends'])
                if rep == 0: old_positions[qi] = z['positions'].copy()
                else: assert np.array_equal(old_positions[qi],z['positions'])
            cases[qi] = cells,q,ends
    samples = [sorted(qids,key=lambda qi:(int(cases[qi][2][-1]),qi))[i] for i in (0,9,18,27,36,45,54,63)]
    assert samples == F['cpu_reference_query_ids']
    paths = [RES/f'full_pq8x6_file{d}.bin' for d in (0,1)]
    observed = paths+[BASE/'query.bin', bpath,BASE/'imi-layout.npz',BASE/'imi-centers.npz',rpath]
    initial = {str(p):stat(p) for p in observed}
    assert initial == F['observed_input_stats']
    atomic(D/'manifest.json',dict(freeze_sha256=freeze_sha, query_ids=qids,
        cpu_reference_query_ids=samples, policy=F['policy'], observed_input_stats=initial))
    import cupy as cp
    from adaptive_native_producer import ResidentProducer
    from partial_adc_fixed6 import Fixed6Arena, SUBSETS, PARTIAL_FULL, sequential_partial_reference
    dev = cp.cuda.runtime.getDeviceProperties(0)
    env = dict(cupy=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),
        cuda_driver=int(cp.cuda.runtime.driverGetVersion()),device_name=dev['name'].decode(),device_total_bytes=int(dev['totalGlobalMem']))
    assert env == F['environment']
    # Compile partial kernels before the resident corpus consumes GPU memory.
    for kernel in PARTIAL_FULL.values(): kernel.compile()
    cp.cuda.Device().synchronize(); cp.get_default_memory_pool().free_all_blocks()
    # Flush allocation is charged before the fixed arena, identical across all arms.
    flush = cp.empty(256*1024**2, 'u1')
    p = ResidentProducer(6,paths,book,counts,starts,centers,max_r=100000,
                         reserve_bytes=8388608,expected_file_sha=audit['file_sha256'])
    s = Fixed6Arena(p); cp.cuda.Device().synchronize()
    atomic(D/'memory.json',dict(environment=env,ledger=p.ledger,max_n=p.max_n,
        arena_bytes=s.allocation_bytes,flush_bytes=flush.nbytes,raw_staging_bytes=14400000))
    code = [np.memmap(path,'u1','r').reshape(-1,6) for path in paths]
    def cpu_scores(qi,depth):
        cells,q,ends = cases[qi]; table = np.empty((317,8,64),'f4')
        for row,c in enumerate(cells):
            for sub in range(8):
                accum = np.zeros(64,'f4')
                for j in range(16):
                    dim = sub*16+j; part = dim//64; cent = int(c)%1024 if part else int(c)//1024
                    residual = np.float32(q[dim]-centers[part,cent,dim%64])
                    diff = book[sub,:,j]-residual; accum += diff*diff
                table[row,sub] = accum
        assert np.array_equal(table.view('u4'),cp.asnumpy(p.table,stream=p.stream).view('u4'))
        out = np.empty(int(ends[-1]),'f4')
        for row,c in enumerate(cells):
            d = int(c)%2; start = int(starts[d][int(c)//2]); n = int(counts[c])
            out[ends[row]:ends[row+1]] = sequential_partial_reference(table[row],code[d][start:start+n],depth)
        return out
    # Global parity gate precedes any partial-depth timing or output.
    checks = []
    for qi in qids:
        cells,q,_ = cases[qi]; s.measure_wall(cells,q,8,50000)
        scores,pos = s.diagnostic_copy_and_check()
        assert sha(scores) == refs[qi]['actual_full_gpu_score_sha256'] and np.array_equal(pos,old_positions[qi])
        checks.append(dict(qid=qi,score_sha256=sha(scores),positions_sha256=sha(pos)))
    atomic(D/'legacy_parity.json',dict(complete=True,rows=checks))
    rows = []; saved = {}; cpu_reference_hashes = {}
    configs = [(d,r) for d in (4,6,8) for r in (20000,50000,100000)]
    cells,q,_ = cases[qids[0]]
    for depth,r in configs:
        s.measure_wall(cells,q,depth,r)  # Untimed in reports; primes every exact configuration.
        s.diagnostic_copy_and_check()
    for rep in range(3):
        for qi in qids:
            for ci in range(9):
                depth,r = configs[(ci+rep*3)%9]; cells,q,ends = cases[qi]
                flush.fill(rep+1); cp.cuda.Device().synchronize()
                wall = s.measure_wall(cells,q,depth,r)
                scores,pos = s.diagnostic_copy_and_check()
                key = (qi,depth,r); ph = sha(pos); sh = sha(scores)
                if rep == 0:
                    if qi in samples:
                        if (qi,depth) not in cpu_reference_hashes:
                            cpu = cpu_scores(qi,depth)
                            assert np.array_equal(scores.view('u4'),cpu.view('u4'))
                            cpu_reference_hashes[qi,depth] = sha(cpu)
                            del cpu
                        assert sh == cpu_reference_hashes[qi,depth]
                    saved[key] = (ph,sh,pos.copy())
                    path = D/f'q{qi}_d{depth}_r{r}.npz'
                    with path.open('wb') as f:
                        np.savez_compressed(f,positions=pos,cells=cells,ends=ends,query_id=qi,depth=depth,r=r)
                        f.flush();os.fsync(f.fileno())
                else: assert saved[key][:2] == (ph,sh)
                flush.fill(rep+2); cp.cuda.Device().synchronize()
                phases = s.diagnose_events(cells,q,depth,r)
                ds,dp = s.diagnostic_copy_and_check(); assert sha(ds)==sh and sha(dp)==ph
                row = dict(qid=qi,depth=depth,r=r,repeat=rep,n=int(ends[-1]),wall_ms=wall,
                           positions_sha256=ph,scores_sha256=sh,**phases)
                rows.append(row)
                with (D/'rows.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
            print('PASS_QUERY',rep,qi,flush=True)
    for qi in qids:
        for depth in (4,6,8):
            for lo,hi in ((20000,50000),(50000,100000)):
                assert np.isin(saved[qi,depth,lo][2],saved[qi,depth,hi][2],assume_unique=True).all()
    verify(); assert initial == {str(p):stat(p) for p in observed}
    assert len(rows)==1728
    atomic(D/'complete.json',dict(complete=True,rows=len(rows),query_units=64,
        rows_sha256=sha_file(D/'rows.jsonl'),freeze_sha256=freeze_sha,
        cpu_reference_score_sha256={f'{qi}:{depth}':h for (qi,depth),h in cpu_reference_hashes.items()},
        scope='Existing development queries; actual producer timing, no raw/HBF/E2E timing.'))
    print('COMPLETE',flush=True)

if __name__ == '__main__': main()
