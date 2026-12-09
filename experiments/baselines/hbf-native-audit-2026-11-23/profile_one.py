import sys,socket,json
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02'
mode=sys.argv[1];P=Path(__file__).resolve().parent
src=P/('native_bench.py' if mode=='native' else 'compiled_bench.py')
sys.argv=[str(src),'--canonical'] if mode=='native' else [str(src),'--library']
exec(compile(src.read_text().split('\nrows=[]\n',1)[0],str(src),'exec'))
qi=int(np.argmax(N));cp.cuda.Device().synchronize();cp.cuda.profiler.start()
r=one(np.array([qi]));cp.cuda.profiler.stop()
(P/f'profile_{mode}_validation.json').write_text(json.dumps(dict(qid=qi,scan_count=int(N[qi]),scope='Profiler run: instrumented times are not benchmark latency',result=r),indent=2))
