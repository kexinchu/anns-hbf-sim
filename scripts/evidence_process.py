"""Capture subprocess evidence before returning or propagating failure.

Each prefix is single-use. An interrupted controller leaves exit=null/running=true,
which is not a success. This helper never marks simulation validity/calibration.
"""
import gzip,json,pathlib,subprocess,time


def capture(command,prefix,**kwargs):
    prefix=pathlib.Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    paths={k:pathlib.Path(str(prefix)+v) for k,v in [('status','.status.json'),('stdout','.stdout.gz'),('stderr','.stderr.txt')]}
    if any(p.exists() for p in paths.values()):raise FileExistsError('evidence prefix already exists')
    with paths['status'].open('x') as f:json.dump({'exit':None,'running':True,'timed_out':False},f)
    start=time.monotonic()
    def save(stdout,stderr,status):
        encode=lambda b:b.encode('utf-8') if isinstance(b,str) else b or b''
        paths['stdout'].write_bytes(gzip.compress(encode(stdout),mtime=0))
        paths['stderr'].write_bytes(encode(stderr))
        paths['status'].write_text(json.dumps({**status,'running':False,'wall_seconds':time.monotonic()-start})+'\n')
    try:r=subprocess.run(command,capture_output=True,**kwargs)
    except subprocess.TimeoutExpired as e:
        save(e.stdout,e.stderr,{'exit':None,'timed_out':True});raise
    except subprocess.CalledProcessError as e:
        save(e.stdout,e.stderr,{'exit':e.returncode,'timed_out':False});raise
    except OSError as e:
        save(b'',str(e),{'exit':None,'timed_out':False,'launch_error':type(e).__name__});raise
    save(r.stdout,r.stderr,{'exit':r.returncode,'timed_out':False})
    return r
