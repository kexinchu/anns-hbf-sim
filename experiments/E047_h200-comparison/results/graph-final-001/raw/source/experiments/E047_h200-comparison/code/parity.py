from record import *
import numpy as np,concurrent.futures as cf,time
out=Path(sys.argv[1])
exe=E/'results'/sys.argv[2]/'raw/replay'
def trial(k):
    rnd=np.random.default_rng(47+k)
    lens=[[1,4,256,4096],[133,3111,1001,4128],[65536,152,1500,22323],[600000,156,3269,10248],[10111,257,128,256]][k]
    n=sum(lens)
    p=rnd.integers(0,(1<<26) if k!=4 else 2048,size=n,dtype=np.uint32)
    if k==2:p=np.arange(n,dtype='u4')
    if k==3:p=np.repeat(rnd.integers(0,1<<25,size=(n+255)//256,dtype=np.uint32),256)[:n]+(np.arange(n,dtype=np.uint32)%256)
    if k==1:p[1::19]=p[0:len(p)-1:19]
    path=out/f'{k}.u32'
    ((p>>4)*64+(p&15)).tofile(path)
    table=out/f'{k}.txt'
    table.write_text(''.join(f'{z} {i} 120046 300123 2609495 5981043 543234 759002\n' for i,z in enumerate(lens)))
    for kind in ['fast','full']:
        start=time.time()
        data=subprocess.check_output([exe,table,path,'4',kind])
        (out/f'{k}.{kind}.json').write_bytes(data)
        print(k,kind,round(time.time()-start,3),data,flush=True)
    return (out/f'{k}.fast.json').read_bytes()==(out/f'{k}.full.json').read_bytes()
with cf.ThreadPoolExecutor(5) as pool:
    ok=list(pool.map(trial,range(5)));print(ok);assert all(ok)
