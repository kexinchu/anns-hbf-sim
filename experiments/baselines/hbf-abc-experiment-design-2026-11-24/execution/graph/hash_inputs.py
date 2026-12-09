"""One-time read-only full input provenance; run outside formal timing windows."""
import argparse,json,hashlib,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/kec23008'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=a.root;s=r/'hbf-architecture-minimal-2026-11-24/a/shared/pq64'
    paths=[r/'ANNS-Data/LAION10M/base.10M.fbin',r/'ANNS-Data/LAION10M/query.10k.fbin',
        Path('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index'),
        r/'hbf-diskann-2026-11-23/laion256_pq_compressed.bin',r/'hbf-diskann-2026-11-23/laion256_pq_pivots.bin']
    paths += [s/name for name in ('centers.npy','labels.npy','list_order.npy','list_sizes.npy')]
    rows=[]
    for path in paths:
        st=path.stat();h=hashlib.sha256();start=time.perf_counter()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
        after=path.stat();assert (st.st_size,st.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
        row=dict(path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=h.hexdigest(),hash_seconds=time.perf_counter()-start)
        rows.append(row);print(json.dumps(row),flush=True)
    with a.out.open('x') as f:json.dump(dict(scope='full content hashes; source read-only; hashing excluded from performance measurements',files=rows),f,indent=2)

if __name__=='__main__':main()
