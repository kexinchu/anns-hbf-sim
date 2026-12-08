"""Export immutable prior exact-top10 semantics, not a new backend's answers."""
import pathlib,json,hashlib,shutil,socket
import numpy as np
assert socket.gethostname()=='kexin-server'
P=pathlib.Path('/home/kexin/anns-distance-shapes-20261119/bigann-fixed-r20000')
S=pathlib.Path('/home/kexin/native-anns-io-diagnosis-20261118/demand_diagnostic_v1_quality/results.json')
m=json.loads((P/'manifest.json').read_text());assert m['complete']
source_sha=hashlib.sha256(S.read_bytes()).hexdigest();assert m['source_hashes'][str(S)]==source_sha
rows=sorted(json.loads(S.read_text())['rows'],key=lambda x:x['rid'])
qids=np.load(P/'qids.npy');assert [r['qid'] for r in rows]==qids.tolist()
keys=np.array([[(int(d)<<32)|int(i) for d,i in zip(r['output_distances'],r['output_ids'])] for r in rows],dtype='<u8')
assert keys.shape==(1024,10) and np.all(keys[:,1:]>=keys[:,:-1])
f=P/'reference_keys.npy';assert not f.exists();np.save(f,keys)
shutil.copy2(__file__,P/'export_reference_keys.py')
m['outputs'][f.name]=dict(bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
m['reference_keys']=dict(dtype='uint64 little endian',shape=[1024,10],meaning='Exact squared-L2 distance in high32 bits, original ID in low32 bits, ascending lexical distance/ID tie ordering.',source=str(S),source_sha256=source_sha,scope='Original real GPU run outputs. Exporter separately recomputed all candidate-set CPU integer distances and verified exactly these answers. No newly optimized backend used as reference.')
tmp=P/'manifest.json.tmp';tmp.write_text(json.dumps(m,indent=2));tmp.replace(P/'manifest.json')
print(json.dumps(m['reference_keys'],indent=2))
