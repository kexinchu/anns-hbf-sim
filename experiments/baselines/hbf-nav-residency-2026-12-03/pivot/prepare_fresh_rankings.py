"""Rank solely from completed fresh native export; remote CPU only, no fallback."""
import argparse,hashlib,json,shutil,socket
from pathlib import Path
assert socket.gethostname().split('.')[0]=='cloudsys02','REMOTE CPU ONLY'
import numpy as np
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
a=ap.parse_args();a.source=a.source.resolve();a.out=a.out.resolve();mfile=a.source/'training_manifest.json';m=json.loads(mfile.read_text())
assert m['complete'] is True
assert m['train_rows']==[0,4096] and m['validation_rows']==[4096,4608] and m['test_rows']==[4608,8704]
assert m['paths_include_initial_entry'] is True and m['source_step0_provenance']
chargeable=m.get('initial_entry_chargeable',False)
nav_expected=dict(L=768,batch=32,contexts=4,terminal_R=128,cache='none',pivot=m['pivot_prefix'] if chargeable else 'none',budget_bytes=4*1024**3)
assert m['navigation']==nav_expected
assert sha(a.source/'train_paths.npz')==m['train_paths_sha256']
assert sha(Path(m['semantic_report']))==m['semantic_report_sha256']
semantic=json.loads(Path(m['semantic_report']).read_text())
assert semantic['passed'] is True and semantic['identity']==m['identity']
assert semantic['mixed_hit_miss_covered'] and semantic['capped_partial_cache_passed']
assert sha(a.source/('train_pivot_deferred_4g' if chargeable else 'train_deferred_4g')/'expanded.bin')==m['expanded_sha256']
z=np.load(a.source/'train_paths.npz');flat=z['ids'];qids=z['query_ids'];lengths=z['lengths'];N=10004480
assert len(lengths)==4096 and np.all(lengths>0) and np.array_equal(qids,np.repeat(np.arange(4096),lengths))
starts=np.r_[0,np.cumsum(lengths)];assert starts[-1]==len(flat)
if chargeable:
    assert m['training_entry_kind']=='pivot_per_query' and m['first_chargeable_step']==0
    entryfile=a.source/'entry_ids.npy';assert sha(entryfile)==m['entry_ids_sha256']
    entries=np.load(entryfile,allow_pickle=False);assert entries.shape==(4096,) and np.array_equal(entries,flat[starts[:-1]])
    gatefile=Path(m['pivot_semantic_report']);assert sha(gatefile)==m['pivot_semantic_report_sha256']
    gate=json.loads(gatefile.read_text());assert gate['passed'] and gate['identity']==m['identity'] and gate['pivot_identity']==m['pivot_identity']
    assert all(sha(Path(m['pivot_prefix'])/name)==value for name,value in m['pivot_identity'].items())
else:
    assert np.all(flat[starts[:-1]]==m['training_entry_node']) and m['training_entry_node']==2175604
assert flat.min()>=0 and flat.max()<N
assert all(len(np.unique(flat[starts[q]:starts[q+1]]))==lengths[q] for q in range(4096))
a.out.mkdir(exist_ok=False,parents=True)
shutil.copyfile(a.source/'train_paths.npz',a.out/'train_paths.npz')
if chargeable:
    shutil.copyfile(entryfile,a.out/'entry_ids.npy');m['entry_ids_path']=str((a.out/'entry_ids.npy').resolve())
freq=np.bincount(flat,minlength=N).astype('f8');positive=np.flatnonzero(freq)
hot=positive[np.lexsort((positive,-freq[positive]))].astype('<u4');hot.tofile(a.out/'frequency.u32')
dt=np.dtype({'names':['raw','degree','edges'],'formats':[('f4',512),'u4',('u4',64)],'offsets':[0,2048,2052],'itemsize':2308})
g=np.memmap('/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.bin',mode='r',dtype=dt,shape=(N,));score=freq.copy()
for off in range(0,len(positive),4096):
    ids=positive[off:off+4096];x=g[ids];assert np.all(x['degree']<=64)
    mask=np.arange(64)[None,:]<x['degree'][:,None];edges=x['edges'][mask];assert np.all(edges<N)
    w=np.broadcast_to((.1*freq[ids]/np.maximum(x['degree'],1))[:,None],mask.shape)[mask];np.add.at(score,edges,w)
ix=np.flatnonzero(score);rank=ix[np.lexsort((ix,-score[ix]))].astype('<u4');rank.tofile(a.out/'frequency_onehop.u32')
pos=np.full(N,N,'i4');pos[rank]=np.arange(len(rank),dtype='i4')
strong=positive[np.lexsort((positive,pos[positive],-freq[positive]))].astype('<u4');strong.tofile(a.out/'frequency_tie_onehop.u32')
meta=dict(m);meta.update(artifact_status='corrected_fresh_native_single_source',source_training_manifest=str(mfile),source_training_manifest_sha256=sha(mfile),preparation_script_sha256=sha(Path(__file__)),files={p.name:sha(p) for p in a.out.glob('*.u32')},ranking_rule='visit frequency including resident entry; onehop score=freq+0.1 neighbor-distributed freq; strong-hot frequency primary, onehop rank then ID ties',numerical_execution='remote CPU only; no calibration or test reads',unique_visited=len(positive))
(a.out/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(dict(complete=True,out=str(a.out),visits=len(flat),unique_visited=len(positive),files=meta['files']),indent=2))
