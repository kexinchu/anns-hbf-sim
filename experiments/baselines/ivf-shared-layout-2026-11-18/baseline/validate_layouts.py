"""Validation-only page/timing comparison, explicit record format. Remote only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import socket
assert socket.gethostname().startswith('cloudsys01')
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from legacy_simulate import simulate
p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--layouts',type=Path,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--record-bytes',type=int,required=True);p.add_argument('--capacity',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference',default='recursive_geometry');p.add_argument('--timing',action='store_true');p.add_argument('--frozen-selection',type=Path);a=p.parse_args()
is_test='test' in a.trace.name
if is_test:
    assert a.frozen_selection, 'final test requires explicit frozen-selection manifest'
    freeze=json.loads(a.frozen_selection.read_text())
    assert a.width in freeze['allowed_widths'] and a.capacity==freeze['capacity'] and a.record_bytes==freeze['record_bytes']
else:assert 'validation' in a.trace.name, 'input split must be explicitly named validation'
assert a.capacity*a.record_bytes<=4096
ids=np.load(a.trace)['ids'][:,:a.width];assert ids.shape[1]==a.width and np.all(ids>=0)
results={};perquery={};t0=time.time()
for path in sorted(a.layouts.glob('*.npy')):
    mapping=np.load(path,mmap_mode='r');occupancy=np.bincount(mapping)
    if is_test:assert hashlib.sha256(mapping.tobytes()).hexdigest()==freeze['layout_hashes'][path.stem]
    assert occupancy.max()<=a.capacity and len(occupancy)==int(np.ceil(len(mapping)/a.capacity))
    pages=[];full=[];partial=[];bankloads=[]
    for row in ids:
        assert len(np.unique(row))==len(row)
        pg,counts=np.unique(mapping[row],return_counts=True);pages.append(len(pg));bankloads.append(int(np.bincount(pg%256,minlength=256).max()))
        if a.timing:
            req={int(page):int(count)*a.record_bytes for page,count in zip(pg,counts)}
            for mode,dest in [(True,full),(False,partial)]:dest.append(simulate([req],banks=256,channels=16,tr=2.72,cbw=24000.,slots=2,full=mode,outstanding=32)['service_us'])
    data={'pages':np.array(pages),'max_bank_pages':np.array(bankloads)}
    if a.timing:data.update(full_us=np.array(full),partial_us=np.array(partial))
    perquery[path.stem]=data
    results[path.stem]={'sha256':hashlib.sha256(mapping.tobytes()).hexdigest(),'means':{k:float(v.mean()) for k,v in data.items()},'p95':{k:float(np.quantile(v,.95)) for k,v in data.items()}}
    print(json.dumps({'method':path.stem,**results[path.stem],'elapsed_s':time.time()-t0}),flush=True)
reference=perquery[a.reference]
for name,rows in perquery.items():
    results[name]['paired_reference_savings']={}
    for metric,v in rows.items():
        delta=reference[metric]-v;err=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
        results[name]['paired_reference_savings'][metric]={'mean':float(delta.mean()),'ci95':[float(delta.mean()-err),float(delta.mean()+err)]}
report={'host':socket.gethostname(),'trace':str(a.trace),'split':'frozen_test' if is_test else 'validation','queries':len(ids),'width':a.width,'record_bytes':a.record_bytes,'capacity':a.capacity,'reference':a.reference,'results':results,'limits':'Fixed-ready replay, tR2.72us,256banks,16channels,32outstanding/channel; not measured end-to-end.'}
a.output.write_text(json.dumps(report,indent=2));np.savez(a.output.with_suffix('.npz'),**{f'{name}_{metric}':v for name,rows in perquery.items() for metric,v in rows.items()})
