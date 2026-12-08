"""Existing-codec/cache/bounded-I/O composition; logical proxy, NOT GPU/HBF time."""
from pathlib import Path
import collections, csv, hashlib, importlib.util, json, time
import faiss
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent.parent / 'Ideas/hbf-quantization-coldpage-screen-2026-11-05'
spec = importlib.util.spec_from_file_location('old_model', OUT.parent / 'hbf-anns-strict-2026-11-02/simulate.py')
sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
faiss.omp_set_num_threads(4)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def dump(name, obj): (OUT/name).write_text(json.dumps(obj, indent=2)+'\n')
def quality(rr):
    a=np.array([r['recall'] for r in rr])
    return dict(mean_recall=float(a.mean()), fraction_ge90=float((a>=.9-1e-12).mean()),
                passes=bool(a.mean()>=.95-1e-12 and (a>=.9-1e-12).mean()>=.9-1e-12))
def main():
    started=time.time(); meta=json.loads((SRC/'data/input.json').read_text())
    x=np.load(SRC/'data/x.npy',mmap_mode='r'); q=np.load(SRC/'data/q.npy')
    pm=np.load(SRC/'data/page_map.npy'); manifest=json.loads((SRC/'results/codecs.json').read_text())
    old=list(csv.DictReader((SRC/'results/configurations.csv').open()))
    widths=(10,16,24,32,48,64,96,128,192,256,384,512)
    qualified=[]
    for r in old:
        if r['split']=='calibration' and r['meets_quality']=='True' and (int(r['width']) in widths):
            qualified.append((r['codec'], r['mode'], int(r['width'])))
    ranks={name:np.load(SRC/f'results/ranks-{name}.npz')['ids'] for name,_,_ in qualified}
    # Decode centers and compute a conservative stored scalar reconstruction
    # error bound. These are ordinary metric triangle inequalities, not a new
    # pruning mechanism. Charge one float32 error radius per database vector.
    decoded={}; radius={}
    for name in sorted(set(n for n,_,_ in qualified if n in ('PQ8','PQ16','PQ32','PQ64'))):
        idx=faiss.read_index(str(SRC/f'models/{name}.index')); dec=np.empty_like(x)
        for lid in range(idx.nlist):
            n=idx.invlists.list_size(lid)
            ids=faiss.rev_swig_ptr(idx.invlists.get_ids(lid),n)
            codes=faiss.rev_swig_ptr(idx.invlists.get_codes(lid),n*idx.code_size).reshape(n,idx.code_size)
            dec[ids]=idx.pq.decode(codes)+idx.quantizer.reconstruct(lid)
        err=np.sqrt(np.square(x.astype(np.float64)-dec.astype(np.float64)).sum(1))
        rad=np.nextafter(err.astype(np.float32),np.float32(np.inf))
        assert np.all(rad.astype(np.float64)>=err)
        decoded[name]=dec; radius[name]=rad
    print('decoded existing PQ models', list(decoded), flush=True)
    kth=[]; tol=[]
    for qi in range(len(q)):
        with np.load(SRC/f'data/truth-{qi}.npz') as z: kth.append(float(z['kth']));tol.append(float(z['tolerance']))
    rows=[]; all_candidates={}; demand_traces={}
    # Screening obtains exact information only after the corresponding page
    # is consumed. Admission windows incur explicit sequential I/O phases.
    for codec,mode,width in qualified:
        candidates=ranks[codec][:,:width]; base_bytes=manifest[codec]['total_hbm_model_bytes']
        for screen in ([0,1] if codec in decoded and mode=='exact-rerank' else [0]):
          for window in ([1,8,32] if screen else [256]):
            key=f'{codec}|{mode}|R{width}|screen{screen}|W{window}'
            per=[]; traces=[]
            for qi,ids in enumerate(candidates):
                # Exact candidate distances are the reference and are revealed
                # to online screening only on completed reads.
                distances=np.square(x[ids].astype(np.float64)-q[qi].astype(np.float64)).sum(1)
                oracle_top=np.lexsort((ids,distances))[:10]
                refids=set(map(int,ids[oracle_top])); pp=pm[ids]
                if mode=='compressed-only': groups=[]; output=ids[:10]; ds=distances[:10]
                else:
                    groups=[]; observed=[]; tau=np.inf
                    if screen:
                        dd=np.sqrt(np.square(decoded[codec][ids].astype(np.float64)-q[qi].astype(np.float64)).sum(1))
                        lower=np.maximum(dd-radius[codec][ids].astype(np.float64)-1e-10,0)**2
                        assert np.all(lower<=distances+1e-10)
                    else: lower=np.zeros(len(ids))
                    page_ids=list(dict.fromkeys(map(int,pp)))
                    page_ids.sort(key=lambda p:(float(lower[pp==p].min()),p))
                    while page_ids:
                        ready=[p for p in page_ids if float(lower[pp==p].min())<=tau+1e-10]
                        if not ready: break
                        wave=ready[:window]; groups.append(wave)
                        for p in wave: observed.extend(np.flatnonzero(pp==p).tolist())
                        page_ids=[p for p in page_ids if p not in set(wave)]
                        if len(observed)>=10: tau=float(np.partition(distances[observed],9)[9])
                    take=np.array(observed)[np.lexsort((ids[observed],distances[observed]))[:10]]
                    output=ids[take];ds=distances[take]
                    assert set(map(int,output))==refids
                rec=float(np.mean(ds<=kth[qi]+tol[qi]));traces.append(groups)
                per.append(dict(query=qi,recall=rec,phases=len(groups),logical_pages=sum(map(len,groups))))
            assert all(len(set(p for g in t for p in g))==sum(map(len,t)) for t in traces)
            demand_traces[key]=traces
            all_candidates[key]=dict(codec=codec,mode=mode,width=width,screen=screen,window=window,
                 resident_bytes=base_bytes+(len(x)*4 if screen else 0),per_query=per)
    # Only pre-existing compatible methods; unused budget buys an explicit raw
    # page cache (4096 payload + conservative 64 bytes metadata per entry).
    for cap in (16,24,32,40):
      for key,cfg in all_candidates.items():
        base=cfg['resident_bytes'];head=int(cap*1024**2-base)
        if head<0:continue
        for cache in ('none','static','lru'):
          capacity=0 if cache=='none' else head//4160
          counts=collections.Counter(p for qi in meta['calibration'] for g in demand_traces[key][qi] for p in g)
          hot=set(p for p,_ in sorted(counts.items(),key=lambda z:(-z[1],z[0]))[:capacity])
          for split in ('calibration','evaluation'):
            lru=collections.OrderedDict(); rr=[]
            for qi in meta[split]:
                if cache=='static' and split=='calibration':
                    # Leave this query out of cache training. Otherwise a cache
                    # selected on its own training requests can beat richer
                    # codes spuriously, then collapse on held-out requests.
                    other=counts.copy()
                    other.subtract(p for g in demand_traces[key][qi] for p in g)
                    current_hot=set(p for p,c in sorted(other.items(),key=lambda z:(-z[1],z[0]))[:capacity] if c>0)
                else: current_hot=hot
                misses=[];hits=0; sense_us=0.;lb_us=0.;phase_count=0
                for wave in demand_traces[key][qi]:
                    missing=[]
                    for p in wave:
                        hit=(p in current_hot) if cache=='static' else (p in lru if cache=='lru' else False)
                        if hit:hits+=1
                        else:missing.append(p)
                        if cache=='lru' and capacity:
                            lru[p]=None;lru.move_to_end(p)
                            if len(lru)>capacity:lru.popitem(last=False)
                    if missing:
                        # Addresses of this admission wave are now known;
                        # finite per-channel credits + two bank staging slots.
                        z=sim.simulate([{p:4096 for p in missing}],banks=256,channels=16,
                                       tr=12.,cbw=24000.,slots=2,full=True,outstanding=16)
                        sense_us+=z['service_us'];lb_us+=z['lb_us'];phase_count+=1
                    misses.extend(missing)
                item=dict(cap_mib=cap,key=key,codec=cfg['codec'],mode=cfg['mode'],width=cfg['width'],screen=cfg['screen'],
                          window=cfg['window'],cache=cache,cache_pages=capacity,resident_bytes=base+capacity*4160,
                          split=split,query=qi,recall=cfg['per_query'][qi]['recall'],
                          pages_before_cache=cfg['per_query'][qi]['logical_pages'],cache_hits=hits,miss_pages=len(misses),
                          io_phases=phase_count,model_io_us=sense_us,model_phase_lower_bound_us=lb_us)
                rows.append(item)
    with (OUT/'local_per_query.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped=collections.defaultdict(list)
    for r in rows:grouped[(r['cap_mib'],r['key'],r['cache'],r['split'])].append(r)
    summaries={}
    for key,rr in grouped.items():
        z=dict(cap_mib=key[0],key=key[1],cache=key[2],split=key[3],**quality(rr),
               resident_bytes=rr[0]['resident_bytes'],cache_pages=rr[0]['cache_pages'])
        for col in ('miss_pages','pages_before_cache','cache_hits','io_phases','model_io_us','model_phase_lower_bound_us'):
            z['mean_'+col]=float(np.mean([r[col] for r in rr]))
        summaries[key]=z
    selected={}
    for cap in (16,24,32,40):
        eligible=[z for (c,_,_,sp),z in summaries.items() if c==cap and sp=='calibration' and z['passes']]
        for objective in ('mean_miss_pages','mean_model_io_us'):
            # Include compressed-only only when its output quality qualifies.
            best=min(eligible,key=lambda z:(z[objective],z['resident_bytes'],z['key'],z['cache']))
            ev=summaries[(cap,best['key'],best['cache'],'evaluation')]
            selected[f'{cap}|{objective}']=dict(calibration=best,evaluation=ev)
    dump('local_selections.json',selected)
    dump('local_summaries.json',list(summaries.values()))
    dump('local_audit.json',dict(status='PASS',rows=len(rows),candidate_configurations=len(all_candidates),
         exact_candidate_set_screening_preserved=True,conservative_FP32_radii=True,
         calibration_only_selection=True,cache_payload_and_metadata_charged=True,
         static_cache_calibration_leave_one_query_out=True,
         cache_evaluation_starts_empty_except_calibration_trained_static=True,
         runtime_screen_CPU_cost_not_charged=True,model_GPU_timing=False,physical_sense_measurement=False,
         note='Screen metadata fetched/processed online is unpriced, making screening optimistic; phases are charged. Tiny proxy cannot establish above-HBM viability.',
         elapsed_s=time.time()-started,inputs={str(p):sha(p) for p in [SRC/'data/input.json',SRC/'results/codecs.json',SRC/'results/configurations.csv',OUT/'PROTOCOL.md',Path(__file__)]}))
    print(json.dumps(selected,indent=2),flush=True)
if __name__=='__main__':main()
