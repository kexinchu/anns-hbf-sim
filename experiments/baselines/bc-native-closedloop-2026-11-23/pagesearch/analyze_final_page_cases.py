#!/usr/bin/env python3
"""Offline final page-family evidence; no native search or index access."""
import argparse
import csv
import hashlib
import json
import statistics
import struct
from pathlib import Path
import numpy as np
from analyze_page_profile import analyze

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def csvrows(p):
    with p.open() as f: return list(csv.DictReader(f))
def matrix(p):
    raw=p.read_bytes();n,d=struct.unpack('<II',raw[:8]);assert len(raw)==8+n*d*4
    return n,d,raw[8:]
def table(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def dist(xs): return dict(mean=statistics.mean(xs),minimum=min(xs),maximum=max(xs),values=xs)

def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.evidence.resolve();out=a.output.resolve();assert not out.exists()
    sel=read(root/'final-v1-selection.json');testspec=read(root/'final-v1-test.json');profspec=read(root/'final-v1-profiles.json')
    assert testspec['selection_manifest_sha256']==profspec['selection_manifest_sha256']==sha(root/'final-v1-selection.json')
    keys=[k for k,v in sel['selected'].items() if v['case']['family'] in ('starling','octopus')];assert len(keys)==20
    prefix={}
    for ext in ('fbin','truth'):
        if ext=='fbin':
            n,d,b=matrix(root/'data'/('profile.'+ext));tn,td,tb=matrix(root/'data'/('test.'+ext))
            assert b==tb[:len(b)]
        else:
            pr=(root/'data/profile.truth').read_bytes();tr=(root/'data/test.truth').read_bytes()
            n,d=struct.unpack('<II',pr[:8]);tn,td=struct.unpack('<II',tr[:8])
            assert len(pr)==8+n*d*8 and len(tr)==8+tn*td*8
            assert pr[8:8+n*d*4]==tr[8:8+n*d*4]
            assert pr[8+n*d*4:]==tr[8+tn*td*4:8+tn*td*4+n*d*4]
        assert n==32 and tn==1024 and d==td
        prefix[ext]={'profile_rows':n,'test_rows':tn,'dimension':d,'exact_prefix':True}
    pq=np.load(root/'data/profile_qids.npy');tq=np.load(root/'data/test_qids.npy')
    assert pq.shape==(32,) and tq.shape==(1024,) and np.array_equal(pq,tq[:32])
    prefix['qids']={'exact_prefix':True,'profile_original_qids':pq.tolist()}
    for name in ['profile.fbin','profile.truth','test.fbin','test.truth','cachetrain.fbin','profile_qids.npy','test_qids.npy']:
        digest=sha(root/'data'/name);assert sel['data_sha256']['data/'+name]==digest
        prefix.setdefault('sha256',{})[name]=digest
    out.mkdir(parents=True)
    (out/'INPUT_PREFIX_AUDIT.json').write_text(json.dumps(prefix,indent=2)+'\n')
    results={};flat=[];repetitions=[]
    for key in keys:
        v=sel['selected'][key];profile=root/'final-v1-profiles'/('profile-'+key);pcfg=read(profile/'case.json')
        timing=root/'final-v1-test'/('test-b1-'+key)
        offsets=None
        if pcfg.get('page_cache_pages',0):
            artifact=pcfg['page_cache_artifact'];rel=artifact.split('/bc-native-closedloop-20261123/',1)[1]
            ap=root/rel;offsets=ap.parent/'page_offsets.bin';doc=read(ap)
            assert doc==read(profile/'summary.json')['page_cache_artifact']
            assert sha(offsets)==doc['page_offsets_sha256']
        fp=sel['runtime_fingerprints']['profile:'+key+':instrumented']
        for item in fp['files']:
            if any(role in item['roles'] for role in ('query','truth','warmup','node_cache_metadata','node_cache_list','page_cache_metadata','page_cache_list','cache_index_lineage')):
                local=root/item['path'].split('/bc-native-closedloop-20261123/',1)[1]
                assert sha(local)==item['sha256'],(key,local)
        summary=analyze(profile,out/key,offsets,timing,True)
        ss=csvrows(out/key/'per_query.csv');summary['wrapper_us_mean']=statistics.mean(float(x['wrapper_us']) for x in ss)
        summary['wait_fraction_of_sum_wrappers']=sum(float(x['wait_interval_us']) for x in ss)/sum(float(x['wrapper_us']) for x in ss)
        summary['native_io_us_mean']=statistics.mean(float(x['native_io_us']) for x in csvrows(profile/f"native_L{pcfg['L']}.csv"))
        blocks=[]
        for block in range(1,6):
            folder=root/'final-v1-test'/f'test-b{block}-{key}';s=read(folder/'summary.json');c=read(folder/'case.json');run=read(folder/'run.json')
            assert run['exit_code']==0 and not run['timed_out'] and s['queries']==1024
            assert c['binary_sha256']==pcfg['binary_sha256']
            for field in ['L','width','threads','method','mem_L','nav_percent','cache_nodes','use_ratio','page_cache_pages','page_cache_artifact','cache_artifact','cold','cpus','cache_train','index']:
                assert c.get(field)==pcfg.get(field),(key,block,field)
            nr=csvrows(folder/f"native_L{c['L']}.csv");assert len(nr)==1024
            physical=all('physical_pages' in q for q in nr)
            for q in nr:
                if physical:
                    assert int(q['n_4k'])==int(q['physical_pages'])+int(q['page_cache_hits'])
                    assert int(q['physical_pages'])==int(q['completed_pages'])
                    assert int(q['physical_io_batches'])<=int(q['nonempty_io_batches'])
            b=dict(key=key,block=block,queries=1024,recall=s['recall_at_10'],qps=s['qps'],peak_rss_kib=run['gnu_time_peak_rss_kib'],logical_bytes=statistics.mean(int(q['n_4k'])*4096 for q in nr),actual_submitted_bytes=statistics.mean(int(q['physical_pages'] if physical else q['n_4k'])*4096 for q in nr),logical_waves=statistics.mean(int(q['nonempty_io_batches']) for q in nr),physical_miss_waves=statistics.mean(int(q['physical_io_batches'] if physical else q['nonempty_io_batches']) for q in nr),page_cache_hits=statistics.mean(int(q['page_cache_hits']) if physical else 0 for q in nr),physical_source='direct_counter' if physical else 'inferred_all_submitted_logical_reads_no_reader_cache')
            assert abs(b['logical_bytes']-s['logical_requested_bytes_mean'])<1e-8
            assert abs(b['logical_waves']-s['nonempty_io_batches_mean'])<1e-8
            if physical and 'physical_requested_bytes_mean' in s:
                assert abs(b['actual_submitted_bytes']-s['physical_requested_bytes_mean'])<1e-8
                assert abs(b['physical_miss_waves']-s['physical_nonempty_io_batches_mean'])<1e-8
            blocks.append(b);repetitions.append(b)
        aggregates={f:dist([b[f] for b in blocks]) for f in ['recall','qps','peak_rss_kib','logical_bytes','actual_submitted_bytes','logical_waves','physical_miss_waves','page_cache_hits']}
        results[key]=dict(case=v['case'],cells=v['cells'],control_for=v.get('control_for',[]),profile=summary,test1024_five_blocks=aggregates)
        flat.append(dict(key=key,family=v['case']['family'],threads=pcfg['threads'],nav_percent=pcfg['nav_percent'],L=pcfg['L'],width=pcfg['width'],node_cache=pcfg['cache_nodes'],page_cache=pcfg.get('page_cache_pages',0),cells=json.dumps(v['cells']),**{'test_'+field+'_'+stat:aggregates[field][stat] for field in aggregates for stat in ('mean','minimum','maximum')},**{'profile32_'+field:summary[field] for field in ['logical_bytes_mean','actual_submitted_bytes_mean','logical_nonempty_waves_mean','physical_nonempty_waves_mean','wait_interval_us_mean','post_submit_compute_interval_us_mean','submit_interval_us_mean','outside_traced_wave_spans_us_mean','wrapper_us_mean','wait_fraction_of_sum_wrappers','native_io_us_mean']}))
        print(key,'profile PASS; 5 timing blocks reconciled',flush=True)
    pairs=[]
    for pair in sel['paired_ablations']:
        ck,ok=pair['cached_key'],pair['control_key'];cc=read(root/'final-v1-profiles'/('profile-'+ck)/'case.json');oc=read(root/'final-v1-profiles'/('profile-'+ok)/'case.json')
        for field in ['L','width','threads','method','mem_L','nav_percent','cache_nodes','use_ratio','cold','cpus','cache_train','index','binary_sha256']:
            assert cc.get(field)==oc.get(field),(ck,ok,field)
        assert cc['page_cache_pages']>0 and oc['page_cache_pages']==0
        checks=[]
        for phase,block,n in [('test',b,1024) for b in range(1,6)]+[('profile',None,32)]:
            prefix='test-b'+str(block)+'-' if phase=='test' else 'profile-';folder=root/('final-v1-test' if phase=='test' else 'final-v1-profiles')
            for suffix in ('idx_uint32.bin','dists_float.bin'):
                cf=folder/(prefix+ck)/f"native_{cc['L']}_{suffix}";of=folder/(prefix+ok)/f"native_{oc['L']}_{suffix}"
                cn,cd,cb=matrix(cf);on,od,ob=matrix(of);assert cn==on==n and cd==od==10 and cb==ob,(ck,ok,phase,block,suffix)
                checks.append(dict(phase=phase,block=block,suffix=suffix,queries=n,values=n*10,cached_sha256=sha(cf),off_sha256=sha(of),equal=True))
        cb=results[ck]['test1024_five_blocks'];ob=results[ok]['test1024_five_blocks']
        pairs.append(dict(cached_key=ck,control_key=ok,checks=checks,full_test_paired_queries=5120,profile_paired_queries=32,test_storage_bytes_reduction_fraction=1-cb['actual_submitted_bytes']['mean']/ob['actual_submitted_bytes']['mean'],test_miss_waves_reduction_fraction=1-cb['physical_miss_waves']['mean']/ob['physical_miss_waves']['mean'],test_qps_ratios=[x/y for x,y in zip(cb['qps']['values'],ob['qps']['values'])],profile_host_wait_cached_us=results[ck]['profile']['wait_interval_us_mean'],profile_host_wait_off_us=results[ok]['profile']['wait_interval_us_mean']))
    cells=[]
    for cell in sel['cells']:
        if cell['family'] in ('starling','octopus') and cell['threads']==8 and cell['budget_mib']==512:
            k=cell['selected_key'];cells.append(dict(cell=cell,key=k,results=results[k]))
    audit=dict(complete=True,page_cases=len(keys),profile_queries_checked=len(keys)*32,timing_blocks_checked=len(keys)*5,timing_queries_checked=len(keys)*5*1024,timing_profile_prefix_matched_values_per_output=len(keys)*32*10,cacheoff_pairs=len(pairs),cacheoff_test_paired_queries=sum(p['full_test_paired_queries'] for p in pairs),cacheoff_test_values_checked_per_output=sum(p['full_test_paired_queries']*10 for p in pairs),cacheoff_profile_paired_queries=sum(p['profile_paired_queries'] for p in pairs),input_prefix=prefix,selection_sha256=sha(root/'final-v1-selection.json'),analyzer_sha256=sha(Path(__file__)),profile_analyzer_sha256=sha(Path(__file__).with_name('analyze_page_profile.py')))
    (out/'ALL_CASES.json').write_text(json.dumps(results,indent=2)+'\n');table(out/'ALL_CASES.csv',flat);table(out/'ALL_TIMING_BLOCKS.csv',repetitions)
    (out/'CACHE_OFF_AUDIT.json').write_text(json.dumps(pairs,indent=2)+'\n');(out/'T8_512_CELLS.json').write_text(json.dumps(cells,indent=2)+'\n');(out/'AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='input_prefix'},indent=2))

if __name__=='__main__':main()
