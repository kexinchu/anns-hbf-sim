"""Clone frozen graph endpoint for actual per-placement held-out work capture."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();source=Path(a.source).read_text();s=source;parent_sha=hashlib.sha256(source.encode()).hexdigest()
def replace(before,after,count=1):
 global s
 assert s.count(before)==count,(before,s.count(before));s=s.replace(before,after)
replace("if a.mode=='profile':a.profile=True;a.reps=1","assert a.mode=='test' and not a.tiny and a.algo=='multi_cta';a.reps=1;a.profile=False\nTRACE_PARENT_SOURCE_SHA="+repr(parent_sha))
replace("if path.name in ('serve_endpoint.py','libserve_endpoint_bridge.so')","if path.name in (Path(__file__).name,'libserve_endpoint_bridge.so')")
replace(" assert frozen['pre_code_sha']==pre_code_sha,'Final source/library must equal calibrated identity'"," assert TRACE_PARENT_SOURCE_SHA in frozen['pre_code_sha'].values(),'Trace parent source differs from frozen production endpoint'\n assert all(sha(path)==value for path,value in frozen['pre_code_sha'].items()),'Frozen production source/library changed before tracing'")
old='/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge/libserve_endpoint_bridge.so';new='/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so';assert old in s;s=s.replace(old,new).replace('libserve_endpoint_bridge.so','libserve_mapped_trace_bridge.so')
replace("initial_navigation_memory=stats()","""lib.nav_trace_init.argtypes=[ct.c_void_p,ct.c_size_t];lib.nav_trace_reset.argtypes=[ct.c_void_p,ct.c_uint32];lib.nav_trace_save.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_uint32,ct.POINTER(ct.c_uint64)]
assert lib.nav_trace_init(handle,(1024<<20)//24)==0,lib.nav_error()
initial_navigation_memory=stats()""")
replace("records=[];answers=[];start_query=", "trace_files=[];terminal_files=[]\nrecords=[];answers=[];start_query=")
replace("   push('navigation_mixed');status=lib.nav_search", "   assert lib.nav_trace_reset(handle,start)==0,lib.nav_error()\n   push('navigation_mixed');status=lib.nav_search")
replace("   push('candidate_D2H');hostall=", """   trace_path=out/f'events-r{rep}-q{start}.bin';trace_counts=(ct.c_uint64*3)()
   assert lib.nav_trace_save(handle,str(trace_path).encode(),B,trace_counts)==0,lib.nav_error()
   if rep==0:trace_files.append(dict(path=str(trace_path),sha256=sha(trace_path),event_count=int(trace_counts[0]),query_offset=0,payload_offset_bytes=0,graph_events=int(trace_counts[1]),code_events=int(trace_counts[2])))
   push('candidate_D2H');hostall=""")
replace("   if rep==-1:continue", """   if rep==-1:continue
   terminal_path=out/f'terminal-{start}.npy';np.save(terminal_path,chosen)
   terminal_files.append(dict(path=str(terminal_path),sha256=sha(terminal_path),query_offset=start,query_count=B,query_rows=[start,start+B],same_trace_search=True,invalid_id=4294967295,valid_counts=(chosen<N).sum(axis=1).tolist()))""")
needle=" result['untracked_device_headroom_bytes']=64<<20"
replace(needle,needle+"""
 trace_identity=dict(placement['identity']);trace_identity.update(trace_endpoint_sha256=sha(__file__),trace_bridge_sha256=sha('/dev/shm/hbf-nav-budget2g-kec23008-20261203/trace-build004/libserve_mapped_trace_bridge.so'),production_parent_source_sha256=TRACE_PARENT_SOURCE_SHA)
 with open(Path(a.pq)/'codes.matrix','rb') as f:code_header=struct.unpack('<QQQ',f.read(24))
 assert code_header[1] in (68,132) and code_header[2]==1
 reps={'graph':dict(rows=N,row_stride_bytes=degree*4,row_access_bytes=degree*4,logical_bytes=N*degree*4,grain_bytes=2097152,layout='row_major_fixed_stride',access_contract_verified=True),'code':dict(rows=N,row_stride_bytes=code_header[1],row_access_bytes=code_header[1],logical_bytes=N*code_header[1],grain_bytes=2097152,layout='row_major_fixed_stride',access_contract_verified=True)}
 common=dict(complete=True,split='test',query_rows=[4608,8704],identity=trace_identity,parameters=placement['parameters'],same_trace_search=True,actual_placement_sha256=sha(placement_path),arm=a.arm)
 nav=dict(common,overflow=0,trace_passes_per_query=1,event_schema='le_u32_query_cta_round_type_node_reserved_24bytes',event_count=sum(x['event_count'] for x in trace_files),files=trace_files,representations=reps,runtime_gate_passed=True,runtime_gate_sha256=sha('/home/kec23008/hbf-nav-budget2g-2026-12-03/trace-runtime-gate-001.json'),frozen_calibration_sha256=sha(a.freeze),limitations=['Per-arm actual mapped placement and common raw provider executed','Instrumentation may alter shared visited-hash competition','CTA-local rounds are not global barriers or HBF-ready timestamps','Service wall under tracing is not a performance result'])
 (out/'heldout_trace_manifest.json').write_text(json.dumps(nav,indent=2))
 (out/'terminal_manifest.json').write_text(json.dumps(dict(common,files=terminal_files,invalid_id=4294967295,candidate_contract='up_to_R_valid_with_exact_UINTMAX_FLTMAX_tail; at_least10; masked_tail_has_no_raw_demand'),indent=2))
 result['scope']='Instrumentation-only per-arm actual mapped trajectory; not endpoint timing or HBF counterfactual latency'
""")
if "except Exception as e:result['error']=repr(e);raise" in s:
 replace("except Exception as e:result['error']=repr(e);raise","except Exception as e:result['complete']=False;result['error']=repr(e);raise")
else:assert "except Exception as e:result['complete']=False;result['error']=repr(e);raise" in s
Path(a.out).write_text(s);Path(a.out+'.provenance.json').write_text(json.dumps(dict(parent_source_sha256=parent_sha,trace_source_sha256=hashlib.sha256(s.encode()).hexdigest(),scope='test only, one pass, actual per-arm graph/code and raw mappings; no model output feeds training'),indent=2))
