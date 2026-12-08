"""Prepare a separate trace ABI bridge from audited serving source; no compile/run."""
from pathlib import Path
import argparse,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args()
s=Path(a.source).read_text();sha=hashlib.sha256(s.encode()).hexdigest()
assert 'hbf_trace_state' not in s
s='#include <trace_capture.cuh>\n#include <fstream>\n'+s
s=s.replace('struct State{','using TS=n::cagra::detail::hbf_trace_state;\nusing TE=n::cagra::detail::hbf_trace_event;\nstruct State{\n std::unique_ptr<raft::device_matrix<TS,int64_t>> trace;TE* trace_host=nullptr;size_t trace_capacity=0;uint32_t trace_qbase=0;')
needle='auto&s=*(State*)handle;n::cagra::search_params p;'
assert s.count(needle)==1
s=s.replace(needle,needle+'if(s.trace){if(algo!=0||width<1)throw std::runtime_error("trace requires MULTI_CTA positive width");p.hbf_trace_state=s.trace->data_handle();p.hbf_trace_query_base=0;}')
pos=s.index('void nav_destroy(')
api=r'''
int nav_trace_init(void*handle,size_t capacity){try{
 auto&s=*(State*)handle;if(s.trace||!capacity)throw std::runtime_error("trace initialize once with positive capacity");
 if(capacity>SIZE_MAX/sizeof(TE))throw std::runtime_error("trace size overflow");
 s.resource.reserve_external_host(capacity*sizeof(TE));
 ck(cudaHostAlloc((void**)&s.trace_host,capacity*sizeof(TE),cudaHostAllocMapped));
 s.trace_capacity=capacity;s.trace=std::make_unique<raft::device_matrix<TS,int64_t>>(raft::make_device_matrix<TS,int64_t>(s.res,1,1));
 return 0;}catch(std::exception const&e){error=e.what();return -1;}}
int nav_trace_reset(void*handle,uint32_t query_base){try{
 auto&s=*(State*)handle;if(!s.trace)throw std::runtime_error("trace not initialized");ck(cudaDeviceSynchronize());
 void*device_events=nullptr;ck(cudaHostGetDevicePointer(&device_events,s.trace_host,0));
 TS state{(TE*)device_events,s.trace_capacity,0,0,query_base};s.trace_qbase=query_base;
 ck(cudaMemcpy(s.trace->data_handle(),&state,sizeof(state),cudaMemcpyHostToDevice));return 0;
 }catch(std::exception const&e){error=e.what();return -1;}}
int nav_trace_save(void*handle,const char*path,uint32_t batch,uint64_t*out){try{
 auto&s=*(State*)handle;ck(cudaDeviceSynchronize());TS state;
 ck(cudaMemcpy(&state,s.trace->data_handle(),sizeof(state),cudaMemcpyDeviceToHost));
 if(state.overflow||state.count>s.trace_capacity)throw std::runtime_error("trace overflow rejects whole batch");
 if(access(path,F_OK)==0)throw std::runtime_error("trace output must be fresh");
 std::vector<bool> graph_queries(batch,false),code_queries(batch,false);
 size_t graphs=0,codes=0;for(size_t i=0;i<state.count;i++){auto&e=s.trace_host[i];
 if(e.query<s.trace_qbase||e.query>=s.trace_qbase+batch||e.node>=s.rows||(e.type!=1&&e.type!=2)||(e.type==1&&e.round==0))throw std::runtime_error("trace event identity/range invalid");
 graphs+=e.type==1;codes+=e.type==2;if(e.type==1)graph_queries[e.query-s.trace_qbase]=true;else code_queries[e.query-s.trace_qbase]=true;}
 for(uint32_t q=0;q<batch;q++)if(!graph_queries[q]||!code_queries[q])throw std::runtime_error("trace per-query coverage missing");
 if(!graphs||!codes)throw std::runtime_error("empty trace event family");
 std::ofstream f(path,std::ios::binary);f.write((char*)s.trace_host,state.count*sizeof(TE));if(!f)throw std::runtime_error("trace output failure");
 out[0]=state.count;out[1]=graphs;out[2]=codes;return 0;
 }catch(std::exception const&e){error=e.what();return -1;}}
'''
s=s[:pos]+api+s[pos:]
Path(a.out).write_text(s);Path(a.out+'.source.json').write_text(json.dumps(dict(serving_source_sha256=sha,trace_bridge_sha256=hashlib.sha256(s.encode()).hexdigest(),scope='one-shot trace only; pinned storage retained until process exit; not production timing'),indent=2))
