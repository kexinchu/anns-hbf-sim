"""Source-only frontier and pivot validation patch; run by make_overlay.py."""
from pathlib import Path
P=Path(__file__).resolve().parent
def replace(path,old,new):
 s=path.read_text()
 if new in s:return
 assert s.count(old)==1,(path,old,s.count(old))
 path.write_text(s.replace(old,new))
replace(P/"overlay"/'impl/hyd_search_v2.cuh','if (!flag && id > mv && ((tmp_id & 0x80000000u) == 0))','if (i < sz && !flag && id > mv && ((tmp_id & 0x80000000u) == 0))')
replace(P/"overlay"/'impl/hyd_search_v2.cuh','if (id >= ef_search) {','if (id >= min(sz - count, ef_search)) {')
replace(P/"overlay"/'hyd_task_runner.cu','#include <numeric>','#include <numeric>\n#include <stdexcept>')
replace(P/"overlay"/'hyd_task_runner.cu','          fprintf(stderr, "??? %d\\n", request[j]);\n          throw;','          fprintf(stderr, "invalid_navigation_request state=%d round=%d context=%d query_local=%d pivot=%d node=%d num_data=%d\\n", int(state),round,cid,query_base_+j,nav_graph!=nullptr,request[j],num_data);\n          throw std::runtime_error("invalid navigation request; see stage diagnostics");')
replace(P/"overlay"/'hyd_task_runner.cu','            nav_graph->translate(request, qcnt);\n','            for(int j=0;j<qcnt;j++){\n              if(request[j]<0||request[j]>=nav_graph->num_node){\n                fprintf(stderr,"invalid_pivot_local_entry state=%d round=%d context=%d query_local=%d entry=%d pivot_nodes=%d\\n",int(state),round,cid,query_base_+j,request[j],nav_graph->num_node);\n                throw std::runtime_error("pivot kernel returned out-of-range local entry");\n              }\n              if(getenv("BC_DEBUG_ENTRY"))fprintf(stderr,"pivot_local_entry context=%d query_local=%d entry=%d\\n",cid,query_base_+j,request[j]);\n            }\n            nav_graph->translate(request, qcnt);\n            for(int j=0;j<qcnt;j++){\n              if(request[j]<0||request[j]>=num_data){\n                fprintf(stderr,"invalid_pivot_global_entry context=%d query_local=%d entry=%d num_data=%d\\n",cid,query_base_+j,request[j],num_data);\n                throw std::runtime_error("pivot mapping returned out-of-range global entry");\n              }\n              if(getenv("BC_DEBUG_ENTRY"))fprintf(stderr,"pivot_global_entry context=%d query_local=%d entry=%d\\n",cid,query_base_+j,request[j]);\n            }\n')
s=(P/'base/nav_graph.cu').read_text()
s=s.replace('#include <algorithm>','#include <algorithm>\n#include <stdexcept>')
s=s.replace('      assert(fscanf(f, "%d", &x) == 1);','      if(fscanf(f, "%d", &x)!=1 || x<0) throw std::runtime_error("invalid pivot mapping file");')
s=s.replace('      entry[i] = mapping[entry[i]];','      if(entry[i]<0 || size_t(entry[i])>=mapping.size()) throw std::runtime_error("pivot local entry outside mapping");\n      entry[i] = mapping[entry[i]];')
(P/'overlay/nav_graph.cu').write_text(s)
