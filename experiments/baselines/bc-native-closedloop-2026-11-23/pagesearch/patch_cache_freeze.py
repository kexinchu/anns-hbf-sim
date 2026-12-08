#!/usr/bin/env python3
"""Add optional frozen native cache-list import/export and build-only mode."""
import difflib,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'cachefreeze';out.mkdir(exist_ok=True)
needle='''    _pFlashIndex->generate_cache_list_from_sample_queries(
        warmup_query_file, 15, 6, num_nodes_to_cache, num_threads, node_list, use_page_search, mem_L);
    _pFlashIndex->load_cache_list(node_list);'''
replacement='''    if (const char* input = std::getenv("BC_CACHE_IDS_IN")) {
      std::ifstream in(input, std::ios::binary);
      uint32_t magic=0, available=0;
      in.read(reinterpret_cast<char*>(&magic),4);
      in.read(reinterpret_cast<char*>(&available),4);
      if (!in || magic!=0x31434342 || available<num_nodes_to_cache ||
          available>_pFlashIndex->bc_num_points())
        throw std::runtime_error("Invalid frozen cache header/count");
      node_list.resize(num_nodes_to_cache);
      in.read(reinterpret_cast<char*>(node_list.data()),4*node_list.size());
      if (!in) throw std::runtime_error("Truncated frozen cache IDs");
      std::vector<uint32_t> sorted_ids=node_list;
      std::sort(sorted_ids.begin(),sorted_ids.end());
      if (sorted_ids.back()>=_pFlashIndex->bc_num_points() ||
          std::adjacent_find(sorted_ids.begin(),sorted_ids.end())!=sorted_ids.end())
        throw std::runtime_error("Duplicate or out-of-range frozen cache ID");
    } else {
      _pFlashIndex->generate_cache_list_from_sample_queries(
          warmup_query_file, 15, 6, num_nodes_to_cache, num_threads, node_list, use_page_search, mem_L);
    }
    if (const char* output = std::getenv("BC_CACHE_IDS_OUT")) {
      std::ofstream cache_out(output,std::ios::binary);
      const uint32_t magic=0x31434342, count=node_list.size();
      cache_out.write(reinterpret_cast<const char*>(&magic),4);
      cache_out.write(reinterpret_cast<const char*>(&count),4);
      cache_out.write(reinterpret_cast<const char*>(node_list.data()),4*node_list.size());
      if (!cache_out) throw std::runtime_error("Cannot write frozen cache IDs");
    }
    if (std::getenv("BC_CACHE_TRAIN_ONLY")) {
      if (!std::getenv("BC_CACHE_IDS_OUT"))
        throw std::runtime_error("Build-only requires BC_CACHE_IDS_OUT");
      return 0;
    }
    _pFlashIndex->load_cache_list(node_list);'''
for method in ['starling','octopus']:
    patches=[]
    for rel,old,new in [('tests/search_disk_index.cpp',needle,replacement),
      ('include/pq_flash_index.h','   protected:','    _u64 bc_num_points() const { return num_points; }\n\n   protected:')]:
        path=root/method/rel;before=path.read_text();assert before.count(old)==1,(method,rel)
        (out/f'{method}-{Path(rel).name}.cachefix-v1').write_text(before)
        after=before.replace(old,new);path.write_text(after)
        patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel))
    (out/f'{method}-cachefreeze.patch').write_text(''.join(patches))
