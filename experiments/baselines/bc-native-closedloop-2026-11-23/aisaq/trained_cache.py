#!/usr/bin/env python3
"""Add opt-in official sample-query cache selection; retain default BFS path."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
p=root/'include/pq_flash_index.h';s=p.read_text()
start=s.index('#ifdef EXEC_ENV_OLS',s.index('aisaq_pq_cache_lookup'))
end=s.index('    DISKANN_DLLEXPORT void cache_bfs_levels',start)
a=s[start:end]
a=a.replace('std::vector<uint32_t> &node_list);','std::vector<uint32_t> &node_list,\n                                                                   const struct aisaq_search_config *bc_config = nullptr);')
assert a.count('bc_config = nullptr')==2
s=s[:start]+a+s[end:];p.write_text(s)
p=root/'src/pq_flash_index.cpp';s=p.read_text()
start=s.index('#ifdef EXEC_ENV_OLS\ntemplate <typename T, typename LabelT>\nvoid PQFlashIndex<T, LabelT>::generate_cache_list_from_sample_queries')
end=s.index('template <typename T, typename LabelT>\nvoid PQFlashIndex<T, LabelT>::cache_bfs_levels',start)
a=s[start:end]
a=a.replace('std::vector<uint32_t> &node_list)','std::vector<uint32_t> &node_list,\n                                                                      const struct aisaq_search_config *bc_config)')
assert a.count('const struct aisaq_search_config *bc_config)')==2
a=a.replace('beamwidth, filtered_search, label_for_search, false);','beamwidth, filtered_search, label_for_search, false, nullptr, bc_config);')
assert 'false, nullptr, bc_config);' in a
s=s[:start]+a+s[end:];p.write_text(s)
p=root/'apps/search_disk_index.cpp';s=p.read_text()
a='''        diskann::cout << "Caching " << num_nodes_to_cache << " nodes around medoid(s)" << std::endl;
        _pFlashIndex->cache_bfs_levels(num_nodes_to_cache, node_list);
        // if (num_nodes_to_cache > 0)
        //     _pFlashIndex->generate_cache_list_from_sample_queries(warmup_query_file, 15, 6, num_nodes_to_cache,
        //     num_threads, node_list);'''
b='''        const char *bc_train = std::getenv("BC_CACHE_TRAIN_FILE");
        if (bc_train && *bc_train) {
            if (!file_exists(bc_train) || beamwidth == 0 || Lvec.size() != 1)
                throw std::runtime_error("BC cache training requires existing file, explicit W, and one L");
            diskann::cout << "BC cache training via official sample-query selector: file=" << bc_train
                          << " L=" << Lvec[0] << " W=" << beamwidth << " requested_nodes=" << num_nodes_to_cache << std::endl;
            _pFlashIndex->generate_cache_list_from_sample_queries(bc_train, Lvec[0], beamwidth,
                                                                num_nodes_to_cache, num_threads, node_list,
                                                                &aisaq_search_config);
        } else {
            diskann::cout << "Caching " << num_nodes_to_cache << " nodes around medoid(s)" << std::endl;
            _pFlashIndex->cache_bfs_levels(num_nodes_to_cache, node_list);
        }
        diskann::cout << "BC selected cache nodes=" << node_list.size() << std::endl;
        const char *bc_cache_out = std::getenv("BC_CACHE_IDS_FILE");
        if (bc_cache_out && *bc_cache_out) {
            std::ofstream bc_out(bc_cache_out, std::ios::binary);
            const uint64_t bc_n = node_list.size();
            bc_out.write(reinterpret_cast<const char *>(&bc_n), sizeof(bc_n));
            bc_out.write(reinterpret_cast<const char *>(node_list.data()), node_list.size() * sizeof(uint32_t));
            if (!bc_out) throw std::runtime_error("BC cache node-list export failed");
        }'''
assert s.count(a)==1
s=s.replace(a,b);p.write_text(s)
