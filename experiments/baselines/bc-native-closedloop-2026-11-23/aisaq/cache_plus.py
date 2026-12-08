from pathlib import Path
import sys
for arg in sys.argv[1:]:
 root=Path(arg)
 p=root/'src/pq_flash_index.cpp';s=p.read_text()
 a='''    uint64_t tenp_nodes = (uint64_t)(std::round(this->_num_points * 0.1));'''
 b='''    const char *bc_uncap = std::getenv("BC_CACHE_UNCAP_BFS");
    const bool bc_uncapped_bfs = bc_uncap && std::string(bc_uncap) == "1";
    uint64_t tenp_nodes = bc_uncapped_bfs ? this->_num_points : (uint64_t)(std::round(this->_num_points * 0.1));
    if (bc_uncapped_bfs) diskann::cout << "BC BFS cap explicitly raised to index size=" << this->_num_points << std::endl;'''
 assert s.count(a)==1;s=s.replace(a,b)
 a='''    diskann::cout << "BC cache training distinct visited nodes=" << bc_positive << std::endl;'''
 b=a+'''
    const char *bc_hybrid = std::getenv("BC_CACHE_HYBRID");
    if (bc_hybrid && std::string(bc_hybrid) == "1") {
        node_list.resize(std::min(node_list.size(), static_cast<size_t>(bc_positive)));
        diskann::cout << "BC hybrid positive cached nodes=" << node_list.size() << std::endl;
    }'''
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
 p=root/'apps/search_disk_index.cpp';s=p.read_text()
 s='#include <unordered_set>\n'+s
 a='''            diskann::cout << "BC cache training ns=" << bc_train_ns << std::endl;'''
 b=a+'''
            const char *bc_hybrid = std::getenv("BC_CACHE_HYBRID");
            if (bc_hybrid && std::string(bc_hybrid) == "1") {
                const size_t bc_goal = std::min(static_cast<size_t>(num_nodes_to_cache),
                                                static_cast<size_t>(_pFlashIndex->get_num_points()));
                std::vector<uint32_t> bc_bfs;
                _pFlashIndex->cache_bfs_levels(std::min(bc_goal + node_list.size(),
                                                        static_cast<size_t>(_pFlashIndex->get_num_points())), bc_bfs);
                std::unordered_set<uint32_t> bc_seen(node_list.begin(), node_list.end());
                for (uint32_t bc_id : bc_bfs) {
                    if (node_list.size() == bc_goal) break;
                    if (bc_seen.insert(bc_id).second) node_list.push_back(bc_id);
                }
                if (node_list.size() != bc_goal) throw std::runtime_error("BC hybrid BFS fill did not reach target");
            }'''
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
