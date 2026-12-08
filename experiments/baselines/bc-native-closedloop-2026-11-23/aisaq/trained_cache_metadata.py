from pathlib import Path
import sys
for arg in sys.argv[1:]:
 root=Path(arg)
 p=root/'src/pq_flash_index.cpp';s=p.read_text()
 a='''    this->_count_visited_nodes = false;

    diskann::aligned_free(samples);'''
 b='''    this->_count_visited_nodes = false;
    const auto bc_positive = std::count_if(this->_node_visit_counter.begin(), this->_node_visit_counter.end(),
                                         [](const std::pair<uint32_t, uint32_t> &x) { return x.second > 0; });
    diskann::cout << "BC cache training distinct visited nodes=" << bc_positive << std::endl;

    diskann::aligned_free(samples);'''
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
 p=root/'apps/search_disk_index.cpp';s=p.read_text()
 a='''            _pFlashIndex->generate_cache_list_from_sample_queries(bc_train, Lvec[0], beamwidth,
                                                                num_nodes_to_cache, num_threads, node_list,
                                                                &aisaq_search_config);'''
 b='''            const auto bc_train_start = std::chrono::steady_clock::now();
'''+a+'''
            const auto bc_train_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - bc_train_start).count();
            diskann::cout << "BC cache training ns=" << bc_train_ns << std::endl;'''
 assert s.count(a)==1;s=s.replace(a,b);p.write_text(s)
