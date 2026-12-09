"""Same optional held-out-independent cache warmup in control and metrics drivers."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'apps/search_disk_index.cpp';s=p.read_text()
def replace(old,new,count=1):
 global s
 assert s.count(old)==count,(old[:70],s.count(old))
 s=s.replace(old,new)
replace('    std::string warmup_query_file = index_path_prefix + "_sample_data.bin";',
'''    std::string warmup_query_file = index_path_prefix + "_sample_data.bin";
    const char *bc_warmup_path = std::getenv("BC_WARMUP_FILE");
    const bool bc_warmup_enabled = bc_warmup_path && *bc_warmup_path;
    if (bc_warmup_enabled) {
        warmup_query_file = bc_warmup_path;
        if (!file_exists(warmup_query_file) || beamwidth == 0 || Lvec.size() != 1)
            throw std::runtime_error("BC warmup requires existing file, explicit W, and one L per process");
    }''')
replace('    uint64_t warmup_L = 20;','    uint64_t warmup_L = bc_warmup_enabled ? Lvec.front() : 20;')
replace('    if (WARMUP)\n    {','    if (WARMUP || bc_warmup_enabled)\n    {')
replace('        std::vector<uint64_t> warmup_result_ids_64(warmup_num, 0);\n        std::vector<float> warmup_result_dists(warmup_num, 0);',
'''        if (warmup_dim != query_dim) throw std::runtime_error("Warmup dimension mismatch");
        const uint32_t warmup_k = bc_warmup_enabled ? recall_at : 1;
        std::vector<uint64_t> warmup_result_ids_64(warmup_num * warmup_k, 0);
        std::vector<float> warmup_result_dists(warmup_num * warmup_k, 0);''')
replace('''            _pFlashIndex->cached_beam_search(warmup + (i * warmup_aligned_dim), 1, warmup_L,
                                             warmup_result_ids_64.data() + (i * 1),
                                             warmup_result_dists.data() + (i * 1), 4);''',
'''            _pFlashIndex->cached_beam_search(warmup + (i * warmup_aligned_dim), warmup_k, warmup_L,
                                             warmup_result_ids_64.data() + (i * warmup_k),
                                             warmup_result_dists.data() + (i * warmup_k),
                                             bc_warmup_enabled ? beamwidth : 4,
                                             use_reorder_data, nullptr, &aisaq_search_config);''')
replace('        diskann::cout << "..done" << std::endl;\n    }',
'''        diskann::cout << "..done" << std::endl;
        if (bc_warmup_enabled) {
            diskann::aligned_free(warmup);
            warmup = nullptr;
        }
    }''')
p.write_text(s)
print('optional same-policy warmup installed')
