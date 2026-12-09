from pathlib import Path
import sys
for arg in sys.argv[1:]:
 p=Path(arg)/'apps/search_disk_index.cpp';s=p.read_text()
 start=s.index('    /* load pq cache */')
 end=s.index('    omp_set_num_threads(num_threads);',start)
 block=s[start:end]
 replacement='''    if (!bc_init_before_training && bc_initialize_aisaq() != 0) return -1;

'''
 s=s[:start]+replacement+s[end:]
 marker='    if (num_nodes_to_cache > 0) {'
 init='''    // Sample-driven node-cache selection calls native search, so its AiSAQ
    // reader contexts and medoid PQ data must already exist. Default BFS keeps
    // the upstream initialization order; both routes initialize exactly once.
    auto bc_initialize_aisaq = [&]() -> int {
'''+block+'''        return 0;
    };
    const char *bc_train_init = std::getenv("BC_CACHE_TRAIN_FILE");
    const bool bc_init_before_training = aisaq_search_config.aisaq && num_nodes_to_cache > 0 &&
                                         bc_train_init && *bc_train_init;
    if (bc_init_before_training && bc_initialize_aisaq() != 0) return -1;

'''
 assert s.count(marker)==1;s=s.replace(marker,init+marker);p.write_text(s)
