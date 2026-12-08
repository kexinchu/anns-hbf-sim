"""Same minimal wrapper timer/export in control and instrumented drivers."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'apps/search_disk_index.cpp';s=p.read_text()
def edit(old,new):
 global s
 assert s.count(old)==1,(old[:70],s.count(old));s=s.replace(old,new)
edit('''        auto s = std::chrono::high_resolution_clock::now();''','''        std::vector<uint64_t> bc_wrapper_ns(query_num);
        auto s = std::chrono::high_resolution_clock::now();''')
edit('''        for (int64_t i = 0; i < (int64_t)query_num; i++)
        {''','''        for (int64_t i = 0; i < (int64_t)query_num; i++)
        {
            const auto bc_query_start=std::chrono::steady_clock::now();''')
edit('''        }
        auto e = std::chrono::high_resolution_clock::now();''','''            bc_wrapper_ns[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-bc_query_start).count();
        }
        auto e = std::chrono::high_resolution_clock::now();''')
edit('        delete[] stats;',r'''        std::ofstream wrapper(result_output_prefix + "_" + std::to_string(L) + "_wrapper.csv");
        wrapper << "query_row,wrapper_ns,native_us,io_us,cpu_us,n_ios,native_hops,n_cmps,n_cache_hits\n";
        wrapper << std::setprecision(17);
        for (uint64_t qi=0;qi<query_num;++qi) {
            const auto &x=stats[qi];
            wrapper << qi << ',' << bc_wrapper_ns[qi] << ',' << x.total_us << ',' << x.io_us << ',' << x.cpu_us << ',' << x.n_ios << ',' << x.n_hops << ',' << x.n_cmps << ',' << x.n_cache_hits << '\n';
        }
        std::ofstream driver(result_output_prefix + "_" + std::to_string(L) + "_driver.json");
        driver << std::setprecision(17) << "{\"queries\":" << query_num << ",\"seconds\":" << diff.count() << ",\"qps\":" << qps << ",\"native_recall_percent\":" << recall << "}\n";
        delete[] stats;''')
p.write_text(s)
