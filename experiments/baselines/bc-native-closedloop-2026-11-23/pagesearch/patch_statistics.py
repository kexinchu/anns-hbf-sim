#!/usr/bin/env python3
"""Add after-timed-loop statistics export; no search decisions changed."""
from pathlib import Path
import sys

repo = Path(sys.argv[1])
path = repo / 'tests/search_disk_index.cpp'
text = path.read_text()
assert 'BC_STATS_PREFIX' not in text
text = text.replace('#include <atomic>', '#include <atomic>\n#include <cstdlib>\n#include <fstream>')
anchor = '    delete[] stats;'
assert text.count(anchor) == 1
addition = r'''
    // Measurement export occurs strictly after the native timed query loop.
    // All fields below are existing native QueryStats; n_hops is nonempty
    // frontier I/O batches, not an algorithm-independent dependency depth.
    if (const char* bc_prefix = std::getenv("BC_STATS_PREFIX")) {
      const std::string bc_base = std::string(bc_prefix) + "_L" + std::to_string(L);
      std::ofstream bc_csv(bc_base + ".csv");
      if (!bc_csv) throw std::runtime_error("Cannot open BC statistics output");
      bc_csv << "query_local_id,total_us,n_4k,n_ios,nonempty_io_batches,n_cmps,n_cache_hits,native_io_us,native_cpu_us\n";
      bc_csv << std::setprecision(12);
      for (size_t bc_i=0; bc_i<query_num; ++bc_i) {
        const auto& bc_s = stats[bc_i];
        bc_csv << bc_i << ',' << bc_s.total_us << ',' << bc_s.n_4k << ','
               << bc_s.n_ios << ',' << bc_s.n_hops << ',' << bc_s.n_cmps << ','
               << bc_s.n_cache_hits << ',' << bc_s.io_us << ',' << bc_s.cpu_us << '\n';
      }
      std::ofstream bc_meta(bc_base + ".json");
      if (!bc_meta) throw std::runtime_error("Cannot open BC metadata output");
      bc_meta << std::setprecision(17)
              << "{\"queries\":" << query_num << ",\"search_L\":" << L
              << ",\"threads\":" << num_threads << ",\"max_beamwidth\":" << optimized_beamwidth
              << ",\"mem_L\":" << mem_L << ",\"cache_nodes\":" << num_nodes_to_cache
              << ",\"page_search\":" << (use_page_search ? "true" : "false")
              << ",\"use_ratio\":" << use_ratio
              << ",\"loop_wall_seconds\":" << diff.count()
              << ",\"loop_qps\":" << query_num / diff.count()
              << ",\"load_rss_mib_floor\":" << load_mem << ",\"cache_rss_mib_floor\":" << cache_mem
              << ",\"native_peak_rss_mib_floor\":" << getProcessPeakRSS()
              << ",\"native_recall_percent\":" << recall
              << ",\"native_io_cpu_timers_valid\":" << (use_page_search ? "false" : "true")
              << ",\"stats_export_outside_timed_loop\":true}\n";
    }
'''
path.write_text(text.replace(anchor, addition + anchor))

# This native asynchronous helper is used only by 4KiB page-search requests.
# Reject negative/short reads rather than accepting only the completion count.
reader = repo / 'src/linux_aligned_file_reader.cpp'
rtext = reader.read_text()
anchor = '''  int n_ops = read_reqs.size();
  std::vector<iocb_t *>    cbs(n_ops, nullptr);'''
assert rtext.count(anchor) == 1
rtext = rtext.replace(anchor, '''  int n_ops = read_reqs.size();
  for (const auto& req : read_reqs) {
    if (req.len != 4096) throw std::runtime_error("BC checked async page path requires 4096B requests");
  }
  std::vector<iocb_t *>    cbs(n_ops, nullptr);''')
anchor = '''    std::cerr << "io_getevents() failed; returned " << ret;
    exit(-1);
  }
}'''
assert rtext.count(anchor) == 1
rtext = rtext.replace(anchor, '''    std::cerr << "io_getevents() failed; returned " << ret;
    exit(-1);
  }
  for (const auto& event : evts) {
    if (event.res != 4096 || event.res2 != 0) {
      std::cerr << "BC async page short/error completion: " << event.res << ", " << event.res2 << std::endl;
      exit(-1);
    }
  }
}''')
reader.write_text(rtext)
print('Patched post-loop statistics export and existing async-page completion checks.')
