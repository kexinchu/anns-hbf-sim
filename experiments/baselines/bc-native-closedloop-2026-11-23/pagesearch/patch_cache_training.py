#!/usr/bin/env python3
"""Correct page-frontier frequency accounting; preserve upstream snapshots."""
import difflib,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'cachefix';out.mkdir(exist_ok=True)
old='''            auto &cnt = this->node_visit_counter[retset[marker].id].second;
            ++cnt;'''
new='''            // Count the requested frontier nodes, not the cursor after selection.
            for (const auto frontier_id : frontier) {
              ++this->node_visit_counter.at(frontier_id).second;
            }'''
anchor='''    this->count_visited_nodes = false;

    diskann::aligned_free(samples);'''
audit='''    this->count_visited_nodes = false;
    // Optional training-only evidence; disabled in ordinary benchmark runs.
    if (const char* audit_file = std::getenv("BC_CACHE_AUDIT_FILE")) {
      std::ofstream audit(audit_file);
      if (!audit) throw std::runtime_error("Cannot open BC_CACHE_AUDIT_FILE");
      audit << "rank,node_id,visits,selected\\n";
      for (size_t rank = 0; rank < node_visit_counter.size(); ++rank) {
        const auto& entry = node_visit_counter[rank];
        if (entry.second || rank < num_nodes_to_cache)
          audit << rank << "," << entry.first << "," << entry.second << ","
                << (rank < num_nodes_to_cache) << "\\n";
      }
    }

    diskann::aligned_free(samples);'''
for method in ['starling','octopus']:
    patches=[]
    for relative,needle,replacement,expected in [('src/page_search.cpp',old,new,3),('src/pq_flash_index.cpp',anchor,audit,1)]:
        path=root/method/relative;before=path.read_text();assert before.count(needle)==expected,(method,relative)
        backup=out/f'{method}-{Path(relative).name}.upstream';assert not backup.exists();backup.write_text(before)
        after=before.replace(needle,replacement);path.write_text(after)
        patches.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+relative,tofile='b/'+relative))
    (out/f'{method}-cachefix.patch').write_text(''.join(patches))
