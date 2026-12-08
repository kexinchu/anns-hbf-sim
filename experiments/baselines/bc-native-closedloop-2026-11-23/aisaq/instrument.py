"""Add measurement-only counters to pinned AiSAQ; refuse unexpected source.
Counters measure native requests/barriers, not NAND senses or universal DAG depth.
"""
from pathlib import Path
import sys
root=Path(sys.argv[1])
def edit(name,old,new,count=1):
 p=root/name;s=p.read_text(encoding='utf-8-sig')
 assert s.count(old)==count,(name,old[:70],s.count(old),count)
 p.write_text(s.replace(old,new))

edit('include/percentile_stats.h','    unsigned n_hops = 0;       // # search hops',
'''    unsigned n_hops = 0;       // # search hops
    // BC: additive native counters, never used by search decisions.
    uint64_t bc_graph_bytes = 0, bc_pq_bytes = 0;
    uint64_t bc_graph_stages = 0, bc_pq_stages = 0, bc_iterations = 0;
    uint64_t bc_pq_ios = 0, bc_graph_ios = 0;''')
edit('include/aisaq_pq_reader.h','namespace diskann {','namespace diskann {\nextern thread_local uint64_t bc_last_pq_read_bytes;')
edit('src/aisaq_pq_reader.cpp','namespace diskann\n{','namespace diskann\n{\nthread_local uint64_t bc_last_pq_read_bytes = 0;')
edit('src/aisaq_pq_reader.cpp','    io_count = 0;','    io_count = 0;\n    bc_last_pq_read_bytes = 0;',2)
edit('src/aisaq_pq_reader.cpp','            io_count++;','            io_count++;\n            bc_last_pq_read_bytes += uint64_t(read_sector_count) * SECTOR_SIZE;',2)
edit('src/pq_flash_index.cpp','            stats->n_ios += io_count;',
'''            stats->n_ios += io_count;
            stats->bc_pq_ios += io_count;
            stats->bc_pq_bytes += bc_last_pq_read_bytes;
            stats->bc_pq_stages += (io_count > 0);''')
edit('src/pq_flash_index.cpp','''    while (retset.has_unexpanded_node() && num_ios < io_limit)
    {''','''    while (retset.has_unexpanded_node() && num_ios < io_limit)
    {
        if (stats) ++stats->bc_iterations;''')
edit('src/pq_flash_index.cpp','''    while (retset.has_unexpanded_node() && num_ios < io_limit) {''','''    while (retset.has_unexpanded_node() && num_ios < io_limit) {
        if (stats) ++stats->bc_iterations;''')
for req,n in [('frontier_read_reqs',2),('vec_read_reqs',2)]:
 old=f'            reader->read({req}, ctx); // synchronous IO linux' if req=='frontier_read_reqs' else f'        reader->read({req}, ctx); // synchronous IO linux'
 indent='            ' if req=='frontier_read_reqs' else '        '
 new=indent+f'''if (stats && !{req}.empty()) {{
{indent}    ++stats->bc_graph_stages;
{indent}    stats->bc_graph_ios += {req}.size();
{indent}    for (const auto &r : {req}) stats->bc_graph_bytes += r.len;
{indent}}}\n'''+old
 edit('src/pq_flash_index.cpp',old,new,n)

edit('apps/search_disk_index.cpp','        delete[] stats;',r'''        // Write outside the timed query interval; no per-request logging.
        std::ofstream bc_out(result_output_prefix + "_" + std::to_string(L) + "_bcstats.csv");
        bc_out << "query_row,L,W,total_us,io_us,cpu_us,n_ios,n_cmps,n_cache_hits,native_hops,graph_stages,pq_stages,iterations,graph_ios,pq_ios,graph_bytes,pq_bytes\n";
        bc_out << std::setprecision(17);
        for (uint64_t qi=0; qi<query_num; ++qi) {
            const auto &x=stats[qi];
            bc_out << qi << ',' << L << ',' << optimized_beamwidth << ',' << x.total_us << ',' << x.io_us << ',' << x.cpu_us << ',' << x.n_ios << ',' << x.n_cmps << ',' << x.n_cache_hits << ',' << x.n_hops << ',' << x.bc_graph_stages << ',' << x.bc_pq_stages << ',' << x.bc_iterations << ',' << x.bc_graph_ios << ',' << x.bc_pq_ios << ',' << x.bc_graph_bytes << ',' << x.bc_pq_bytes << '\n';
        }
        bc_out.close();
        std::ofstream bc_wall(result_output_prefix + "_" + std::to_string(L) + "_bcwall.json");
        bc_wall << std::setprecision(17) << "{\"queries\":" << query_num << ",\"seconds\":" << diff.count() << ",\"qps\":" << qps << ",\"recall_percent\":" << recall << "}\n";
        delete[] stats;''')
print('measurement patch applied')
