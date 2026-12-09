#!/usr/bin/env python3
"""Ordinary immutable 4KiB reader cache; search algorithm stays unchanged."""
import difflib,sys
from pathlib import Path
root=Path(sys.argv[1]);out=root/'pagecache';out.mkdir(exist_ok=True)
for method in ['starling','octopus']:
  patches=[]
  for rel in ['include/linux_aligned_file_reader.h','src/linux_aligned_file_reader.cpp','tests/search_disk_index.cpp']:
    p=root/method/rel;s=p.read_text();before=s
    if rel.endswith('.h'):
      s=s.replace('#include "aligned_file_reader.h"','#include "aligned_file_reader.h"\n#include <array>\n#include <unordered_map>')
      s=s.replace('  uint64_t     file_sz;','  std::vector<std::array<char,4096>> bc_cached_pages;\n  std::unordered_map<uint64_t,size_t> bc_page_index;\n  uint64_t     file_sz;')
      s=s.replace(' public:',' public:\n  static thread_local uint64_t bc_submitted, bc_completed, bc_hits, bc_miss_batches;',1)
    elif rel.endswith('linux_aligned_file_reader.cpp'):
      s='#include <fstream>\n#include <cstdlib>\n#include <sys/stat.h>\n'+s
      anchor='void LinuxAlignedFileReader::open(const std::string &fname) {'
      definitions='''thread_local uint64_t LinuxAlignedFileReader::bc_submitted=0;
thread_local uint64_t LinuxAlignedFileReader::bc_completed=0;
thread_local uint64_t LinuxAlignedFileReader::bc_hits=0;
thread_local uint64_t LinuxAlignedFileReader::bc_miss_batches=0;
'''
      s=s.replace(anchor,definitions+anchor)
      anchor='  std::cerr << "Opened file : " << fname << std::endl;'
      preload='''
  if (const char* page_file=std::getenv("BC_PAGE_CACHE_FILE")) {
    std::ifstream input(page_file,std::ios::binary);
    uint32_t magic=0,available=0;
    input.read(reinterpret_cast<char*>(&magic),4);
    input.read(reinterpret_cast<char*>(&available),4);
    const char* count_env=std::getenv("BC_PAGE_CACHE_PAGES");
    const uint64_t count=count_env?std::stoull(count_env):available;
    struct stat info;
    if (!input || magic!=0x31504342 || !count || count>available ||
        fstat(file_desc,&info) || available>uint64_t(info.st_size)/4096)
      throw std::runtime_error("Invalid static page-cache header/count");
    bc_cached_pages.resize(count);bc_page_index.reserve(count);
    void* aligned=nullptr;
    if(posix_memalign(&aligned,4096,4096)) throw std::bad_alloc();
    for(size_t i=0;i<count;++i) {
      uint64_t offset=0;input.read(reinterpret_cast<char*>(&offset),8);
      if(!input || offset<4096 || offset%4096 || offset+4096>uint64_t(info.st_size) ||
         !bc_page_index.emplace(offset,i).second)
        throw std::runtime_error("Invalid/duplicate static page offset");
      if(pread(file_desc,aligned,4096,offset)!=4096)
        throw std::runtime_error("Static page cache preload short/error read");
      std::memcpy(bc_cached_pages[i].data(),aligned,4096);
    }
    free(aligned);
    diskann::cout << "BC static page cache loaded: " << count << " pages" << std::endl;
  }
'''
      s=s.replace(anchor,anchor+preload)
      start=s.index('int LinuxAlignedFileReader::submit_reqs(');end=s.index('void LinuxAlignedFileReader::get_events',start)
      f=s[start:end]
      anchor='  int n_ops = read_reqs.size();'
      replacement='''  std::vector<AlignedRead> misses;
  if(!bc_page_index.empty()) misses.reserve(read_reqs.size());
  if(!bc_page_index.empty()) for(const auto& req:read_reqs) {
    if(req.len!=4096) throw std::runtime_error("Static cache requires 4096B reads");
    const auto hit=bc_page_index.find(req.offset);
    if(hit==bc_page_index.end()) misses.push_back(req);
    else {
      std::memcpy(req.buf,bc_cached_pages[hit->second].data(),4096);
      ++bc_hits;
    }
  }
  const auto& effective=bc_page_index.empty()?read_reqs:misses;
  const int n_ops=effective.size();
  if(!n_ops) return 0;
  bc_submitted+=n_ops;++bc_miss_batches;'''
      assert f.count(anchor)==1;f=f.replace(anchor,replacement)
      f=f.replace('read_reqs[j].','effective[j].');s=s[:start]+f+s[end:]
      anchor='void LinuxAlignedFileReader::get_events(IOContext& ctx, int n_ops) {'
      s=s.replace(anchor,anchor+'\n  if(!n_ops) return;')
      anchor='  for (const auto& event : evts) {'
      s=s.replace(anchor,'  bc_completed+=n_ops;\n'+anchor)
    else:
      anchor='    std::vector<double> bc_wrapper_us(query_num);'
      s=s.replace(anchor,anchor+'\n    std::vector<uint64_t> bc_physical(query_num),bc_completed(query_num),bc_hits(query_num),bc_batches(query_num);')
      anchor='const auto bc_begin=std::chrono::steady_clock::now();'
      s=s.replace(anchor,'''const auto bc_before_sub=LinuxAlignedFileReader::bc_submitted;
          const auto bc_before_done=LinuxAlignedFileReader::bc_completed;
          const auto bc_before_hits=LinuxAlignedFileReader::bc_hits;
          const auto bc_before_batches=LinuxAlignedFileReader::bc_miss_batches;
          '''+anchor)
      anchor='bc_wrapper_us[i]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-bc_begin).count();'
      s=s.replace(anchor,anchor+'''
          bc_physical[i]=LinuxAlignedFileReader::bc_submitted-bc_before_sub;
          bc_completed[i]=LinuxAlignedFileReader::bc_completed-bc_before_done;
          bc_hits[i]=LinuxAlignedFileReader::bc_hits-bc_before_hits;
          bc_batches[i]=LinuxAlignedFileReader::bc_miss_batches-bc_before_batches;''')
      s=s.replace('query_local_id,wrapper_us,total_us','query_local_id,physical_pages,completed_pages,page_cache_hits,physical_io_batches,wrapper_us,total_us')
      s=s.replace("bc_csv << bc_i << ',' << bc_wrapper_us[bc_i]", "bc_csv << bc_i << ',' << bc_physical[bc_i] << ',' << bc_completed[bc_i] << ',' << bc_hits[bc_i] << ',' << bc_batches[bc_i] << ',' << bc_wrapper_us[bc_i]")
    assert s!=before,(method,rel)
    (out/f'{method}-{Path(rel).name}.cachefreeze').write_text(before);p.write_text(s)
    patches.extend(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel))
  (out/f'{method}-static-page-cache.patch').write_text(''.join(patches))
