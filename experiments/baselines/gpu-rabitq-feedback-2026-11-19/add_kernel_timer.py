from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-feedback-20261119/upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu');s=p.read_text();start=s.index('  const char* fb_path=')
i=s.index('  if (!use_4bit) {',start)
s=s[:i]+'''  bool fb_timing=std::getenv("FB_KERNEL_TIMING")!=nullptr;
  cudaEvent_t fb_begin,fb_end;
  if(fb_timing){cudaEventCreate(&fb_begin);cudaEventCreate(&fb_end);cudaEventRecord(fb_begin,stream_);}
'''+s[i:]
i=s.index('  // Merge results',start)
s=s[:i]+'''  if(fb_timing)cudaEventRecord(fb_end,stream_);
'''+s[i:]
i=s.index('  if(fb_path){\n    static unsigned seq',start)
s=s[:i]+'''  if(fb_timing){float ms;cudaEventSynchronize(fb_end);cudaEventElapsedTime(&ms,fb_begin,fb_end);cudaEventDestroy(fb_begin);cudaEventDestroy(fb_end);fprintf(stdout,"KERNEL %zu %d %d %.9f\\n",num_queries,fb_mode,fb_path!=nullptr,ms);}
'''+s[i:];p.write_text(s)
