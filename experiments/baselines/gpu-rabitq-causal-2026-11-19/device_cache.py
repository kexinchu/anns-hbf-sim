from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-causal-20261119/upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu');s=p.read_text()
s=s.replace('  // Launch modified kernel with packed queries instead of LUT','  stageaudit::mark("concat_and_finish_reorder",stream_);\n  // Launch modified kernel with packed queries instead of LUT',1)
s=s.replace('  RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props, dev_id));','''  stageaudit::mark("get_device",stream_);
  static thread_local int cached_id=-1;
  static thread_local cudaDeviceProp cached_props{};
  if(std::getenv("DEVICE_CACHE") && cached_id==dev_id){dev_props=cached_props;}
  else{RAFT_CUDA_TRY(cudaGetDeviceProperties(&dev_props,dev_id));cached_id=dev_id;cached_props=dev_props;}
  stageaudit::mark("device_properties",stream_);''',1)
s=s.replace('stageaudit::mark("seed_and_reorder",stream_)','stageaudit::mark("kernel_attributes",stream_)')
p.write_text(s)
