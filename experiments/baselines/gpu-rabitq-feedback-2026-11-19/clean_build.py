from pathlib import Path
import subprocess,shutil
p=Path('/home/kexin/gpu-rabitq-feedback-20261119');f=p/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu'
full=f.read_text();(p/'query_instrumented.cu').write_text(full);shutil.copy(p/'bench',p/'bench_timer')
orig=(p/'query_original.cu').read_text();old='kernel<<<gridDim, blockDim, shared_mem_size, stream_>>>(kernelParams);'
new='''if (effective_sorted_pairs != d_sorted_pairs && warmup_clusters>0 && warmup_clusters<nprobe) {
 auto first=kernelParams;first.num_pairs=num_queries*warmup_clusters;
 kernel<<<first.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(first);
 auto rest=kernelParams;rest.num_pairs-=first.num_pairs;rest.d_sorted_pairs+=first.num_pairs;
 kernel<<<rest.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(rest);
 }else{kernel<<<gridDim, blockDim, shared_mem_size, stream_>>>(kernelParams);}'''
for variant in ['wave','recheck']:
 if variant=='wave':s=orig.replace(old,new)
 else:
  s=full;start=s.index('template <int NumBits, bool WithEx, bool UseQueryByteLut');end=s.index('__inline__ __device__ float warpReduceSum',start)
  a=s[start:end].replace('auto* fb = params.fb_records ? params.fb_records + size_t(block_id)*24 : nullptr;','unsigned long long* const fb = nullptr;').replace('params.fb_mode','1')
  s=s[:start]+a+s[end:]
 f.write_text(s);(p/f'query_clean_{variant}.cu').write_text(s)
 with (p/f'clean_{variant}_build.log').open('w') as log:
  subprocess.run(['python3','build.py'],stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run(['python3','link.py'],stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy(p/'bench',p/f'bench_clean_{variant}');print('BUILT',variant,flush=True)
