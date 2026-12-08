from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-feedback-20261119/upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/searcher_gpu_quantize_query.cu')
s=p.read_text().replace('if(params.fb_mode && keep)','if((params.fb_mode & 1) && keep)').replace('if(params.fb_mode)candidate_count','if(params.fb_mode & 1)candidate_count').replace('if (params.fb_mode || fb)', 'if ((params.fb_mode & 1) || fb)')
old='kernel<<<gridDim, blockDim, shared_mem_size, stream_>>>(kernelParams);'
new='''if ((fb_mode & 2) && effective_sorted_pairs != d_sorted_pairs && warmup_clusters>0 && warmup_clusters<nprobe) {
          auto first=kernelParams;first.num_pairs=num_queries*warmup_clusters;
          kernel<<<first.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(first);
          auto rest=kernelParams;rest.num_pairs-=first.num_pairs;rest.d_sorted_pairs+=first.num_pairs;
          size_t skip=size_t(first.num_pairs)*split_max_blocks_per_pair;
          if(rest.fb_records)rest.fb_records+=skip*24;
          if(rest.fb_lbs)rest.fb_lbs+=skip*max_candidates_per_pair;
          kernel<<<rest.num_pairs*split_max_blocks_per_pair,blockDim,shared_mem_size,stream_>>>(rest);
        }else{kernel<<<gridDim, blockDim, shared_mem_size, stream_>>>(kernelParams);}'''
print('launchers',s.count(old));s=s.replace(old,new);p.write_text(s)
