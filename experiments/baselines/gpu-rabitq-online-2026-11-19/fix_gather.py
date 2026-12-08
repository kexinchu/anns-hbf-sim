from pathlib import Path
r=Path('/home/kexin/gpu-rabitq-online-20261119');p=r/'upstream/cpp/src/neighbors/ivf_rabitq/gpu_index/ivf_gpu.cu';s=p.read_text();old='''      size_t chunk_size = batch_vectors / num_threads;
      size_t start      = tid * chunk_size;
      size_t end        = (tid == num_threads - 1) ? batch_vectors : start + chunk_size;'''
new='''      const size_t active_threads = omp_get_num_threads();
      if (batch_count == 1 && tid == 0) {fprintf(stderr,"GATHER requested=%zu active=%zu\\n",num_threads,active_threads);}
      size_t chunk_size = batch_vectors / active_threads;
      size_t start      = tid * chunk_size;
      size_t end        = (tid == active_threads - 1) ? batch_vectors : start + chunk_size;'''
assert old in s;s=s.replace(old,new);p.write_text(s)
