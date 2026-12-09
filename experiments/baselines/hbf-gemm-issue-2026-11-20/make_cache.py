from pathlib import Path
s=Path('baseline.cu').read_text().replace('using LL=long long;', 'static int carveout=50;\nextern "C" void set_carveout(int value){carveout=value;}\nusing LL=long long;').replace('cudaFuncAttributePreferredSharedMemoryCarveout,100','cudaFuncAttributePreferredSharedMemoryCarveout,carveout')
Path('cache.cu').write_text(s)
s=Path('pipeline_pack.cu').read_text().replace('using LL=long long;', 'static int carveout=50;\nextern "C" void set_carveout(int value){carveout=value;}\nusing LL=long long;').replace('cudaFuncAttributePreferredSharedMemoryCarveout,100','cudaFuncAttributePreferredSharedMemoryCarveout,carveout')
Path('tp_cache.cu').write_text(s)
