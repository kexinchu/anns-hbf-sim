from pathlib import Path
p=Path('/home/kexin/gpu-rabitq-causal-20261119/main.cpp');s=p.read_text();s=s[s.index('#include "audit.hpp"'):]
s='''#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <optional>
#include <cstdlib>
struct PoolGuard {
 rmm::mr::pool_memory_resource pool{rmm::mr::cuda_memory_resource{},512ull<<20,2ull<<30};
 std::optional<cuda::mr::any_resource<cuda::mr::device_accessible>> old;
 PoolGuard(){if(std::getenv("POOL"))old.emplace(rmm::mr::set_current_device_resource(pool));}
 ~PoolGuard(){if(old)rmm::mr::set_current_device_resource(std::move(*old));}
};
'''+s;p.write_text(s)
